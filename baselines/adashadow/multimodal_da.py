from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.da_baselines import (
    batch_to_device,
    build_loader,
    collect_named_param_state,
    finalize_summary,
    forward_backbone,
    get_stream_domains,
    prepare_common_runtime,
    save_standard_outputs,
)
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, evaluate_accuracy, inject_lora, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _score_candidate_blocks(model, loader, candidate_blocks: Sequence[int], device: torch.device, max_batches: int):
    scores = {int(idx): 0.0 for idx in candidate_blocks}
    n = 0
    model.eval()
    for bid, batch in enumerate(loader):
        batch_d = batch_to_device(batch, device)
        out = model.backbone.vilt(
            input_ids=batch_d['input_ids'], attention_mask=batch_d['attention_mask'], pixel_values=batch_d['pixel_values'], pixel_mask=batch_d['pixel_mask'], return_dict=True, output_hidden_states=True
        )
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        logits = model.classifier(model.dropout(pooled))
        probs = torch.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
        entropy = entropy / max(torch.log(torch.tensor(float(probs.size(1)), device=entropy.device)), torch.tensor(1.0, device=entropy.device))
        hs = out.hidden_states
        for idx in candidate_blocks:
            h_in = hs[idx]
            h_out = hs[idx + 1]
            cls_delta = torch.norm(h_out[:, 0, :] - h_in[:, 0, :], dim=1)
            token_delta = torch.norm(h_out - h_in, dim=2).mean(dim=1)
            scores[int(idx)] += float(((0.5 * cls_delta + 0.5 * token_delta) * entropy).mean().item())
        n += 1
        if bid + 1 >= max_batches:
            break
    if n > 0:
        for k in list(scores.keys()):
            scores[k] /= float(n)
    mean_entropy = 0.0 if n == 0 else float(entropy.mean().item())
    return scores, mean_entropy


def _select_blocks(scores: Dict[int, float], sigma: float, explicit_topk: int) -> List[int]:
    if explicit_topk > 0:
        topk = min(explicit_topk, len(scores))
    else:
        topk = max(1, int(round(len(scores) * sigma)))
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [int(idx) for idx, _ in ordered[:topk]]


def _set_sparse_trainable(model, selected_blocks: Sequence[int], train_classifier: bool):
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        for idx in selected_blocks:
            if name.startswith(f'backbone.vilt.encoder.layer.{idx}.') and ('.lora_A' in name or '.lora_B' in name):
                p.requires_grad = True
        if train_classifier and name.startswith('classifier.'):
            p.requires_grad = True


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashadow-mm-da')
    data_root = os.environ.get('DA_BDDA_ROOT', DATA_ROOT_DEFAULT)
    model_root = os.environ.get('DA_VILT_MODEL_ROOT', MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    batch_size = int(os.environ.get('DA_BATCH_SIZE', '16'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '4'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '1024'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '512'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(512, eval_samples))))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    lr = float(os.environ.get('DA_LR', '1e-4'))
    num_steps = int(os.environ.get('DA_ADASHADOW_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    lora_rank = int(os.environ.get('DA_LORA_RANK', '8'))
    lora_alpha = float(os.environ.get('DA_LORA_ALPHA', '16'))
    lora_dropout = float(os.environ.get('DA_LORA_DROPOUT', '0.0'))
    lora_last_n = int(os.environ.get('DA_LORA_LAST_N', '4'))
    score_batches = int(os.environ.get('DA_ADASHADOW_SCORE_BATCHES', '4'))
    sigma = float(os.environ.get('DA_ADASHADOW_SIGMA', '0.5'))
    topk = int(os.environ.get('DA_ADASHADOW_TOPK', '0'))
    train_classifier = os.environ.get('DA_LORA_TRAIN_CLASSIFIER', '1') == '1'

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, 0, 0, False, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    inject_lora(model, last_n_blocks=lora_last_n, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout, target_modules=['query', 'value'])
    model.to(device)
    clear_guard_loader = runtime['clear_guard_loader']
    processor = runtime['processor']
    candidate_blocks = list(range(max(0, len(model.backbone.vilt.encoder.layer) - max(1, lora_last_n)), len(model.backbone.vilt.encoder.layer)))
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    for rid, domain in enumerate(get_stream_domains(num_cycles, windows_per_domain, DOMAINS)):
        domain_name = f'BDD-A-{domain}'
        train_loader, _ = build_loader(data_root, f'{domain}.jsonl', train_samples, batch_size, workers, 1000 + rid, processor, True)
        eval_loader, _ = build_loader(data_root, f'{domain}.jsonl', eval_samples, batch_size, workers, 2000 + rid, processor, False)
        before_acc = evaluate_accuracy(model, eval_loader, device)
        clear_before_acc = evaluate_accuracy(model, clear_guard_loader, device)
        pre_state = collect_named_param_state(model)
        scores, mean_entropy = _score_candidate_blocks(model, train_loader, candidate_blocks, device, score_batches)
        selected_blocks = _select_blocks(scores, sigma=sigma, explicit_topk=topk)
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'AdaShadow', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})
        _set_sparse_trainable(model, selected_blocks, train_classifier=train_classifier)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr) if params else None
        t0 = time.time(); monitor.start(); step = 0
        while opt is not None and step < num_steps:
            for batch in train_loader:
                batch_d = batch_to_device(batch, device)
                logits, _, _ = forward_backbone(model, batch_d, device)
                probs = torch.softmax(logits, dim=1)
                conf, pseudo = probs.max(dim=1)
                mask = conf > pseudo_thresh
                loss_t = F.cross_entropy(logits[mask], pseudo[mask]) if mask.any() else logits.sum() * 0.0
                loss = loss_t
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                    iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'AdaShadow', 'adapt_iter': int(step), 'robust_risk': 0.0, 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
                if step >= num_steps:
                    break
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            after_acc = evaluate_accuracy(model, eval_loader, device)
            clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
            rollback = 1
        monitor.stop(); elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': 'AdaShadow', 'action_steps': num_steps, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': float(mean_entropy), 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'selected_blocks': ','.join(str(x) for x in selected_blocks), 'selected_block_count': len(selected_blocks), 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=AdaShadow blocks={selected_blocks} acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, {'avg_selected_block_count': float(sum(h['selected_block_count'] for h in history) / max(len(history), 1))}))
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, {'avg_selected_block_count': float(sum(h['selected_block_count'] for h in history) / max(len(history), 1))})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
