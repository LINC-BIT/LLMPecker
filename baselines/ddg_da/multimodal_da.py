from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.da_baselines import (
    batch_to_device,
    build_loader,
    finalize_summary,
    get_stream_domains,
    l2_anchor_loss,
    prepare_common_runtime,
    save_standard_outputs,
)
from applications.multimodal.ddg_da_support import DDGRepresentationEncoder, encode_window_concept, extract_sample_representation, random_drift_augment_batch, stack_history_concepts, weight_entropy
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, SOURCE_TRAIN_FILE, evaluate_accuracy, load_jsonl, make_dataloader, sample_rows, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _build_weighted_loader(rows, weights: torch.Tensor, batch_size: int, workers: int, processor):
    subset = make_dataloader(rows, batch_size=batch_size, workers=workers, shuffle=False, processor=processor).dataset
    sampler = WeightedRandomSampler(weights=weights.cpu(), num_samples=len(weights), replacement=True)
    return torch.utils.data.DataLoader(subset, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=True, collate_fn=lambda b: processor and __import__('applications.multimodal.driver_attention', fromlist=['collate_multimodal']).collate_multimodal(b, processor))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'ddg-mm-da')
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
    lr = float(os.environ.get('DA_LR', '1e-5'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    history_windows = int(os.environ.get('DA_DDG_HISTORY_WINDOWS', '3'))
    concept_dim = int(os.environ.get('DA_DDG_CONCEPT_DIM', '128'))
    hidden_dim = int(os.environ.get('DA_DDG_HIDDEN_DIM', '256'))
    source_memory_samples = int(os.environ.get('DA_DDG_SOURCE_MEMORY_SAMPLES', '1024'))
    ddg_steps = int(os.environ.get('DA_DDG_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    max_batches = int(os.environ.get('DA_DDG_MAX_BATCHES', '4'))
    last_n_blocks = int(os.environ.get('DA_DDG_LAST_N', '2'))

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, 0, 0, False, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    clear_guard_loader = runtime['clear_guard_loader']
    processor = runtime['processor']
    anchor_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    pooled_dim = model.classifier.in_features
    num_labels = model.classifier.out_features
    encoder = DDGRepresentationEncoder(input_dim=pooled_dim + num_labels, concept_dim=concept_dim, hidden_dim=hidden_dim).to(device)
    history_concepts: Deque[torch.Tensor] = deque(maxlen=history_windows)
    src_rows = load_jsonl(os.path.join(data_root, SOURCE_TRAIN_FILE))
    src_rows = sample_rows(src_rows, source_memory_samples, 2027)
    src_loader = make_dataloader(src_rows, batch_size=batch_size, workers=workers, shuffle=False, processor=processor)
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
        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        concept = encode_window_concept(model, train_loader, encoder, device, max_batches=max_batches)
        history_concepts.append(concept.detach().cpu())
        if len(history_concepts) > 1:
            hist = stack_history_concepts(list(history_concepts), history_windows=history_windows)
            pred_strength = float(torch.norm(hist[-1] - hist[0]).item() / max((hist[-1] - hist[0]).numel() ** 0.5, 1.0))
        else:
            hist = stack_history_concepts(list(history_concepts), history_windows=history_windows)
            pred_strength = 0.0
        # compute source weights from current concept similarity
        repr_list = []
        for batch in src_loader:
            sample_repr, _pooled, _probs = extract_sample_representation(model, batch, encoder, device)
            repr_list.append(sample_repr.detach().cpu())
        sample_repr = torch.cat(repr_list, dim=0)
        current_concept = hist[-1]
        sims = F.normalize(sample_repr, dim=-1) @ F.normalize(current_concept.unsqueeze(0), dim=-1).T
        weights = torch.softmax(sims.squeeze(1), dim=0)
        weight_entropy_value = float(weight_entropy(weights).item())
        sampler = WeightedRandomSampler(weights=weights.cpu(), num_samples=len(weights), replacement=True)
        src_ds = make_dataloader(src_rows, batch_size=batch_size, workers=workers, shuffle=False, processor=processor).dataset
        replay_loader = torch.utils.data.DataLoader(src_ds, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=True, collate_fn=lambda b: __import__('applications.multimodal.driver_attention', fromlist=['collate_multimodal']).collate_multimodal(b, processor))
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'DDG-DA', 'adapt_iter': 0, 'robust_risk': float(pred_strength), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        for blk in model.backbone.vilt.encoder.layer[-max(1, int(last_n_blocks)):]:
            for p in blk.parameters():
                p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        t0 = time.time(); monitor.start(); step = 0
        while step < ddg_steps:
            for batch in replay_loader:
                bd = batch_to_device(batch, device)
                bd['pixel_values'] = random_drift_augment_batch(bd['pixel_values'], min(1.0, 4.0 * pred_strength))
                out = model.backbone.vilt(input_ids=bd['input_ids'], attention_mask=bd['attention_mask'], pixel_values=bd['pixel_values'], pixel_mask=bd['pixel_mask'], return_dict=True)
                pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
                logits = model.classifier(model.dropout(pooled))
                loss_src = F.cross_entropy(logits, bd['labels'])
                loss_l2 = l2_anchor_loss(model, anchor_params, device)
                loss = loss_src + lambda_l2 * loss_l2
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(iter_eval_every, 1) == 0 or step == ddg_steps:
                    iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'DDG-DA', 'adapt_iter': int(step), 'robust_risk': float(pred_strength), 'loss_total': float(loss.detach().item()), 'loss_t': 0.0, 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
                if step >= ddg_steps:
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
        row = {'round': rid, 'target_domain': domain_name, 'action': 'DDG-DA', 'action_steps': ddg_steps, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': float(pred_strength), 'novelty': 0.0, 'robust_risk': float(pred_strength), 'weight_entropy': weight_entropy_value, 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=DDG-DA strength={pred_strength:.4f} acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every))
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
