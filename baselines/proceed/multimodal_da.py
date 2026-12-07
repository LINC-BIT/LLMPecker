from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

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
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, evaluate_accuracy, set_seed
from applications.multimodal.proceed_support import (
    ProceedConceptEncoder,
    apply_proceed_scales,
    clear_proceed_scales,
    compute_window_delta,
    wrap_vilt_with_proceed,
)
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _freeze_for_feedback(model, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if action_name == 'A1':
        blocks = []
    elif action_name == 'A2':
        blocks = model.backbone.vilt.encoder.layer[-2:]
    else:
        blocks = model.backbone.vilt.encoder.layer[-4:]
    for blk in blocks:
        for p in blk.parameters():
            p.requires_grad = True


def _action_name_from_strength(strength: float) -> str:
    if strength < 0.12:
        return 'A1'
    if strength < 0.25:
        return 'A2'
    return 'A3'


def _heuristic_scales(layer_specs, delta: torch.Tensor, strength: float):
    scales = {}
    base = torch.tanh(delta)
    mean_coeff = float(base.abs().mean().item())
    for li, spec in enumerate(layer_specs):
        depth = (li + 1) / float(max(len(layer_specs), 1))
        coeff = 1.0 + float(strength) * (0.25 + 0.35 * depth) * (1.0 + mean_coeff)
        alpha = torch.ones(spec.in_features, device=delta.device, dtype=delta.dtype) * coeff
        beta = torch.ones(spec.out_features, device=delta.device, dtype=delta.dtype) * coeff
        scales[spec.key] = (alpha, beta)
    return scales


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'proceed-mm-da')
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
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '1024'))
    source_replay_batch = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '16'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.5'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    feedback_batches = int(os.environ.get('DA_PROCEED_MAX_BATCHES', '4'))
    last_n_blocks = int(os.environ.get('DA_PROCEED_LAST_N', '4'))
    concept_dim = int(os.environ.get('DA_PROCEED_CONCEPT_DIM', '128'))
    hidden_dim = int(os.environ.get('DA_PROCEED_HIDDEN_DIM', '256'))
    feedback_base_steps = int(os.environ.get('DA_PROCEED_FB_STEPS', '8'))

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, source_replay_samples, source_replay_batch, True, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    clear_guard_loader = runtime['clear_guard_loader']
    source_iter = runtime['source_iter']
    processor = runtime['processor']
    anchor_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    layer_specs, wrapped = wrap_vilt_with_proceed(model, last_n_blocks=last_n_blocks, include_classifier=True)
    pooled_dim = model.classifier.in_features
    num_labels = model.classifier.out_features
    prev_encoder = ProceedConceptEncoder(input_dim=pooled_dim + num_labels, concept_dim=concept_dim, hidden_dim=hidden_dim).to(device)
    curr_encoder = ProceedConceptEncoder(input_dim=pooled_dim + num_labels, concept_dim=concept_dim, hidden_dim=hidden_dim).to(device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_train_loader = None
    prev_domain_name: Optional[str] = None

    for rid, domain in enumerate(get_stream_domains(num_cycles, windows_per_domain, DOMAINS)):
        domain_name = f'BDD-A-{domain}'
        train_loader, _ = build_loader(data_root, f'{domain}.jsonl', train_samples, batch_size, workers, 1000 + rid, processor, True)
        eval_loader, _ = build_loader(data_root, f'{domain}.jsonl', eval_samples, batch_size, workers, 2000 + rid, processor, False)
        clear_proceed_scales(model)
        before_acc = evaluate_accuracy(model, eval_loader, device)
        clear_before_acc = evaluate_accuracy(model, clear_guard_loader, device)
        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        delta_norm = 0.0
        action_name = 'A1'
        if prev_train_loader is not None:
            delta, _c_prev, _c_curr = compute_window_delta(model, prev_train_loader, train_loader, prev_encoder, curr_encoder, device, feedback_batches)
            delta_norm = float(torch.norm(delta).item() / max(math.sqrt(delta.numel()), 1.0))
            action_name = _action_name_from_strength(delta_norm)
            scales = _heuristic_scales(layer_specs, delta, strength=min(1.0, 4.0 * delta_norm))
            apply_proceed_scales(wrapped, scales)
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': f'PROCEED-{action_name}', 'adapt_iter': 0, 'robust_risk': float(delta_norm), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})

        if prev_train_loader is not None:
            _freeze_for_feedback(model, action_name)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr) if params else None
        else:
            opt = None
        t0 = time.time(); monitor.start(); step = 0
        max_steps = {'A1': feedback_base_steps, 'A2': feedback_base_steps * 2, 'A3': feedback_base_steps * 4}[action_name]
        while opt is not None and step < max_steps:
            for batch_t in prev_train_loader:
                batch_s = next(source_iter)
                bt = batch_to_device(batch_t, device)
                bs = batch_to_device(batch_s, device)
                logits_t = model.classifier(model.dropout(model.backbone.vilt(input_ids=bt['input_ids'], attention_mask=bt['attention_mask'], pixel_values=bt['pixel_values'], pixel_mask=bt['pixel_mask'], return_dict=True).pooler_output))
                probs = torch.softmax(logits_t, dim=1)
                conf, pseudo = probs.max(dim=1)
                mask = conf > pseudo_thresh
                loss_t = F.cross_entropy(logits_t[mask], pseudo[mask]) if mask.any() else logits_t.sum() * 0.0
                logits_s = model.classifier(model.dropout(model.backbone.vilt(input_ids=bs['input_ids'], attention_mask=bs['attention_mask'], pixel_values=bs['pixel_values'], pixel_mask=bs['pixel_mask'], return_dict=True).pooler_output))
                loss_src = F.cross_entropy(logits_s, bs['labels'])
                loss_l2 = l2_anchor_loss(model, anchor_params, device)
                loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(iter_eval_every, 1) == 0 or step == max_steps:
                    iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': f'PROCEED-{action_name}', 'adapt_iter': int(step), 'robust_risk': float(delta_norm), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
                if step >= max_steps:
                    break
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_proceed_scales(model)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            clear_proceed_scales(model)
            after_acc = evaluate_accuracy(model, eval_loader, device)
            clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
            rollback = 1
        monitor.stop(); elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': f'PROCEED-{action_name}', 'action_steps': max_steps if prev_train_loader is not None else 0, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': float(delta_norm), 'novelty': 0.0, 'robust_risk': float(delta_norm), 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=PROCEED-{action_name} delta={delta_norm:.4f} acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every))
        prev_train_loader = train_loader
        prev_domain_name = domain_name
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
