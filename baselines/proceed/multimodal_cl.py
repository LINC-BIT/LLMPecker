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
from applications.multimodal.cl_baselines import base_round_row, batch_to_device, evaluate_metrics, finalize_summary, get_common_cfg, get_stream_events, l2_anchor_loss, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.multimodal.crisismmd import set_seed
from applications.multimodal.proceed_support import ProceedConceptEncoder, apply_proceed_scales, clear_proceed_scales, compute_window_delta, wrap_vilt_with_proceed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


def _freeze_for_feedback(model, action_name: str):
    for p in model.parameters(): p.requires_grad = False
    for p in model.classifier.parameters(): p.requires_grad = True
    if action_name == 'A1': blocks = model.backbone.vilt.encoder.layer[-1:]
    elif action_name == 'A2': blocks = model.backbone.vilt.encoder.layer[-2:]
    else: blocks = model.backbone.vilt.encoder.layer[-4:]
    for blk in blocks:
        for p in blk.parameters(): p.requires_grad = True


def _action_name_from_strength(strength: float) -> str:
    if strength < 0.12: return 'A1'
    if strength < 0.25: return 'A2'
    return 'A3'


def _heuristic_scales(layer_specs, delta: torch.Tensor, strength: float):
    scales = {}; base = torch.tanh(delta); mean_coeff = float(base.abs().mean().item())
    for li, spec in enumerate(layer_specs):
        depth = (li + 1) / float(max(len(layer_specs), 1))
        coeff = 1.0 + float(strength) * (0.25 + 0.35 * depth) * (1.0 + mean_coeff)
        alpha = torch.ones(spec.in_features, device=delta.device, dtype=delta.dtype) * coeff
        beta = torch.ones(spec.out_features, device=delta.device, dtype=delta.dtype) * coeff
        scales[spec.key] = (alpha, beta)
    return scales


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'proceed-crisismmd-cl')
    lr = float(os.environ.get('CL_PROCEED_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feedback_batches = int(os.environ.get('CL_PROCEED_MAX_BATCHES', '4'))
    last_n_blocks = int(os.environ.get('CL_PROCEED_LAST_N', '4'))
    concept_dim = int(os.environ.get('CL_PROCEED_CONCEPT_DIM', '128'))
    hidden_dim = int(os.environ.get('CL_PROCEED_HIDDEN_DIM', '256'))
    base_steps = int(os.environ.get('CL_PROCEED_FB_STEPS', '8'))
    runtime = prepare_runtime(cfg, device, use_source_replay=True)
    model = runtime['model']
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    layer_specs, wrapped = wrap_vilt_with_proceed(model, last_n_blocks=last_n_blocks, include_classifier=True)
    prev_encoder = ProceedConceptEncoder(model.classifier.in_features + model.classifier.out_features, concept_dim, hidden_dim).to(device)
    curr_encoder = ProceedConceptEncoder(model.classifier.in_features + model.classifier.out_features, concept_dim, hidden_dim).to(device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    prev_train_loader: Optional[object] = None
    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        train_loader, eval_loader, _train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=True)
        clear_proceed_scales(model)
        before = evaluate_metrics(model, eval_loader, device)
        delta_norm = 0.0; action_name = 'A1'
        if prev_train_loader is not None:
            delta, _a, _b = compute_window_delta(model, prev_train_loader, train_loader, prev_encoder, curr_encoder, device, feedback_batches)
            delta_norm = float(torch.norm(delta).item() / max(math.sqrt(delta.numel()), 1.0))
            action_name = _action_name_from_strength(delta_norm)
            apply_proceed_scales(wrapped, _heuristic_scales(layer_specs, delta, min(1.0, 4.0 * delta_norm)))
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': f'PROCEED-{action_name}', 'adapt_iter': 0, 'robust_risk': delta_norm, 'iter_after_acc': before['acc'], 'iter_after_macro_f1': before['macro_f1'], 'rollback': 0})
        max_steps = {'A1': base_steps, 'A2': base_steps * 2, 'A3': base_steps * 4}[action_name] if prev_train_loader is not None else 0
        t0 = time.time(); monitor.start(); step = 0
        if max_steps > 0:
            _freeze_for_feedback(model, action_name)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            while step < max_steps:
                for batch_t in train_loader:
                    bt = batch_to_device(batch_t, device)
                    logits_t = model(input_ids=bt['input_ids'], attention_mask=bt['attention_mask'], pixel_values=bt['pixel_values'], pixel_mask=bt['pixel_mask'])
                    loss_t = F.cross_entropy(logits_t, bt['labels'])
                    loss_src = torch.zeros((), device=device)
                    if runtime['source_iter'] is not None and lambda_src > 0:
                        bs = batch_to_device(next(runtime['source_iter']), device)
                        logits_s = model(input_ids=bs['input_ids'], attention_mask=bs['attention_mask'], pixel_values=bs['pixel_values'], pixel_mask=bs['pixel_mask'])
                        loss_src = F.cross_entropy(logits_s, bs['labels'])
                    loss_l2 = l2_anchor_loss(model, anchor, device)
                    loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                    if step % max(cfg['iter_eval_every'], 1) == 0 or step == max_steps:
                        it = evaluate_metrics(model, eval_loader, device)
                        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': f'PROCEED-{action_name}', 'adapt_iter': step, 'robust_risk': delta_norm, 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': it['acc'], 'iter_after_macro_f1': it['macro_f1'], 'rollback': 0})
                    if step >= max_steps: break
        after = evaluate_metrics(model, eval_loader, device)
        clear_proceed_scales(model)
        monitor.stop(); elapsed = time.time() - t0
        row = base_round_row(rid, event, f'PROCEED-{action_name}', before, after, elapsed, monitor.summarize(), action_steps=max_steps, robust_risk=delta_norm, risk_score=delta_norm, rollback=0)
        history.append(row)
        logger.info(f"[round={rid}] CrisisMMD-{event} action=PROCEED-{action_name} delta={delta_norm:.4f} acc={before['acc']:.4f}->{after['acc']:.4f}")
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every']))
        prev_train_loader = train_loader
    summary = finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every'])
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
