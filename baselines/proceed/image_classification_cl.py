from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.cl_baselines import (
    accuracy_with_stats,
    base_round_row,
    finalize_summary,
    get_common_cfg,
    l2_anchor_loss,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
)
from applications.image_classification.proceed_support import (
    ProceedConceptEncoder,
    apply_proceed_scales,
    clear_proceed_scales,
    compute_window_delta,
    wrap_vit_with_proceed,
)

set_random_seed(1)
torch.set_num_threads(4)


def _freeze_for_feedback(model, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if action_name == 'A1':
        blocks = model.vit.encoder.layer[-1:]
    elif action_name == 'A2':
        blocks = model.vit.encoder.layer[-2:]
    else:
        blocks = model.vit.encoder.layer[-4:]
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
        depth = float(li + 1) / float(max(len(layer_specs), 1))
        coeff = 1.0 + float(strength) * (0.25 + 0.35 * depth) * (1.0 + mean_coeff)
        alpha = torch.ones(spec.in_features, device=delta.device, dtype=delta.dtype) * coeff
        beta = torch.ones(spec.out_features, device=delta.device, dtype=delta.dtype) * coeff
        scales[spec.key] = (alpha, beta)
    return scales


def _accuracy(model, loader, device):
    return accuracy_with_stats(model, loader, device)['acc']


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_PROCEED_NUM_WORKERS', os.environ.get('CL_BASELINE_NUM_WORKERS', '0')))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'proceed-cl')
    lr = float(os.environ.get('CL_PROCEED_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feedback_batches = int(os.environ.get('CL_PROCEED_MAX_BATCHES', '4'))
    last_n_blocks = int(os.environ.get('CL_PROCEED_LAST_N', '4'))
    concept_dim = int(os.environ.get('CL_PROCEED_CONCEPT_DIM', '128'))
    hidden_dim = int(os.environ.get('CL_PROCEED_HIDDEN_DIM', '256'))
    base_steps = int(os.environ.get('CL_PROCEED_FB_STEPS', '8'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = runtime['model']
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    layer_specs, wrapped = wrap_vit_with_proceed(model, last_n_blocks=last_n_blocks, include_classifier=True)
    prev_encoder = ProceedConceptEncoder(model.config.hidden_size + model.classifier.out_features, concept_dim, hidden_dim).to(device)
    curr_encoder = ProceedConceptEncoder(model.config.hidden_size + model.classifier.out_features, concept_dim, hidden_dim).to(device)
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_train_loader: Optional[object] = None

    for rid, task_name in enumerate(runtime['stream_tasks']):
        train_loader, eval_loader = make_window_loaders(cfg, task_name, rid)
        clear_proceed_scales(model)
        before = accuracy_with_stats(model, eval_loader, device)
        guard_before = _accuracy(model, runtime['source_guard_loader'], device)
        delta_norm = 0.0
        action_name = 'A1'
        max_steps = 0
        if prev_train_loader is not None:
            delta, _a, _b = compute_window_delta(model, prev_train_loader, train_loader, prev_encoder, curr_encoder, device, feedback_batches)
            delta_norm = float(torch.norm(delta).item() / max(math.sqrt(delta.numel()), 1.0))
            action_name = _action_name_from_strength(delta_norm)
            apply_proceed_scales(wrapped, _heuristic_scales(layer_specs, delta, min(1.0, 4.0 * delta_norm)))
            max_steps = {'A1': base_steps, 'A2': base_steps * 2, 'A3': base_steps * 4}[action_name]

        iteration_history.append({
            'round': rid,
            'target_domain': 'GTSRB-%s' % task_name,
            'action': 'PROCEED-%s' % action_name,
            'adapt_iter': 0,
            'robust_risk': delta_norm,
            'iter_after_acc': before['acc'],
            'iter_clear_after_acc': guard_before,
            'rollback': 0,
        })

        t0 = time.time()
        monitor.start()
        step = 0
        if max_steps > 0:
            _freeze_for_feedback(model, action_name)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            while step < max_steps:
                for x, y in train_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    loss_t = model(x, labels=y).loss
                    loss_src = torch.zeros((), device=device)
                    if runtime['source_iter'] is not None and lambda_src > 0:
                        xs, ys = next(runtime['source_iter'])
                        xs = xs.to(device, non_blocking=True)
                        ys = ys.to(device, non_blocking=True)
                        loss_src = model(xs, labels=ys).loss
                    loss_l2 = l2_anchor_loss(model, anchor, device)
                    loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    step += 1
                    if step % max(cfg['iter_eval_every'], 1) == 0 or step == max_steps:
                        it = _accuracy(model, eval_loader, device)
                        it_guard = _accuracy(model, runtime['source_guard_loader'], device)
                        iteration_history.append({
                            'round': rid,
                            'target_domain': 'GTSRB-%s' % task_name,
                            'action': 'PROCEED-%s' % action_name,
                            'adapt_iter': step,
                            'robust_risk': delta_norm,
                            'loss_total': float(loss.detach().item()),
                            'loss_t': float(loss_t.detach().item()),
                            'loss_src': float(loss_src.detach().item()),
                            'loss_l2': float(loss_l2.detach().item()),
                            'iter_after_acc': it,
                            'iter_clear_after_acc': it_guard,
                            'rollback': 0,
                        })
                    if step >= max_steps:
                        break
        after_acc = _accuracy(model, eval_loader, device)
        guard_after = _accuracy(model, runtime['source_guard_loader'], device)
        clear_proceed_scales(model)
        monitor.stop()
        elapsed = time.time() - t0
        row = base_round_row(
            rid,
            task_name,
            'PROCEED-%s' % action_name,
            before['acc'],
            after_acc,
            elapsed,
            monitor.summarize(),
            action_steps=max_steps,
            clear_before_acc=guard_before,
            clear_after_acc=guard_after,
            robust_risk=delta_norm,
            risk_score=delta_norm,
            uncertainty=before['uncertainty'],
            severity=before['severity'],
            rollback=0,
        )
        history.append(row)
        logger.info('[round=%d] GTSRB-%s action=PROCEED-%s delta=%.4f acc=%.4f->%.4f' % (rid, task_name, action_name, delta_norm, before['acc'], after_acc))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))
        prev_train_loader = train_loader

    summary = finalize_summary(history, iteration_history, cfg, extra={'proceed_last_n': last_n_blocks})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

