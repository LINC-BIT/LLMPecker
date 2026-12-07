from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Deque, Dict, List

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.cl_baselines import (
    accuracy_with_stats,
    base_round_row,
    feature_centroid,
    finalize_summary,
    freeze_last_n_blocks,
    get_common_cfg,
    l2_anchor_loss,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
)

set_random_seed(1)
torch.set_num_threads(4)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_MCDDD_NUM_WORKERS', os.environ.get('CL_BASELINE_NUM_WORKERS', '0')))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'mcddd-cl')
    lr = float(os.environ.get('CL_MCDDD_LR', os.environ.get('CL_LR', '1e-5')))
    steps = int(os.environ.get('CL_MCDDD_STEPS', os.environ.get('CL_A2_STEPS', '16')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feature_batches = int(os.environ.get('CL_MCDDD_FEATURE_BATCHES', '4'))
    history_windows = int(os.environ.get('CL_MCDDD_HISTORY_WINDOWS', '3'))
    trigger_th = float(os.environ.get('CL_MCDDD_TRIGGER_TH', '0.35'))
    last_n_blocks = int(os.environ.get('CL_MCDDD_LAST_N', '2'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = runtime['model']
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    feature_history: Deque[torch.Tensor] = deque(maxlen=history_windows)
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, task_name in enumerate(runtime['stream_tasks']):
        train_loader, eval_loader = make_window_loaders(cfg, task_name, rid)
        before = accuracy_with_stats(model, eval_loader, device)
        guard_before = accuracy_with_stats(model, runtime['source_guard_loader'], device)['acc']
        centroid = feature_centroid(model, train_loader, device, feature_batches)
        discrepancy = 0.0
        if feature_history:
            discrepancy = max(float(torch.norm(centroid - h, dim=1).mean().item()) for h in feature_history)
        feature_history.append(centroid)
        trigger = discrepancy > trigger_th and len(feature_history) >= history_windows
        iteration_history.append({
            'round': rid,
            'target_domain': 'GTSRB-%s' % task_name,
            'action': 'MCD-DD',
            'adapt_iter': 0,
            'robust_risk': discrepancy,
            'mcd_score': discrepancy,
            'drift_detected': int(trigger),
            'iter_after_acc': before['acc'],
            'iter_clear_after_acc': guard_before,
            'rollback': 0,
        })
        t0 = time.time()
        monitor.start()
        step = 0
        if trigger:
            freeze_last_n_blocks(model, last_n_blocks)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            while step < steps:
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
                    if step % max(cfg['iter_eval_every'], 1) == 0 or step == steps:
                        it = accuracy_with_stats(model, eval_loader, device)['acc']
                        it_guard = accuracy_with_stats(model, runtime['source_guard_loader'], device)['acc']
                        iteration_history.append({
                            'round': rid,
                            'target_domain': 'GTSRB-%s' % task_name,
                            'action': 'MCD-DD',
                            'adapt_iter': step,
                            'robust_risk': discrepancy,
                            'mcd_score': discrepancy,
                            'drift_detected': int(trigger),
                            'loss_total': float(loss.detach().item()),
                            'loss_t': float(loss_t.detach().item()),
                            'loss_src': float(loss_src.detach().item()),
                            'loss_l2': float(loss_l2.detach().item()),
                            'iter_after_acc': it,
                            'iter_clear_after_acc': it_guard,
                            'rollback': 0,
                        })
                    if step >= steps:
                        break
        after = accuracy_with_stats(model, eval_loader, device)
        guard_after = accuracy_with_stats(model, runtime['source_guard_loader'], device)['acc']
        monitor.stop()
        elapsed = time.time() - t0
        row = base_round_row(
            rid,
            task_name,
            'MCD-DD',
            before['acc'],
            after['acc'],
            elapsed,
            monitor.summarize(),
            action_steps=steps if trigger else 0,
            clear_before_acc=guard_before,
            clear_after_acc=guard_after,
            trigger=int(trigger),
            drift_detected=int(trigger),
            mcd_score=discrepancy,
            risk_score=discrepancy,
            robust_risk=discrepancy,
            severity=before['severity'],
            uncertainty=before['uncertainty'],
            rollback=0,
        )
        history.append(row)
        logger.info('[round=%d] GTSRB-%s action=MCD-DD trigger=%d score=%.4f acc=%.4f->%.4f' % (rid, task_name, int(trigger), discrepancy, before['acc'], after['acc']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))

    summary = finalize_summary(history, iteration_history, cfg, extra={'mcddd_last_n': last_n_blocks})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

