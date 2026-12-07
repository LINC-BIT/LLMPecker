from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.cl_baselines import (
    accuracy_with_stats,
    base_round_row,
    extract_logits,
    finalize_summary,
    get_common_cfg,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
)

set_random_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _pht_move_bias(model, loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor):
    logits = extract_logits(model, loader, device)
    if logits.numel() == 0:
        return {'num_updated_classes': 0, 'mean_abs_bias_shift': 0.0}
    n, c = logits.shape
    quota = max(int(region_frac * n), int(min_region))
    top2_vals, top2_idx = torch.topk(logits, k=min(2, c), dim=1)
    pred = top2_idx[:, 0]
    top1 = top2_vals[:, 0]
    top2 = top2_vals[:, 1] if c > 1 else torch.full_like(top1, -1e9)
    old = model.classifier.bias.detach().clone()
    new = old.clone()
    deltas = []
    for cls in range(c):
        other = torch.where(pred == cls, top2, top1)
        margin = logits[:, cls] - other
        pos = margin[pred == cls]
        neg = margin[pred != cls]
        if pos.numel() < min_region or neg.numel() < min_region:
            continue
        delta = -0.5 * (torch.topk(pos, k=min(quota, pos.numel()), largest=False).values.mean() + torch.topk(neg, k=min(quota, neg.numel()), largest=True).values.mean())
        delta = torch.clamp(delta * step_size, -max_bias_shift, max_bias_shift)
        if torch.isfinite(delta):
            deltas.append(float(delta.item()))
            new[cls] = new[cls] + delta
    if source_anchor > 0:
        new = (1.0 - source_anchor) * new + source_anchor * source_bias.to(new.device)
    model.classifier.bias.data.copy_(new.to(model.classifier.bias.device))
    return {
        'num_updated_classes': len(deltas),
        'mean_abs_bias_shift': float(np.mean(np.abs(deltas))) if deltas else 0.0,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_PHT_NUM_WORKERS', os.environ.get('CL_BASELINE_NUM_WORKERS', '0')))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'pht-cl')
    region_frac = float(os.environ.get('CL_PHT_REGION_FRAC', '0.02'))
    min_region = int(os.environ.get('CL_PHT_MIN_REGION', '8'))
    max_bias_shift = float(os.environ.get('CL_PHT_MAX_BIAS_SHIFT', '0.25'))
    step_size = float(os.environ.get('CL_PHT_STEP_SIZE', '1.0'))
    source_anchor = float(os.environ.get('CL_PHT_SOURCE_ANCHOR', '0.0'))

    runtime = prepare_runtime(cfg, device, use_source_replay=False, caller_file=__file__)
    model = runtime['model']
    if model.classifier.bias is None:
        raise ValueError('classifier bias required by PHT')
    source_bias = model.classifier.bias.detach().cpu().clone()
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, task_name in enumerate(runtime['stream_tasks']):
        train_loader, eval_loader = make_window_loaders(cfg, task_name, rid)
        before = accuracy_with_stats(model, eval_loader, device)
        guard_before = accuracy_with_stats(model, runtime['source_guard_loader'], device)['acc']
        iteration_history.append({
            'round': rid,
            'target_domain': 'GTSRB-%s' % task_name,
            'action': 'PHT',
            'adapt_iter': 0,
            'iter_after_acc': before['acc'],
            'iter_clear_after_acc': guard_before,
            'rollback': 0,
        })
        t0 = time.time()
        monitor.start()
        info = _pht_move_bias(model, train_loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor)
        after = accuracy_with_stats(model, eval_loader, device)
        guard_after = accuracy_with_stats(model, runtime['source_guard_loader'], device)['acc']
        monitor.stop()
        elapsed = time.time() - t0
        iteration_history.append({
            'round': rid,
            'target_domain': 'GTSRB-%s' % task_name,
            'action': 'PHT',
            'adapt_iter': 1,
            'iter_after_acc': after['acc'],
            'iter_clear_after_acc': guard_after,
            'rollback': 0,
        })
        row = base_round_row(
            rid,
            task_name,
            'PHT',
            before['acc'],
            after['acc'],
            elapsed,
            monitor.summarize(),
            action_steps=1,
            clear_before_acc=guard_before,
            clear_after_acc=guard_after,
            severity=before['severity'],
            uncertainty=before['uncertainty'],
            rollback=0,
            **info
        )
        history.append(row)
        logger.info('[round=%d] GTSRB-%s action=PHT acc=%.4f->%.4f' % (rid, task_name, before['acc'], after['acc']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))

    summary = finalize_summary(history, iteration_history, cfg)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

