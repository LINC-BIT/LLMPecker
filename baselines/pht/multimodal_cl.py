from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed
from applications.multimodal.cl_baselines import base_round_row, evaluate_metrics, finalize_summary, forward_logits, get_common_cfg, get_stream_events, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.multimodal.crisismmd import set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


@torch.no_grad()
def _collect_logits(model, loader, device):
    out = []
    for batch in loader:
        logits, _ = forward_logits(model, batch, device)
        out.append(logits.detach().cpu())
    return torch.cat(out, dim=0) if out else torch.empty((0, model.classifier.out_features))


@torch.no_grad()
def _pht_move_bias(model, loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor):
    logits = _collect_logits(model, loader, device)
    if logits.numel() == 0:
        return {'num_updated_classes': 0, 'mean_abs_bias_shift': 0.0}
    n, c = logits.shape
    quota = max(int(region_frac * n), int(min_region))
    top2_vals, top2_idx = torch.topk(logits, k=min(2, c), dim=1)
    pred = top2_idx[:, 0]; top1 = top2_vals[:, 0]; top2 = top2_vals[:, 1] if c > 1 else torch.full_like(top1, -1e9)
    old = model.classifier.bias.detach().clone(); new = old.clone(); deltas = []
    for cls in range(c):
        other = torch.where(pred == cls, top2, top1)
        margin = logits[:, cls] - other
        pos = margin[pred == cls]; neg = margin[pred != cls]
        if pos.numel() < min_region or neg.numel() < min_region:
            continue
        delta = -0.5 * (torch.topk(pos, k=min(quota, pos.numel()), largest=False).values.mean() + torch.topk(neg, k=min(quota, neg.numel()), largest=True).values.mean())
        delta = torch.clamp(delta * step_size, -max_bias_shift, max_bias_shift)
        if torch.isfinite(delta):
            deltas.append(float(delta.item())); new[cls] = new[cls] + delta
    if source_anchor > 0:
        new = (1.0 - source_anchor) * new + source_anchor * source_bias.to(new.device)
    model.classifier.bias.data.copy_(new.to(model.classifier.bias.device))
    return {'num_updated_classes': len(deltas), 'mean_abs_bias_shift': float(np.mean(np.abs(deltas))) if deltas else 0.0}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'pht-crisismmd-cl')
    region_frac = float(os.environ.get('CL_PHT_REGION_FRAC', '0.02'))
    min_region = int(os.environ.get('CL_PHT_MIN_REGION', '8'))
    max_bias_shift = float(os.environ.get('CL_PHT_MAX_BIAS_SHIFT', '0.25'))
    step_size = float(os.environ.get('CL_PHT_STEP_SIZE', '1.0'))
    source_anchor = float(os.environ.get('CL_PHT_SOURCE_ANCHOR', '0.0'))
    runtime = prepare_runtime(cfg, device, use_source_replay=False)
    model = runtime['model']
    if model.classifier.bias is None: raise ValueError('classifier bias required by PHT')
    source_bias = model.classifier.bias.detach().cpu().clone()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        train_loader, eval_loader, _train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=False)
        before = evaluate_metrics(model, eval_loader, device)
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'PHT', 'adapt_iter': 0, 'iter_after_acc': before['acc'], 'iter_after_macro_f1': before['macro_f1'], 'rollback': 0})
        t0 = time.time(); monitor.start()
        info = _pht_move_bias(model, train_loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor)
        after = evaluate_metrics(model, eval_loader, device)
        monitor.stop(); elapsed = time.time() - t0
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'PHT', 'adapt_iter': 1, 'iter_after_acc': after['acc'], 'iter_after_macro_f1': after['macro_f1'], 'rollback': 0})
        row = base_round_row(rid, event, 'PHT', before, after, elapsed, monitor.summarize(), action_steps=1, rollback=0, **info)
        history.append(row)
        logger.info(f"[round={rid}] CrisisMMD-{event} action=PHT acc={before['acc']:.4f}->{after['acc']:.4f}")
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, 1))
    summary = finalize_summary(history, iteration_history, cfg, 1)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
