"""
PHT-M-style online baseline for semantic segmentation.

For SegFormer, the proactive threshold movement is mapped to the decode-head
classifier bias. The boundary movement is estimated from unlabeled target-window
pixel logits and guarded by clear-domain rollback.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.semantic_segmentation.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.semantic_segmentation_da import (
    DOMAINS,
    SEGFORMER_LOCAL_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    _build_window_loaders,
    _collect_cityscapes_stream_pairs,
    _load_source_model,
    _seg_metrics,
)

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def _decode_classifier(model: nn.Module) -> nn.Module:
    if hasattr(model.decode_head, 'classifier'):
        return model.decode_head.classifier
    raise ValueError('SegFormer decode_head.classifier not found; cannot run PHT baseline.')


@torch.no_grad()
def _collect_window_logits(model: nn.Module, loader, device: torch.device, max_pixels: int, use_amp: bool) -> torch.Tensor:
    model.eval()
    logits_list = []
    total = 0
    for x, _y in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(pixel_values=x).logits.detach().float()
        logits = logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1]).cpu()
        if logits.shape[0] > 0:
            keep = min(logits.shape[0], max(1, max_pixels - total))
            if keep < logits.shape[0]:
                idx = torch.randperm(logits.shape[0])[:keep]
                logits = logits[idx]
            logits_list.append(logits)
            total += int(logits.shape[0])
        if total >= max_pixels:
            break
    if not logits_list:
        return torch.empty((0, 0))
    return torch.cat(logits_list, dim=0)[:max_pixels]


@torch.no_grad()
def _pht_move_bias(
    model: nn.Module,
    train_loader,
    device: torch.device,
    source_bias: torch.Tensor,
    region_frac: float,
    min_region: int,
    max_bias_shift: float,
    step_size: float,
    source_anchor: float,
    max_pixels: int,
    use_amp: bool,
) -> Dict:
    classifier = _decode_classifier(model)
    if classifier.bias is None:
        raise ValueError('PHT baseline requires decode_head.classifier bias to exist.')
    logits = _collect_window_logits(model, train_loader, device=device, max_pixels=max_pixels, use_amp=use_amp)
    if logits.numel() == 0:
        return {
            'window_size': 0,
            'quota': 0,
            'num_updated_classes': 0,
            'mean_abs_bias_shift': 0.0,
            'mean_signed_bias_shift': 0.0,
            'mean_pos_margin': 0.0,
            'mean_neg_margin': 0.0,
        }

    num_pixels, num_classes = logits.shape
    quota = max(int(region_frac * num_pixels), int(min_region))
    top2_vals, top2_idx = torch.topk(logits, k=min(2, num_classes), dim=1)
    pred = top2_idx[:, 0]
    top1 = top2_vals[:, 0]
    top2 = top2_vals[:, 1] if num_classes > 1 else torch.full_like(top1, -1e9)

    old_bias = classifier.bias.detach().clone().cpu()
    new_bias = old_bias.clone()
    class_deltas = []
    pos_margins = []
    neg_margins = []
    for cls in range(num_classes):
        other_max = torch.where(pred == cls, top2, top1)
        cls_margin = logits[:, cls] - other_max
        pos_vals = cls_margin[pred == cls]
        neg_vals = cls_margin[pred != cls]
        if pos_vals.numel() < min_region or neg_vals.numel() < min_region:
            continue
        pos_sel = torch.topk(pos_vals, k=min(quota, pos_vals.numel()), largest=False).values
        neg_sel = torch.topk(neg_vals, k=min(quota, neg_vals.numel()), largest=True).values
        mu_pos = pos_sel.mean()
        mu_neg = neg_sel.mean()
        delta = torch.clamp(-0.5 * (mu_pos + mu_neg) * step_size, min=-max_bias_shift, max=max_bias_shift)
        if not torch.isfinite(delta):
            continue
        new_bias[cls] = new_bias[cls] + delta
        class_deltas.append(float(delta.item()))
        pos_margins.append(float(mu_pos.item()))
        neg_margins.append(float(mu_neg.item()))

    if source_anchor > 0.0:
        new_bias = (1.0 - source_anchor) * new_bias + source_anchor * source_bias.to(new_bias.device)
    classifier.bias.data.copy_(new_bias.to(device=device, dtype=classifier.bias.dtype))

    return {
        'window_size': int(num_pixels),
        'quota': int(quota),
        'num_updated_classes': int(len(class_deltas)),
        'mean_abs_bias_shift': float(np.mean(np.abs(class_deltas))) if class_deltas else 0.0,
        'mean_signed_bias_shift': float(np.mean(class_deltas)) if class_deltas else 0.0,
        'mean_pos_margin': float(np.mean(pos_margins)) if pos_margins else 0.0,
        'mean_neg_margin': float(np.mean(neg_margins)) if neg_margins else 0.0,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'pht-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    region_frac = float(os.environ.get('DA_PHT_REGION_FRAC', '0.02'))
    min_region = int(os.environ.get('DA_PHT_MIN_REGION', '128'))
    max_bias_shift = float(os.environ.get('DA_PHT_MAX_BIAS_SHIFT', '0.25'))
    step_size = float(os.environ.get('DA_PHT_STEP_SIZE', '1.0'))
    source_anchor = float(os.environ.get('DA_PHT_SOURCE_ANCHOR', '0.0'))
    max_pixels = int(os.environ.get('DA_PHT_MAX_PIXELS', '65536'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    model = _load_source_model(source_ckpt, segformer_dir, device)
    classifier = _decode_classifier(model)
    if classifier.bias is None:
        raise ValueError('Loaded decode classifier does not expose bias; cannot run PHT baseline.')
    source_bias = classifier.bias.detach().clone().cpu()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'
        seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval)
        before_miou, before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': 'PHT-M-base', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(before_miou), 'iter_after_pixacc': float(before_pixacc), 'iter_clear_after_miou': float(clear_before), 'rollback': 0, 'mean_abs_bias_shift': 0.0, 'mean_pos_margin': 0.0, 'mean_neg_margin': 0.0, 'num_updated_classes': 0})

        old_bias = classifier.bias.detach().clone()
        t0 = time.time()
        monitor.start()
        stats = _pht_move_bias(model, train_loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor, max_pixels, use_amp)
        after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            rollback = 1
            classifier.bias.data.copy_(old_bias)
            after_miou, after_pixacc = before_miou, before_pixacc
            clear_after = clear_before
            stats['mean_abs_bias_shift'] = 0.0
            stats['mean_signed_bias_shift'] = 0.0
            stats['num_updated_classes'] = 0
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_miou = after_miou - before_miou
        iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': 'PHT-M', 'adapt_iter': 1, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(after_miou), 'iter_after_pixacc': float(after_pixacc), 'iter_clear_after_miou': float(clear_after), 'rollback': int(rollback), 'mean_abs_bias_shift': float(stats['mean_abs_bias_shift']), 'mean_pos_margin': float(stats['mean_pos_margin']), 'mean_neg_margin': float(stats['mean_neg_margin']), 'num_updated_classes': int(stats['num_updated_classes'])})
        row = {'round': rid, 'target_domain': domain_name, 'action': 'PHT-M', 'action_steps': int(1 if stats['num_updated_classes'] > 0 and rollback == 0 else 0), 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_miou': float(before_miou), 'after_miou': float(after_miou), 'delta_miou': float(delta_miou), 'before_pixacc': float(before_pixacc), 'after_pixacc': float(after_pixacc), 'clear_before_miou': float(clear_before), 'clear_after_miou': float(clear_after), 'rollback': int(rollback), **stats, 'retraining_time_s': float(elapsed), **res_m}
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f"[round={rid}] {domain_name} action=PHT-M updated={stats['num_updated_classes']} mIoU={before_miou:.4f}->{after_miou:.4f}")

    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
            writer.writeheader(); writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)), 'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)), 'avg_delta_miou': float(sum(h['delta_miou'] for h in history) / max(len(history), 1)), 'avg_num_updated_classes': float(sum(h['num_updated_classes'] for h in history) / max(len(history), 1)), 'avg_abs_bias_shift': float(sum(h['mean_abs_bias_shift'] for h in history) / max(len(history), 1)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'pht_region_frac': float(region_frac), 'pht_min_region': int(min_region), 'pht_max_bias_shift': float(max_bias_shift), 'pht_step_size': float(step_size), 'pht_source_anchor': float(source_anchor), 'pht_max_pixels': int(max_pixels)}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
