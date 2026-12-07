"""
Source-only online baseline for semantic segmentation:
- Load source-pretrained SegFormer-B2.
- No target adaptation on the stream.
- Evaluate each window and log round/iteration metrics.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch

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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'source-only-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'

    model = _load_source_model(source_ckpt, segformer_dir, device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders(
        domain='clear',
        train_n=min(train_samples, 120),
        eval_n=min(max(clear_guard_samples, 1), clear_pairs_n),
        bs=bs,
        workers=workers,
        seed=42,
        train_resize_hw=(train_h, train_w),
        eval_resize_hw=(eval_h, eval_w),
        cache_train=False,
        cache_eval=cache_eval,
    )

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'
        seed = 1000 + rid
        _, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
            train_resize_hw=(train_h, train_w),
            eval_resize_hw=(eval_h, eval_w),
            cache_train=cache_target,
            cache_eval=cache_eval,
        )

        t0 = time.time()
        monitor.start()
        miou, pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': 'Source-Only',
                'adapt_iter': 0,
                'robust_risk': 0.0,
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'pseudo_ratio': 0.0,
                'iter_after_miou': float(miou),
                'iter_after_pixacc': float(pixacc),
                'iter_clear_after_miou': float(clear_miou),
                'rollback': 0,
            }
        )

        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'Source-Only',
            'action_steps': 0,
            'severity': 0.0,
            'risk_mean': 0.0,
            'uncertainty': 0.0,
            'risk_score': 0.0,
            'novelty': 0.0,
            'robust_risk': 0.0,
            'before_miou': float(miou),
            'after_miou': float(miou),
            'delta_miou': 0.0,
            'before_pixacc': float(pixacc),
            'after_pixacc': float(pixacc),
            'clear_before_miou': float(clear_miou),
            'clear_after_miou': float(clear_miou),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=Source-Only mIoU={miou:.4f}')

    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
            writer.writeheader()
            writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_domain,
        'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)),
        'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)),
        'avg_delta_miou': 0.0,
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': 0,
        'iter_eval_samples': 0,
        'iter_clear_eval': 0,
        'use_amp': int(use_amp),
        'train_resize_hw': [int(train_h), int(train_w)],
        'eval_resize_hw': [int(eval_h), int(eval_w)],
        'clear_guard_samples': int(clear_guard_samples),
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
