"""
Source-only labeled CL baseline for image classification.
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

from applications.image_classification.resource_monitor import NvidiaResourceMonitor
from applications.image_classification.class_incremental_data import (
    SOURCE_CKPT_DEFAULT,
    accuracy,
    build_source_loader,
    build_stream_tasks,
    build_task_loaders,
    load_source_model,
    parse_task_order,
)

set_random_seed(1)
torch.set_num_threads(4)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', '0'))
    out_tag = os.environ.get('CL_TAG', 'source-only-cl')
    num_cycles = int(os.environ.get('CL_NUM_CYCLES', '5'))
    windows_per_task = int(os.environ.get('CL_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('CL_BATCH_SIZE', '64'))
    workers = int(os.environ.get('CL_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('CL_TRAIN_SAMPLES_PER_WINDOW', '4096'))
    eval_samples = int(os.environ.get('CL_EVAL_SAMPLES_PER_WINDOW', '1024'))
    source_ckpt = os.environ.get('CL_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get('CL_SOURCE_ROOT', 'data/raw/synsigns/train_ImageFolder/')
    source_guard_samples = int(os.environ.get('CL_SOURCE_GUARD_SAMPLES', '2048'))

    model = load_source_model(source_ckpt, device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    source_guard_loader = build_source_loader(
        root=source_root,
        n_samples=source_guard_samples,
        bs=bs,
        workers=workers,
        seed=42,
        eval_mode=True,
    )
    stream_tasks = build_stream_tasks(num_cycles, windows_per_task, parse_task_order())

    for rid, task_name in enumerate(stream_tasks):
        display_name = f'GTSRB-{task_name}'
        seed = 1000 + rid
        _, eval_loader = build_task_loaders(task_name, train_samples, eval_samples, bs, workers, seed)

        t0 = time.time()
        monitor.start()
        acc = accuracy(model, eval_loader, device)
        guard_acc = accuracy(model, source_guard_loader, device)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': display_name,
                'action': 'Source-Only',
                'adapt_iter': 0,
                'robust_risk': 0.0,
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_acc': float(acc),
                'iter_clear_after_acc': float(guard_acc),
                'rollback': 0,
            }
        )
        history.append(
            {
                'round': rid,
                'target_domain': display_name,
                'action': 'Source-Only',
                'action_steps': 0,
                'severity': 0.0,
                'risk_mean': 0.0,
                'uncertainty': 0.0,
                'risk_score': 0.0,
                'novelty': 0.0,
                'robust_risk': 0.0,
                'before_acc': float(acc),
                'after_acc': float(acc),
                'delta_acc': 0.0,
                'clear_before_acc': float(guard_acc),
                'clear_after_acc': float(guard_acc),
                'rollback': 0,
                'retraining_time_s': float(elapsed),
                **res_m,
            }
        )
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {display_name} action=Source-Only acc={acc:.4f}')

    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_task,
        'avg_before_acc': float(sum(h['before_acc'] for h in history) / max(len(history), 1)),
        'avg_after_acc': float(sum(h['after_acc'] for h in history) / max(len(history), 1)),
        'avg_delta_acc': 0.0,
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': 0,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
