"""
Source-only online baseline for BDD100K object detection.

Loads a source-pretrained detector, performs no target adaptation, and evaluates
on each target stream window. Output format mirrors other DA tasks:
round_metrics.csv/json and iteration_metrics.csv/json.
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
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir

from applications.object_detection.bdd100k import (
    BDDDetectionDataset,
    collate_fn,
    evaluate_map50,
    make_detector,
    seed_all,
)
from applications.object_detection.resource_monitor import NvidiaResourceMonitor

WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
SOURCE_CKPT = Path(os.environ.get('DA_SOURCE_CKPT', 'checkpoints/object_detection/source_fasterrcnn_bdd_daytime.pt'))
TARGET_DOMAINS = [x.strip() for x in os.environ.get('DA_TARGET_DOMAINS', 'cloudy,rain,snow,night').split(',') if x.strip()]


def _infer_detector_arch(state: Dict[str, torch.Tensor]) -> str:
    keys = list(state.keys())
    if any(k.startswith('backbone.body.0.0.') or '.block.' in k for k in keys):
        return 'mobilenet_v3_fpn'
    return 'resnet50_fpn'


def _load_model(device: torch.device):
    if not SOURCE_CKPT.exists():
        raise FileNotFoundError(f'source checkpoint not found: {SOURCE_CKPT}')
    ckpt = torch.load(SOURCE_CKPT, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    arch = os.environ.get('DA_DET_ARCH') or _infer_detector_arch(state)
    model = make_detector(arch=arch).to(device)
    model.load_state_dict(state, strict=True)
    print(f'loaded detector: arch={arch}, ckpt={SOURCE_CKPT}')
    return model


def _make_loader(manifest: Path, domain: str, limit: int, batch_size: int, resize_short: int, max_size: int, seed: int, workers: int):
    ds = BDDDetectionDataset(
        manifest,
        domains=[domain],
        resize_short=resize_short,
        max_size=max_size,
        unlabeled=False,
        limit=limit,
        shuffle_seed=seed,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate_fn)


def main() -> None:
    seed = int(os.environ.get('DA_SEED', '1'))
    seed_all(seed)
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val_manifest = Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json')))
    resize_short = int(os.environ.get('DA_DET_RESIZE_SHORT', '480'))
    max_size = int(os.environ.get('DA_DET_MAX_SIZE', '800'))
    batch_size = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    eval_limit = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '120'))
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    tag = os.environ.get('DA_TAG', 'source-only-det-bdd')

    res_dir = Path(get_res_save_dir(__file__, tag=tag))
    res_dir.mkdir(parents=True, exist_ok=True)
    model = _load_model(device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    rows: List[Dict[str, object]] = []
    iteration_history: List[Dict[str, object]] = []
    round_id = 0
    for cycle in range(num_cycles):
        for domain in TARGET_DOMAINS:
            for w in range(windows_per_domain):
                round_id += 1
                sample_seed = seed + cycle * 1000 + TARGET_DOMAINS.index(domain) * 100 + w
                eval_loader = _make_loader(val_manifest, domain, eval_limit, batch_size, resize_short, max_size, sample_seed + 17, workers)
                t0 = time.time()
                monitor.start()
                metrics = evaluate_map50(model, eval_loader, device)
                monitor.stop()
                elapsed = time.time() - t0
                resource = monitor.summarize()

                iteration_history.append({
                    'round': int(round_id),
                    'target_domain': domain,
                    'action': 'Source-Only',
                    'components': '',
                    'adapt_iter': 0,
                    'robust_risk': 0.0,
                    'loss_total': 0.0,
                    'loss_pseudo': 0.0,
                    'loss_src': 0.0,
                    'pseudo_ratio': 0.0,
                    'pseudo_score': 0.0,
                    'iter_after_map50': float(metrics['map50']),
                    'num_eval_images': float(metrics.get('num_eval_images', 0.0)),
                    'rollback': 0,
                })
                row = {
                    'round': round_id,
                    'cycle': cycle,
                    'window_in_domain': w,
                    'domain': domain,
                    'action': 'Source-Only',
                    'components': '',
                    'steps': 0,
                    'before_map50': float(metrics['map50']),
                    'after_map50': float(metrics['map50']),
                    'delta_map50': 0.0,
                    'severity': 0.0,
                    'risk_mean': 0.0,
                    'uncertainty': 0.0,
                    'novelty': 0.0,
                    'risk_score': 0.0,
                    'robust_risk': 0.0,
                    'loss_total': 0.0,
                    'loss_pseudo': 0.0,
                    'loss_src': 0.0,
                    'pseudo_ratio': 0.0,
                    'pseudo_score': 0.0,
                    'rollback': 0,
                    'retraining_time_s': float(elapsed),
                    **resource,
                }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False))

    if rows:
        with (res_dir / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if iteration_history:
        with (res_dir / 'iteration_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
            writer.writeheader()
            writer.writerows(iteration_history)
    write_json(str(res_dir / 'round_metrics.json'), rows, backup=False)
    write_json(str(res_dir / 'iteration_metrics.json'), iteration_history, backup=False)
    summary = {
        'source_ckpt': str(SOURCE_CKPT),
        'target_domains': TARGET_DOMAINS,
        'num_rounds': len(rows),
        'num_iteration_records': len(iteration_history),
        'mean_before_map50': float(np.mean([r['before_map50'] for r in rows])) if rows else 0.0,
        'mean_after_map50': float(np.mean([r['after_map50'] for r in rows])) if rows else 0.0,
        'last_after_map50': float(rows[-1]['after_map50']) if rows else 0.0,
        'result_dir': str(res_dir),
    }
    write_json(str(res_dir / 'summary.json'), summary, backup=False)
    print(f'result_dir={res_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
