from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    make_pseudo_targets,
    move_targets_to_device,
    optimizer_for_trainable,
    seed_all,
    set_trainable_components,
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


def _make_loader(manifest: Path, domain: str, limit: int, batch_size: int, resize_short: int, max_size: int, unlabeled: bool, seed: int, workers: int, shuffle: Optional[bool] = None):
    ds = BDDDetectionDataset(
        manifest,
        domains=[domain],
        resize_short=resize_short,
        max_size=max_size,
        unlabeled=unlabeled,
        limit=limit,
        shuffle_seed=seed,
    )
    if shuffle is None:
        shuffle = unlabeled
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate_fn)


def _append_iter(history: List[Dict[str, object]], round_id: int, domain: str, action: str, components: str, adapt_iter: int, metrics: Dict[str, float], **extra) -> None:
    row = {
        'round': int(round_id),
        'target_domain': domain,
        'action': action,
        'components': components,
        'adapt_iter': int(adapt_iter),
        'robust_risk': float(extra.pop('robust_risk', 0.0)),
        'loss_total': float(extra.pop('loss_total', 0.0)),
        'loss_pseudo': float(extra.pop('loss_pseudo', 0.0)),
        'loss_src': float(extra.pop('loss_src', 0.0)),
        'pseudo_ratio': float(extra.pop('pseudo_ratio', 0.0)),
        'pseudo_score': float(extra.pop('pseudo_score', 0.0)),
        'iter_after_map50': float(metrics['map50']),
        'num_eval_images': float(metrics.get('num_eval_images', 0.0)),
        'rollback': int(extra.pop('rollback', 0)),
    }
    row.update(extra)
    history.append(row)


def _write_outputs(res_dir: Path, rows: List[Dict[str, object]], iteration_history: List[Dict[str, object]], summary_extra: Dict[str, object]) -> None:
    if rows:
        with (res_dir / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if iteration_history:
        fieldnames = list(dict.fromkeys(k for row in iteration_history for k in row.keys()))
        with (res_dir / 'iteration_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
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
        **summary_extra,
    }
    write_json(str(res_dir / 'summary.json'), summary, backup=False)
    print(f'result_dir={res_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _env_common():
    seed = int(os.environ.get('DA_SEED', '1'))
    seed_all(seed)
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = {
        'seed': seed,
        'device': device,
        'train_manifest': Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json'))),
        'val_manifest': Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json'))),
        'resize_short': int(os.environ.get('DA_DET_RESIZE_SHORT', '480')),
        'max_size': int(os.environ.get('DA_DET_MAX_SIZE', '800')),
        'batch_size': int(os.environ.get('DA_BATCH_SIZE', '2')),
        'workers': int(os.environ.get('DA_NUM_WORKERS', '2')),
        'num_cycles': int(os.environ.get('DA_NUM_CYCLES', '5')),
        'windows_per_domain': int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2')),
        'train_limit': int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '120')),
        'eval_limit': int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '120')),
        'gpu_idx': int(os.environ.get('DA_GPU_IDX', '0')),
    }
    return cfg


def _feedback_adapt(model, feedback_loader, source_loader, eval_loader, device, steps: int, lr: float, pseudo_thr: float, lambda_src: float, iter_eval_every: int, round_id: int, domain: str, iteration_history: List[Dict[str, object]]):
    components = ['roi_heads', 'rpn']
    set_trainable_components(model, components)
    optimizer = optimizer_for_trainable(model, lr=lr)
    if optimizer is None or steps <= 0 or feedback_loader is None:
        return {'loss_total': 0.0, 'loss_pseudo': 0.0, 'loss_src': 0.0, 'pseudo_ratio': 0.0, 'pseudo_score': 0.0}
    feedback_iter = iter(feedback_loader)
    source_iter = iter(source_loader) if source_loader is not None else None
    total_loss = total_pseudo = total_src = total_ratio = total_score = 0.0
    done = 0
    for step in range(1, steps + 1):
        try:
            images, _ = next(feedback_iter)
        except StopIteration:
            feedback_iter = iter(feedback_loader)
            images, _ = next(feedback_iter)
        images = [x.to(device) for x in images]
        model.eval()
        with torch.no_grad():
            preds = model(images)
            pseudo_targets, ratio, pseudo_score = make_pseudo_targets(preds, images, pseudo_thr)
        loss_value = pseudo_value = src_value = 0.0
        if sum(int(t['labels'].numel()) for t in pseudo_targets) > 0:
            model.train()
            pseudo_loss = sum(v for v in model(images, pseudo_targets).values())
            src_loss = torch.tensor(0.0, device=device)
            if source_iter is not None and lambda_src > 0:
                try:
                    src_images, src_targets = next(source_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    src_images, src_targets = next(source_iter)
                src_images = [x.to(device) for x in src_images]
                src_targets = move_targets_to_device(src_targets, device)
                src_loss = sum(v for v in model(src_images, src_targets).values())
            loss = pseudo_loss + lambda_src * src_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            pseudo_value = float(pseudo_loss.detach().cpu())
            src_value = float(src_loss.detach().cpu())
            total_loss += loss_value
            total_pseudo += pseudo_value
            total_src += src_value
        total_ratio += ratio
        total_score += pseudo_score
        done += 1
        if step % iter_eval_every == 0 or step == steps:
            metrics = evaluate_map50(model, eval_loader, device)
            _append_iter(iteration_history, round_id, domain, 'PROCEED', '+'.join(components), step, metrics, loss_total=loss_value, loss_pseudo=pseudo_value, loss_src=src_value, pseudo_ratio=ratio, pseudo_score=pseudo_score)
    return {'loss_total': total_loss / max(done, 1), 'loss_pseudo': total_pseudo / max(done, 1), 'loss_src': total_src / max(done, 1), 'pseudo_ratio': total_ratio / max(done, 1), 'pseudo_score': total_score / max(done, 1)}


def main() -> None:
    cfg = _env_common()
    device = cfg['device']
    tag = os.environ.get('DA_TAG', 'proceed-det-bdd')
    steps = int(os.environ.get('DA_PROCEED_STEPS', os.environ.get('DA_A2_STEPS', '12')))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '3'))
    lr = float(os.environ.get('DA_LR', '0.0005'))
    pseudo_thr = float(os.environ.get('DA_PSEUDO_THRESH', '0.30'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.50'))
    source_replay = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '160'))
    res_dir = Path(get_res_save_dir(__file__, tag=tag)); res_dir.mkdir(parents=True, exist_ok=True)
    model = _load_model(device)
    source_loader = _make_loader(cfg['train_manifest'], 'daytime', source_replay, cfg['batch_size'], cfg['resize_short'], cfg['max_size'], False, cfg['seed'] + 91, cfg['workers'])
    monitor = NvidiaResourceMonitor(gpu_idx=cfg['gpu_idx'], interval_s=1.0)
    rows: List[Dict[str, object]] = []
    iteration_history: List[Dict[str, object]] = []
    prev_feedback_loader = None
    round_id = 0
    for cycle in range(cfg['num_cycles']):
        for domain in TARGET_DOMAINS:
            for w in range(cfg['windows_per_domain']):
                round_id += 1
                sample_seed = cfg['seed'] + cycle * 1000 + TARGET_DOMAINS.index(domain) * 100 + w
                cur_train = _make_loader(cfg['train_manifest'], domain, cfg['train_limit'], cfg['batch_size'], cfg['resize_short'], cfg['max_size'], True, sample_seed, cfg['workers'])
                eval_loader = _make_loader(cfg['val_manifest'], domain, cfg['eval_limit'], cfg['batch_size'], cfg['resize_short'], cfg['max_size'], False, sample_seed + 17, cfg['workers'])
                before = evaluate_map50(model, eval_loader, device)
                _append_iter(iteration_history, round_id, domain, 'PROCEED', 'roi_heads+rpn', 0, before)
                monitor.start(); t0 = time.time()
                adapt = _feedback_adapt(model, prev_feedback_loader, source_loader, eval_loader, device, steps, lr, pseudo_thr, lambda_src, iter_eval_every, round_id, domain, iteration_history)
                monitor.stop(); elapsed = time.time() - t0; resource = monitor.summarize()
                after = evaluate_map50(model, eval_loader, device)
                _append_iter(iteration_history, round_id, domain, 'PROCEED', 'roi_heads+rpn', steps, after, loss_total=adapt['loss_total'], loss_pseudo=adapt['loss_pseudo'], loss_src=adapt['loss_src'], pseudo_ratio=adapt['pseudo_ratio'], pseudo_score=adapt['pseudo_score'])
                row = {'round': round_id, 'cycle': cycle, 'window_in_domain': w, 'domain': domain, 'action': 'PROCEED', 'components': 'roi_heads+rpn', 'steps': steps, 'before_map50': float(before['map50']), 'after_map50': float(after['map50']), 'delta_map50': float(after['map50'] - before['map50']), 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'novelty': 0.0, 'risk_score': 0.0, 'robust_risk': 0.0, **adapt, 'rollback': 0, 'retraining_time_s': float(elapsed), **resource}
                rows.append(row); print(json.dumps(row, ensure_ascii=False))
                prev_feedback_loader = cur_train
    _write_outputs(res_dir, rows, iteration_history, {'steps': steps, 'iter_eval_every': iter_eval_every})

if __name__ == '__main__':
    main()
