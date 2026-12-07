from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from utils.common.data_record import write_json

from applications.multimodal.crisismmd import (
    DEFAULT_SOURCE_EVENTS,
    DEFAULT_TARGET_EVENTS,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SPLIT_ROOT_DEFAULT,
    evaluate_metrics,
    iter_infinite,
    load_crisismmd_rows,
    load_source_checkpoint,
    load_vilt_processor,
    make_dataloader,
    parse_events,
    sample_rows,
    split_rows_for_offline_online,
)


def get_common_cfg(prefix: str = 'CL') -> Dict:
    source_events = parse_events(os.environ.get(f'{prefix}_SOURCE_EVENTS'), DEFAULT_SOURCE_EVENTS)
    target_events = parse_events(os.environ.get(f'{prefix}_TARGET_EVENTS'), DEFAULT_TARGET_EVENTS)
    return {
        'split_root': os.environ.get(f'{prefix}_CRISIS_SPLIT_ROOT', SPLIT_ROOT_DEFAULT),
        'model_root': os.environ.get(f'{prefix}_VILT_MODEL_ROOT', MODEL_ROOT_DEFAULT),
        'source_ckpt': os.environ.get(f'{prefix}_SOURCE_CKPT', SOURCE_CKPT_DEFAULT),
        'source_events': source_events,
        'target_events': target_events,
        'num_cycles': int(os.environ.get(f'{prefix}_NUM_CYCLES', '5')),
        'windows_per_domain': int(os.environ.get(f'{prefix}_WINDOWS_PER_DOMAIN', '2')),
        'batch_size': int(os.environ.get(f'{prefix}_BATCH_SIZE', '16')),
        'workers': int(os.environ.get(f'{prefix}_NUM_WORKERS', '4')),
        'train_samples': int(os.environ.get(f'{prefix}_TRAIN_SAMPLES_PER_WINDOW', '512')),
        'eval_samples': int(os.environ.get(f'{prefix}_EVAL_SAMPLES_PER_WINDOW', '256')),
        'source_guard_samples': int(os.environ.get(f'{prefix}_SOURCE_GUARD_SAMPLES', '256')),
        'source_replay_samples': int(os.environ.get(f'{prefix}_SOURCE_REPLAY_SAMPLES', '512')),
        'source_replay_batch': int(os.environ.get(f'{prefix}_SOURCE_REPLAY_BATCH', '16')),
        'offline_ratio': float(os.environ.get(f'{prefix}_OFFLINE_CALIB_RATIO', '0.25')),
        'split_seed': int(os.environ.get(f'{prefix}_OFFLINE_SPLIT_SEED', '11')),
        'iter_eval_every': int(os.environ.get(f'{prefix}_ITER_EVAL_EVERY', '4')),
    }


def get_stream_events(num_cycles: int, windows_per_domain: int, events: Sequence[str]) -> List[str]:
    return [e for _ in range(int(num_cycles)) for e in events for _w in range(int(windows_per_domain))]


def prepare_runtime(cfg: Dict, device: torch.device, use_source_replay: bool = True):
    processor = load_vilt_processor(cfg['model_root'])
    model = load_source_checkpoint(cfg['source_ckpt'], device, model_root=cfg['model_root'])
    source_train_rows = load_crisismmd_rows(cfg['split_root'], ['train'], cfg['source_events'])
    source_dev_rows = load_crisismmd_rows(cfg['split_root'], ['dev'], cfg['source_events'])
    source_guard_rows = sample_rows(source_dev_rows, cfg['source_guard_samples'], 42)
    source_guard_loader = make_dataloader(source_guard_rows, cfg['batch_size'], cfg['workers'], False, processor)
    source_iter = None
    if use_source_replay:
        replay_rows = sample_rows(source_train_rows, cfg['source_replay_samples'], 2027)
        replay_loader = make_dataloader(replay_rows, cfg['source_replay_batch'], cfg['workers'], True, processor)
        source_iter = iter_infinite(replay_loader)
    online_rows = {}
    for event in cfg['target_events']:
        rows = load_crisismmd_rows(cfg['split_root'], ['train', 'dev', 'test'], [event])
        _, rows = split_rows_for_offline_online(rows, cfg['offline_ratio'], cfg['split_seed'])
        online_rows[event] = rows
    return {
        'processor': processor,
        'model': model,
        'source_guard_loader': source_guard_loader,
        'source_iter': source_iter,
        'online_rows': online_rows,
    }


def make_window_loaders(runtime: Dict, cfg: Dict, event: str, rid: int, shuffle_train: bool = True):
    rows = runtime['online_rows'][event]
    train_rows = sample_rows(rows, cfg['train_samples'], 1000 + rid)
    eval_rows = sample_rows(rows, cfg['eval_samples'], 2000 + rid)
    train_loader = make_dataloader(train_rows, cfg['batch_size'], cfg['workers'], shuffle_train, runtime['processor'])
    eval_loader = make_dataloader(eval_rows, cfg['batch_size'], cfg['workers'], False, runtime['processor'])
    return train_loader, eval_loader, train_rows, eval_rows


def batch_to_device(batch: Dict, device: torch.device) -> Dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def forward_logits(model, batch: Dict, device: torch.device):
    batch = batch_to_device(batch, device)
    logits = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        pixel_values=batch['pixel_values'],
        pixel_mask=batch['pixel_mask'],
    )
    return logits, batch


def l2_anchor_loss(model, anchor_params: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    loss = torch.zeros((), device=device)
    for name, p in model.named_parameters():
        if p.requires_grad and name in anchor_params:
            loss = loss + (p - anchor_params[name].to(device, dtype=p.dtype)).pow(2).mean()
    return loss


def save_standard_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], summary: Dict):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
    write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader(); writer.writerows(history)
    if iteration_history:
        fields = sorted({k for r in iteration_history for k in r.keys()})
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(iteration_history)
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


def finalize_summary(history: List[Dict], iteration_history: List[Dict], cfg: Dict, iter_eval_every: int, extra: Optional[Dict] = None) -> Dict:
    summary = {
        'num_rounds': len(history),
        'num_cycles': int(cfg['num_cycles']),
        'windows_per_domain': int(cfg['windows_per_domain']),
        'source_events': cfg['source_events'],
        'target_events': cfg['target_events'],
        'avg_before_acc': float(sum(h.get('before_acc', 0.0) for h in history) / max(len(history), 1)),
        'avg_after_acc': float(sum(h.get('after_acc', 0.0) for h in history) / max(len(history), 1)),
        'avg_delta_acc': float(sum(h.get('delta_acc', 0.0) for h in history) / max(len(history), 1)),
        'avg_before_macro_f1': float(sum(h.get('before_macro_f1', 0.0) for h in history) / max(len(history), 1)),
        'avg_after_macro_f1': float(sum(h.get('after_macro_f1', 0.0) for h in history) / max(len(history), 1)),
        'avg_delta_macro_f1': float(sum(h.get('delta_macro_f1', 0.0) for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h.get('energy_j', 0.0) for h in history)),
        'avg_gpu_mem_mb': float(sum(h.get('avg_gpu_mem_mb', 0.0) for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(iter_eval_every),
    }
    if extra:
        summary.update(extra)
    return summary


def base_round_row(rid: int, event: str, action: str, before: Dict, after: Dict, elapsed: float, monitor_summary: Dict, **extra):
    row = {
        'round': int(rid),
        'target_domain': f'CrisisMMD-{event}',
        'event_name': event,
        'action': action,
        'before_acc': float(before['acc']),
        'after_acc': float(after['acc']),
        'delta_acc': float(after['acc'] - before['acc']),
        'before_macro_f1': float(before['macro_f1']),
        'after_macro_f1': float(after['macro_f1']),
        'delta_macro_f1': float(after['macro_f1'] - before['macro_f1']),
        'retraining_time_s': float(elapsed),
        **monitor_summary,
    }
    row.update(extra)
    return row
