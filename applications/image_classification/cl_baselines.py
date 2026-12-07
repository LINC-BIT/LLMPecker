from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir

from applications.image_classification.resource_monitor import NvidiaResourceMonitor
from applications.image_classification.class_incremental_data import (
    SOURCE_CKPT_DEFAULT,
    SOURCE_ROOT_DEFAULT,
    build_source_loader,
    build_stream_tasks,
    build_task_loaders,
    infinite_iterator,
    load_source_model,
    parse_task_order,
)


def ordered_fieldnames(rows: List[Dict]) -> List[str]:
    seen = set()
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def write_dict_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fieldnames(rows))
        writer.writeheader()
        writer.writerows(rows)


def save_standard_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], summary: Dict) -> None:
    write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
    write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
    write_dict_csv(os.path.join(log_dir, 'round_metrics.csv'), history)
    write_dict_csv(os.path.join(log_dir, 'iteration_metrics.csv'), iteration_history)
    Path(os.path.join(log_dir, 'summary.json')).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


def get_common_cfg() -> Dict:
    return {
        'gpu_idx': int(os.environ.get('CL_GPU_IDX', '0')),
        'out_tag': os.environ.get('CL_TAG', 'baseline-cl'),
        'num_cycles': int(os.environ.get('CL_NUM_CYCLES', '5')),
        'windows_per_task': int(os.environ.get('CL_WINDOWS_PER_DOMAIN', '2')),
        'batch_size': int(os.environ.get('CL_BATCH_SIZE', '64')),
        'workers': int(os.environ.get('CL_NUM_WORKERS', '8')),
        'train_samples': int(os.environ.get('CL_TRAIN_SAMPLES_PER_WINDOW', '4096')),
        'eval_samples': int(os.environ.get('CL_EVAL_SAMPLES_PER_WINDOW', '1024')),
        'iter_eval_every': int(os.environ.get('CL_ITER_EVAL_EVERY', '5')),
        'source_ckpt': os.environ.get('CL_SOURCE_CKPT', SOURCE_CKPT_DEFAULT),
        'source_root': os.environ.get('CL_SOURCE_ROOT', SOURCE_ROOT_DEFAULT),
        'source_guard_samples': int(os.environ.get('CL_SOURCE_GUARD_SAMPLES', '2048')),
        'source_replay_samples': int(os.environ.get('CL_SOURCE_REPLAY_SAMPLES', '2048')),
        'source_replay_batch': int(os.environ.get('CL_SOURCE_REPLAY_BATCH', '32')),
        'task_order': parse_task_order(),
    }


def prepare_runtime(cfg: Dict, device: torch.device, use_source_replay: bool, caller_file: str) -> Dict:
    model = load_source_model(cfg['source_ckpt'], device)
    source_guard_loader = build_source_loader(
        cfg['source_root'],
        cfg['source_guard_samples'],
        cfg['batch_size'],
        cfg['workers'],
        42,
        eval_mode=True,
    )
    source_iter = None
    if use_source_replay:
        source_loader = build_source_loader(
            cfg['source_root'],
            cfg['source_replay_samples'],
            cfg['source_replay_batch'],
            cfg['workers'],
            2027,
            eval_mode=False,
        )
        source_iter = infinite_iterator(source_loader)
    stream_tasks = build_stream_tasks(cfg['num_cycles'], cfg['windows_per_task'], cfg['task_order'])
    monitor = NvidiaResourceMonitor(gpu_idx=cfg['gpu_idx'], interval_s=1.0)
    log_dir = get_res_save_dir(caller_file, tag=cfg['out_tag'])
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    return {
        'model': model,
        'source_guard_loader': source_guard_loader,
        'source_iter': source_iter,
        'stream_tasks': stream_tasks,
        'monitor': monitor,
        'log_dir': log_dir,
    }


def make_window_loaders(cfg: Dict, task_name: str, round_id: int):
    seed = 1000 + int(round_id)
    return build_task_loaders(
        task_name,
        cfg['train_samples'],
        cfg['eval_samples'],
        cfg['batch_size'],
        cfg['workers'],
        seed,
    )


def _resolve_anchor_tensor(anchor: Dict[str, torch.Tensor], name: str):
    if name in anchor:
        return anchor[name]
    if '.base.' in name:
        alt = name.replace('.base.', '.')
        if alt in anchor:
            return anchor[alt]
    if name.endswith('.base.weight'):
        alt = name[:-12] + '.weight'
        if alt in anchor:
            return anchor[alt]
    if name.endswith('.base.bias'):
        alt = name[:-10] + '.bias'
        if alt in anchor:
            return anchor[alt]
    return None


def l2_anchor_loss(model, anchor: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    loss = torch.zeros((), device=device)
    for name, cur in model.named_parameters():
        if not cur.requires_grad:
            continue
        ref = _resolve_anchor_tensor(anchor, name)
        if ref is None:
            continue
        ref = ref.to(device=device, dtype=cur.dtype)
        loss = loss + (cur - ref).pow(2).mean()
    return loss


def freeze_last_n_blocks(model, last_n_blocks: int, train_classifier: bool = True) -> None:
    for p in model.parameters():
        p.requires_grad = False
    if train_classifier:
        for p in model.classifier.parameters():
            p.requires_grad = True
    if int(last_n_blocks) <= 0:
        return
    for blk in model.vit.encoder.layer[-max(1, int(last_n_blocks)) :]:
        for p in blk.parameters():
            p.requires_grad = True


@torch.no_grad()
def extract_logits(model, loader, device: torch.device) -> torch.Tensor:
    out = []
    model.eval()
    for x, _y in loader:
        x = x.to(device, non_blocking=True)
        out.append(model(x).logits.detach().cpu())
    if not out:
        return torch.empty((0, model.classifier.out_features), dtype=torch.float32)
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_features(model, loader, device: torch.device, max_batches: Optional[int] = None) -> torch.Tensor:
    feats = []
    model.eval()
    for bid, (x, _y) in enumerate(loader):
        if max_batches is not None and bid >= int(max_batches):
            break
        x = x.to(device, non_blocking=True)
        out = model.vit(pixel_values=x)
        feats.append(out.last_hidden_state[:, 0, :].detach().cpu())
    if not feats:
        return torch.empty((0, model.config.hidden_size), dtype=torch.float32)
    return torch.cat(feats, dim=0)


@torch.no_grad()
def feature_centroid(model, loader, device: torch.device, max_batches: int) -> torch.Tensor:
    feats = extract_features(model, loader, device, max_batches=max_batches)
    if feats.numel() == 0:
        return torch.zeros((1, model.config.hidden_size), dtype=torch.float32)
    return feats.mean(dim=0, keepdim=True)


@torch.no_grad()
def accuracy_with_stats(model, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    conf_sum = 0.0
    pred_hist = None
    label_hist = None
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).logits
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        conf_sum += conf.sum().item()
        c = logits.shape[1]
        if pred_hist is None:
            pred_hist = torch.zeros(c, dtype=torch.float32)
            label_hist = torch.zeros(c, dtype=torch.float32)
        pred_hist += torch.bincount(pred.detach().cpu(), minlength=c).float()
        label_hist += torch.bincount(y.detach().cpu(), minlength=c).float()
    acc = float(correct / max(total, 1))
    mean_conf = float(conf_sum / max(total, 1))
    pred_hist = pred_hist / pred_hist.sum().clamp_min(1.0)
    label_hist = label_hist / label_hist.sum().clamp_min(1.0)
    denom = torch.log(torch.tensor(float(len(pred_hist))))
    pred_entropy = float((-(pred_hist * pred_hist.clamp_min(1e-8).log()).sum() / denom).item())
    label_entropy = float((-(label_hist * label_hist.clamp_min(1e-8).log()).sum() / denom).item())
    return {
        'acc': acc,
        'uncertainty': float(1.0 - mean_conf),
        'pred_shift': pred_entropy,
        'label_shift': label_entropy,
        'severity': float(0.5 * (1.0 - acc) + 0.5 * (1.0 - mean_conf)),
    }


def base_round_row(
    round_id: int,
    task_name: str,
    action: str,
    before_acc: float,
    after_acc: float,
    elapsed: float,
    resource_summary: Dict,
    action_steps: int = 0,
    rollback: int = 0,
    clear_before_acc: Optional[float] = None,
    clear_after_acc: Optional[float] = None,
    **extra
) -> Dict:
    row = {
        'round': int(round_id),
        'target_domain': 'GTSRB-%s' % task_name,
        'action': action,
        'action_steps': int(action_steps),
        'before_acc': float(before_acc),
        'after_acc': float(after_acc),
        'delta_acc': float(after_acc - before_acc),
        'clear_before_acc': float(before_acc if clear_before_acc is None else clear_before_acc),
        'clear_after_acc': float(after_acc if clear_after_acc is None else clear_after_acc),
        'rollback': int(rollback),
        'retraining_time_s': float(elapsed),
    }
    row.update(resource_summary)
    row.update(extra)
    return row


def finalize_summary(history: List[Dict], iteration_history: List[Dict], cfg: Dict, extra: Optional[Dict] = None) -> Dict:
    summary = {
        'num_rounds': len(history),
        'num_cycles': cfg['num_cycles'],
        'windows_per_domain': cfg['windows_per_task'],
        'avg_before_acc': float(sum(h['before_acc'] for h in history) / max(len(history), 1)),
        'avg_after_acc': float(sum(h['after_acc'] for h in history) / max(len(history), 1)),
        'avg_delta_acc': float(sum(h['delta_acc'] for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h.get('energy_j', 0.0) for h in history)),
        'avg_gpu_mem_mb': float(sum(h.get('avg_gpu_mem_mb', 0.0) for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(cfg['iter_eval_every']),
    }
    if extra:
        summary.update(extra)
    return summary

