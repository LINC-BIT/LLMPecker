from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.common.data_record import write_json

from applications.multimodal.driver_attention import (
    DATA_ROOT_DEFAULT,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_TRAIN_FILE,
    SOURCE_VAL_FILE,
    collate_multimodal,
    evaluate_accuracy,
    iter_infinite,
    load_jsonl,
    load_source_checkpoint,
    load_vilt_processor,
    make_dataloader,
    sample_rows,
)


def get_stream_domains(num_cycles: int, windows_per_domain: int, domains: Sequence[str]) -> List[str]:
    return [d for _ in range(int(num_cycles)) for d in domains for _w in range(int(windows_per_domain))]


def make_rows_loader(rows: Sequence[Dict], batch_size: int, workers: int, shuffle: bool, processor):
    return make_dataloader(rows, batch_size=batch_size, workers=workers, shuffle=shuffle, processor=processor)


def build_loader(data_root: str, filename: str, sample_n: int, batch_size: int, workers: int, seed: int, processor, shuffle: bool):
    rows = load_jsonl(os.path.join(data_root, filename))
    rows = sample_rows(rows, sample_n, seed)
    return make_rows_loader(rows, batch_size=batch_size, workers=workers, shuffle=shuffle, processor=processor), rows


def prepare_common_runtime(
    batch_size: int,
    workers: int,
    eval_samples: int,
    clear_guard_samples: int,
    source_replay_samples: int,
    source_replay_batch: int,
    use_source_replay: bool,
    data_root: str = DATA_ROOT_DEFAULT,
    model_root: str = MODEL_ROOT_DEFAULT,
    source_ckpt: str = SOURCE_CKPT_DEFAULT,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = load_vilt_processor(model_root)
    model = load_source_checkpoint(source_ckpt, device=device, model_root=model_root)
    clear_rows = load_jsonl(os.path.join(data_root, SOURCE_VAL_FILE))
    clear_rows = sample_rows(clear_rows, clear_guard_samples, 42)
    clear_guard_loader = make_rows_loader(clear_rows, batch_size=batch_size, workers=workers, shuffle=False, processor=processor)
    source_iter = None
    if use_source_replay:
        src_rows = load_jsonl(os.path.join(data_root, SOURCE_TRAIN_FILE))
        src_rows = sample_rows(src_rows, source_replay_samples, 2027)
        src_loader = make_rows_loader(src_rows, batch_size=source_replay_batch, workers=workers, shuffle=True, processor=processor)
        source_iter = iter_infinite(src_loader)
    return {
        'processor': processor,
        'model': model,
        'clear_guard_loader': clear_guard_loader,
        'clear_rows': clear_rows,
        'source_iter': source_iter,
        'device': device,
    }


def batch_to_device(batch: Dict, device: torch.device) -> Dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def forward_backbone(model, batch: Dict, device: torch.device, output_hidden_states: bool = False):
    batch = batch_to_device(batch, device)
    out = model.backbone.vilt(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        pixel_values=batch['pixel_values'],
        pixel_mask=batch['pixel_mask'],
        return_dict=True,
        output_hidden_states=output_hidden_states,
    )
    pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
    logits = model.classifier(model.dropout(pooled))
    return logits, pooled, out


def collect_window_tensors(model, loader, device: torch.device, max_batches: int = 4, output_hidden_states: bool = False):
    pooled_list = []
    probs_list = []
    hidden_states = []
    labels_list = []
    model.eval()
    with torch.no_grad():
        for bid, batch in enumerate(loader):
            logits, pooled, out = forward_backbone(model, batch, device, output_hidden_states=output_hidden_states)
            probs = torch.softmax(logits, dim=1)
            pooled_list.append(pooled.detach().cpu())
            probs_list.append(probs.detach().cpu())
            labels_list.append(batch['labels'].detach().cpu())
            if output_hidden_states:
                hidden_states.append([h.detach().cpu() for h in out.hidden_states])
            if bid + 1 >= max_batches:
                break
    if len(pooled_list) == 0:
        return {
            'pooled': torch.empty((0, model.classifier.in_features)),
            'probs': torch.empty((0, model.classifier.out_features)),
            'labels': torch.empty((0,), dtype=torch.long),
            'hidden_states': [],
        }
    return {
        'pooled': torch.cat(pooled_list, dim=0),
        'probs': torch.cat(probs_list, dim=0),
        'labels': torch.cat(labels_list, dim=0),
        'hidden_states': hidden_states,
    }


def random_augment_pixel_values(pixel_values: torch.Tensor, strength: float = 0.2) -> torch.Tensor:
    xa = pixel_values.clone()
    if torch.rand(()) < 0.5:
        xa = torch.flip(xa, dims=[3])
    b = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * float(strength)
    c = (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * float(0.5 * strength)
    xa = xa * b + c
    xa = xa + (0.01 + 0.05 * strength) * torch.randn_like(xa)
    return xa.clamp(-5.0, 5.0)


def extract_adaptive_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_adaptive_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and name in state:
                p.data.copy_(state[name].to(p.device, dtype=p.dtype))


def collect_named_param_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def l2_anchor_loss(model: nn.Module, anchor_params: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    loss = torch.zeros((), device=device)
    for name, p_cur in model.named_parameters():
        if p_cur.requires_grad and name in anchor_params:
            loss = loss + (p_cur - anchor_params[name].to(device, dtype=p_cur.dtype)).pow(2).mean()
    return loss


def save_standard_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], summary: Dict):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
    write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    if iteration_history:
        fields = sorted({k for r in iteration_history for k in r.keys()})
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(iteration_history)
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


def finalize_summary(history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, iter_eval_every: int, extra: Optional[Dict] = None) -> Dict:
    summary = {
        'num_rounds': len(history),
        'num_cycles': int(num_cycles),
        'windows_per_domain': int(windows_per_domain),
        'avg_before_acc': float(sum(h.get('before_acc', 0.0) for h in history) / max(len(history), 1)),
        'avg_after_acc': float(sum(h.get('after_acc', 0.0) for h in history) / max(len(history), 1)),
        'avg_delta_acc': float(sum(h.get('delta_acc', 0.0) for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h.get('energy_j', 0.0) for h in history)),
        'avg_gpu_mem_mb': float(sum(h.get('avg_gpu_mem_mb', 0.0) for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(iter_eval_every),
    }
    if extra:
        summary.update(extra)
    return summary
