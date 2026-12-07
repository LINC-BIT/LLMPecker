
"""
AdaShift-aligned online baseline for semantic segmentation.

The SegFormer source model is kept as the backbone. Lightweight LoRA adapters
are injected into high-level encoder stages. Environment embeddings from shallow
features trigger adapter-state restoration and entropy-minimization updates.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__(); self.base = base; self.rank = int(rank); self.scaling = float(alpha) / max(float(rank), 1.0); self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.base.weight.requires_grad = False
        if self.base.bias is not None: self.base.bias.requires_grad = False
        kw = {'device': base.weight.device, 'dtype': base.weight.dtype}
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features, **kw)); self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0)); nn.init.zeros_(self.lora_B)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t())


def _replace_linear_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear): setattr(module, name, LoRALinear(child, rank, alpha, dropout))
        else: _replace_linear_with_lora(child, rank, alpha, dropout)


def _inject_adapters(model: nn.Module, stage_ids: Sequence[int], rank: int, alpha: float, dropout: float):
    for p in model.parameters(): p.requires_grad = False
    for sid in stage_ids:
        for blk in model.segformer.encoder.block[int(sid)]: _replace_linear_with_lora(blk, rank, alpha, dropout)


def _set_trainable_subset(model: nn.Module):
    for p in model.parameters(): p.requires_grad = False
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad = True; module.lora_B.requires_grad = True
        elif isinstance(module, nn.LayerNorm):
            for p in module.parameters(): p.requires_grad = True


def _iter_adaptive_named_params(model: nn.Module):
    for name, p in model.named_parameters():
        if p.requires_grad: yield name, p


def _extract_adaptive_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in _iter_adaptive_named_params(model)}


def _load_adaptive_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    with torch.no_grad():
        for name, p in _iter_adaptive_named_params(model):
            if name in state: p.data.copy_(state[name].to(p.device))


def _count_adaptive_params(model: nn.Module) -> int:
    return int(sum(p.numel() for _name, p in _iter_adaptive_named_params(model)))


def _pool_hidden(h: torch.Tensor) -> torch.Tensor:
    h = h.float()
    if h.ndim == 4: return h.flatten(2).mean(dim=2)
    if h.ndim == 3: return h.mean(dim=1)
    return h.reshape(h.shape[0], -1)


@torch.no_grad()
def _extract_environment_embedding(model: nn.Module, x: torch.Tensor, use_amp: bool) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=use_amp):
        out = model(pixel_values=x, output_hidden_states=True)
    hs = getattr(out, 'hidden_states', None)
    shallow = hs[1] if hs is not None and len(hs) > 1 else out.logits
    pooled = _pool_hidden(shallow)
    return torch.cat([pooled.mean(dim=0), pooled.var(dim=0, unbiased=False)], dim=0)


def _wasserstein_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    a = torch.sort(a.reshape(-1).float().cpu()).values; b = torch.sort(b.reshape(-1).float().cpu()).values; n = min(a.numel(), b.numel())
    return 0.0 if n == 0 else float(torch.mean(torch.abs(a[:n] - b[:n])).item())


@torch.no_grad()
def _batch_confidence(model: nn.Module, x: torch.Tensor, device: torch.device, use_amp: bool) -> float:
    model.eval(); x = x.to(device, non_blocking=True)
    with torch.cuda.amp.autocast(enabled=use_amp): logits = model(pixel_values=x).logits
    probs = torch.softmax(logits.float(), dim=1); ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1)
    return float((-ent.mean()).item())


def _make_tensor_loader(x: torch.Tensor, batch_size: int) -> DataLoader:
    return DataLoader(TensorDataset(x.cpu(), torch.zeros(x.size(0), dtype=torch.long)), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)


def _adapt_one_epoch(model: nn.Module, x_window: torch.Tensor, device: torch.device, lr: float, batch_size: int, use_amp: bool) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params: return 0.0
    opt = torch.optim.AdamW(params, lr=lr); scaler = torch.cuda.amp.GradScaler(enabled=use_amp); model.train(); last = 0.0
    for x, _ in _make_tensor_loader(x_window, batch_size):
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(pixel_values=x).logits; probs = torch.softmax(logits.float(), dim=1); loss = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        if use_amp: scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else: loss.backward(); opt.step()
        last = float(loss.detach().item())
    return last


def _estimate_upload_mb(num_samples: int, c: int, h: int, w: int) -> float:
    return float(num_samples * c * h * w * 4 / (1024.0 * 1024.0))


def _estimate_download_mb(param_count: int) -> float:
    return float(param_count * 4 / (1024.0 * 1024.0))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashift-seg'); num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3')); windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2')); workers = int(os.environ.get('DA_NUM_WORKERS', '8')); train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200')); eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT); segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    trigger_window = int(os.environ.get('DA_ADASHIFT_TRIGGER_WINDOW', '4')); trigger_th = float(os.environ.get('DA_ADASHIFT_TRIGGER_TH', '0.02')); adapter_bottleneck = int(os.environ.get('DA_ADASHIFT_ADAPTER_BOTTLENECK', '16')); adapter_lr = float(os.environ.get('DA_ADASHIFT_ADAPTER_LR', '1e-4')); max_states = int(os.environ.get('DA_ADASHIFT_MAX_STATES', '8')); clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    lora_rank = int(os.environ.get('DA_ADASHIFT_LORA_RANK', str(adapter_bottleneck))); lora_alpha = float(os.environ.get('DA_ADASHIFT_LORA_ALPHA', str(max(adapter_bottleneck, 1)))); lora_dropout = float(os.environ.get('DA_ADASHIFT_LORA_DROPOUT', '0.0')); lora_stages = [int(x) for x in os.environ.get('DA_ADASHIFT_STAGES', '2,3').split(',') if x.strip()]
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64')); use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'; cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'; cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    base_h = int(os.environ.get('DA_IMAGE_H', '512')); base_w = int(os.environ.get('DA_IMAGE_W', '1024')); train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h))); train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w))); eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h))); eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    model = _load_source_model(source_ckpt, segformer_dir, device); _inject_adapters(model, lora_stages, lora_rank, lora_alpha, lora_dropout); model.to(device); _set_trainable_subset(model)
    adaptive_param_count = _count_adaptive_params(model); state_bank: List[Dict[str, torch.Tensor]] = [_extract_adaptive_state(model)]
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True); history=[]; iteration_history=[]
    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear')); _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    env_hist = None; emb_window: Deque[torch.Tensor] = deque(maxlen=trigger_window); x_window: Deque[torch.Tensor] = deque(maxlen=trigger_window); batches_since_trigger = trigger_window
    for rid, domain in enumerate(stream_domains):
        domain_name=f'Cityscapes-{domain}'; seed=1000+rid; train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval)
        before_miou,before_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_before,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp); pre_state=deepcopy(model.state_dict())
        num_requests=0; num_restores=0; total_upload_mb=0.0; total_download_mb=0.0; request_distances=[]; request_confidences=[]; last_loss=0.0
        iteration_history.append({'round':rid,'target_domain':domain_name,'action':'AdaShift','adapt_iter':0,'trigger_distance':0.0,'trigger_threshold':trigger_th,'selected_state_idx':0,'confidence':0.0,'loss_total':0.0,'iter_after_miou':before_miou,'iter_after_pixacc':before_pixacc,'iter_clear_after_miou':clear_before,'rollback':0})
        t0=time.time(); monitor.start()
        for x, _y in train_loader:
            x = x.to(device, non_blocking=True); emb = _extract_environment_embedding(model, x, use_amp).detach().cpu(); emb_window.append(emb); x_window.append(x.detach().cpu()); batches_since_trigger += 1
            if len(emb_window) < trigger_window: continue
            emb_cur = torch.stack(list(emb_window), dim=0).mean(dim=0); dis_e = float('inf') if env_hist is None else _wasserstein_1d(emb_cur, env_hist); triggered = env_hist is None or (dis_e > trigger_th and batches_since_trigger >= trigger_window)
            if not triggered: continue
            upload_x = torch.cat(list(x_window), dim=0); total_upload_mb += _estimate_upload_mb(upload_x.size(0), 3, train_h, train_w); request_distances.append(0.0 if not np.isfinite(dis_e) else dis_e)
            best_idx=0; best_conf=float('-inf'); upload_dev=upload_x.to(device, non_blocking=True)
            for s_idx, state in enumerate(state_bank):
                _load_adaptive_state(model, state); conf=_batch_confidence(model, upload_dev, device, use_amp)
                if conf > best_conf: best_conf=conf; best_idx=s_idx
            request_confidences.append(best_conf); _load_adaptive_state(model, state_bank[best_idx]); num_restores += int(best_idx != len(state_bank)-1)
            last_loss = _adapt_one_epoch(model, upload_x, device, adapter_lr, bs, use_amp); total_download_mb += _estimate_download_mb(adaptive_param_count); num_requests += 1; batches_since_trigger = 0; env_hist = emb_cur
            new_state = _extract_adaptive_state(model); state_bank.append(new_state); state_bank = state_bank[-max_states:]
            miou,pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); cmiou,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
            iteration_history.append({'round':rid,'target_domain':domain_name,'action':'AdaShift-req','adapt_iter':num_requests,'trigger_distance':request_distances[-1],'trigger_threshold':trigger_th,'selected_state_idx':best_idx,'confidence':best_conf,'loss_total':last_loss,'iter_after_miou':miou,'iter_after_pixacc':pixacc,'iter_clear_after_miou':cmiou,'rollback':0})
        after_miou,after_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_after,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp); rollback=0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_state); state_bank[-1] = _extract_adaptive_state(model); after_miou,after_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_after,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp); rollback=1
        monitor.stop(); elapsed=time.time()-t0; res_m=monitor.summarize(); delta=after_miou-before_miou
        row={'round':rid,'target_domain':domain_name,'action':'AdaShift','action_steps':num_requests,'num_requests':num_requests,'num_restores':num_restores,'trigger_window':trigger_window,'trigger_threshold':trigger_th,'mean_trigger_distance':float(np.mean(request_distances)) if request_distances else 0.0,'mean_confidence':float(np.mean(request_confidences)) if request_confidences else 0.0,'state_bank_size':len(state_bank),'upload_mb':total_upload_mb,'download_mb':total_download_mb,'before_miou':before_miou,'after_miou':after_miou,'delta_miou':delta,'before_pixacc':before_pixacc,'after_pixacc':after_pixacc,'clear_before_miou':clear_before,'clear_after_miou':clear_after,'rollback':rollback,'last_loss':last_loss,'retraining_time_s':elapsed,**res_m}
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iteration_history,backup=False); logger.info(f'[round={rid}] {domain_name} req={num_requests} restores={num_restores} mIoU={before_miou:.4f}->{after_miou:.4f}')
    if history:
        with open(os.path.join(log_dir,'round_metrics.csv'),'w',newline='',encoding='utf-8') as f: writer=csv.DictWriter(f,fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir,'iteration_metrics.csv'),'w',newline='',encoding='utf-8') as f: writer=csv.DictWriter(f,fieldnames=list(iteration_history[0].keys())); writer.writeheader(); writer.writerows(iteration_history)
    summary={'num_rounds':len(history),'num_cycles':num_cycles,'windows_per_domain':windows_per_domain,'avg_before_miou':float(sum(h['before_miou'] for h in history)/max(len(history),1)),'avg_after_miou':float(sum(h['after_miou'] for h in history)/max(len(history),1)),'avg_delta_miou':float(sum(h['delta_miou'] for h in history)/max(len(history),1)),'avg_num_requests':float(sum(h['num_requests'] for h in history)/max(len(history),1)),'total_upload_mb':float(sum(h['upload_mb'] for h in history)),'total_download_mb':float(sum(h['download_mb'] for h in history)),'total_energy_j':float(sum(h['energy_j'] for h in history)),'avg_gpu_mem_mb':float(sum(h['avg_gpu_mem_mb'] for h in history)/max(len(history),1)),'num_iteration_records':len(iteration_history),'adaptive_param_count':adaptive_param_count,'adapter_bottleneck':adapter_bottleneck,'max_states':max_states,'lora_stages':lora_stages,'use_amp':int(use_amp),'train_resize_hw':[train_h,train_w],'eval_resize_hw':[eval_h,eval_w]}
    Path(os.path.join(log_dir,'summary.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
