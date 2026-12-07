
"""
MMD-UDA online baseline for semantic segmentation.

Objective per target window:
    L = CE(source_labeled) + lambda_mmd * MMD2(source_feat, target_feat)

The implementation reuses the semantic-segmentation stream protocol and writes
round_metrics.csv / iteration_metrics.csv compatible with other baselines.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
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
    SOURCE_ROOT_DEFAULT,
    _build_iter_eval_loader,
    _build_source_replay_loader,
    _build_window_loaders,
    _collect_cityscapes_stream_pairs,
    _infinite_iterator,
    _load_source_model,
    _seg_metrics,
)

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def _pool_hidden(h: torch.Tensor) -> torch.Tensor:
    h = h.float()
    if h.ndim == 4:
        return h.flatten(2).mean(dim=2)
    if h.ndim == 3:
        return h.mean(dim=1)
    return h.reshape(h.shape[0], -1)


def _extract_feat(model: nn.Module, x: torch.Tensor, use_amp: bool) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=use_amp):
        out = model(pixel_values=x, output_hidden_states=True)
    hs = getattr(out, 'hidden_states', None)
    feat = _pool_hidden(hs[-1]) if hs is not None and len(hs) > 0 else _pool_hidden(out.logits)
    return F.normalize(feat, dim=1)


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).T
    dist2 = (x2 + y2 - 2.0 * x @ y.T).clamp_min(0.0)
    return torch.exp(-gamma * dist2)


def _mmd2_rbf(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    return _rbf_kernel(x, x, gamma).mean() + _rbf_kernel(y, y, gamma).mean() - 2.0 * _rbf_kernel(x, y, gamma).mean()


def _set_trainable(model: nn.Module, stages: List[int], train_decode_head: bool):
    for p in model.parameters():
        p.requires_grad = False
    if train_decode_head:
        for p in model.decode_head.parameters():
            p.requires_grad = True
    for sid in stages:
        for p in model.segformer.encoder.patch_embeddings[int(sid)].parameters():
            p.requires_grad = True
        for p in model.segformer.encoder.layer_norm[int(sid)].parameters():
            p.requires_grad = True
        for blk in model.segformer.encoder.block[int(sid)]:
            for p in blk.parameters():
                p.requires_grad = True


def _mmd_adapt(
    model: nn.Module,
    train_loader,
    iter_eval_loader,
    clear_guard_loader,
    source_replay_iter,
    device: torch.device,
    num_steps: int,
    lr: float,
    lambda_mmd: float,
    mmd_gamma: float,
    iter_eval_every: int,
    use_amp: bool,
    round_id: int,
    domain_name: str,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    step = 0
    model.train()
    while step < num_steps:
        for xt, _ in train_loader:
            xs, ys = next(source_replay_iter)
            xt = xt.to(device, non_blocking=True)
            xs = xs.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out_s = model(pixel_values=xs, labels=ys)
                loss_src = out_s.loss
            feat_s = _extract_feat(model, xs, use_amp=use_amp)
            feat_t = _extract_feat(model, xt, use_amp=use_amp)
            loss_mmd = _mmd2_rbf(feat_s, feat_t, gamma=mmd_gamma)
            loss = loss_src + lambda_mmd * loss_mmd
            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step >= num_steps:
                iter_miou, iter_pixacc = _seg_metrics(model, iter_eval_loader, device, use_amp=use_amp)
                iter_clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append({
                    'round': int(round_id), 'target_domain': domain_name, 'action': 'MMD-UDA', 'adapt_iter': int(step),
                    'robust_risk': 0.0, 'loss_total': float(loss.detach().item()),
                    'loss_t': float(loss_mmd.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': 0.0,
                    'iter_after_miou': float(iter_miou), 'iter_after_pixacc': float(iter_pixacc),
                    'iter_clear_after_miou': float(iter_clear_miou), 'rollback': 0,
                })
            if step >= num_steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'mmd-uda-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get('DA_SOURCE_ROOT', SOURCE_ROOT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '512'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '2'))
    mmd_steps = int(os.environ.get('DA_MMD_STEPS', os.environ.get('DA_A2_STEPS', '14')))
    lambda_mmd = float(os.environ.get('DA_MMD_LAMBDA', '0.5'))
    mmd_gamma = float(os.environ.get('DA_MMD_GAMMA', '1.0'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    iter_eval_samples = int(os.environ.get('DA_ITER_EVAL_SAMPLES', '64'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    cache_source = os.environ.get('DA_CACHE_SOURCE_REPLAY', '0') == '1'
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))
    train_stages = [int(x) for x in os.environ.get('DA_MMD_TRAIN_STAGES', '3').split(',') if x.strip()]

    model = _load_source_model(source_ckpt, segformer_dir, device)
    _set_trainable(model, stages=train_stages, train_decode_head=True)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    src_loader = _build_source_replay_loader(source_root, source_replay_samples, source_replay_bs, workers, 2027, (train_h, train_w), cache_source)
    source_replay_iter = _infinite_iterator(src_loader)
    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'; seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval)
        iter_eval_loader = _build_iter_eval_loader(eval_loader, iter_eval_samples, seed + 29)
        before_miou, before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'MMD-UDA', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': before_miou, 'iter_after_pixacc': before_pixacc, 'iter_clear_after_miou': clear_before, 'rollback': 0})
        t0 = time.time(); monitor.start()
        _mmd_adapt(model, train_loader, iter_eval_loader, clear_guard_loader, source_replay_iter, device, mmd_steps, lr, lambda_mmd, mmd_gamma, iter_eval_every, use_amp, rid, domain_name, iteration_history)
        after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        monitor.stop(); elapsed = time.time() - t0; res_m = monitor.summarize(); delta = after_miou - before_miou
        row = {'round': rid, 'target_domain': domain_name, 'action': 'MMD-UDA', 'action_steps': mmd_steps, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_miou': before_miou, 'after_miou': after_miou, 'delta_miou': delta, 'before_pixacc': before_pixacc, 'after_pixacc': after_pixacc, 'clear_before_miou': clear_before, 'clear_after_miou': clear_after, 'rollback': 0, 'retraining_time_s': elapsed, **res_m}
        history.append(row); write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False); write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=MMD-UDA steps={mmd_steps} mIoU={before_miou:.4f}->{after_miou:.4f}')

    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys())); writer.writeheader(); writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)), 'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)), 'avg_delta_miou': float(sum(h['delta_miou'] for h in history) / max(len(history), 1)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'mmd_steps': mmd_steps, 'mmd_lambda': lambda_mmd, 'mmd_gamma': mmd_gamma, 'mmd_train_stages': train_stages, 'use_amp': int(use_amp), 'train_resize_hw': [train_h, train_w], 'eval_resize_hw': [eval_h, eval_w]}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
