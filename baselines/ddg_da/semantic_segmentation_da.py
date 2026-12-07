"""
DDG-DA online baseline for semantic segmentation.

This semantic-segmentation version keeps the online protocol of the image
classification baseline while using a checkpoint-free distribution generator:
historical target-window concepts predict source replay weights and drift
augmentation strength for proactive SegFormer adaptation.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.semantic_segmentation.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.semantic_segmentation_da import (
    DOMAINS,
    NUM_CLASSES,
    SEGFORMER_LOCAL_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_ROOT_DEFAULT,
    SegPairDataset,
    _build_window_loaders,
    _collect_cityscapes_stream_pairs,
    _collect_gta5_pairs,
    _load_source_model,
    _make_loader,
    _sample_subset,
    _seg_metrics,
)

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def random_drift_augment_batch(x: torch.Tensor, strength: float) -> torch.Tensor:
    strength = float(max(0.0, min(1.0, strength)))
    xa = x.clone()
    if strength <= 0.0:
        return xa
    if torch.rand((), device=xa.device) < 0.5:
        xa = torch.flip(xa, dims=[3])
    brightness = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * (0.3 + 0.5 * strength)
    offset = (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * (0.08 + 0.24 * strength)
    noise = (0.01 + 0.08 * strength) * torch.randn_like(xa)
    xa = xa * brightness + offset + noise
    if strength > 0.35:
        scale = 1.0 - 0.45 * strength
        xa = xa * scale + (1.0 - scale) * xa.mean(dim=1, keepdim=True)
    if strength > 0.65:
        xa = torch.roll(xa, shifts=int(2 * strength), dims=3)
    return xa.clamp(-3.0, 3.0)


@torch.no_grad()
def _window_concept(model: nn.Module, loader, device: torch.device, max_batches: int, use_amp: bool) -> torch.Tensor:
    model.eval()
    prob_sum = None
    ent_sum = 0.0
    total = 0
    for batch_idx, (x, _y) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(pixel_values=x).logits.float()
        probs = torch.softmax(logits, dim=1)
        mean_prob = probs.mean(dim=(0, 2, 3))
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()
        prob_sum = mean_prob if prob_sum is None else prob_sum + mean_prob
        ent_sum += float(entropy.item())
        total += 1
    if total <= 0 or prob_sum is None:
        raise RuntimeError('DDG window concept encoding received no samples')
    mean_prob = prob_sum / float(total)
    ent = torch.tensor([ent_sum / float(total)], device=mean_prob.device, dtype=mean_prob.dtype)
    return F.normalize(torch.cat([mean_prob, ent], dim=0), dim=0)


def _stack_history(history: Sequence[torch.Tensor], history_windows: int) -> torch.Tensor:
    if len(history) == 0:
        raise ValueError('history must contain at least one concept')
    trimmed = list(history[-history_windows:])
    while len(trimmed) < history_windows:
        trimmed.insert(0, trimmed[0])
    return torch.stack(trimmed, dim=0)


def _predict_future_concept(history_concepts: torch.Tensor) -> Tuple[torch.Tensor, float]:
    if history_concepts.shape[0] < 2:
        delta = torch.zeros_like(history_concepts[-1])
    else:
        delta = (history_concepts[1:] - history_concepts[:-1]).mean(dim=0)
    pred = F.normalize(history_concepts[-1] + delta, dim=0)
    strength = float(torch.clamp(delta.norm(), 0.0, 1.0).item())
    return pred, strength


def _build_source_subset(root: str, n_samples: int, bs: int, workers: int, seed: int, resize_hw: Tuple[int, int], cache_in_ram: bool):
    pairs = _collect_gta5_pairs(root)
    ds_all = SegPairDataset(pairs, resize_hw=resize_hw, label_mode='gta5_train_id_19', cache_in_ram=cache_in_ram, augment=False)
    subset = _sample_subset(ds_all, n_samples, seed)
    loader = _make_loader(subset, bs, workers, shuffle=False)
    return subset, loader


def _build_weighted_loader(subset, weights: torch.Tensor, bs: int, workers: int):
    sampler = WeightedRandomSampler(weights=weights.cpu().double(), num_samples=len(weights), replacement=True)
    return DataLoader(subset, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=True)


@torch.no_grad()
def _compute_source_weights(source_ref: nn.Module, subset_loader, future_concept: torch.Tensor, device: torch.device, use_amp: bool) -> Tuple[torch.Tensor, float]:
    source_ref.eval()
    scores = []
    future_prob = future_concept[:NUM_CLASSES].to(device)
    future_ent = future_concept[NUM_CLASSES:].to(device)
    for x, _y in subset_loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = source_ref(pixel_values=x).logits.float()
        probs = torch.softmax(logits, dim=1)
        mean_prob = probs.mean(dim=(2, 3))
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean(dim=(1, 2), keepdim=False)
        prob_sim = F.cosine_similarity(F.normalize(mean_prob, dim=1), F.normalize(future_prob.view(1, -1), dim=1), dim=1)
        ent_sim = -torch.abs(entropy - future_ent.view(1)[0])
        scores.append(prob_sim + 0.1 * ent_sim)
    if not scores:
        return torch.ones(1), 0.0
    logits = torch.cat(scores, dim=0)
    weights = torch.softmax(logits, dim=0).detach().cpu()
    entropy = -(weights * weights.clamp_min(1e-8).log()).sum() / np.log(max(int(weights.numel()), 2))
    return weights, float(entropy.item())


def _freeze_for_ddg(model: nn.Module, stages: Sequence[int]):
    for p in model.parameters():
        p.requires_grad = False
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


def _ddg_adapt(model, replay_loader, eval_loader, clear_guard_loader, device, num_steps, lr, pred_strength, anchor_params, lambda_l2, stages, iter_eval_every, use_amp, round_id, domain_name, weight_entropy_value, iteration_history):
    if num_steps <= 0:
        return
    _freeze_for_ddg(model, stages=stages)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    model.train()
    step = 0
    while step < num_steps:
        for x, y in replay_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            x = random_drift_augment_batch(x, pred_strength)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(pixel_values=x, labels=y)
                loss_src = out.loss
                loss_l2 = torch.zeros((), device=device)
                if lambda_l2 > 0.0:
                    for name, p_cur in model.named_parameters():
                        if p_cur.requires_grad:
                            loss_l2 = loss_l2 + (p_cur - anchor_params[name].to(p_cur.device)).pow(2).mean()
                loss = loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            step += 1
            if (iter_eval_every <= 0 and step >= num_steps) or (iter_eval_every > 0 and (step % iter_eval_every == 0 or step >= num_steps)):
                iter_miou, iter_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
                iter_clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append({'round': int(round_id), 'target_domain': domain_name, 'action': 'DDG-DA', 'adapt_iter': int(step), 'pred_strength': float(pred_strength), 'weight_entropy': float(weight_entropy_value), 'loss_total': float(loss.detach().item()), 'loss_t': 0.0, 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_miou': float(iter_miou), 'iter_after_pixacc': float(iter_pixacc), 'iter_clear_after_miou': float(iter_clear_miou), 'rollback': 0})
            if step >= num_steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'ddg-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    lr = float(os.environ.get('DA_LR', '2e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get('DA_SOURCE_ROOT', SOURCE_ROOT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    ddg_steps = int(os.environ.get('DA_DDG_STEPS', os.environ.get('DA_A2_STEPS', '14')))
    ddg_stages = [int(x.strip()) for x in os.environ.get('DA_DDG_STAGES', '2,3').split(',') if x.strip()]
    history_windows = int(os.environ.get('DA_DDG_HISTORY_WINDOWS', '3'))
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '512'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', str(bs)))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    concept_batches = int(os.environ.get('DA_DDG_CONCEPT_BATCHES', '2'))
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    cache_source = os.environ.get('DA_CACHE_SOURCE_REPLAY', '0') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    base_h = int(os.environ.get('DA_IMAGE_H', '512')); base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h))); train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h))); eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    model = _load_source_model(source_ckpt, segformer_dir, device)
    source_ref = _load_source_model(source_ckpt, segformer_dir, device)
    source_ref.eval()
    for p in source_ref.parameters():
        p.requires_grad = False
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    concept_history: Deque[torch.Tensor] = deque(maxlen=history_windows)

    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'; seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval)
        before_miou, before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        pred_strength = 0.0; entropy_value = 0.0
        action_name = 'DDG-DA-WARMUP' if len(concept_history) == 0 else 'DDG-DA'
        iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': action_name, 'adapt_iter': 0, 'pred_strength': 0.0, 'weight_entropy': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(before_miou), 'iter_after_pixacc': float(before_pixacc), 'iter_clear_after_miou': float(clear_before), 'rollback': 0})
        pre_state = deepcopy(model.state_dict())
        t0 = time.time(); monitor.start()
        if len(concept_history) > 0:
            history_tensor = _stack_history(list(concept_history), history_windows=history_windows).to(device)
            future_concept, pred_strength = _predict_future_concept(history_tensor)
            replay_subset, replay_repr_loader = _build_source_subset(source_root, source_replay_samples, source_replay_bs, workers, 2027 + rid, (train_h, train_w), cache_source)
            weights, entropy_value = _compute_source_weights(source_ref, replay_repr_loader, future_concept, device, use_amp=use_amp)
            replay_loader = _build_weighted_loader(replay_subset, weights, bs, workers)
            _ddg_adapt(model, replay_loader, eval_loader, clear_guard_loader, device, ddg_steps, lr, pred_strength, anchor_params, lambda_l2, ddg_stages, iter_eval_every, use_amp, rid, domain_name, entropy_value, iteration_history)
        after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_state)
            after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
            clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
            rollback = 1
            iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': 'DDG-DA', 'adapt_iter': -1, 'pred_strength': float(pred_strength), 'weight_entropy': float(entropy_value), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(after_miou), 'iter_after_pixacc': float(after_pixacc), 'iter_clear_after_miou': float(clear_after), 'rollback': 1})
        monitor.stop(); elapsed = time.time() - t0; res_m = monitor.summarize()
        row = {'round': rid, 'target_domain': domain_name, 'action': action_name, 'action_steps': int(ddg_steps if len(concept_history) > 0 and rollback == 0 else 0), 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_miou': float(before_miou), 'after_miou': float(after_miou), 'delta_miou': float(after_miou - before_miou), 'before_pixacc': float(before_pixacc), 'after_pixacc': float(after_pixacc), 'clear_before_miou': float(clear_before), 'clear_after_miou': float(clear_after), 'rollback': int(rollback), 'pred_strength': float(pred_strength), 'weight_entropy': float(entropy_value), 'history_size': int(len(concept_history)), 'retraining_time_s': float(elapsed), **res_m}
        history.append(row); write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False); write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f"[round={rid}] {domain_name} action={row['action']} steps={row['action_steps']} strength={pred_strength:.3f} mIoU={before_miou:.4f}->{after_miou:.4f}")
        concept = _window_concept(source_ref, train_loader, device, max_batches=concept_batches, use_amp=use_amp)
        concept_history.append(concept.detach().cpu())
    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys())); writer.writeheader(); writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)), 'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)), 'avg_delta_miou': float(sum(h['delta_miou'] for h in history) / max(len(history), 1)), 'avg_pred_strength': float(sum(h['pred_strength'] for h in history) / max(len(history), 1)), 'avg_weight_entropy': float(sum(h['weight_entropy'] for h in history) / max(len(history), 1)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'iter_eval_every': int(iter_eval_every), 'ddg_steps': int(ddg_steps), 'ddg_stages': ddg_stages, 'ddg_history_windows': int(history_windows), 'ddg_concept_batches': int(concept_batches), 'source_replay_samples': int(source_replay_samples)}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
