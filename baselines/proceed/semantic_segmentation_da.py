"""
PROCEED-style online baseline for semantic segmentation.

Protocol:
1) feedback-adapt on the previous observed window;
2) estimate drift between previous and current target windows;
3) apply temporary layer-wise scaling to SegFormer encoder/decode linear layers;
4) evaluate current window with clear-domain rollback guard.
"""

from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _sanitize_key(name: str) -> str:
    return name.replace('.', '__')


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    module = root
    for part in path.split('.'):
        module = getattr(module, part)
    return module


def _set_module(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split('.')
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


@dataclass
class LayerSpec:
    key: str
    path: str
    in_features: int
    out_features: int


class ProceedLinear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self._alpha: Optional[torch.Tensor] = None
        self._beta: Optional[torch.Tensor] = None

    def set_scale(self, alpha: torch.Tensor, beta: torch.Tensor) -> None:
        self._alpha = alpha
        self._beta = beta

    def clear_scale(self) -> None:
        self._alpha = None
        self._beta = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._alpha is None or self._beta is None:
            return self.base(x)
        alpha = self._alpha.to(device=x.device, dtype=x.dtype).view(*([1] * (x.dim() - 1)), -1)
        beta = self._beta.to(device=x.device, dtype=x.dtype).view(*([1] * (x.dim() - 1)), -1)
        return F.linear(x * alpha, self.base.weight, self.base.bias) * beta


def _target_linear_paths(model: nn.Module, stage_ids: List[int], include_decode_head: bool) -> List[str]:
    paths: List[str] = []
    for sid in stage_ids:
        for bid, blk in enumerate(model.segformer.encoder.block[int(sid)]):
            prefix = f'segformer.encoder.block.{int(sid)}.{int(bid)}'
            for name, module in blk.named_modules():
                if isinstance(module, nn.Linear):
                    paths.append(f'{prefix}.{name}' if name else prefix)
    if include_decode_head:
        for name, module in model.decode_head.named_modules():
            if isinstance(module, nn.Linear):
                paths.append(f'decode_head.{name}' if name else 'decode_head')
    return paths


def wrap_segformer_with_proceed(model: nn.Module, stage_ids: List[int], include_decode_head: bool) -> Tuple[List[LayerSpec], Dict[str, ProceedLinear]]:
    specs: List[LayerSpec] = []
    wrapped: Dict[str, ProceedLinear] = {}
    seen = set()
    for path in _target_linear_paths(model, stage_ids=stage_ids, include_decode_head=include_decode_head):
        if path in seen:
            continue
        seen.add(path)
        module = _resolve_module(model, path)
        if not isinstance(module, nn.Linear):
            continue
        wrapper = ProceedLinear(module)
        _set_module(model, path, wrapper)
        key = _sanitize_key(path)
        wrapped[key] = wrapper
        specs.append(LayerSpec(key, path, int(module.in_features), int(module.out_features)))
    return specs, wrapped


def clear_proceed_scales(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, ProceedLinear):
            module.clear_scale()


def apply_proceed_scales(wrapped_layers: Dict[str, ProceedLinear], scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> None:
    for key, module in wrapped_layers.items():
        if key in scales:
            alpha, beta = scales[key]
            module.set_scale(alpha=alpha, beta=beta)
        else:
            module.clear_scale()


@torch.no_grad()
def _window_concept(model: nn.Module, loader, device: torch.device, max_batches: int, use_amp: bool) -> torch.Tensor:
    clear_proceed_scales(model)
    model.eval()
    total = 0
    prob_sum = None
    ent_sum = 0.0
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
        raise RuntimeError('window concept encoding received no samples')
    mean_prob = prob_sum / float(total)
    ent = torch.tensor([ent_sum / float(total)], device=mean_prob.device, dtype=mean_prob.dtype)
    return torch.cat([mean_prob, ent], dim=0)


def compute_window_delta(model: nn.Module, prev_loader, curr_loader, device: torch.device, max_batches: int, use_amp: bool):
    c_prev = _window_concept(model, prev_loader, device, max_batches=max_batches, use_amp=use_amp)
    c_curr = _window_concept(model, curr_loader, device, max_batches=max_batches, use_amp=use_amp)
    return c_curr - c_prev, c_prev, c_curr


def generate_scales(layer_specs: List[LayerSpec], delta: torch.Tensor, max_shift: float) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    delta = delta.detach().float()
    strength = torch.clamp(delta.norm(), 0.0, 1.0) * float(max_shift)
    direction = torch.sign(delta[:-1].mean()) if delta.numel() > 1 else torch.tensor(1.0, device=delta.device)
    if float(direction.item()) == 0.0:
        direction = torch.tensor(1.0, device=delta.device)
    scales = {}
    for i, spec in enumerate(layer_specs):
        sign = direction if i % 2 == 0 else -direction
        alpha = torch.full((spec.in_features,), 1.0 + float(sign * strength), device=delta.device)
        beta = torch.full((spec.out_features,), 1.0 - float(sign * strength * 0.5), device=delta.device)
        scales[spec.key] = (alpha, beta)
    return scales


def _freeze_for_feedback(model: nn.Module, action_name: str):
    clear_proceed_scales(model)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.decode_head.parameters():
        p.requires_grad = True
    if action_name == 'A1':
        return
    stages = [3] if action_name == 'A2' else [2, 3]
    for sid in stages:
        for p in model.segformer.encoder.patch_embeddings[sid].parameters():
            p.requires_grad = True
        for p in model.segformer.encoder.layer_norm[sid].parameters():
            p.requires_grad = True
        for blk in model.segformer.encoder.block[sid]:
            for p in blk.parameters():
                p.requires_grad = True


def _feedback_adapt(model, feedback_loader, iter_eval_loader, clear_guard_loader, device, action_name, num_steps, lr, source_replay_iter, lambda_src, anchor_params, lambda_l2, pseudo_thresh, entropy_weight, iter_eval_every, use_amp, round_id, target_domain, feedback_domain, iteration_history):
    if num_steps <= 0:
        return
    _freeze_for_feedback(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    model.train()
    step = 0
    while step < num_steps:
        for x, _ in feedback_loader:
            x = x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                with torch.no_grad():
                    warm_logits = model(pixel_values=x).logits.detach()
                    warm_prob = torch.softmax(warm_logits, dim=1)
                    conf, pseudo = warm_prob.max(dim=1)
                logits = model(pixel_values=x).logits
                mask = conf > pseudo_thresh
                pseudo_ratio = float(mask.float().mean().item())
                if mask.any():
                    loss_t = F.cross_entropy(logits, pseudo, reduction='none')[mask].mean()
                else:
                    p = torch.softmax(logits, dim=1)
                    loss_t = entropy_weight * (-(p * p.clamp_min(1e-8).log()).sum(dim=1)).mean()
                loss_src = torch.zeros((), device=device)
                if source_replay_iter is not None and lambda_src > 0.0:
                    xs, ys = next(source_replay_iter)
                    xs = xs.to(device, non_blocking=True)
                    ys = ys.to(device, non_blocking=True)
                    loss_src = model(pixel_values=xs, labels=ys).loss
                loss_l2 = torch.zeros((), device=device)
                if lambda_l2 > 0.0:
                    for name, p_cur in model.named_parameters():
                        if p_cur.requires_grad:
                            loss_l2 = loss_l2 + (p_cur - anchor_params[name].to(p_cur.device)).pow(2).mean()
                loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            step += 1
            if (iter_eval_every <= 0 and step >= num_steps) or (iter_eval_every > 0 and (step % iter_eval_every == 0 or step >= num_steps)):
                iter_miou, iter_pixacc = _seg_metrics(model, iter_eval_loader, device, use_amp=use_amp)
                iter_clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append({'round': int(round_id), 'target_domain': target_domain, 'feedback_domain': feedback_domain, 'action': f'FB-{action_name}', 'adapt_iter': int(step), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'pseudo_ratio': float(pseudo_ratio), 'iter_after_miou': float(iter_miou), 'iter_after_pixacc': float(iter_pixacc), 'iter_clear_after_miou': float(iter_clear_miou), 'delta_norm': 0.0, 'rollback': 0})
            if step >= num_steps:
                break
    clear_proceed_scales(model)


def _seg_metrics_with_current_scales(model: nn.Module, loader, device: torch.device, use_amp: bool):
    model.eval()
    from baselines.risk_controller.semantic_segmentation_da import NUM_CLASSES, IGNORE_LABEL
    conf = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.float64, device=device)
    total = 0
    correct = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=y.shape[-2:], mode='bilinear', align_corners=False)
            pred = logits.argmax(dim=1)
            mask = y != IGNORE_LABEL
            gt = y[mask]; pd = pred[mask]
            total += int(gt.numel()); correct += int((gt == pd).sum().item())
            conf += torch.bincount(gt * NUM_CLASSES + pd, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES).double()
    iou = torch.diag(conf) / (conf.sum(1) + conf.sum(0) - torch.diag(conf) + 1e-6)
    valid = (conf.sum(1) + conf.sum(0)) > 0
    return float(iou[valid].mean().item() if valid.any() else 0.0), float(correct / max(total, 1))


def _mean_scale_shift(scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> float:
    vals = []
    for alpha, beta in scales.values():
        vals.append(float((alpha - 1.0).abs().mean().item()))
        vals.append(float((beta - 1.0).abs().mean().item()))
    return float(sum(vals) / max(len(vals), 1))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'proceed-seg')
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
    use_source_replay = os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1'
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '512'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '2'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.6'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.80'))
    entropy_weight = float(os.environ.get('DA_ENTROPY_WEIGHT', '0.05'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    fb_action = os.environ.get('DA_PROCEED_FB_ACTION', 'A2')
    fb_steps = int(os.environ.get('DA_PROCEED_FB_STEPS', os.environ.get('DA_A2_STEPS', '14')))
    concept_batches = int(os.environ.get('DA_PROCEED_CONCEPT_BATCHES', '2'))
    max_scale_shift = float(os.environ.get('DA_PROCEED_MAX_SCALE_SHIFT', '0.05'))
    stage_ids = [int(x.strip()) for x in os.environ.get('DA_PROCEED_STAGES', '2,3').split(',') if x.strip()]
    include_decode_head = os.environ.get('DA_PROCEED_INCLUDE_DECODE_HEAD', '1') == '1'
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    cache_source_replay = os.environ.get('DA_CACHE_SOURCE_REPLAY', '0') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    base_h = int(os.environ.get('DA_IMAGE_H', '512')); base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h))); train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h))); eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    model = _load_source_model(source_ckpt, segformer_dir, device)
    layer_specs, wrapped_layers = wrap_segformer_with_proceed(model, stage_ids=stage_ids, include_decode_head=include_decode_head)
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    source_replay_iter = None
    if use_source_replay:
        src_loader = _build_source_replay_loader(source_root, source_replay_samples, source_replay_bs, workers, 2027, (train_h, train_w), cache_source_replay)
        source_replay_iter = _infinite_iterator(src_loader)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    prev_train_loader = None; prev_domain_name = None
    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'; seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval)
        monitor.start(); t0 = time.time(); clear_proceed_scales(model)
        if prev_train_loader is not None and fb_steps > 0:
            _feedback_adapt(model, prev_train_loader, eval_loader, clear_guard_loader, device, fb_action, fb_steps, lr, source_replay_iter, lambda_src, anchor_params, lambda_l2, pseudo_thresh, entropy_weight, iter_eval_every, use_amp, rid, domain_name, prev_domain_name or 'None', iteration_history)
        base_before_miou, base_before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        after_miou, after_pixacc = base_before_miou, base_before_pixacc
        clear_after = clear_before; rollback = 0; proactive_applied = 0; delta_norm = 0.0; scale_shift = 0.0
        iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'feedback_domain': prev_domain_name or 'None', 'action': 'PROCEED-base', 'adapt_iter': 0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(base_before_miou), 'iter_after_pixacc': float(base_before_pixacc), 'iter_clear_after_miou': float(clear_before), 'delta_norm': 0.0, 'rollback': 0})
        if prev_train_loader is not None and layer_specs:
            with torch.no_grad():
                delta, _c_prev, _c_curr = compute_window_delta(model, prev_train_loader, train_loader, device, max_batches=concept_batches, use_amp=use_amp)
                delta_norm = float(delta.norm().item())
                scales = generate_scales(layer_specs, delta, max_shift=max_scale_shift)
                scale_shift = _mean_scale_shift(scales)
                apply_proceed_scales(wrapped_layers, scales)
                proactive_applied = 1
                after_miou, after_pixacc = _seg_metrics_with_current_scales(model, eval_loader, device, use_amp=use_amp)
                clear_after, _ = _seg_metrics_with_current_scales(model, clear_guard_loader, device, use_amp=use_amp)
                if clear_after < clear_before - clear_guard_max_drop:
                    rollback = 1; clear_proceed_scales(model)
                    after_miou, after_pixacc = base_before_miou, base_before_pixacc
                    clear_after = clear_before; proactive_applied = 0; scale_shift = 0.0
                iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'feedback_domain': prev_domain_name, 'action': 'PROCEED', 'adapt_iter': -1, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_miou': float(after_miou), 'iter_after_pixacc': float(after_pixacc), 'iter_clear_after_miou': float(clear_after), 'delta_norm': float(delta_norm), 'rollback': int(rollback)})
        clear_proceed_scales(model); monitor.stop(); elapsed = time.time() - t0; res_m = monitor.summarize()
        row = {'round': rid, 'target_domain': domain_name, 'feedback_domain': prev_domain_name, 'fb_action': fb_action, 'fb_steps': int(fb_steps if prev_train_loader is not None else 0), 'before_miou': float(base_before_miou), 'after_miou': float(after_miou), 'delta_miou': float(after_miou - base_before_miou), 'before_pixacc': float(base_before_pixacc), 'after_pixacc': float(after_pixacc), 'clear_before_miou': float(clear_before), 'clear_after_miou': float(clear_after), 'delta_norm': float(delta_norm), 'scale_shift_mean': float(scale_shift), 'proactive_applied': int(proactive_applied), 'rollback': int(rollback), 'retraining_time_s': float(elapsed), **res_m}
        history.append(row); write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False); write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} fb={prev_domain_name} mIoU={base_before_miou:.4f}->{after_miou:.4f} delta={delta_norm:.4f}')
        prev_train_loader = train_loader; prev_domain_name = domain_name
    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys())); writer.writeheader(); writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)), 'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)), 'avg_delta_miou': float(sum(h['delta_miou'] for h in history) / max(len(history), 1)), 'avg_delta_norm': float(sum(h['delta_norm'] for h in history) / max(len(history), 1)), 'avg_scale_shift_mean': float(sum(h['scale_shift_mean'] for h in history) / max(len(history), 1)), 'num_proactive_applied': int(sum(h['proactive_applied'] for h in history)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'num_wrapped_layers': int(len(layer_specs)), 'proceed_stages': stage_ids, 'proceed_max_scale_shift': float(max_scale_shift)}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
