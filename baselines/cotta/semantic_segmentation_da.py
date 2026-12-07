"""
CoTTA baseline for online continual test-time adaptation on semantic segmentation.

This follows the image-classification CoTTA baseline in this repository while
reusing the SegFormer/Cityscapes stream utilities from the risk-controller runner.
"""

from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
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
    _build_iter_eval_loader,
    _build_window_loaders,
    _collect_cityscapes_stream_pairs,
    _load_source_model,
    _seg_metrics,
)

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def _random_augment_batch(x: torch.Tensor) -> torch.Tensor:
    xa = x.clone()
    if torch.rand((), device=xa.device) < 0.5:
        xa = torch.flip(xa, dims=[3])
    brightness = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.3
    contrast = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.2
    xa = xa * contrast * brightness
    xa = xa + 0.03 * torch.randn_like(xa)
    return xa.clamp(-3.0, 3.0)


@torch.no_grad()
def _ema_update(teacher: nn.Module, student: nn.Module, alpha: float):
    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
        p_t.data.mul_(alpha).add_(p_s.data, alpha=1.0 - alpha)


def _stochastic_restore(student: nn.Module, source_anchor: Dict[str, torch.Tensor], restore_prob: float):
    if restore_prob <= 0.0:
        return
    with torch.no_grad():
        for name, p in student.named_parameters():
            if (not p.requires_grad) or (name not in source_anchor):
                continue
            anchor = source_anchor[name].to(device=p.device, dtype=p.dtype)
            mask = torch.rand_like(p) < restore_prob
            if mask.any():
                p.data[mask] = anchor[mask]


@torch.no_grad()
def _teacher_pseudo_probs(
    x: torch.Tensor,
    source_ref: nn.Module,
    teacher: nn.Module,
    conf_th: float,
    n_aug: int,
    use_amp: bool,
) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=use_amp):
        src_logits = source_ref(pixel_values=x).logits
        src_probs = torch.softmax(src_logits, dim=1)
        src_conf = src_probs.max(dim=1).values.mean(dim=(1, 2))
        teacher_base = torch.softmax(teacher(pixel_values=x).logits, dim=1)
        low_mask = src_conf < conf_th
        if low_mask.any() and n_aug > 0:
            aug_probs = []
            for _ in range(n_aug):
                xa = _random_augment_batch(x)
                aug_probs.append(torch.softmax(teacher(pixel_values=xa).logits, dim=1))
            teacher_aug = torch.stack(aug_probs, dim=0).mean(dim=0)
            teacher_base[low_mask] = teacher_aug[low_mask]
    return teacher_base


def _cotta_adapt(
    student: nn.Module,
    teacher: nn.Module,
    source_ref: nn.Module,
    source_anchor: Dict[str, torch.Tensor],
    train_loader,
    iter_eval_loader,
    clear_guard_loader,
    device: torch.device,
    num_steps: int,
    lr: float,
    ema_alpha: float,
    conf_th: float,
    n_aug: int,
    restore_prob: float,
    iter_eval_every: int,
    use_amp: bool,
    round_id: int,
    domain_name: str,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    student.train()
    teacher.eval()
    source_ref.eval()
    params = [p for p in student.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    step = 0
    while step < num_steps:
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            teacher_probs = _teacher_pseudo_probs(
                x=x,
                source_ref=source_ref,
                teacher=teacher,
                conf_th=conf_th,
                n_aug=n_aug,
                use_amp=use_amp,
            )
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = student(pixel_values=x).logits
                logp = F.log_softmax(logits, dim=1)
                loss_t = -(teacher_probs * logp).sum(dim=1).mean()
                loss = loss_t

            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            _ema_update(teacher=teacher, student=student, alpha=ema_alpha)
            _stochastic_restore(student=student, source_anchor=source_anchor, restore_prob=restore_prob)
            step += 1

            if iter_eval_every <= 0:
                should_eval = step >= num_steps
            else:
                should_eval = step % iter_eval_every == 0 or step >= num_steps
            if should_eval:
                iter_miou, iter_pixacc = _seg_metrics(teacher, iter_eval_loader, device, use_amp=use_amp)
                iter_clear_miou, _ = _seg_metrics(teacher, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': domain_name,
                        'action': 'CoTTA',
                        'adapt_iter': int(step),
                        'robust_risk': 0.0,
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': 0.0,
                        'loss_l2': 0.0,
                        'pseudo_ratio': 1.0,
                        'iter_after_miou': float(iter_miou),
                        'iter_after_pixacc': float(iter_pixacc),
                        'iter_clear_after_miou': float(iter_clear_miou),
                        'rollback': 0,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'cotta-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    iter_eval_samples = int(os.environ.get('DA_ITER_EVAL_SAMPLES', '64'))
    cotta_steps = int(os.environ.get('DA_COTTA_STEPS', os.environ.get('DA_A2_STEPS', '14')))
    ema_alpha = float(os.environ.get('DA_COTTA_EMA_ALPHA', '0.999'))
    conf_th = float(os.environ.get('DA_COTTA_CONF_TH', '0.90'))
    n_aug = int(os.environ.get('DA_COTTA_N_AUG', '2'))
    restore_prob = float(os.environ.get('DA_COTTA_RESTORE_PROB', '0.001'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    student = _load_source_model(source_ckpt, segformer_dir, device)
    teacher = deepcopy(student).to(device)
    source_ref = deepcopy(student).to(device)
    for p in source_ref.parameters():
        p.requires_grad = False
    source_ref.eval()
    source_anchor = {n: p.detach().clone() for n, p in student.named_parameters()}
    for p in student.parameters():
        p.requires_grad = True

    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear'))
    _, clear_guard_loader = _build_window_loaders(
        domain='clear',
        train_n=min(train_samples, 120),
        eval_n=min(max(clear_guard_samples, 1), clear_pairs_n),
        bs=bs,
        workers=workers,
        seed=42,
        train_resize_hw=(train_h, train_w),
        eval_resize_hw=(eval_h, eval_w),
        cache_train=False,
        cache_eval=cache_eval,
    )

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'Cityscapes-{domain}'
        seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
            train_resize_hw=(train_h, train_w),
            eval_resize_hw=(eval_h, eval_w),
            cache_train=cache_target,
            cache_eval=cache_eval,
        )
        iter_eval_loader = _build_iter_eval_loader(eval_loader, iter_eval_samples, seed + 29)

        before_miou, before_pixacc = _seg_metrics(teacher, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(teacher, clear_guard_loader, device, use_amp=use_amp)
        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': 'CoTTA',
                'adapt_iter': 0,
                'robust_risk': 0.0,
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'pseudo_ratio': 1.0,
                'iter_after_miou': float(before_miou),
                'iter_after_pixacc': float(before_pixacc),
                'iter_clear_after_miou': float(clear_before),
                'rollback': 0,
            }
        )

        t0 = time.time()
        monitor.start()
        _cotta_adapt(
            student=student,
            teacher=teacher,
            source_ref=source_ref,
            source_anchor=source_anchor,
            train_loader=train_loader,
            iter_eval_loader=iter_eval_loader,
            clear_guard_loader=clear_guard_loader,
            device=device,
            num_steps=cotta_steps,
            lr=lr,
            ema_alpha=ema_alpha,
            conf_th=conf_th,
            n_aug=n_aug,
            restore_prob=restore_prob,
            iter_eval_every=iter_eval_every,
            use_amp=use_amp,
            round_id=rid,
            domain_name=domain_name,
            iteration_history=iteration_history,
        )
        after_miou, after_pixacc = _seg_metrics(teacher, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(teacher, clear_guard_loader, device, use_amp=use_amp)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_miou = after_miou - before_miou

        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'CoTTA',
            'action_steps': cotta_steps,
            'severity': 0.0,
            'risk_mean': 0.0,
            'uncertainty': 0.0,
            'risk_score': 0.0,
            'novelty': 0.0,
            'robust_risk': 0.0,
            'before_miou': float(before_miou),
            'after_miou': float(after_miou),
            'delta_miou': float(delta_miou),
            'before_pixacc': float(before_pixacc),
            'after_pixacc': float(after_pixacc),
            'clear_before_miou': float(clear_before),
            'clear_after_miou': float(clear_after),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(
            f'[round={rid}] {domain_name} action=CoTTA steps={cotta_steps} '
            f'mIoU={before_miou:.4f}->{after_miou:.4f}'
        )

    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
            writer.writeheader()
            writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_domain,
        'avg_before_miou': float(sum(h['before_miou'] for h in history) / max(len(history), 1)),
        'avg_after_miou': float(sum(h['after_miou'] for h in history) / max(len(history), 1)),
        'avg_delta_miou': float(sum(h['delta_miou'] for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(iter_eval_every),
        'iter_eval_samples': int(iter_eval_samples),
        'use_amp': int(use_amp),
        'train_resize_hw': [int(train_h), int(train_w)],
        'eval_resize_hw': [int(eval_h), int(eval_w)],
        'clear_guard_samples': int(clear_guard_samples),
        'cotta_steps': int(cotta_steps),
        'cotta_ema_alpha': float(ema_alpha),
        'cotta_conf_th': float(conf_th),
        'cotta_n_aug': int(n_aug),
        'cotta_restore_prob': float(restore_prob),
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
