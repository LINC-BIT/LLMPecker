"""
AdaShadow-aligned online baseline for semantic segmentation.

The implementation mirrors image_classification_da/run_adashadow_da.py, adapted
for SegFormer encoder stages and Cityscapes mIoU evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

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

BlockId = Tuple[int, int]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        param_kwargs = {
            'device': self.base.weight.device,
            'dtype': self.base.weight.dtype,
        }
        self.lora_A = nn.Parameter(torch.zeros(self.rank, self.in_features, **param_kwargs))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, **param_kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta


def _replace_linear_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            _replace_linear_with_lora(child, rank=rank, alpha=alpha, dropout=dropout)


def _parse_stage_ids(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(',') if x.strip()]


def _format_block_id(block_id: BlockId) -> str:
    return f's{int(block_id[0])}b{int(block_id[1])}'


def _format_block_ids(block_ids: Sequence[BlockId]) -> str:
    return ','.join(_format_block_id(x) for x in block_ids)


def _inject_lora(
    model: nn.Module,
    stage_ids: Sequence[int],
    rank: int,
    alpha: float,
    dropout: float,
) -> List[BlockId]:
    for p in model.parameters():
        p.requires_grad = False
    candidate_blocks: List[BlockId] = []
    for sid in stage_ids:
        stage = model.segformer.encoder.block[int(sid)]
        for bid, blk in enumerate(stage):
            _replace_linear_with_lora(blk, rank=rank, alpha=alpha, dropout=dropout)
            candidate_blocks.append((int(sid), int(bid)))
    return candidate_blocks


def _collect_scoring_batch(loader, max_samples: int) -> torch.Tensor:
    xs = []
    total = 0
    for x, _y in loader:
        xs.append(x)
        total += int(x.size(0))
        if total >= max_samples:
            break
    if not xs:
        return torch.empty((0, 3, 1, 1))
    return torch.cat(xs, dim=0)[:max_samples]


@torch.no_grad()
def _score_candidate_blocks(
    model: nn.Module,
    x: torch.Tensor,
    candidate_blocks: Sequence[BlockId],
    device: torch.device,
    use_amp: bool,
):
    if x.numel() == 0:
        return {bid: 0.0 for bid in candidate_blocks}, 0.0
    model.eval()
    activations: Dict[BlockId, Tuple[torch.Tensor, torch.Tensor]] = {}
    handles = []

    def make_hook(block_id: BlockId):
        def hook(_module, inputs, output):
            h_in = inputs[0].detach()
            h_out = output[0].detach() if isinstance(output, tuple) else output.detach()
            activations[block_id] = (h_in, h_out)
        return hook

    for block_id in candidate_blocks:
        sid, bid = block_id
        blk = model.segformer.encoder.block[int(sid)][int(bid)]
        handles.append(blk.register_forward_hook(make_hook(block_id)))
    try:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(pixel_values=x).logits
        probs = torch.softmax(logits.float(), dim=1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1)
        entropy = entropy / max(math.log(max(probs.size(1), 2)), 1e-6)
        entropy_scalar = float(entropy.mean().item())
        scores = {}
        for block_id in candidate_blocks:
            if block_id not in activations:
                scores[block_id] = 0.0
                continue
            h_in, h_out = activations[block_id]
            delta = torch.norm((h_out.float() - h_in.float()), dim=-1).mean(dim=1)
            scores[block_id] = float((delta * entropy_scalar).mean().item())
        return scores, entropy_scalar
    finally:
        for h in handles:
            h.remove()


def _select_blocks(scores: Dict[BlockId, float], sigma: float, explicit_topk: int) -> List[BlockId]:
    if not scores:
        return []
    if explicit_topk > 0:
        topk = min(explicit_topk, len(scores))
    else:
        topk = max(1, int(round(len(scores) * sigma)))
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    return [bid for bid, _score in ordered[:topk]]


def _set_sparse_trainable(model: nn.Module, selected_blocks: Sequence[BlockId], train_decode_head: bool):
    for p in model.parameters():
        p.requires_grad = False
    for sid, bid in selected_blocks:
        block = model.segformer.encoder.block[int(sid)][int(bid)]
        for module in block.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad = True
                module.lora_B.requires_grad = True
    if train_decode_head:
        for p in model.decode_head.parameters():
            p.requires_grad = True


def _selected_param_names(model: nn.Module) -> List[str]:
    return [name for name, p in model.named_parameters() if p.requires_grad]


def _count_selected_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _integrate_sparse_update(model: nn.Module, pre_state: Dict[str, torch.Tensor], selected_names: Sequence[str], alpha: float):
    alpha = float(alpha)
    if alpha >= 1.0:
        return
    selected = set(selected_names)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in selected:
                continue
            prev = pre_state[name].to(device=p.device, dtype=p.dtype)
            p.data.copy_(prev + alpha * (p.data - prev))


def _sparse_entropy_adapt(
    model: nn.Module,
    train_loader,
    iter_eval_loader,
    clear_guard_loader,
    device: torch.device,
    num_steps: int,
    lr: float,
    adapt_bs: int,
    iter_eval_every: int,
    use_amp: bool,
    round_id: int,
    domain_name: str,
    selected_blocks: Sequence[BlockId],
    block_scores: Dict[BlockId, float],
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    adapt_loader = DataLoader(
        train_loader.dataset,
        batch_size=adapt_bs,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    model.train()
    step = 0
    selected_blocks_str = _format_block_ids(selected_blocks)
    mean_score = float(np.mean(list(block_scores.values()))) if block_scores else 0.0
    while step < num_steps:
        for x, _ in adapt_loader:
            x = x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(pixel_values=x).logits
                probs = torch.softmax(logits, dim=1)
                loss = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()

            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            step += 1
            if iter_eval_every <= 0:
                should_eval = step >= num_steps
            else:
                should_eval = step % iter_eval_every == 0 or step >= num_steps
            if should_eval:
                iter_miou, iter_pixacc = _seg_metrics(model, iter_eval_loader, device, use_amp=use_amp)
                iter_clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': domain_name,
                        'action': 'AdaShadow',
                        'adapt_iter': int(step),
                        'loss_total': float(loss.detach().item()),
                        'loss_entropy': float(loss.detach().item()),
                        'iter_after_miou': float(iter_miou),
                        'iter_after_pixacc': float(iter_pixacc),
                        'iter_clear_after_miou': float(iter_clear_miou),
                        'rollback': 0,
                        'num_selected_blocks': int(len(selected_blocks)),
                        'selected_blocks': selected_blocks_str,
                        'mean_block_score': mean_score,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashadow-seg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    iter_eval_samples = int(os.environ.get('DA_ITER_EVAL_SAMPLES', '64'))
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'

    adashadow_steps = int(os.environ.get('DA_ADASHADOW_STEPS', '14'))
    adashadow_lr = float(os.environ.get('DA_ADASHADOW_LR', '5e-3'))
    adashadow_sigma = float(os.environ.get('DA_ADASHADOW_SIGMA', '0.50'))
    adashadow_alpha = float(os.environ.get('DA_ADASHADOW_ALPHA', '0.1'))
    adashadow_adapt_bs = int(os.environ.get('DA_ADASHADOW_BATCH_SIZE', str(bs)))
    adashadow_score_samples = int(os.environ.get('DA_ADASHADOW_SCORE_SAMPLES', '16'))
    adashadow_topk = int(os.environ.get('DA_ADASHADOW_SELECT_TOPK', '0'))
    lora_rank = int(os.environ.get('DA_ADASHADOW_LORA_RANK', '8'))
    lora_alpha = float(os.environ.get('DA_ADASHADOW_LORA_ALPHA', '16'))
    lora_dropout = float(os.environ.get('DA_ADASHADOW_LORA_DROPOUT', '0.0'))
    lora_stages = _parse_stage_ids(os.environ.get('DA_ADASHADOW_LORA_STAGES', '2,3'))
    train_decode_head = os.environ.get('DA_ADASHADOW_TRAIN_DECODE_HEAD', '1') == '1'

    model = _load_source_model(source_ckpt, segformer_dir, device)
    candidate_blocks = _inject_lora(
        model,
        stage_ids=lora_stages,
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
    )
    model.to(device)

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

        before_miou, before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        score_x = _collect_scoring_batch(train_loader, max_samples=adashadow_score_samples)
        block_scores, window_uncertainty = _score_candidate_blocks(model, score_x, candidate_blocks, device, use_amp=use_amp)
        selected_blocks = _select_blocks(block_scores, sigma=adashadow_sigma, explicit_topk=adashadow_topk)
        _set_sparse_trainable(model, selected_blocks=selected_blocks, train_decode_head=train_decode_head)
        selected_names = _selected_param_names(model)
        selected_param_count = _count_selected_params(model)
        selected_blocks_str = _format_block_ids(selected_blocks)
        mean_score = float(np.mean(list(block_scores.values()))) if block_scores else 0.0

        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': 'AdaShadow',
                'adapt_iter': 0,
                'loss_total': 0.0,
                'loss_entropy': 0.0,
                'iter_after_miou': float(before_miou),
                'iter_after_pixacc': float(before_pixacc),
                'iter_clear_after_miou': float(clear_before),
                'rollback': 0,
                'num_selected_blocks': int(len(selected_blocks)),
                'selected_blocks': selected_blocks_str,
                'mean_block_score': mean_score,
            }
        )

        pre_round_state = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        _sparse_entropy_adapt(
            model=model,
            train_loader=train_loader,
            iter_eval_loader=iter_eval_loader,
            clear_guard_loader=clear_guard_loader,
            device=device,
            num_steps=adashadow_steps,
            lr=adashadow_lr,
            adapt_bs=adashadow_adapt_bs,
            iter_eval_every=iter_eval_every,
            use_amp=use_amp,
            round_id=rid,
            domain_name=domain_name,
            selected_blocks=selected_blocks,
            block_scores=block_scores,
            iteration_history=iteration_history,
        )
        _integrate_sparse_update(
            model=model,
            pre_state=pre_round_state,
            selected_names=selected_names,
            alpha=adashadow_alpha,
        )
        after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_round_state)
            after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
            clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
            rollback = 1
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        if rollback == 1:
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': domain_name,
                    'action': 'AdaShadow',
                    'adapt_iter': int(adashadow_steps),
                    'loss_total': 0.0,
                    'loss_entropy': 0.0,
                    'iter_after_miou': float(after_miou),
                    'iter_after_pixacc': float(after_pixacc),
                    'iter_clear_after_miou': float(clear_after),
                    'rollback': 1,
                    'num_selected_blocks': int(len(selected_blocks)),
                    'selected_blocks': selected_blocks_str,
                    'mean_block_score': mean_score,
                }
            )

        delta_miou = after_miou - before_miou
        ordered_scores = sorted(block_scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'AdaShadow',
            'action_steps': int(adashadow_steps if rollback == 0 else 0),
            'severity': 0.0,
            'risk_mean': 0.0,
            'uncertainty': float(window_uncertainty),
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
            'rollback': int(rollback),
            'candidate_blocks': _format_block_ids(candidate_blocks),
            'selected_blocks': selected_blocks_str,
            'num_selected_blocks': int(len(selected_blocks)),
            'selected_param_count': int(selected_param_count),
            'mean_block_score': mean_score,
            'max_block_score': float(ordered_scores[0][1]) if ordered_scores else 0.0,
            'selection_sigma': float(adashadow_sigma),
            'integration_alpha': float(adashadow_alpha),
            'adapt_batch_size': int(adashadow_adapt_bs),
            'retraining_time_s': float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(
            f'[round={rid}] {domain_name} action=AdaShadow blocks=[{selected_blocks_str}] '
            f'mIoU={before_miou:.4f}->{after_miou:.4f} rollback={rollback}'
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
        'adashadow_steps': int(adashadow_steps),
        'adashadow_lr': float(adashadow_lr),
        'adashadow_sigma': float(adashadow_sigma),
        'adashadow_alpha': float(adashadow_alpha),
        'adashadow_batch_size': int(adashadow_adapt_bs),
        'adashadow_score_samples': int(adashadow_score_samples),
        'candidate_block_count': int(len(candidate_blocks)),
        'lora_rank': int(lora_rank),
        'lora_alpha': float(lora_alpha),
        'lora_stages': [int(x) for x in lora_stages],
        'train_decode_head': int(train_decode_head),
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
