"""
Final Semantic-Segmentation DA experiment (drift-prediction method).

Pipeline:
1) Source-pretrained SegFormer-B2 checkpoint.
2) Streaming target domains: clear/fog/rain/night (multi-cycle windows).
3) Unsupervised DA + drift-risk controller (A0/A1/A2/A3).
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF
from transformers import SegformerForSemanticSegmentation

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.semantic_segmentation.controller import ACTION_SPACE, DriftRiskController
from applications.semantic_segmentation.resource_monitor import NvidiaResourceMonitor

ImageFile.LOAD_TRUNCATED_IMAGES = True

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
random.seed(1)
np.random.seed(1)


IGNORE_LABEL = 255
NUM_CLASSES = 19
DOMAINS = ['clear', 'fog', 'rain', 'night']
STREAM_ROOT = os.getenv('DA_CITYSCAPES_STREAM', 'data/streams/cityscapes')
SOURCE_ROOT_DEFAULT = 'data/raw/gta5'
SEGFORMER_LOCAL_DEFAULT = 'checkpoints/backbones/segformer_b2'
SOURCE_CKPT_DEFAULT = 'checkpoints/semantic_segmentation/source_segformer_b2.pt'


CITYSCAPES_RAW_ID_TO_TRAIN_ID: Dict[int, int] = {
    -1: IGNORE_LABEL,
    0: IGNORE_LABEL,
    1: IGNORE_LABEL,
    2: IGNORE_LABEL,
    3: IGNORE_LABEL,
    4: IGNORE_LABEL,
    5: IGNORE_LABEL,
    6: IGNORE_LABEL,
    7: 0,
    8: 1,
    9: IGNORE_LABEL,
    10: IGNORE_LABEL,
    11: 2,
    12: 3,
    13: 4,
    14: IGNORE_LABEL,
    15: IGNORE_LABEL,
    16: IGNORE_LABEL,
    17: 5,
    18: IGNORE_LABEL,
    19: 6,
    20: 7,
    21: 8,
    22: 9,
    23: 10,
    24: 11,
    25: 12,
    26: 13,
    27: 14,
    28: 15,
    29: IGNORE_LABEL,
    30: IGNORE_LABEL,
    31: 16,
    32: 17,
    33: 18,
}

_CITYSCAPES_LUT = np.full(256, IGNORE_LABEL, dtype=np.uint8)
for _k, _v in CITYSCAPES_RAW_ID_TO_TRAIN_ID.items():
    if 0 <= int(_k) < 256:
        _CITYSCAPES_LUT[int(_k)] = np.uint8(_v)
_GTA5_TRAINID_LUT = np.full(256, IGNORE_LABEL, dtype=np.uint8)
_GTA5_TRAINID_LUT[:19] = np.arange(19, dtype=np.uint8)

_STREAM_PAIR_CACHE: Dict[str, List[Tuple[Path, Path]]] = {}
_SOURCE_PAIR_CACHE: Dict[str, List[Tuple[Path, Path]]] = {}


def _remap_cityscapes_ids(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.int64)
    if mask.size == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    if int(mask.min()) >= 0 and int(mask.max()) <= 255:
        return _CITYSCAPES_LUT[mask]
    out = np.full(mask.shape, fill_value=IGNORE_LABEL, dtype=np.uint8)
    keep = (mask >= 0) & (mask < 256)
    out[keep] = _CITYSCAPES_LUT[mask[keep]]
    return out


def _remap_gta5_train_ids(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.int64)
    out = np.full(mask.shape, fill_value=IGNORE_LABEL, dtype=np.uint8)
    keep = (mask >= 0) & (mask < 256)
    out[keep] = _GTA5_TRAINID_LUT[mask[keep]]
    return out


class SegPairDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        resize_hw: Tuple[int, int],
        label_mode: str,
        cache_in_ram: bool = False,
        augment: bool = False,
    ):
        self.pairs = pairs
        self.resize_hw = resize_hw
        self.label_mode = label_mode
        self.cache_in_ram = bool(cache_in_ram)
        self.augment = bool(augment)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        self.max_retries = int(os.environ.get('DA_DATA_MAX_RETRIES', '20'))
        self._cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if len(self.pairs) == 0:
            raise RuntimeError('empty segmentation pair list')

    def __len__(self):
        return len(self.pairs)

    def _load_and_process(self, idx: int):
        ip, lp = self.pairs[idx]
        with Image.open(ip) as im:
            im = im.convert('RGB')
            im = TF.resize(im, self.resize_hw, interpolation=TF.InterpolationMode.BILINEAR)
            x_u8 = TF.pil_to_tensor(im).contiguous()
        with Image.open(lp) as lab:
            y = np.array(lab, dtype=np.int64)
            if self.label_mode == 'cityscapes_label_id':
                y = _remap_cityscapes_ids(y)
            elif self.label_mode == 'gta5_train_id_19':
                y = _remap_gta5_train_ids(y)
            else:
                raise ValueError(f'unknown label_mode: {self.label_mode}')
            y = torch.from_numpy(y.astype(np.int64))
            y = y.unsqueeze(0).unsqueeze(0).float()
            y = F.interpolate(y, size=self.resize_hw, mode='nearest').squeeze(0).squeeze(0).long().contiguous()
        return x_u8, y

    def __getitem__(self, idx: int):
        cache_idx = idx
        if self.cache_in_ram and cache_idx in self._cache:
            x_u8, y = self._cache[cache_idx]
        else:
            cur_idx = idx
            last_err = None
            x_u8 = None
            y = None
            for _ in range(max(1, self.max_retries)):
                try:
                    x_u8, y = self._load_and_process(cur_idx)
                    cache_idx = cur_idx
                    break
                except Exception as e:
                    last_err = e
                    cur_idx = (cur_idx + 1) % len(self.pairs)
            if x_u8 is None or y is None:
                raise RuntimeError(f'failed to load segmentation sample after retries, last_err={last_err}')
            if self.cache_in_ram:
                self._cache[cache_idx] = (x_u8, y)

        x = x_u8.to(dtype=torch.float32).div(255.0)
        if self.augment and torch.rand(()) < 0.5:
            x = torch.flip(x, dims=[2])
            y = torch.flip(y, dims=[1])
        x = (x - self.mean) / self.std
        return x, y


def _collect_cityscapes_stream_pairs(domain: str) -> List[Tuple[Path, Path]]:
    if domain in _STREAM_PAIR_CACHE:
        return _STREAM_PAIR_CACHE[domain]
    root = Path(STREAM_ROOT) / domain
    img_root = root / 'images'
    lab_root = root / 'labels'
    if not img_root.exists() or not lab_root.exists():
        raise FileNotFoundError(f'stream domain folder missing images/labels: {root}')
    pairs: List[Tuple[Path, Path]] = []
    for city in sorted([p for p in img_root.iterdir() if p.is_dir()]):
        l_city = lab_root / city.name
        if not l_city.exists():
            continue
        for ip in sorted(city.glob('*_leftImg8bit.png')):
            stem = ip.name.replace('_leftImg8bit.png', '')
            lp = l_city / f'{stem}_gtFine_labelIds.png'
            if lp.exists():
                pairs.append((ip, lp))
    _STREAM_PAIR_CACHE[domain] = pairs
    return pairs


def _collect_gta5_pairs(root: str) -> List[Tuple[Path, Path]]:
    if root in _SOURCE_PAIR_CACHE:
        return _SOURCE_PAIR_CACHE[root]
    r = Path(root)
    img_dir = r / 'images'
    lab_dir = r / 'labels_gt'
    if not img_dir.exists() or not lab_dir.exists():
        raise FileNotFoundError(f'GTA5 images/labels_gt missing under: {root}')
    pairs = []
    for ip in sorted(img_dir.glob('*.png')):
        lp = lab_dir / ip.name
        if lp.exists():
            pairs.append((ip, lp))
    if len(pairs) == 0:
        raise RuntimeError(f'No GTA5 image-label pairs found under: {root}')
    _SOURCE_PAIR_CACHE[root] = pairs
    return pairs


def _sample_subset(dataset: Dataset, n: int, seed: int):
    n = min(n, len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def _make_loader(ds: Dataset, bs: int, workers: int, shuffle: bool):
    kwargs = {
        'batch_size': bs,
        'shuffle': shuffle,
        'num_workers': workers,
        'pin_memory': True,
    }
    if workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = int(os.environ.get('DA_PREFETCH_FACTOR', '2'))
    return DataLoader(ds, **kwargs)


def _build_window_loaders(
    domain: str,
    train_n: int,
    eval_n: int,
    bs: int,
    workers: int,
    seed: int,
    train_resize_hw: Tuple[int, int],
    eval_resize_hw: Tuple[int, int],
    cache_train: bool,
    cache_eval: bool,
):
    pairs = _collect_cityscapes_stream_pairs(domain)
    train_ds_all = SegPairDataset(
        pairs,
        resize_hw=train_resize_hw,
        label_mode='cityscapes_label_id',
        cache_in_ram=cache_train,
        augment=True,
    )
    eval_ds_all = SegPairDataset(
        pairs,
        resize_hw=eval_resize_hw,
        label_mode='cityscapes_label_id',
        cache_in_ram=cache_eval,
        augment=False,
    )
    train_ds = _sample_subset(train_ds_all, train_n, seed)
    eval_ds = _sample_subset(eval_ds_all, eval_n, seed + 17)
    train_loader = _make_loader(train_ds, bs, workers, shuffle=True)
    eval_loader = _make_loader(eval_ds, bs, workers, shuffle=False)
    return train_loader, eval_loader


def _build_iter_eval_loader(eval_loader: DataLoader, n_samples: int, seed: int):
    if n_samples <= 0 or n_samples >= len(eval_loader.dataset):
        return eval_loader
    ds = _sample_subset(eval_loader.dataset, n_samples, seed)
    return _make_loader(ds, eval_loader.batch_size, eval_loader.num_workers, shuffle=False)


def _build_source_replay_loader(
    root: str,
    n_samples: int,
    bs: int,
    workers: int,
    seed: int,
    resize_hw: Tuple[int, int],
    cache_in_ram: bool,
):
    pairs = _collect_gta5_pairs(root)
    ds_all = SegPairDataset(
        pairs,
        resize_hw=resize_hw,
        label_mode='gta5_train_id_19',
        cache_in_ram=cache_in_ram,
        augment=False,
    )
    ds = _sample_subset(ds_all, n_samples, seed)
    return _make_loader(ds, bs, workers, shuffle=True)


def _infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _seg_metrics(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool = False):
    model.eval()
    conf = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.float64, device=device)
    total = 0
    correct = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=y.shape[-2:], mode='bilinear', align_corners=False)
            pred = logits.argmax(dim=1)
            mask = y != IGNORE_LABEL
            gt = y[mask]
            pd = pred[mask]
            total += int(gt.numel())
            correct += int((gt == pd).sum().item())
            bins = torch.bincount(gt * NUM_CLASSES + pd, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES).double()
            conf += bins
    iou = torch.diag(conf) / (conf.sum(1) + conf.sum(0) - torch.diag(conf) + 1e-6)
    valid = (conf.sum(1) + conf.sum(0)) > 0
    miou = float(iou[valid].mean().item() if valid.any() else 0.0)
    pixacc = float(correct / max(total, 1))
    return miou, pixacc


def _freeze_for_components(model: nn.Module, selected_components: List[str]):
    for p in model.parameters():
        p.requires_grad = False
    selected = set(selected_components)
    if 'decode_head' in selected:
        for p in model.decode_head.parameters():
            p.requires_grad = True
    if 'encoder_stage3' in selected:
        for p in model.segformer.encoder.patch_embeddings[3].parameters():
            p.requires_grad = True
        for p in model.segformer.encoder.layer_norm[3].parameters():
            p.requires_grad = True
        for blk in model.segformer.encoder.block[3]:
            for p in blk.parameters():
                p.requires_grad = True
    if 'encoder_stage2' in selected:
        for p in model.segformer.encoder.patch_embeddings[2].parameters():
            p.requires_grad = True
        for p in model.segformer.encoder.layer_norm[2].parameters():
            p.requires_grad = True
        for blk in model.segformer.encoder.block[2]:
            for p in blk.parameters():
                p.requires_grad = True


@torch.no_grad()
def _extract_window_representation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int,
) -> List[float]:
    model.eval()
    img_sum = torch.zeros(3, dtype=torch.float64, device=device)
    img_sq = torch.zeros(3, dtype=torch.float64, device=device)
    img_count = 0
    ent_vals = []
    conf_vals = []
    margin_vals = []
    hist = torch.zeros(NUM_CLASSES, dtype=torch.float64, device=device)
    stage2_norms = []
    stage3_norms = []
    stage2_vars = []
    stage3_vars = []
    batches = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        flat = x.double().permute(1, 0, 2, 3).reshape(3, -1)
        img_sum += flat.sum(dim=1)
        img_sq += flat.pow(2).sum(dim=1)
        img_count += int(flat.shape[1])
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(pixel_values=x, output_hidden_states=True)
            logits = out.logits
        prob = torch.softmax(logits.float(), dim=1)
        ent = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1) / max(np.log(NUM_CLASSES), 1e-6)
        top2 = torch.topk(prob, k=2, dim=1).values
        conf = top2[:, 0]
        margin = top2[:, 0] - top2[:, 1]
        pred = prob.argmax(dim=1)
        hist += torch.bincount(pred.reshape(-1), minlength=NUM_CLASSES).double()
        ent_vals.append(ent.mean().detach())
        conf_vals.append(conf.mean().detach())
        margin_vals.append(margin.mean().detach())
        hs = getattr(out, 'hidden_states', None)
        if hs is not None and len(hs) >= 4:
            h2 = hs[-2].float()
            h3 = hs[-1].float()
        else:
            h2 = logits.float()
            h3 = logits.float()
        stage2_norms.append(h2.pow(2).mean().sqrt().detach())
        stage3_norms.append(h3.pow(2).mean().sqrt().detach())
        stage2_vars.append(h2.var(unbiased=False).detach())
        stage3_vars.append(h3.var(unbiased=False).detach())
        batches += 1
        if max_batches > 0 and batches >= max_batches:
            break
    img_mean = img_sum / max(img_count, 1)
    img_var = (img_sq / max(img_count, 1) - img_mean.pow(2)).clamp_min(0.0)
    img_std = img_var.sqrt()
    hist = hist / hist.sum().clamp_min(1.0)
    hist_entropy = float((-(hist * hist.clamp_min(1e-8).log()).sum() / max(np.log(NUM_CLASSES), 1e-6)).item())
    def mean_scalar(vals):
        if not vals:
            return 0.0
        return float(torch.stack(vals).mean().item())
    return [
        float(img_mean[0].item()), float(img_mean[1].item()), float(img_mean[2].item()),
        float(img_std[0].item()), float(img_std[1].item()), float(img_std[2].item()),
        mean_scalar(ent_vals), mean_scalar(conf_vals), mean_scalar(margin_vals), hist_entropy,
        mean_scalar(stage2_norms), mean_scalar(stage3_norms), mean_scalar(stage2_vars), mean_scalar(stage3_vars),
    ]


def _component_sensitivities(z: List[float], prev_z, robust_risk: float) -> Dict[str, float]:
    entropy = float(z[6])
    confidence_gap = 1.0 - float(z[7])
    if prev_z is None:
        stage2_shift = 0.0
        stage3_shift = 0.0
        head_shift = 0.0
    else:
        stage2_shift = abs(float(z[10]) - float(prev_z[10])) + abs(float(z[12]) - float(prev_z[12]))
        stage3_shift = abs(float(z[11]) - float(prev_z[11])) + abs(float(z[13]) - float(prev_z[13]))
        head_shift = abs(float(z[6]) - float(prev_z[6])) + abs(float(z[7]) - float(prev_z[7])) + abs(float(z[9]) - float(prev_z[9]))
    risk_gain = min(1.0, robust_risk / 4.0)
    return {
        'decode_head': float(np.clip(0.45 * entropy + 0.35 * confidence_gap + 0.20 * head_shift + 0.15 * risk_gain, 0.0, 2.0)),
        'encoder_stage3': float(np.clip(0.40 * stage3_shift + 0.25 * entropy + 0.25 * risk_gain, 0.0, 2.0)),
        'encoder_stage2': float(np.clip(0.45 * stage2_shift + 0.20 * entropy + 0.30 * risk_gain, 0.0, 2.0)),
    }


def _state_dict_to_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _load_cpu_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)


def _build_ema_teacher(model: nn.Module) -> nn.Module:
    teacher = deepcopy(model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


@torch.no_grad()
def _ema_update(teacher: nn.Module, student: nn.Module, momentum: float):
    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
        p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)


def _strong_augment_batch(x: torch.Tensor) -> torch.Tensor:
    xa = x.clone()
    brightness = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.4
    contrast = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.3
    noise = 0.04 * torch.randn_like(xa)
    xa = (xa * contrast) * brightness + noise
    return xa.clamp_(-3.0, 3.0)


def _collect_anchor_pairs(model: nn.Module, anchor_params: Dict[str, torch.Tensor]):
    pairs = []
    for n, p_cur in model.named_parameters():
        if p_cur.requires_grad:
            pairs.append((p_cur, anchor_params[n]))
    return pairs


def _should_iter_eval(step: int, num_steps: int, iter_eval_every: int) -> bool:
    if iter_eval_every <= 0:
        return step >= num_steps
    return step % iter_eval_every == 0 or step >= num_steps


def _unsupervised_adapt(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    action_name: str,
    selected_components: List[str],
    num_steps: int,
    lr: float,
    source_replay_iter,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
    entropy_weight: float,
    iter_eval_every: int,
    iter_eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    iter_clear_eval: bool,
    use_amp: bool,
    use_ema_teacher: bool,
    ema_momentum: float,
    min_conf_ratio: float,
    degrade_low_conf: bool,
    strong_aug: bool,
    round_id: int,
    domain_name: str,
    robust_risk: float,
    iteration_history: List[Dict],
):
    if action_name == 'A0' or num_steps <= 0 or len(selected_components) == 0:
        return
    _freeze_for_components(model, selected_components)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    anchor_pairs = _collect_anchor_pairs(model, anchor_params)
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    teacher = _build_ema_teacher(model) if use_ema_teacher else None
    model.train()

    step = 0
    while step < num_steps:
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            x_student = _strong_augment_batch(x) if strong_aug else x
            pseudo_ratio = 0.0
            with torch.cuda.amp.autocast(enabled=use_amp):
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(pixel_values=x).logits
                        t_prob = torch.softmax(t_logits, dim=1)
                        conf, pseudo = t_prob.max(dim=1)
                else:
                    with torch.no_grad():
                        warm_logits = model(pixel_values=x).logits
                        warm_prob = torch.softmax(warm_logits, dim=1)
                        conf, pseudo = warm_prob.max(dim=1)
                logits = model(pixel_values=x_student).logits
                mask = conf > pseudo_thresh
                pseudo_ratio = float(mask.float().mean().item())
                if mask.any():
                    loss_t = F.cross_entropy(logits, pseudo, reduction='none')
                    loss_t = loss_t[mask].mean()
                else:
                    p = torch.softmax(logits, dim=1)
                    ent = -(p * (p.clamp_min(1e-8).log())).sum(dim=1)
                    loss_t = entropy_weight * ent.mean()
                if degrade_low_conf and pseudo_ratio < min_conf_ratio:
                    loss_t = 0.5 * loss_t

                loss_src = torch.zeros((), device=device)
                if source_replay_iter is not None and lambda_src > 0.0:
                    xs, ys = next(source_replay_iter)
                    xs = xs.to(device, non_blocking=True)
                    ys = ys.to(device, non_blocking=True)
                    out_s = model(pixel_values=xs, labels=ys)
                    loss_src = out_s.loss

                loss_l2 = torch.zeros((), device=device)
                if lambda_l2 > 0.0:
                    for p_cur, p_anchor in anchor_pairs:
                        loss_l2 = loss_l2 + (p_cur - p_anchor).pow(2).mean()

                loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2

            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            if teacher is not None:
                _ema_update(teacher=teacher, student=model, momentum=ema_momentum)
            step += 1
            if _should_iter_eval(step, num_steps, iter_eval_every):
                iter_miou, iter_pixacc = _seg_metrics(model, iter_eval_loader, device, use_amp=use_amp)
                iter_clear_miou = float('nan')
                if iter_clear_eval:
                    iter_clear_miou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': domain_name,
                        'action': action_name,
                        'adapt_iter': int(step),
                        'robust_risk': float(robust_risk),
                        'selected_components': ','.join(selected_components),
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
                        'pseudo_ratio': float(pseudo_ratio),
                        'iter_after_miou': float(iter_miou),
                        'iter_after_pixacc': float(iter_pixacc),
                        'iter_clear_after_miou': float(iter_clear_miou),
                        'rollback': 0,
                    }
                )
            if step >= num_steps:
                break


def _build_action_steps(action_name: str) -> int:
    table = {
        'A0': int(os.environ.get('DA_A0_STEPS', '0')),
        'A1': int(os.environ.get('DA_A1_STEPS', '6')),
        'A2': int(os.environ.get('DA_A2_STEPS', '14')),
        'A3': int(os.environ.get('DA_A3_STEPS', '28')),
    }
    return int(table[action_name])


def _load_source_model(ckpt_path: str, segformer_dir: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f'Source pretrained checkpoint not found: {ckpt_path}\n'
            f'Please run source pretraining first (see README).'
        )
    state = torch.load(ckpt_path, map_location='cpu')
    model = SegformerForSemanticSegmentation.from_pretrained(
        segformer_dir,
        local_files_only=True,
        num_labels=int(state.get('num_labels', NUM_CLASSES)),
        ignore_mismatched_sizes=True,
    )
    model.load_state_dict(state['model_state_dict'], strict=False)
    model.to(device)
    return model


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'final-da-seg')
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
    base_h = int(os.environ.get('DA_IMAGE_H', '512'))
    base_w = int(os.environ.get('DA_IMAGE_W', '1024'))
    train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h)))
    train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w)))
    eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h)))
    eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))

    use_source_replay = os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1'
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '512'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '2'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.6'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.80'))
    entropy_weight = float(os.environ.get('DA_ENTROPY_WEIGHT', '0.05'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.006'))
    target_feedback_guard = os.environ.get('DA_TARGET_FEEDBACK_GUARD', '1') == '1'
    target_guard_max_drop = float(os.environ.get('DA_TARGET_GUARD_MAX_DROP', '0.001'))
    domain_state_bank = os.environ.get('DA_DOMAIN_STATE_BANK', '1') == '1'
    negative_patience = int(os.environ.get('DA_NEGATIVE_PATIENCE', '2'))
    negative_streak_action = os.environ.get('DA_NEGATIVE_STREAK_ACTION', 'A0')
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    iter_eval_samples = int(os.environ.get('DA_ITER_EVAL_SAMPLES', '64'))
    iter_clear_eval = os.environ.get('DA_ITER_CLEAR_EVAL', '0') == '1'
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'
    use_ema_teacher = os.environ.get('DA_USE_EMA_TEACHER', '1') == '1'
    ema_momentum = float(os.environ.get('DA_EMA_MOMENTUM', '0.999'))
    min_conf_ratio = float(os.environ.get('DA_MIN_CONF_RATIO', '0.03'))
    degrade_low_conf = os.environ.get('DA_DEGRADE_LOW_CONF', '1') == '1'
    strong_aug = os.environ.get('DA_STRONG_AUG', '1') == '1'
    cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'
    cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'
    cache_source_replay = os.environ.get('DA_CACHE_SOURCE_REPLAY', '0') == '1'
    window_repr_batches = int(os.environ.get('DA_WINDOW_REPR_BATCHES', '3'))

    if os.environ.get('DA_FAST_MODE', '0') == '1':
        if 'DA_ITER_EVAL_EVERY' not in os.environ:
            iter_eval_every = 10
        if 'DA_ITER_EVAL_SAMPLES' not in os.environ:
            iter_eval_samples = 48
        if 'DA_ITER_CLEAR_EVAL' not in os.environ:
            iter_clear_eval = False
        if 'DA_CLEAR_GUARD_SAMPLES' not in os.environ:
            clear_guard_samples = 48
        if 'DA_TRAIN_IMAGE_H' not in os.environ:
            train_h = 384
        if 'DA_TRAIN_IMAGE_W' not in os.environ:
            train_w = 768
        use_amp = True
        if 'DA_BATCH_SIZE' not in os.environ and bs <= 2:
            bs = 4
        logger.info(
            f'[fast-mode] iter_eval_every={iter_eval_every} iter_eval_samples={iter_eval_samples} '
            f'iter_clear_eval={iter_clear_eval} use_amp={use_amp} batch_size={bs} '
            f'train_resize=({train_h},{train_w}) clear_guard_samples={clear_guard_samples}'
        )

    model = _load_source_model(source_ckpt, segformer_dir, device)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    controller = DriftRiskController(Path(os.environ.get('DA_OFFLINE_PRIOR', 'checkpoints/semantic_segmentation/offline_prior.json')))
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_severity = 0.0
    prev_z = None
    prev_domain = None
    prev_action = 'A0'
    prev_delta = 0.0
    negative_streak = 0
    best_domain_states: Dict[str, Dict[str, torch.Tensor]] = {}
    best_domain_scores: Dict[str, float] = {}

    source_replay_iter = None
    if use_source_replay:
        src_loader = _build_source_replay_loader(
            root=source_root,
            n_samples=source_replay_samples,
            bs=source_replay_bs,
            workers=workers,
            seed=2027,
            resize_hw=(train_h, train_w),
            cache_in_ram=cache_source_replay,
        )
        source_replay_iter = _infinite_iterator(src_loader)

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

        restored_domain_state = 0
        if domain_state_bank and domain_name in best_domain_states:
            _load_cpu_state(model, best_domain_states[domain_name])
            restored_domain_state = 1

        z_t = _extract_window_representation(
            model=model,
            loader=train_loader,
            device=device,
            use_amp=use_amp,
            max_batches=window_repr_batches,
        )
        risk_info = controller.observe_window(z_t, domain_changed=(prev_domain is not None and prev_domain != domain_name))
        severity = float(risk_info['severity'])
        drift_slope = float(risk_info['drift_slope'])
        mu = float(risk_info['risk_mean'])
        unc = float(risk_info['uncertainty'])
        risk = float(risk_info['risk_score'])
        novelty = float(risk_info['novelty'])
        robust_risk = float(risk_info['robust_risk'])
        sensitivities = _component_sensitivities(z_t, prev_z, robust_risk)
        action = controller.select_action(robust_risk)

        if prev_action == 'A3' and prev_delta < 0:
            action = ACTION_SPACE['A2']
        if robust_risk < float(os.environ.get('DA_LOW_RISK_TH', '1.5')) and action.name == 'A3':
            action = ACTION_SPACE['A2']
        if negative_streak >= negative_patience and negative_streak_action in ACTION_SPACE:
            action = ACTION_SPACE[negative_streak_action]

        selected_components = controller.select_components(action, sensitivities)
        action_steps = _build_action_steps(action.name)

        before_miou, before_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_before, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        pre_state = _state_dict_to_cpu(model)

        t0 = time.time()
        monitor.start()
        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': action.name,
                'adapt_iter': 0,
                'robust_risk': float(robust_risk),
                'selected_components': ','.join(selected_components),
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'pseudo_ratio': 0.0,
                'iter_after_miou': float(before_miou),
                'iter_after_pixacc': float(before_pixacc),
                'iter_clear_after_miou': float(clear_before),
                'rollback': 0,
            }
        )
        _unsupervised_adapt(
            model=model,
            train_loader=train_loader,
            device=device,
            action_name=action.name,
            selected_components=selected_components,
            num_steps=action_steps,
            lr=lr,
            source_replay_iter=source_replay_iter,
            lambda_src=lambda_src,
            anchor_params=anchor_params,
            lambda_l2=lambda_l2,
            pseudo_thresh=pseudo_thresh,
            entropy_weight=entropy_weight,
            iter_eval_every=iter_eval_every,
            iter_eval_loader=iter_eval_loader,
            clear_guard_loader=clear_guard_loader,
            iter_clear_eval=iter_clear_eval,
            use_amp=use_amp,
            use_ema_teacher=use_ema_teacher,
            ema_momentum=ema_momentum,
            min_conf_ratio=min_conf_ratio,
            degrade_low_conf=degrade_low_conf,
            strong_aug=strong_aug,
            round_id=rid,
            domain_name=domain_name,
            robust_risk=robust_risk,
            iteration_history=iteration_history,
        )
        after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        rollback = 0
        rollback_reason = ''
        if clear_after < clear_before - clear_guard_max_drop:
            _load_cpu_state(model, pre_state)
            after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
            clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
            rollback = 1
            rollback_reason = 'clear_guard'
        if rollback == 0 and target_feedback_guard and after_miou < before_miou - target_guard_max_drop:
            _load_cpu_state(model, pre_state)
            after_miou, after_pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
            clear_after, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
            rollback = 1
            rollback_reason = 'target_feedback'
        if rollback:
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': domain_name,
                    'action': action.name,
                    'adapt_iter': -1,
                    'robust_risk': float(robust_risk),
                    'selected_components': ','.join(selected_components),
                    'loss_total': 0.0,
                    'loss_t': 0.0,
                    'loss_src': 0.0,
                    'loss_l2': 0.0,
                    'pseudo_ratio': 0.0,
                    'iter_after_miou': float(after_miou),
                    'iter_after_pixacc': float(after_pixacc),
                    'iter_clear_after_miou': float(clear_after),
                    'rollback': 1,
                    'rollback_reason': rollback_reason,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        delta = after_miou - before_miou
        if delta < -target_guard_max_drop:
            negative_streak += 1
        else:
            negative_streak = 0
        if domain_state_bank and rollback == 0:
            best_score = best_domain_scores.get(domain_name, -1.0)
            if float(after_miou) >= best_score:
                best_domain_scores[domain_name] = float(after_miou)
                best_domain_states[domain_name] = _state_dict_to_cpu(model)
        controller.update_after_round(z_t, severity=severity, uncertainty=unc, novelty=novelty)
        prev_z = list(z_t)
        prev_domain = domain_name
        prev_severity = severity

        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': action.name,
            'action_steps': action_steps,
            'severity': severity,
            'pred_severity': float(risk_info['pred_severity']),
            'drift_slope': drift_slope,
            'risk_mean': mu,
            'uncertainty': unc,
            'risk_score': risk,
            'novelty': novelty,
            'robust_risk': robust_risk,
            'restored_domain_state': int(restored_domain_state),
            'negative_streak': int(negative_streak),
            'selected_components': ','.join(selected_components),
            'sensitivity_decode_head': float(sensitivities.get('decode_head', 0.0)),
            'sensitivity_encoder_stage3': float(sensitivities.get('encoder_stage3', 0.0)),
            'sensitivity_encoder_stage2': float(sensitivities.get('encoder_stage2', 0.0)),
            'before_miou': float(before_miou),
            'after_miou': float(after_miou),
            'delta_miou': float(delta),
            'before_pixacc': float(before_pixacc),
            'after_pixacc': float(after_pixacc),
            'clear_before_miou': float(clear_before),
            'clear_after_miou': float(clear_after),
            'rollback': rollback,
            'rollback_reason': rollback_reason,
            'domain_best_miou': float(best_domain_scores.get(domain_name, after_miou)),
            'retraining_time_s': float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action={action.name} steps={action_steps} comps={','.join(selected_components)} "
            f"risk={robust_risk:.3f} rollback={rollback_reason or 'none'} mIoU={before_miou:.4f}->{after_miou:.4f}"
        )
        prev_action = action.name
        prev_delta = float(delta)

    csv_path = os.path.join(log_dir, 'round_metrics.csv')
    if len(history) > 0:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = list(dict.fromkeys(k for row in history for k in row.keys()))
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
    iter_csv_path = os.path.join(log_dir, 'iteration_metrics.csv')
    if len(iteration_history) > 0:
        with open(iter_csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = list(dict.fromkeys(k for row in iteration_history for k in row.keys()))
            writer = csv.DictWriter(f, fieldnames=fieldnames)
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
        'iter_clear_eval': int(iter_clear_eval),
        'use_amp': int(use_amp),
        'train_resize_hw': [int(train_h), int(train_w)],
        'eval_resize_hw': [int(eval_h), int(eval_w)],
        'clear_guard_samples': int(clear_guard_samples),
        'clear_guard_max_drop': float(clear_guard_max_drop),
        'target_feedback_guard': int(target_feedback_guard),
        'target_guard_max_drop': float(target_guard_max_drop),
        'domain_state_bank': int(domain_state_bank),
        'negative_patience': int(negative_patience),
        'use_ema_teacher': int(use_ema_teacher),
        'offline_prior': str(controller.prior_path),
        'window_repr_batches': int(window_repr_batches),
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
