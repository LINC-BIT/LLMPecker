from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification


SOURCE_CKPT_DEFAULT = 'checkpoints/image_classification/source_vit.pt'
SOURCE_ROOT_DEFAULT = 'data/raw/synsigns/train_ImageFolder/'
TARGET_ROOT_DEFAULT = 'data/streams/gtsrb/clear'

TASK_CLASS_GROUPS: Dict[str, List[int]] = {
    'speed-limit': [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'prohibition': [9, 10, 15, 16, 17],
    'warning': [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    'mandatory-other': [12, 13, 14, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42],
}
DEFAULT_TASK_ORDER = ['speed-limit', 'prohibition', 'warning', 'mandatory-other']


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
        param_device = self.base.weight.device
        param_dtype = self.base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.zeros(self.rank, self.in_features, device=param_device, dtype=param_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, self.rank, device=param_device, dtype=param_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta


def replace_linear_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            replace_linear_with_lora(child, rank=rank, alpha=alpha, dropout=dropout)


def inject_lora(model: ViTForImageClassification, last_n_blocks: int, rank: int, alpha: float, dropout: float):
    for p in model.parameters():
        p.requires_grad = False
    blocks = model.vit.encoder.layer
    for blk in blocks[-max(1, last_n_blocks):]:
        replace_linear_with_lora(blk, rank=rank, alpha=alpha, dropout=dropout)


def build_tfms():
    train_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return train_tfm, eval_tfm


def parse_task_order() -> List[str]:
    raw = os.environ.get('CL_TASK_ORDER', ','.join(DEFAULT_TASK_ORDER))
    order = [x.strip() for x in raw.split(',') if x.strip()]
    for task in order:
        if task not in TASK_CLASS_GROUPS:
            raise ValueError(f'Unknown CL task: {task}')
    return order


def build_stream_tasks(num_cycles: int, windows_per_task: int, task_order: Sequence[str]) -> List[str]:
    stream: List[str] = []
    for _ in range(num_cycles):
        for task in task_order:
            for _w in range(windows_per_task):
                stream.append(task)
    return stream


def _sample_indices(candidate_indices: Sequence[int], n: int, seed: int) -> List[int]:
    if len(candidate_indices) == 0:
        return []
    n = min(int(n), len(candidate_indices))
    rng = np.random.RandomState(seed)
    picked = rng.choice(np.asarray(candidate_indices), size=n, replace=False)
    return picked.tolist()


def _filter_indices_by_class(dataset: ImageFolder, class_ids: Iterable[int]) -> List[int]:
    allowed = set(int(x) for x in class_ids)
    return [idx for idx, (_path, label) in enumerate(dataset.samples) if int(label) in allowed]


def build_task_loaders(task_name: str, train_n: int, eval_n: int, bs: int, workers: int, seed: int, root: Optional[str] = None):
    target_root = root or os.environ.get('CL_TARGET_ROOT', TARGET_ROOT_DEFAULT)
    train_tfm, eval_tfm = build_tfms()
    train_ds_full = ImageFolder(target_root, transform=train_tfm)
    eval_ds_full = ImageFolder(target_root, transform=eval_tfm)
    task_indices_train = _filter_indices_by_class(train_ds_full, TASK_CLASS_GROUPS[task_name])
    task_indices_eval = _filter_indices_by_class(eval_ds_full, TASK_CLASS_GROUPS[task_name])
    train_ds = Subset(train_ds_full, _sample_indices(task_indices_train, train_n, seed))
    eval_ds = Subset(eval_ds_full, _sample_indices(task_indices_eval, eval_n, seed + 13))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, eval_loader


def build_source_loader(root: str, n_samples: int, bs: int, workers: int, seed: int, eval_mode: bool = False):
    train_tfm, eval_tfm = build_tfms()
    tfm = eval_tfm if eval_mode else train_tfm
    ds_full = ImageFolder(root, transform=tfm)
    idx = _sample_indices(list(range(len(ds_full))), n_samples, seed)
    ds = Subset(ds_full, idx)
    return DataLoader(ds, batch_size=bs, shuffle=not eval_mode, num_workers=workers, pin_memory=True)


def infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x).logits
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return float(correct / max(total, 1))


def accuracy_and_uncertainty(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    unc_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x).logits
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            unc_sum += (1.0 - conf).sum().item()
    return float(correct / max(total, 1)), float(unc_sum / max(total, 1))


def load_source_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f'Source pretrained checkpoint not found: {ckpt_path}\n'
            'Please run / reuse source pretraining first.'
        )
    state = torch.load(ckpt_path, map_location='cpu')
    num_labels = int(state.get('num_labels', 43))
    if os.environ.get('CL_LOAD_BACKBONE', '0') == '1':
        backbone = os.environ.get('CL_VIT_BACKBONE', 'google/vit-base-patch16-224')
        try:
            model = ViTForImageClassification.from_pretrained(
                backbone,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
            )
        except Exception:
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state['model_state_dict'], strict=False)
    model.to(device)
    return model
