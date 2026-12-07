"""
Source-domain pretraining for ViT on SYNSIGNS.

This script is required before running the risk-controller runner.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification


def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def acc(model, loader, device):
    model.eval()
    c = 0
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            p = model(x).logits.argmax(dim=1)
            c += (p == y).sum().item()
            n += y.numel()
    return c / max(n, 1)


def main():
    set_seed(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src_root = os.environ.get(
        'DA_SOURCE_ROOT',
        'data/raw/synsigns/train_ImageFolder/',
    )
    out_ckpt = os.environ.get(
        'DA_SOURCE_CKPT_OUT',
        'checkpoints/image_classification/source_vit.pt',
    )
    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '2'))
    bs = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '64'))
    workers = int(os.environ.get('DA_SOURCE_NUM_WORKERS', '8'))
    lr = float(os.environ.get('DA_SOURCE_LR', '2e-5'))
    max_samples = int(os.environ.get('DA_SOURCE_MAX_SAMPLES', '0'))

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    base_ds = ImageFolder(src_root, transform=tfm)
    classes = base_ds.classes
    ds = base_ds
    if max_samples > 0:
        max_samples = min(max_samples, len(ds))
        idx = np.random.RandomState(1).choice(len(ds), size=max_samples, replace=False).tolist()
        ds = Subset(ds, idx)
        # Subset does not expose classes; retrieve from base dataset.
        num_labels = len(classes)
    else:
        num_labels = len(classes)
    n_train = int(0.9 * len(ds))
    n_val = len(ds) - n_train
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(1))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)

    init_random = os.environ.get('DA_INIT_RANDOM', '0') == '1'
    backbone = os.environ.get('DA_VIT_BACKBONE', 'checkpoints/backbones/vit_b16')
    if init_random:
        cfg = ViTConfig(num_labels=num_labels)
        model = ViTForImageClassification(cfg).to(device)
        print('Using random-initialized ViT (DA_INIT_RANDOM=1).')
    else:
        model = ViTForImageClassification.from_pretrained(
            backbone,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        ).to(device)
        print(f'Using pretrained backbone: {backbone}')
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best = -1.0
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x, labels=y)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        va = acc(model, val_loader, device)
        print(f'epoch={ep+1}/{epochs} val_acc={va:.4f}')
        if va > best:
            best = va
            Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'num_labels': num_labels,
                    'classes': classes,
                    'val_acc': float(va),
                },
                out_ckpt,
            )
            print(f'saved best checkpoint to: {out_ckpt}')

    print(json.dumps({'best_val_acc': best, 'checkpoint': out_ckpt}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
