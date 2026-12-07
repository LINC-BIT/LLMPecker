"""
Source-domain pretraining for SegFormer-B2 on GTA5 labels.

This script is required before running the risk-controller runner.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.transforms import functional as TF
from transformers import SegformerForSemanticSegmentation

ImageFile.LOAD_TRUNCATED_IMAGES = True


IGNORE_LABEL = 255
NUM_CLASSES = 19
MODEL_LOCAL_DIR = 'checkpoints/backbones/segformer_b2'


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


def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _remap_cityscapes_ids(mask: np.ndarray) -> np.ndarray:
    out = np.full_like(mask, fill_value=IGNORE_LABEL, dtype=np.uint8)
    for k, v in CITYSCAPES_RAW_ID_TO_TRAIN_ID.items():
        out[mask == k] = v
    return out


def _remap_gta5_train_ids(mask: np.ndarray) -> np.ndarray:
    # GTA5 labels in this environment are trainIds in [0, 19].
    # Keep 0..18 and map 19 to ignore.
    out = np.full_like(mask, fill_value=IGNORE_LABEL, dtype=np.uint8)
    keep = (mask >= 0) & (mask <= 18)
    out[keep] = mask[keep].astype(np.uint8)
    out[mask == 19] = IGNORE_LABEL
    out[mask == 255] = IGNORE_LABEL
    return out


class GTA5SegDataset(Dataset):
    def __init__(self, root: str, resize_hw: Tuple[int, int]):
        self.root = Path(root)
        self.resize_hw = resize_hw
        img_dir = self.root / 'images'
        lab_dir = self.root / 'labels_gt'
        if not img_dir.exists() or not lab_dir.exists():
            raise FileNotFoundError(f'GTA5 images/labels_gt not found under: {self.root}')
        pairs: List[Tuple[Path, Path]] = []
        for ip in sorted(img_dir.glob('*.png')):
            lp = lab_dir / ip.name
            if lp.exists():
                pairs.append((ip, lp))
        if len(pairs) == 0:
            raise RuntimeError(f'No valid image-label pairs found in: {self.root}')
        self.pairs = pairs
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        self.max_retries = int(os.environ.get('DA_DATA_MAX_RETRIES', '20'))
        self.label_mode = self._infer_label_mode()

    def _infer_label_mode(self) -> str:
        probe = self.pairs[: min(16, len(self.pairs))]
        vals = set()
        for _, lp in probe:
            arr = np.array(Image.open(lp), dtype=np.int64)
            vals.update(np.unique(arr).tolist())
        vmax = max(vals) if vals else 0
        vmin = min(vals) if vals else 0
        mode = 'gta5_train_id_19' if (vmin >= 0 and vmax <= 19) else 'cityscapes_label_id'
        print(f'[GTA5SegDataset] inferred label_mode={mode} value_range=[{vmin}, {vmax}]')
        return mode

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        cur_idx = idx
        last_err = None
        for _ in range(max(1, self.max_retries)):
            ip, lp = self.pairs[cur_idx]
            try:
                with Image.open(ip) as im:
                    im = im.convert('RGB')
                    im = TF.resize(im, self.resize_hw, interpolation=TF.InterpolationMode.BILINEAR)
                    x = TF.to_tensor(im)
                    x = (x - self.mean) / self.std
                with Image.open(lp) as lab:
                    y = np.array(lab, dtype=np.int64)
                    if self.label_mode == 'gta5_train_id_19':
                        y = _remap_gta5_train_ids(y)
                    else:
                        y = _remap_cityscapes_ids(y)
                    y = torch.from_numpy(y.astype(np.int64))
                    y = y.unsqueeze(0).float()
                    y = F.interpolate(
                        y.unsqueeze(0),
                        size=self.resize_hw,
                        mode='nearest',
                    ).squeeze(0).squeeze(0).long()
                return x, y
            except Exception as e:
                last_err = e
                cur_idx = (cur_idx + 1) % len(self.pairs)
        raise RuntimeError(f'failed to load segmentation sample after retries, last_err={last_err}')


def _fast_miou(model, loader, device):
    conf = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.float64, device=device)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(pixel_values=x).logits
            logits = F.interpolate(logits, size=y.shape[-2:], mode='bilinear', align_corners=False)
            pred = logits.argmax(dim=1)
            mask = y != IGNORE_LABEL
            gt = y[mask]
            pd = pred[mask]
            k = gt * NUM_CLASSES + pd
            bins = torch.bincount(k, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES).double()
            conf += bins
    iou = torch.diag(conf) / (conf.sum(1) + conf.sum(0) - torch.diag(conf) + 1e-6)
    valid = (conf.sum(1) + conf.sum(0)) > 0
    return float(iou[valid].mean().item() if valid.any() else 0.0)


def main():
    set_seed(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    source_root = os.environ.get('DA_SOURCE_ROOT', 'data/raw/gta5')
    model_dir = os.environ.get('DA_SEGFORMER_DIR', MODEL_LOCAL_DIR)
    out_ckpt = os.environ.get(
        'DA_SOURCE_CKPT_OUT',
        'checkpoints/semantic_segmentation/source_segformer_b2.pt',
    )

    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '2'))
    bs = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '4'))
    workers = int(os.environ.get('DA_SOURCE_NUM_WORKERS', '8'))
    lr = float(os.environ.get('DA_SOURCE_LR', '6e-5'))
    max_samples = int(os.environ.get('DA_SOURCE_MAX_SAMPLES', '0'))
    h = int(os.environ.get('DA_IMAGE_H', '512'))
    w = int(os.environ.get('DA_IMAGE_W', '1024'))

    base_ds = GTA5SegDataset(source_root, resize_hw=(h, w))
    ds = base_ds
    if max_samples > 0:
        max_samples = min(max_samples, len(base_ds))
        idx = np.random.RandomState(1).choice(len(base_ds), size=max_samples, replace=False).tolist()
        ds = Subset(base_ds, idx)

    n_train = int(0.9 * len(ds))
    n_val = len(ds) - n_train
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(1))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        model_dir,
        local_files_only=True,
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best = 0.0

    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(pixel_values=x, labels=y)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_miou = _fast_miou(model, val_loader, device)
        print(f'epoch={ep + 1}/{epochs} val_mIoU={val_miou:.4f}')
        if val_miou > best:
            best = val_miou
            Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'num_labels': NUM_CLASSES,
                    'ignore_index': IGNORE_LABEL,
                    'val_miou': float(val_miou),
                    'source_root': source_root,
                    'segformer_dir': model_dir,
                },
                out_ckpt,
            )
            print(f'saved best checkpoint to: {out_ckpt}')

    print(json.dumps({'best_val_miou': best, 'checkpoint': out_ckpt}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
