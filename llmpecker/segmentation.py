"""SegFormer block profiles and Cityscapes online replay."""

from contextlib import contextmanager
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from llmpecker.vision import VisionWorkload, partition
from baselines.risk_controller.semantic_segmentation_da import IGNORE_LABEL, NUM_CLASSES, SegPairDataset


def prepare_segmentation(root, domains, samples, batch_size, seed, phase, setting, device, image_size):
    datasets = {}
    for domain in set(domains):
        folder = root / domain
        pairs = []
        for image in sorted((folder / "images").glob("*/*_leftImg8bit.png")):
            label = folder / "labels" / image.parent.name / image.name.replace("_leftImg8bit", "_gtFine_labelIds")
            if label.exists():
                pairs.append((image, label))
        datasets[domain] = {}
        for split in ("train", "eval"):
            selected = [pair for pair in pairs if partition(pair[0]) == phase + "_" + split]
            if not selected:
                raise ValueError(f"No {phase}/{split} images with matching labels at {folder}")
            datasets[domain][split] = selected

    def batches(tick, split, include_labels=True):
        pairs = datasets[domains[tick]][("train", "eval")[split]]
        rng = np.random.default_rng(seed + 2 * tick + split)
        pairs = [pairs[i] for i in rng.choice(len(pairs), min(samples, len(pairs)), replace=False)]
        data = SegPairDataset(pairs, image_size, "cityscapes_label_id", augment=split == 0)
        return [(x, y if include_labels else None) for x, y in DataLoader(data, batch_size=batch_size)]

    return batches


class SegFormerWorkload(VisionWorkload):
    def __init__(self, model, device, block_limit, scaled_layers, lr):
        encoder = model.segformer.encoder.block
        blocks = [(f"stage.{stage}.{i:02d}", block) for stage, layer in enumerate(encoder)
                  for i, block in enumerate(layer)]
        if not 0 < scaled_layers < len(blocks):
            raise ValueError("--scaled-layers must be less than the number of SegFormer encoder blocks")
        self.scaled_layers = scaled_layers
        super().__init__(model, device, "da", blocks, block_limit, lr)
        self.blocks["decode_head"] = model.decode_head

    @contextmanager
    def inference_model(self, scaled):
        encoder = self.model.segformer.encoder
        if not scaled:
            yield
            return
        original = encoder.block
        remaining = self.scaled_layers
        scaled_stages = []
        for blocks in original:
            take = min(len(blocks), remaining)
            scaled_stages.append(nn.ModuleList(list(blocks)[:take]))
            remaining -= take
        encoder.block = nn.ModuleList(scaled_stages)
        try:
            yield
        finally:
            encoder.block = original

    @torch.no_grad()
    def accuracy(self, batches, scaled=False, measure=False):
        self.model.eval()
        confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=self.device)
        elapsed = 0.0
        with self.inference_model(scaled):
            for images, labels in batches:
                images, labels = images.to(self.device), labels.to(self.device)
                if measure:
                    self.synchronize()
                    start = time.perf_counter()
                logits = self.logits(images)
                predictions = F.interpolate(logits.float(), size=labels.shape[-2:],
                                            mode="bilinear", align_corners=False).argmax(1)
                if measure:
                    self.synchronize()
                    elapsed = max(elapsed, time.perf_counter() - start)
                valid = labels != IGNORE_LABEL
                indices = labels[valid] * NUM_CLASSES + predictions[valid]
                confusion += torch.bincount(indices, minlength=NUM_CLASSES**2).reshape_as(confusion)
        intersect = confusion.diagonal()
        union = confusion.sum(0) + confusion.sum(1) - intersect
        keep = union > 0
        return float((intersect[keep] / union[keep]).mean()) if keep.any() else 0.0, elapsed
