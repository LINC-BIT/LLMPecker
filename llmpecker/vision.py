"""ViT replay, offline measurements, and independent block updates."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from applications.image_classification.class_incremental_data import TASK_CLASS_GROUPS, build_tfms
from llmpecker.scheduler import Window


PARTITIONS = ("history_train", "history_eval", "validation_train", "validation_eval", "online_train", "online_eval")


def partition(path):
    # Keep the same physical GTSRB sign in one partition across weather variants.
    path = Path(path)
    track = path.stem.rsplit("_", 1)[0]
    digest = hashlib.sha256((path.parent.name + "/" + track).encode()).digest()
    return PARTITIONS[int.from_bytes(digest[:8], "big") % len(PARTITIONS)]


def prepare_batches(root, domains, samples, batch_size, seed, phase, setting, device):
    train_transform, eval_transform = build_tfms()
    datasets = {}
    for domain in set(domains):
        folder = root / (domain if setting == "da" else "clear")
        allowed = None if setting == "da" else set(TASK_CLASS_GROUPS[domain])
        pair = []
        for split, transform in (("train", train_transform), ("eval", eval_transform)):
            data = ImageFolder(folder, transform=transform)
            indices = [i for i, (path, label) in enumerate(data.samples)
                       if partition(path) == phase + "_" + split and (allowed is None or label in allowed)]
            if not indices:
                raise ValueError(f"No {phase}/{split} examples at {folder} for {domain}")
            pair.append((data, indices))
        datasets[domain] = pair

    def batches(tick, split, include_labels=True):
        data, indices = datasets[domains[tick]][split]
        rng = np.random.default_rng(seed + 2 * tick + split)
        subset = Subset(data, rng.choice(indices, min(samples, len(indices)), replace=False))
        # Keep batches on the host so profiling does not change GPU reservations.
        loader = DataLoader(subset, batch_size=batch_size)
        return [(images, labels if include_labels else None) for images, labels in loader]

    return batches


class BlockWorkload:
    def __init__(self, model, device, setting, blocks, block_limit, lr):
        self.model = model
        self.device = device
        self.setting = setting
        self.lr = lr
        self.blocks = dict(blocks[-block_limit:] if block_limit else blocks)
        self.reference = None
        self.last_severity = None
        self.drift_age = 0

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def snapshot(self, blocks=None):
        return {name: {key: value.detach().cpu().clone() for key, value in self.blocks[name].state_dict().items()}
                for name in (self.blocks if blocks is None else blocks)}

    def restore(self, snapshot):
        for name, values in snapshot.items():
            self.blocks[name].load_state_dict(values)

    def retrain(self, batches, names, iterations, callback=None, measure=False):
        self.model.requires_grad_(False)
        parameters = []
        if names is None:
            self.model.requires_grad_(True)
            parameters = list(self.model.parameters())
        else:
            for name in names:
                self.blocks[name].requires_grad_(True)
                parameters.extend(self.blocks[name].parameters())
        if self.device.type == "cuda" and measure:
            torch.cuda.reset_peak_memory_stats(self.device)
            baseline = torch.cuda.memory_allocated(self.device)
        else:
            baseline = 0
        optimizer = torch.optim.AdamW(parameters, lr=self.lr)
        durations = []
        extra = 0
        try:
            for step in range(iterations):
                self.model.train(names is None)
                if names is not None:
                    for name in names:
                        self.blocks[name].train()
                self.synchronize()
                start = time.perf_counter()
                loss = self.training_loss(batches[step % len(batches)])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                self.synchronize()
                durations.append(time.perf_counter() - start)
                if baseline:
                    extra = max(extra, torch.cuda.max_memory_allocated(self.device) - baseline)
                if callback is not None:
                    callback(step + 1)
                if baseline:
                    torch.cuda.reset_peak_memory_stats(self.device)
            return max(durations), extra / 2**20
        finally:
            optimizer.zero_grad(set_to_none=True)
            self.model.requires_grad_(False)
            self.model.eval()


class VisionWorkload(BlockWorkload):
    def logits(self, x):
        return self.model(x).logits

    @torch.no_grad()
    def accuracy(self, batches, scaled=False, measure=False):
        self.model.eval()
        correct = count = 0
        elapsed = 0.0
        with self.inference_model(scaled):
            for x, y in batches:
                x, y = x.to(self.device), y.to(self.device)
                if measure:
                    self.synchronize()
                    start = time.perf_counter()
                prediction = self.logits(x).argmax(dim=1)
                if measure:
                    self.synchronize()
                    elapsed = max(elapsed, time.perf_counter() - start)
                correct += int((prediction == y).sum())
                count += len(y)
        return correct / count, elapsed

    @torch.no_grad()
    def observe(self, batches, tick, gpu_load):
        self.model.eval()
        images = torch.cat([x for x, _ in batches])
        means = images.mean(dim=(0, 2, 3))
        conf = []
        for x, _ in batches:
            probs = self.logits(x.to(self.device)).softmax(dim=1)
            conf.append(probs.amax(dim=1).flatten().cpu())
        if self.reference is None:
            self.reference = means.clone()
        severity = float((means - self.reference).abs().mean())
        slope = severity - (self.last_severity if self.last_severity is not None else severity)
        if self.last_severity is None or abs(slope) >= 0.05:
            self.drift_age = 0
            self.drift_start = tick
        else:
            self.drift_age += 1
        self.last_severity = severity
        return [severity, slope, self.drift_start, self.drift_age, float(torch.cat(conf).mean()), gpu_load]

    def training_loss(self, batch):
        images, labels = batch
        logits = self.logits(images.to(self.device))
        if self.setting == "da":
            log_probs = logits.float().log_softmax(1)
            return -(log_probs.exp() * log_probs).sum(1).mean()
        if labels is None:
            raise ValueError("CL updates require available labels")
        return F.cross_entropy(logits, labels.to(self.device))


class ViTWorkload(VisionWorkload):
    def __init__(self, model, device, setting, block_limit, scaled_layers, lr):
        encoder = model.vit.encoder.layer
        if not 0 < scaled_layers < len(encoder):
            raise ValueError("--scaled-layers must be between 1 and the number of encoder blocks minus one")
        self.scaled_layers = scaled_layers
        blocks = [(f"encoder.{i:02d}", block) for i, block in enumerate(encoder)]
        super().__init__(model, device, setting, blocks, block_limit, lr)
        self.blocks["classifier"] = model.classifier

    @contextmanager
    def inference_model(self, scaled):
        if not scaled:
            yield
            return
        encoder = self.model.vit.encoder
        layers = encoder.layer
        encoder.layer = nn.ModuleList(list(layers)[:self.scaled_layers])
        try:
            yield
        finally:
            encoder.layer = layers


def windows(period, durations):
    return tuple(Window(start, duration) for start in range(period)
                 for duration in durations if start + duration < period)
