"""
Source-only online baseline:
- Load source-pretrained model.
- No adaptation on target stream.
- Evaluate each window and log metrics.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


SOURCE_CKPT_DEFAULT = "checkpoints/image_classification/source_vit.pt"
STREAM_ROOT = os.getenv("DA_GTSRB_STREAM", "data/streams/gtsrb")
DOMAINS = ["clear", "fog", "rain", "night"]


def _build_tfms():
    train_tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return train_tfm, eval_tfm


def _sample_subset(dataset, n: int, seed: int):
    n = min(n, len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def _build_window_loaders(domain: str, train_n: int, eval_n: int, bs: int, workers: int, seed: int):
    train_tfm, eval_tfm = _build_tfms()
    droot = os.path.join(STREAM_ROOT, domain)
    train_ds_full = ImageFolder(droot, transform=train_tfm)
    eval_ds_full = ImageFolder(droot, transform=eval_tfm)
    train_ds = _sample_subset(train_ds_full, train_n, seed)
    eval_ds = _sample_subset(eval_ds_full, eval_n, seed + 13)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, eval_loader


def _accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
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


def _load_source_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Source pretrained checkpoint not found: {ckpt_path}\n"
            f"Please run source pretraining first (see README)."
        )
    state = torch.load(ckpt_path, map_location="cpu")
    num_labels = int(state.get("num_labels", 42))
    if os.environ.get("DA_LOAD_BACKBONE", "0") == "1":
        backbone = os.environ.get("DA_VIT_BACKBONE", "google/vit-base-patch16-224")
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
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "source-only-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)

    model = _load_source_model(source_ckpt, device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    _, clear_guard_loader = _build_window_loaders(
        domain="clear",
        train_n=min(train_samples, 2048),
        eval_n=int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(1024, eval_samples)))),
        bs=bs,
        workers=workers,
        seed=42,
    )

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f"GTSRB-{domain}"
        seed = 1000 + rid
        _, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
        )

        t0 = time.time()
        monitor.start()
        acc = _accuracy(model, eval_loader, device)
        clear_acc = _accuracy(model, clear_guard_loader, device)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "Source-Only",
                "adapt_iter": 0,
                "robust_risk": 0.0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(acc),
                "iter_clear_after_acc": float(clear_acc),
                "rollback": 0,
            }
        )

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "Source-Only",
            "action_steps": 0,
            "severity": 0.0,
            "risk_mean": 0.0,
            "uncertainty": 0.0,
            "risk_score": 0.0,
            "novelty": 0.0,
            "robust_risk": 0.0,
            "before_acc": float(acc),
            "after_acc": float(acc),
            "delta_acc": 0.0,
            "clear_before_acc": float(clear_acc),
            "clear_after_acc": float(clear_acc),
            "rollback": 0,
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(f"[round={rid}] {domain_name} action=Source-Only acc={acc:.4f}")

    with open(os.path.join(log_dir, "round_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, "iteration_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        "num_rounds": len(history),
        "num_cycles": num_cycles,
        "windows_per_domain": windows_per_domain,
        "avg_before_acc": float(sum(h["before_acc"] for h in history) / max(len(history), 1)),
        "avg_after_acc": float(sum(h["after_acc"] for h in history) / max(len(history), 1)),
        "avg_delta_acc": 0.0,
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": 0,
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

