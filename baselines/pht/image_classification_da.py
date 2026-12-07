"""
PHT-M-style online baseline for image classification.

Paper reference:
    "Anticipating to Change: A Proactive Approach for Concept Drift
    Adaptation in Data Streams" (2026).

The original paper proposes proactive threshold movement on Hoeffding-tree
split nodes. In this ViT-based streaming setting, we align the same idea to
the multiclass linear classifier head:
1) keep the classifier directions fixed;
2) use the current unlabeled target window as the proactive window;
3) for each class, collect the closest pseudo-labeled samples on both sides
   of the one-vs-rest decision boundary;
4) move only the class bias so the boundary is relocated to the midpoint of
   those two near-boundary regions.

This preserves the paper's "move the boundary, do not retrain the model"
spirit while matching the existing online DA protocol in this directory.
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
            "Please run source pretraining first (see README)."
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
                local_files_only=True,
            )
        except Exception as e:
            logger.warning(f"failed to load backbone ({backbone}), fallback to random config: {e}")
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


@torch.no_grad()
def _collect_window_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    logits_list = []
    for x, _y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).logits.detach().cpu()
        logits_list.append(logits)
    if len(logits_list) == 0:
        return torch.empty((0, 0))
    return torch.cat(logits_list, dim=0)


@torch.no_grad()
def _pht_move_bias(
    model: ViTForImageClassification,
    train_loader: DataLoader,
    device: torch.device,
    source_bias: torch.Tensor,
    region_frac: float,
    min_region: int,
    max_bias_shift: float,
    step_size: float,
    source_anchor: float,
):
    if model.classifier.bias is None:
        raise ValueError("PHT baseline requires classifier bias to exist.")

    logits = _collect_window_logits(model, train_loader, device=device)
    if logits.numel() == 0:
        return {
            "window_size": 0,
            "quota": 0,
            "num_updated_classes": 0,
            "mean_abs_bias_shift": 0.0,
            "mean_signed_bias_shift": 0.0,
            "mean_pos_margin": 0.0,
            "mean_neg_margin": 0.0,
        }

    num_samples, num_classes = logits.shape
    quota = max(int(region_frac * num_samples), int(min_region))
    top2_vals, top2_idx = torch.topk(logits, k=min(2, num_classes), dim=1)
    pred = top2_idx[:, 0]
    top1 = top2_vals[:, 0]
    if num_classes > 1:
        top2 = top2_vals[:, 1]
    else:
        top2 = torch.full_like(top1, fill_value=-1e9)

    old_bias = model.classifier.bias.detach().clone()
    new_bias = old_bias.clone()
    class_deltas = []
    pos_margins = []
    neg_margins = []

    for cls in range(num_classes):
        other_max = torch.where(pred == cls, top2, top1)
        cls_margin = logits[:, cls] - other_max
        pos_vals = cls_margin[pred == cls]
        neg_vals = cls_margin[pred != cls]
        if pos_vals.numel() < min_region or neg_vals.numel() < min_region:
            continue

        pos_sel = torch.topk(pos_vals, k=min(quota, pos_vals.numel()), largest=False).values
        neg_sel = torch.topk(neg_vals, k=min(quota, neg_vals.numel()), largest=True).values
        mu_pos = pos_sel.mean()
        mu_neg = neg_sel.mean()
        delta = -0.5 * (mu_pos + mu_neg)
        delta = torch.clamp(delta * step_size, min=-max_bias_shift, max=max_bias_shift)
        if not torch.isfinite(delta):
            continue

        pos_margins.append(float(mu_pos.item()))
        neg_margins.append(float(mu_neg.item()))
        class_deltas.append(float(delta.item()))
        new_bias[cls] = new_bias[cls] + delta

    if source_anchor > 0.0:
        new_bias = (1.0 - source_anchor) * new_bias + source_anchor * source_bias.to(new_bias.device)

    model.classifier.bias.data.copy_(new_bias.to(device))

    mean_abs = float(np.mean(np.abs(class_deltas))) if len(class_deltas) > 0 else 0.0
    mean_signed = float(np.mean(class_deltas)) if len(class_deltas) > 0 else 0.0
    mean_pos = float(np.mean(pos_margins)) if len(pos_margins) > 0 else 0.0
    mean_neg = float(np.mean(neg_margins)) if len(neg_margins) > 0 else 0.0
    return {
        "window_size": int(num_samples),
        "quota": int(quota),
        "num_updated_classes": int(len(class_deltas)),
        "mean_abs_bias_shift": mean_abs,
        "mean_signed_bias_shift": mean_signed,
        "mean_pos_margin": mean_pos,
        "mean_neg_margin": mean_neg,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "pht-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)

    region_frac = float(os.environ.get("DA_PHT_REGION_FRAC", "0.02"))
    min_region = int(os.environ.get("DA_PHT_MIN_REGION", "8"))
    max_bias_shift = float(os.environ.get("DA_PHT_MAX_BIAS_SHIFT", "0.25"))
    step_size = float(os.environ.get("DA_PHT_STEP_SIZE", "1.0"))
    source_anchor = float(os.environ.get("DA_PHT_SOURCE_ANCHOR", "0.0"))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))

    model = _load_source_model(source_ckpt, device)
    if model.classifier.bias is None:
        raise ValueError("Loaded classifier does not expose bias; cannot run PHT baseline.")
    source_bias = model.classifier.bias.detach().clone().cpu()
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
        train_loader, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
        )

        before_acc = _accuracy(model, eval_loader, device)
        clear_before = _accuracy(model, clear_guard_loader, device)
        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "PHT-M-base",
                "adapt_iter": 0,
                "robust_risk": 0.0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(before_acc),
                "iter_clear_after_acc": float(clear_before),
                "rollback": 0,
                "mean_abs_bias_shift": 0.0,
                "mean_pos_margin": 0.0,
                "mean_neg_margin": 0.0,
                "num_updated_classes": 0,
            }
        )

        old_bias = model.classifier.bias.detach().clone()
        t0 = time.time()
        monitor.start()
        stats = _pht_move_bias(
            model=model,
            train_loader=train_loader,
            device=device,
            source_bias=source_bias,
            region_frac=region_frac,
            min_region=min_region,
            max_bias_shift=max_bias_shift,
            step_size=step_size,
            source_anchor=source_anchor,
        )
        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            rollback = 1
            model.classifier.bias.data.copy_(old_bias)
            after_acc = before_acc
            clear_after = clear_before
            stats["mean_abs_bias_shift"] = 0.0
            stats["mean_signed_bias_shift"] = 0.0
            stats["num_updated_classes"] = 0
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "PHT-M",
                "adapt_iter": 1,
                "robust_risk": 0.0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(after_acc),
                "iter_clear_after_acc": float(clear_after),
                "rollback": int(rollback),
                "mean_abs_bias_shift": float(stats["mean_abs_bias_shift"]),
                "mean_pos_margin": float(stats["mean_pos_margin"]),
                "mean_neg_margin": float(stats["mean_neg_margin"]),
                "num_updated_classes": int(stats["num_updated_classes"]),
            }
        )

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "PHT-M",
            "action_steps": int(1 if stats["num_updated_classes"] > 0 and rollback == 0 else 0),
            "severity": 0.0,
            "risk_mean": 0.0,
            "uncertainty": 0.0,
            "risk_score": 0.0,
            "novelty": 0.0,
            "robust_risk": 0.0,
            "before_acc": float(before_acc),
            "after_acc": float(after_acc),
            "delta_acc": float(delta_acc),
            "clear_before_acc": float(clear_before),
            "clear_after_acc": float(clear_after),
            "rollback": int(rollback),
            "window_size": int(stats["window_size"]),
            "quota": int(stats["quota"]),
            "num_updated_classes": int(stats["num_updated_classes"]),
            "mean_abs_bias_shift": float(stats["mean_abs_bias_shift"]),
            "mean_signed_bias_shift": float(stats["mean_signed_bias_shift"]),
            "mean_pos_margin": float(stats["mean_pos_margin"]),
            "mean_neg_margin": float(stats["mean_neg_margin"]),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action=PHT-M "
            f"updated={stats['num_updated_classes']} acc={before_acc:.4f}->{after_acc:.4f}"
        )

    if len(history) > 0:
        with open(os.path.join(log_dir, "round_metrics.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    if len(iteration_history) > 0:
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
        "avg_delta_acc": float(sum(h["delta_acc"] for h in history) / max(len(history), 1)),
        "avg_num_updated_classes": float(sum(h["num_updated_classes"] for h in history) / max(len(history), 1)),
        "avg_abs_bias_shift": float(sum(h["mean_abs_bias_shift"] for h in history) / max(len(history), 1)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "pht_region_frac": float(region_frac),
        "pht_min_region": int(min_region),
        "pht_max_bias_shift": float(max_bias_shift),
        "pht_step_size": float(step_size),
        "pht_source_anchor": float(source_anchor),
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
