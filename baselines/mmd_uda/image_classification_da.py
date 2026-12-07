"""
MMD-UDA online baseline for image classification.

Objective:
    L = CE(source_labeled) + lambda_mmd * MMD2(source_feat, target_feat)

This follows the spirit of MMD-based domain alignment while keeping
the same streaming protocol and iteration-level logging granularity
as the main method.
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
import torch.nn.functional as F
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
SOURCE_ROOT_DEFAULT = "data/raw/synsigns/train_ImageFolder/"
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


def _build_source_replay_loader(root: str, n_samples: int, bs: int, workers: int, seed: int):
    train_tfm, _ = _build_tfms()
    ds_full = ImageFolder(root, transform=train_tfm)
    ds = _sample_subset(ds_full, n_samples, seed)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)


def _infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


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
        except Exception as e:
            logger.warning(f"failed to load backbone ({backbone}), fallback to random config: {e}")
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    # x: [n,d], y: [m,d]
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).T
    dist2 = (x2 + y2 - 2.0 * x @ y.T).clamp_min(0.0)
    return torch.exp(-gamma * dist2)


def _mmd2_rbf(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    # biased estimator (stable for small batches)
    kxx = _rbf_kernel(x, x, gamma).mean()
    kyy = _rbf_kernel(y, y, gamma).mean()
    kxy = _rbf_kernel(x, y, gamma).mean()
    return kxx + kyy - 2.0 * kxy


def _extract_feat(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model.vit(pixel_values=x)
    # CLS token feature as representation
    feat = out.last_hidden_state[:, 0, :]
    return feat


def _mmd_uda_adapt(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    source_replay_iter,
    device: torch.device,
    num_steps: int,
    lr: float,
    lambda_mmd: float,
    mmd_gamma: float,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)

    step = 0
    while step < num_steps:
        for xt, _ in train_loader:
            xs, ys = next(source_replay_iter)
            xt = xt.to(device, non_blocking=True)
            xs = xs.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)

            logits_s = model(xs).logits
            loss_src = F.cross_entropy(logits_s, ys)

            feat_s = _extract_feat(model, xs)
            feat_t = _extract_feat(model, xt)
            # L2 normalize before MMD to stabilize scale
            feat_s = F.normalize(feat_s, dim=1)
            feat_t = F.normalize(feat_t, dim=1)
            loss_mmd = _mmd2_rbf(feat_s, feat_t, gamma=mmd_gamma)

            loss = loss_src + lambda_mmd * loss_mmd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_after_acc = _accuracy(model, eval_loader, device)
                iter_clear_after_acc = _accuracy(model, clear_guard_loader, device)
                iteration_history.append(
                    {
                        "round": int(round_id),
                        "target_domain": domain_name,
                        "action": "MMD-UDA",
                        "adapt_iter": int(step),
                        "robust_risk": 0.0,
                        "loss_total": float(loss.detach().item()),
                        "loss_t": float(loss_mmd.detach().item()),
                        "loss_src": float(loss_src.detach().item()),
                        "loss_l2": 0.0,
                        "iter_after_acc": float(iter_after_acc),
                        "iter_clear_after_acc": float(iter_clear_after_acc),
                        "rollback": 0,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "mmd-uda-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)

    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "2048"))
    source_replay_bs = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", "32"))
    mmd_steps = int(os.environ.get("DA_MMD_STEPS", os.environ.get("DA_A2_STEPS", "30")))
    lambda_mmd = float(os.environ.get("DA_MMD_LAMBDA", "0.5"))
    mmd_gamma = float(os.environ.get("DA_MMD_GAMMA", "1.0"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))

    model = _load_source_model(source_ckpt, device)
    for p in model.parameters():
        p.requires_grad = True

    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    src_loader = _build_source_replay_loader(
        root=source_root,
        n_samples=source_replay_samples,
        bs=source_replay_bs,
        workers=workers,
        seed=2027,
    )
    source_replay_iter = _infinite_iterator(src_loader)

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
                "action": "MMD-UDA",
                "adapt_iter": 0,
                "robust_risk": 0.0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(before_acc),
                "iter_clear_after_acc": float(clear_before),
                "rollback": 0,
            }
        )

        t0 = time.time()
        monitor.start()
        _mmd_uda_adapt(
            model=model,
            train_loader=train_loader,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            source_replay_iter=source_replay_iter,
            device=device,
            num_steps=mmd_steps,
            lr=lr,
            lambda_mmd=lambda_mmd,
            mmd_gamma=mmd_gamma,
            iter_eval_every=iter_eval_every,
            round_id=rid,
            domain_name=domain_name,
            iteration_history=iteration_history,
        )
        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "MMD-UDA",
            "action_steps": mmd_steps,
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
            "rollback": 0,
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action=MMD-UDA steps={mmd_steps} "
            f"acc={before_acc:.4f}->{after_acc:.4f}"
        )

    csv_path = os.path.join(log_dir, "round_metrics.csv")
    if len(history) > 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    iter_csv_path = os.path.join(log_dir, "iteration_metrics.csv")
    if len(iteration_history) > 0:
        with open(iter_csv_path, "w", newline="", encoding="utf-8") as f:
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
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": int(iter_eval_every),
        "mmd_steps": int(mmd_steps),
        "mmd_lambda": float(lambda_mmd),
        "mmd_gamma": float(mmd_gamma),
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

