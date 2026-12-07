"""
CoTTA baseline for online continual test-time adaptation (image classification).

Key points:
1) Start from an off-the-shelf source-pretrained model.
2) Student learns from teacher soft pseudo labels.
3) Teacher is EMA of student weights.
4) For low source-confidence samples, use augmentation-averaged teacher labels.
5) Use stochastic restoration to preserve source knowledge.
"""

from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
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
        except Exception as e:
            logger.warning(f"failed to load backbone ({backbone}), fallback to random config: {e}")
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


def _random_augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Lightweight stochastic augmentation on normalized tensors."""
    xa = x.clone()
    if torch.rand(()) < 0.5:
        xa = torch.flip(xa, dims=[3])
    # brightness/contrast perturbation
    b = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.2
    c = (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * 0.1
    xa = xa * b + c
    # gaussian noise
    xa = xa + 0.03 * torch.randn_like(xa)
    return xa.clamp(-3.0, 3.0)


def _ema_update(teacher: nn.Module, student: nn.Module, alpha: float):
    with torch.no_grad():
        for p_t, p_s in zip(teacher.parameters(), student.parameters()):
            p_t.data.mul_(alpha).add_(p_s.data, alpha=1.0 - alpha)


def _stochastic_restore(student: nn.Module, source_anchor: Dict[str, torch.Tensor], restore_prob: float):
    if restore_prob <= 0.0:
        return
    with torch.no_grad():
        for name, p in student.named_parameters():
            if (not p.requires_grad) or (name not in source_anchor):
                continue
            mask = torch.rand_like(p) < restore_prob
            if mask.any():
                p.data[mask] = source_anchor[name][mask]


def _teacher_pseudo_probs(
    x: torch.Tensor,
    source_ref: nn.Module,
    teacher: nn.Module,
    conf_th: float,
    n_aug: int,
) -> torch.Tensor:
    with torch.no_grad():
        src_probs = torch.softmax(source_ref(x).logits, dim=1)
        src_conf, _ = src_probs.max(dim=1)
        teacher_base = torch.softmax(teacher(x).logits, dim=1)
        low_mask = src_conf < conf_th
        if low_mask.any() and n_aug > 0:
            aug_probs = []
            for _ in range(n_aug):
                xa = _random_augment_batch(x)
                aug_probs.append(torch.softmax(teacher(xa).logits, dim=1))
            teacher_aug = torch.stack(aug_probs, dim=0).mean(dim=0)
            teacher_base[low_mask] = teacher_aug[low_mask]
        return teacher_base


def _cotta_adapt(
    student: nn.Module,
    teacher: nn.Module,
    source_ref: nn.Module,
    source_anchor: Dict[str, torch.Tensor],
    train_loader: DataLoader,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    device: torch.device,
    num_steps: int,
    lr: float,
    ema_alpha: float,
    conf_th: float,
    n_aug: int,
    restore_prob: float,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    student.train()
    teacher.eval()
    source_ref.eval()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)

    step = 0
    while step < num_steps:
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            teacher_probs = _teacher_pseudo_probs(
                x=x,
                source_ref=source_ref,
                teacher=teacher,
                conf_th=conf_th,
                n_aug=n_aug,
            )
            logits = student(x).logits
            logp = F.log_softmax(logits, dim=1)
            loss_t = -(teacher_probs * logp).sum(dim=1).mean()
            loss = loss_t

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            _ema_update(teacher=teacher, student=student, alpha=ema_alpha)
            _stochastic_restore(student=student, source_anchor=source_anchor, restore_prob=restore_prob)
            step += 1

            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_after_acc = _accuracy(teacher, eval_loader, device)
                iter_clear_after_acc = _accuracy(teacher, clear_guard_loader, device)
                iteration_history.append(
                    {
                        "round": int(round_id),
                        "target_domain": domain_name,
                        "action": "CoTTA",
                        "adapt_iter": int(step),
                        "robust_risk": 0.0,
                        "loss_total": float(loss.detach().item()),
                        "loss_t": float(loss_t.detach().item()),
                        "loss_src": 0.0,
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
    out_tag = os.environ.get("DA_TAG", "cotta-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))

    # Keep adaptation budget close to previous setting by defaulting to A2 steps.
    cotta_steps = int(os.environ.get("DA_COTTA_STEPS", os.environ.get("DA_A2_STEPS", "30")))
    ema_alpha = float(os.environ.get("DA_COTTA_EMA_ALPHA", "0.999"))
    conf_th = float(os.environ.get("DA_COTTA_CONF_TH", "0.90"))
    n_aug = int(os.environ.get("DA_COTTA_N_AUG", "4"))
    restore_prob = float(os.environ.get("DA_COTTA_RESTORE_PROB", "0.001"))

    student = _load_source_model(source_ckpt, device)
    teacher = deepcopy(student).to(device)
    source_ref = deepcopy(student).to(device)
    source_ref.eval()
    for p in source_ref.parameters():
        p.requires_grad = False

    source_anchor = {n: p.detach().clone() for n, p in student.named_parameters()}
    for p in student.parameters():
        p.requires_grad = True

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

        before_acc = _accuracy(teacher, eval_loader, device)
        clear_before = _accuracy(teacher, clear_guard_loader, device)

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "CoTTA",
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
        _cotta_adapt(
            student=student,
            teacher=teacher,
            source_ref=source_ref,
            source_anchor=source_anchor,
            train_loader=train_loader,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            device=device,
            num_steps=cotta_steps,
            lr=lr,
            ema_alpha=ema_alpha,
            conf_th=conf_th,
            n_aug=n_aug,
            restore_prob=restore_prob,
            iter_eval_every=iter_eval_every,
            round_id=rid,
            domain_name=domain_name,
            iteration_history=iteration_history,
        )
        after_acc = _accuracy(teacher, eval_loader, device)
        clear_after = _accuracy(teacher, clear_guard_loader, device)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "CoTTA",
            "action_steps": cotta_steps,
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
            f"[round={rid}] {domain_name} action=CoTTA steps={cotta_steps} "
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
        "cotta_steps": int(cotta_steps),
        "cotta_ema_alpha": float(ema_alpha),
        "cotta_conf_th": float(conf_th),
        "cotta_n_aug": int(n_aug),
        "cotta_restore_prob": float(restore_prob),
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

