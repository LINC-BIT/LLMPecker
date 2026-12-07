"""
DDG-DA online baseline for image classification.

Online protocol:
1) summarize previously observed target windows,
2) predict the current-window distribution via DDG-DA,
3) generate weighted source replay data with predicted drift strength,
4) proactively adapt the model on generated labeled data.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.ddg_da_support import (
    DDGGenerator,
    DDGRepresentationEncoder,
    encode_window_concept,
    extract_sample_representation,
    random_drift_augment_batch,
    stack_history_concepts,
    weight_entropy,
)
from applications.image_classification.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


SOURCE_CKPT_DEFAULT = "checkpoints/image_classification/source_vit.pt"
DDG_CKPT_DEFAULT = "checkpoints/image_classification/ddg_da.pt"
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


def _build_source_subset(root: str, n_samples: int, bs: int, workers: int, seed: int):
    train_tfm, _ = _build_tfms()
    ds_full = ImageFolder(root, transform=train_tfm)
    subset = _sample_subset(ds_full, n_samples, seed)
    loader = DataLoader(subset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    return subset, loader


def _build_weighted_loader(subset, weights: torch.Tensor, bs: int, workers: int):
    sampler = WeightedRandomSampler(weights=weights.cpu(), num_samples=len(weights), replacement=True)
    return DataLoader(subset, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=True)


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


def _freeze_for_ddg(model: nn.Module, last_n_blocks: int):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    num_blocks = len(model.vit.encoder.layer)
    start = max(0, num_blocks - max(1, int(last_n_blocks)))
    for blk in model.vit.encoder.layer[start:]:
        for p in blk.parameters():
            p.requires_grad = True


def _load_source_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Source pretrained checkpoint not found: {ckpt_path}\n"
            "Please run train_vit.py first."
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
    return model, num_labels


@torch.no_grad()
def _compute_source_weights(
    source_ref: nn.Module,
    encoder: DDGRepresentationEncoder,
    generator: DDGGenerator,
    subset_loader: DataLoader,
    history_concepts: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, float, float]:
    repr_list = []
    for x, _y in subset_loader:
        x = x.to(device, non_blocking=True)
        sample_repr, _cls, _probs = extract_sample_representation(source_ref, x, encoder)
        repr_list.append(sample_repr)
    sample_repr = torch.cat(repr_list, dim=0)
    weights, pred_strength, _logits, _sims = generator(history_concepts, sample_repr)
    entropy = weight_entropy(weights) / np.log(max(int(weights.numel()), 2))
    return weights.detach().cpu(), float(pred_strength.detach().item()), float(entropy.detach().item())


def _ddg_adapt(
    model: nn.Module,
    replay_loader: DataLoader,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    device: torch.device,
    num_steps: int,
    lr: float,
    pred_strength: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    last_n_blocks: int,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    weight_entropy_value: float,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    _freeze_for_ddg(model, last_n_blocks=last_n_blocks)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for x, y in replay_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = random_drift_augment_batch(x, pred_strength)
            logits = model(x).logits
            loss_src = F.cross_entropy(logits, y)
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for name, p_cur in model.named_parameters():
                    if not p_cur.requires_grad:
                        continue
                    loss_l2 = loss_l2 + (p_cur - anchor_params[name]).pow(2).mean()
            loss = loss_src + lambda_l2 * loss_l2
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
                        "action": "DDG-DA",
                        "adapt_iter": int(step),
                        "pred_strength": float(pred_strength),
                        "weight_entropy": float(weight_entropy_value),
                        "loss_total": float(loss.detach().item()),
                        "loss_t": 0.0,
                        "loss_src": float(loss_src.detach().item()),
                        "loss_l2": float(loss_l2.detach().item()),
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
    out_tag = os.environ.get("DA_TAG", "ddg-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)
    ddg_ckpt = os.environ.get("DA_DDG_CKPT", DDG_CKPT_DEFAULT)
    ddg_steps = int(os.environ.get("DA_DDG_STEPS", os.environ.get("DA_A2_STEPS", "30")))
    ddg_last_n_blocks = int(os.environ.get("DA_DDG_LAST_N_BLOCKS", "2"))
    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "2048"))
    source_replay_bs = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", str(bs)))
    lambda_l2 = float(os.environ.get("DA_LAMBDA_L2", "1e-4"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    concept_batches = int(os.environ.get("DA_DDG_CONCEPT_BATCHES", "2"))

    if not os.path.exists(ddg_ckpt):
        raise FileNotFoundError(
            f"DDG-DA checkpoint not found: {ddg_ckpt}\n"
            "Please run pretrain_ddg_da.py first."
        )

    model, num_labels = _load_source_model(source_ckpt, device=device)
    source_ref, _ = _load_source_model(source_ckpt, device=device)
    source_ref.eval()
    for p in source_ref.parameters():
        p.requires_grad = False
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}

    ddg_state = torch.load(ddg_ckpt, map_location="cpu")
    ddg_cfg = ddg_state["config"]
    encoder = DDGRepresentationEncoder(
        input_dim=int(ddg_cfg["repr_input_dim"]),
        concept_dim=int(ddg_cfg["concept_dim"]),
        hidden_dim=int(ddg_cfg["encoder_hidden"]),
    ).to(device)
    generator = DDGGenerator(
        history_windows=int(ddg_cfg["history_windows"]),
        concept_dim=int(ddg_cfg["concept_dim"]),
        context_hidden=int(ddg_cfg["context_hidden"]),
        sample_hidden=int(ddg_cfg["sample_hidden"]),
    ).to(device)
    encoder.load_state_dict(ddg_state["encoder_state_dict"])
    generator.load_state_dict(ddg_state["generator_state_dict"])
    encoder.eval()
    generator.eval()

    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    concept_history: Deque[torch.Tensor] = deque(maxlen=int(ddg_cfg["history_windows"]))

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
        pred_strength = 0.0
        entropy_value = 0.0
        replay_subset = None
        replay_loader = None

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "DDG-DA-WARMUP" if len(concept_history) == 0 else "DDG-DA",
                "adapt_iter": 0,
                "pred_strength": float(pred_strength),
                "weight_entropy": float(entropy_value),
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(before_acc),
                "iter_clear_after_acc": float(clear_before),
                "rollback": 0,
            }
        )

        pre_state = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        if len(concept_history) > 0:
            history_tensor = stack_history_concepts(
                list(concept_history),
                history_windows=int(ddg_cfg["history_windows"]),
            ).to(device)
            replay_subset, replay_repr_loader = _build_source_subset(
                root=source_root,
                n_samples=source_replay_samples,
                bs=source_replay_bs,
                workers=workers,
                seed=2027 + rid,
            )
            weights, pred_strength, entropy_value = _compute_source_weights(
                source_ref=source_ref,
                encoder=encoder,
                generator=generator,
                subset_loader=replay_repr_loader,
                history_concepts=history_tensor,
                device=device,
            )
            replay_loader = _build_weighted_loader(
                subset=replay_subset,
                weights=weights,
                bs=bs,
                workers=workers,
            )
            _ddg_adapt(
                model=model,
                replay_loader=replay_loader,
                eval_loader=eval_loader,
                clear_guard_loader=clear_guard_loader,
                device=device,
                num_steps=ddg_steps,
                lr=lr,
                pred_strength=pred_strength,
                anchor_params=anchor_params,
                lambda_l2=lambda_l2,
                last_n_blocks=ddg_last_n_blocks,
                iter_eval_every=iter_eval_every,
                round_id=rid,
                domain_name=domain_name,
                weight_entropy_value=entropy_value,
                iteration_history=iteration_history,
            )

        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_state)
            after_acc = _accuracy(model, eval_loader, device)
            clear_after = _accuracy(model, clear_guard_loader, device)
            rollback = 1
            iteration_history.append(
                {
                    "round": int(rid),
                    "target_domain": domain_name,
                    "action": "DDG-DA",
                    "adapt_iter": -1,
                    "pred_strength": float(pred_strength),
                    "weight_entropy": float(entropy_value),
                    "loss_total": 0.0,
                    "loss_t": 0.0,
                    "loss_src": 0.0,
                    "loss_l2": 0.0,
                    "iter_after_acc": float(after_acc),
                    "iter_clear_after_acc": float(clear_after),
                    "rollback": 1,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "DDG-DA" if len(concept_history) > 0 else "DDG-DA-WARMUP",
            "action_steps": int(ddg_steps if len(concept_history) > 0 else 0),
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
            "rollback": rollback,
            "pred_strength": float(pred_strength),
            "weight_entropy": float(entropy_value),
            "history_size": int(len(concept_history)),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action={row['action']} steps={row['action_steps']} "
            f"strength={pred_strength:.3f} acc={before_acc:.4f}->{after_acc:.4f}"
        )

        concept = encode_window_concept(
            model=source_ref,
            loader=train_loader,
            encoder=encoder,
            device=device,
            max_batches=concept_batches,
        )
        concept_history.append(concept.detach().cpu())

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
        "avg_pred_strength": float(sum(h["pred_strength"] for h in history) / max(len(history), 1)),
        "avg_weight_entropy": float(sum(h["weight_entropy"] for h in history) / max(len(history), 1)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": int(iter_eval_every),
        "ddg_steps": int(ddg_steps),
        "ddg_last_n_blocks": int(ddg_last_n_blocks),
        "ddg_history_windows": int(ddg_cfg["history_windows"]),
        "ddg_concept_batches": int(concept_batches),
        "ddg_num_labels": int(num_labels),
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
