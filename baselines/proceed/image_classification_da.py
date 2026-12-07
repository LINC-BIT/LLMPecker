"""
PROCEED-style online baseline for image classification.

Online protocol:
1) Use the previous observed window for feedback-based adaptation.
2) Estimate concept drift from the previous window to the current window.
3) Generate layer-wise scaling coefficients and proactively modulate ViT.
4) Evaluate on the current window, then clear the temporary scaling.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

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

from applications.image_classification.proceed_support import (
    ProceedAdapter,
    ProceedConceptEncoder,
    apply_proceed_scales,
    clear_proceed_scales,
    compute_window_delta,
    wrap_vit_with_proceed,
)
from applications.image_classification.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


SOURCE_CKPT_DEFAULT = "checkpoints/image_classification/source_vit.pt"
PROCEED_CKPT_DEFAULT = "checkpoints/image_classification/proceed_adapter.pt"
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
        clear_proceed_scales(model)
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x).logits
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return float(correct / max(total, 1))


def _accuracy_with_current_scales(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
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


def _freeze_for_feedback(model: nn.Module, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if action_name == "A1":
        return
    if action_name == "A2":
        blocks = model.vit.encoder.layer[-2:]
    elif action_name == "A3":
        blocks = model.vit.encoder.layer[-4:]
    else:
        blocks = model.vit.encoder.layer
    for blk in blocks:
        for p in blk.parameters():
            p.requires_grad = True


def _feedback_adapt(
    model: nn.Module,
    feedback_loader: DataLoader,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    device: torch.device,
    action_name: str,
    num_steps: int,
    lr: float,
    source_replay_iter,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
    iter_eval_every: int,
    round_id: int,
    target_domain: str,
    feedback_domain: str,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    clear_proceed_scales(model)
    _freeze_for_feedback(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for x, _ in feedback_loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).logits
            probs = torch.softmax(logits, dim=1)
            conf, pseudo = probs.max(dim=1)
            mask = conf > pseudo_thresh
            if mask.any():
                loss_t = F.cross_entropy(logits[mask], pseudo[mask])
            else:
                loss_t = torch.zeros((), device=device)

            loss_src = torch.zeros((), device=device)
            if source_replay_iter is not None and lambda_src > 0.0:
                xs, ys = next(source_replay_iter)
                xs = xs.to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                logits_s = model(xs).logits
                loss_src = F.cross_entropy(logits_s, ys)

            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for name, p_cur in model.named_parameters():
                    if not p_cur.requires_grad:
                        continue
                    loss_l2 = loss_l2 + (p_cur - anchor_params[name]).pow(2).mean()

            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                clear_proceed_scales(model)
                iter_after_acc = _accuracy(model, eval_loader, device)
                iter_clear_after_acc = _accuracy(model, clear_guard_loader, device)
                iteration_history.append(
                    {
                        "round": int(round_id),
                        "target_domain": target_domain,
                        "feedback_domain": feedback_domain,
                        "action": f"FB-{action_name}",
                        "adapt_iter": int(step),
                        "loss_total": float(loss.detach().item()),
                        "loss_t": float(loss_t.detach().item()),
                        "loss_src": float(loss_src.detach().item()),
                        "loss_l2": float(loss_l2.detach().item()),
                        "iter_after_acc": float(iter_after_acc),
                        "iter_clear_after_acc": float(iter_clear_after_acc),
                        "delta_norm": 0.0,
                        "rollback": 0,
                    }
                )
            if step >= num_steps:
                break
    clear_proceed_scales(model)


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
    return model


def _mean_scale_shift(scales: Dict[str, tuple]) -> float:
    total = 0.0
    count = 0
    for alpha, beta in scales.values():
        total += float((alpha - 1.0).abs().mean().item())
        total += float((beta - 1.0).abs().mean().item())
        count += 2
    return total / max(count, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "proceed-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)
    proceed_ckpt = os.environ.get("DA_PROCEED_CKPT", PROCEED_CKPT_DEFAULT)

    if not os.path.exists(proceed_ckpt):
        raise FileNotFoundError(
            f"PROCEED adapter checkpoint not found: {proceed_ckpt}\n"
            "Please run pretrain_proceed_adapter_da.py first."
        )

    use_source_replay = os.environ.get("DA_USE_SOURCE_REPLAY", "1") == "1"
    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "2048"))
    source_replay_bs = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", "32"))
    lambda_src = float(os.environ.get("DA_LAMBDA_SRC", "0.7"))
    lambda_l2 = float(os.environ.get("DA_LAMBDA_L2", "1e-4"))
    pseudo_thresh = float(os.environ.get("DA_PSEUDO_THRESH", "0.70"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    fb_action = os.environ.get("DA_PROCEED_FB_ACTION", "A2")
    fb_steps = int(os.environ.get("DA_PROCEED_FB_STEPS", os.environ.get("DA_A2_STEPS", "30")))
    concept_batches = int(os.environ.get("DA_PROCEED_CONCEPT_BATCHES", "2"))

    model = _load_source_model(source_ckpt, device=device)
    adapter_state = torch.load(proceed_ckpt, map_location="cpu")
    proceed_cfg = adapter_state["config"]
    last_n_blocks = int(proceed_cfg["last_n_blocks"])
    layer_specs, wrapped_layers = wrap_vit_with_proceed(model, last_n_blocks=last_n_blocks, include_classifier=True)

    input_dim = int(proceed_cfg["input_dim"])
    concept_dim = int(proceed_cfg["concept_dim"])
    encoder_hidden = int(proceed_cfg["encoder_hidden"])
    bottleneck = int(proceed_cfg["bottleneck"])
    prev_encoder = ProceedConceptEncoder(input_dim=input_dim, concept_dim=concept_dim, hidden_dim=encoder_hidden).to(device)
    curr_encoder = ProceedConceptEncoder(input_dim=input_dim, concept_dim=concept_dim, hidden_dim=encoder_hidden).to(device)
    adapter = ProceedAdapter(layer_specs=layer_specs, concept_dim=concept_dim, bottleneck_dim=bottleneck).to(device)
    prev_encoder.load_state_dict(adapter_state["prev_encoder"])
    curr_encoder.load_state_dict(adapter_state["curr_encoder"])
    adapter.load_state_dict(adapter_state["adapter"])
    prev_encoder.eval()
    curr_encoder.eval()
    adapter.eval()
    for module in [prev_encoder, curr_encoder, adapter]:
        for p in module.parameters():
            p.requires_grad = False

    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    source_replay_iter = None
    if use_source_replay:
        src_loader = _build_source_replay_loader(
            root=source_root,
            n_samples=source_replay_samples,
            bs=source_replay_bs,
            workers=workers,
            seed=2027,
        )
        source_replay_iter = _infinite_iterator(src_loader)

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

    prev_train_loader: Optional[DataLoader] = None
    prev_domain_name: Optional[str] = None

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

        monitor.start()
        t0 = time.time()
        clear_proceed_scales(model)
        if prev_train_loader is not None and fb_steps > 0:
            _feedback_adapt(
                model=model,
                feedback_loader=prev_train_loader,
                eval_loader=eval_loader,
                clear_guard_loader=clear_guard_loader,
                device=device,
                action_name=fb_action,
                num_steps=fb_steps,
                lr=lr,
                source_replay_iter=source_replay_iter,
                lambda_src=lambda_src,
                anchor_params=anchor_params,
                lambda_l2=lambda_l2,
                pseudo_thresh=pseudo_thresh,
                iter_eval_every=iter_eval_every,
                round_id=rid,
                target_domain=domain_name,
                feedback_domain=prev_domain_name or "None",
                iteration_history=iteration_history,
            )

        base_before_acc = _accuracy(model, eval_loader, device)
        clear_before = _accuracy(model, clear_guard_loader, device)
        after_acc = base_before_acc
        clear_after = clear_before
        rollback = 0
        proactive_applied = 0
        delta_norm = 0.0
        scale_shift = 0.0

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "feedback_domain": prev_domain_name or "None",
                "action": "PROCEED-base",
                "adapt_iter": 0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(base_before_acc),
                "iter_clear_after_acc": float(clear_before),
                "delta_norm": 0.0,
                "rollback": 0,
            }
        )

        if prev_train_loader is not None:
            with torch.no_grad():
                delta, _c_prev, _c_curr = compute_window_delta(
                    model=model,
                    prev_loader=prev_train_loader,
                    curr_loader=train_loader,
                    prev_encoder=prev_encoder,
                    curr_encoder=curr_encoder,
                    device=device,
                    max_batches=concept_batches,
                )
                delta_norm = float(delta.norm().item())
                scales = adapter.generate_scales(delta)
                scale_shift = _mean_scale_shift(scales)
                apply_proceed_scales(wrapped_layers, scales)
                proactive_applied = 1
                after_acc = _accuracy_with_current_scales(model, eval_loader, device)
                clear_after = _accuracy_with_current_scales(model, clear_guard_loader, device)
                if clear_after < clear_before - clear_guard_max_drop:
                    rollback = 1
                    clear_proceed_scales(model)
                    after_acc = base_before_acc
                    clear_after = clear_before
                    proactive_applied = 0
                    scale_shift = 0.0
                iteration_history.append(
                    {
                        "round": int(rid),
                        "target_domain": domain_name,
                        "feedback_domain": prev_domain_name,
                        "action": "PROCEED",
                        "adapt_iter": -1,
                        "loss_total": 0.0,
                        "loss_t": 0.0,
                        "loss_src": 0.0,
                        "loss_l2": 0.0,
                        "iter_after_acc": float(after_acc),
                        "iter_clear_after_acc": float(clear_after),
                        "delta_norm": float(delta_norm),
                        "rollback": int(rollback),
                    }
                )
        clear_proceed_scales(model)

        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - base_before_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "feedback_domain": prev_domain_name,
            "fb_action": fb_action,
            "fb_steps": int(fb_steps if prev_train_loader is not None else 0),
            "before_acc": float(base_before_acc),
            "after_acc": float(after_acc),
            "delta_acc": float(delta_acc),
            "clear_before_acc": float(clear_before),
            "clear_after_acc": float(clear_after),
            "delta_norm": float(delta_norm),
            "scale_shift_mean": float(scale_shift),
            "proactive_applied": int(proactive_applied),
            "rollback": int(rollback),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} fb={prev_domain_name} "
            f"acc={base_before_acc:.4f}->{after_acc:.4f} delta={delta_norm:.4f}"
        )

        prev_train_loader = train_loader
        prev_domain_name = domain_name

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
        "avg_delta_norm": float(sum(h["delta_norm"] for h in history) / max(len(history), 1)),
        "avg_scale_shift_mean": float(sum(h["scale_shift_mean"] for h in history) / max(len(history), 1)),
        "num_proactive_applied": int(sum(h["proactive_applied"] for h in history)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
