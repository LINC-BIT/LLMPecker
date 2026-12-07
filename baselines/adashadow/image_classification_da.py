"""
AdaShadow-aligned online baseline for image classification.

Reference:
    "Responsive Test-Time Model Adaptation for Mobile Applications via
    Runtime-Efficient Sparse Updates" (AdaShadow)

Alignment to this repository:
1) start from the source-pretrained ViT checkpoint already used by other
   baselines in this directory;
2) inject LoRA into candidate ViT blocks;
3) score block importance with a forward-only assessor on the current
   unlabeled target window;
4) update only the top-k critical blocks with entropy minimization;
5) conservatively integrate the sparse update and protect with the same
   clear-domain rollback guard used by other online baselines here.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence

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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta


def _replace_linear_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            _replace_linear_with_lora(child, rank=rank, alpha=alpha, dropout=dropout)


def _inject_lora(
    model: ViTForImageClassification,
    last_n_blocks: int,
    rank: int,
    alpha: float,
    dropout: float,
) -> List[int]:
    for p in model.parameters():
        p.requires_grad = False
    blocks = model.vit.encoder.layer
    start = max(0, len(blocks) - max(1, last_n_blocks))
    candidate_blocks = list(range(start, len(blocks)))
    for idx in candidate_blocks:
        _replace_linear_with_lora(blocks[idx], rank=rank, alpha=alpha, dropout=dropout)
    return candidate_blocks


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
            "Please run source pretraining first."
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


def _collect_scoring_batch(loader: DataLoader, max_samples: int) -> torch.Tensor:
    xs = []
    total = 0
    for x, _y in loader:
        xs.append(x)
        total += int(x.size(0))
        if total >= max_samples:
            break
    if len(xs) == 0:
        return torch.empty((0, 3, 224, 224))
    x_cat = torch.cat(xs, dim=0)
    return x_cat[:max_samples]


@torch.no_grad()
def _score_candidate_blocks(
    model: ViTForImageClassification,
    x: torch.Tensor,
    candidate_blocks: Sequence[int],
    device: torch.device,
):
    if x.numel() == 0:
        return {int(idx): 0.0 for idx in candidate_blocks}, 0.0
    model.eval()
    x = x.to(device, non_blocking=True)
    out = model(pixel_values=x, output_hidden_states=True)
    logits = out.logits
    hidden_states = out.hidden_states
    probs = torch.softmax(logits, dim=1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
    entropy = entropy / max(math.log(max(probs.size(1), 2)), 1e-6)
    scores = {}
    for idx in candidate_blocks:
        h_in = hidden_states[idx]
        h_out = hidden_states[idx + 1]
        cls_delta = torch.norm(h_out[:, 0, :] - h_in[:, 0, :], dim=1)
        token_delta = torch.norm(h_out - h_in, dim=2).mean(dim=1)
        scores[int(idx)] = float(((0.5 * cls_delta + 0.5 * token_delta) * entropy).mean().item())
    return scores, float(entropy.mean().item())


def _select_blocks(scores: Dict[int, float], sigma: float, explicit_topk: int) -> List[int]:
    if len(scores) == 0:
        return []
    if explicit_topk > 0:
        topk = min(explicit_topk, len(scores))
    else:
        topk = max(1, int(round(len(scores) * sigma)))
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [int(idx) for idx, _score in ordered[:topk]]


def _is_selected_param(name: str, selected_blocks: Sequence[int], train_classifier: bool) -> bool:
    for idx in selected_blocks:
        if name.startswith(f"vit.encoder.layer.{idx}."):
            return True
    if train_classifier and name.startswith("classifier."):
        return True
    return False


def _set_sparse_trainable(model: ViTForImageClassification, selected_blocks: Sequence[int], train_classifier: bool):
    for p in model.parameters():
        p.requires_grad = False
    for idx in selected_blocks:
        block = model.vit.encoder.layer[idx]
        for module in block.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad = True
                module.lora_B.requires_grad = True
    if train_classifier:
        for p in model.classifier.parameters():
            p.requires_grad = True


def _count_selected_params(model: nn.Module, selected_blocks: Sequence[int], train_classifier: bool) -> int:
    total = 0
    for name, p in model.named_parameters():
        if _is_selected_param(name, selected_blocks, train_classifier) and p.requires_grad:
            total += int(p.numel())
    return total


def _integrate_sparse_update(
    model: nn.Module,
    pre_state: Dict[str, torch.Tensor],
    selected_blocks: Sequence[int],
    train_classifier: bool,
    alpha: float,
):
    alpha = float(alpha)
    if alpha >= 1.0:
        return
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not _is_selected_param(name, selected_blocks, train_classifier):
                continue
            prev = pre_state[name].to(p.device)
            p.data.copy_(prev + alpha * (p.data - prev))


def _sparse_entropy_adapt(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    device: torch.device,
    num_steps: int,
    lr: float,
    adapt_bs: int,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    selected_blocks: Sequence[int],
    block_scores: Dict[int, float],
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    adapt_loader = DataLoader(
        train_loader.dataset,
        batch_size=adapt_bs,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    selected_blocks_str = ",".join(str(x) for x in selected_blocks)
    while step < num_steps:
        for x, _ in adapt_loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).logits
            probs = torch.softmax(logits, dim=1)
            loss = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1).mean()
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
                        "action": "AdaShadow",
                        "adapt_iter": int(step),
                        "loss_total": float(loss.detach().item()),
                        "loss_entropy": float(loss.detach().item()),
                        "iter_after_acc": float(iter_after_acc),
                        "iter_clear_after_acc": float(iter_clear_after_acc),
                        "rollback": 0,
                        "num_selected_blocks": int(len(selected_blocks)),
                        "selected_blocks": selected_blocks_str,
                        "mean_block_score": float(np.mean(list(block_scores.values()))) if len(block_scores) > 0 else 0.0,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "adashadow-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))

    adashadow_steps = int(os.environ.get("DA_ADASHADOW_STEPS", "30"))
    adashadow_lr = float(os.environ.get("DA_ADASHADOW_LR", "5e-3"))
    adashadow_sigma = float(os.environ.get("DA_ADASHADOW_SIGMA", "0.33"))
    adashadow_alpha = float(os.environ.get("DA_ADASHADOW_ALPHA", "0.1"))
    adashadow_adapt_bs = int(os.environ.get("DA_ADASHADOW_BATCH_SIZE", "4"))
    adashadow_score_samples = int(os.environ.get("DA_ADASHADOW_SCORE_SAMPLES", "64"))
    adashadow_topk = int(os.environ.get("DA_ADASHADOW_SELECT_TOPK", "0"))
    lora_rank = int(os.environ.get("DA_ADASHADOW_LORA_RANK", "8"))
    lora_alpha = float(os.environ.get("DA_ADASHADOW_LORA_ALPHA", "16"))
    lora_dropout = float(os.environ.get("DA_ADASHADOW_LORA_DROPOUT", "0.0"))
    lora_last_n = int(os.environ.get("DA_ADASHADOW_LAST_N", "12"))
    train_classifier = os.environ.get("DA_ADASHADOW_TRAIN_CLASSIFIER", "1") == "1"

    model = _load_source_model(source_ckpt, device)
    candidate_blocks = _inject_lora(
        model,
        last_n_blocks=lora_last_n,
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
    )
    model.to(device)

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
        score_x = _collect_scoring_batch(train_loader, max_samples=adashadow_score_samples)
        block_scores, window_uncertainty = _score_candidate_blocks(model, score_x, candidate_blocks, device)
        selected_blocks = _select_blocks(block_scores, sigma=adashadow_sigma, explicit_topk=adashadow_topk)
        _set_sparse_trainable(model, selected_blocks=selected_blocks, train_classifier=train_classifier)
        selected_param_count = _count_selected_params(
            model,
            selected_blocks=selected_blocks,
            train_classifier=train_classifier,
        )

        selected_blocks_str = ",".join(str(x) for x in selected_blocks)
        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "AdaShadow",
                "adapt_iter": 0,
                "loss_total": 0.0,
                "loss_entropy": 0.0,
                "iter_after_acc": float(before_acc),
                "iter_clear_after_acc": float(clear_before),
                "rollback": 0,
                "num_selected_blocks": int(len(selected_blocks)),
                "selected_blocks": selected_blocks_str,
                "mean_block_score": float(np.mean(list(block_scores.values()))) if len(block_scores) > 0 else 0.0,
            }
        )

        pre_round_state = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        _sparse_entropy_adapt(
            model=model,
            train_loader=train_loader,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            device=device,
            num_steps=adashadow_steps,
            lr=adashadow_lr,
            adapt_bs=adashadow_adapt_bs,
            iter_eval_every=iter_eval_every,
            round_id=rid,
            domain_name=domain_name,
            selected_blocks=selected_blocks,
            block_scores=block_scores,
            iteration_history=iteration_history,
        )
        _integrate_sparse_update(
            model=model,
            pre_state=pre_round_state,
            selected_blocks=selected_blocks,
            train_classifier=train_classifier,
            alpha=adashadow_alpha,
        )
        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_round_state)
            after_acc = _accuracy(model, eval_loader, device)
            clear_after = _accuracy(model, clear_guard_loader, device)
            rollback = 1
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        if rollback == 1 and len(iteration_history) > 0:
            iteration_history.append(
                {
                    "round": int(rid),
                    "target_domain": domain_name,
                    "action": "AdaShadow",
                    "adapt_iter": int(adashadow_steps),
                    "loss_total": 0.0,
                    "loss_entropy": 0.0,
                    "iter_after_acc": float(after_acc),
                    "iter_clear_after_acc": float(clear_after),
                    "rollback": 1,
                    "num_selected_blocks": int(len(selected_blocks)),
                    "selected_blocks": selected_blocks_str,
                    "mean_block_score": float(np.mean(list(block_scores.values()))) if len(block_scores) > 0 else 0.0,
                }
            )

        delta_acc = after_acc - before_acc
        ordered_scores = sorted(block_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "AdaShadow",
            "action_steps": int(adashadow_steps if rollback == 0 else 0),
            "severity": 0.0,
            "risk_mean": 0.0,
            "uncertainty": float(window_uncertainty),
            "risk_score": 0.0,
            "novelty": 0.0,
            "robust_risk": 0.0,
            "before_acc": float(before_acc),
            "after_acc": float(after_acc),
            "delta_acc": float(delta_acc),
            "clear_before_acc": float(clear_before),
            "clear_after_acc": float(clear_after),
            "rollback": int(rollback),
            "candidate_blocks": ",".join(str(x) for x in candidate_blocks),
            "selected_blocks": selected_blocks_str,
            "num_selected_blocks": int(len(selected_blocks)),
            "selected_param_count": int(selected_param_count),
            "mean_block_score": float(np.mean(list(block_scores.values()))) if len(block_scores) > 0 else 0.0,
            "max_block_score": float(ordered_scores[0][1]) if len(ordered_scores) > 0 else 0.0,
            "selection_sigma": float(adashadow_sigma),
            "integration_alpha": float(adashadow_alpha),
            "adapt_batch_size": int(adashadow_adapt_bs),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action=AdaShadow "
            f"blocks=[{selected_blocks_str}] acc={before_acc:.4f}->{after_acc:.4f} rollback={rollback}"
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
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": int(iter_eval_every),
        "adashadow_steps": int(adashadow_steps),
        "adashadow_lr": float(adashadow_lr),
        "adashadow_sigma": float(adashadow_sigma),
        "adashadow_alpha": float(adashadow_alpha),
        "adashadow_batch_size": int(adashadow_adapt_bs),
        "candidate_block_count": int(len(candidate_blocks)),
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_last_n": int(lora_last_n),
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
