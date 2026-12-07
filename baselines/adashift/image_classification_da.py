"""
AdaShift-aligned online baseline for image classification.

Reference:
    "AdaShift: Anti-Collapse and Real-Time Deep Model Evolution for
    Mobile Vision Applications" (IEEE TMC 2025)

Alignment to this repository:
1) Use the source-pretrained ViT as the frozen backbone.
2) Plug lightweight residual adapters into ViT blocks except the first
   shallow block, which stays frozen for environment embedding extraction.
3) Exclude category embeddings for image classification, following the
   paper's image-classification extension; trigger adaptation only by
   environment-embedding distance.
4) When a trigger fires, restore the most confident historical adapter
   state, then run one-epoch entropy-minimization adaptation on the
   uploaded window.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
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


class ParallelFFNAdapter(nn.Module):
    def __init__(self, hidden_dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, hidden_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x)))


class ViTLayerWithAdapter(nn.Module):
    def __init__(self, base_layer: nn.Module, hidden_dim: int, bottleneck: int):
        super().__init__()
        self.base = base_layer
        self.adapter = ParallelFFNAdapter(hidden_dim=hidden_dim, bottleneck=bottleneck)

    def forward(self, hidden_states: torch.Tensor, head_mask=None, output_attentions: bool = False):
        outputs = self.base(hidden_states, head_mask=head_mask, output_attentions=output_attentions)
        layer_output = outputs[0] + self.adapter(outputs[0])
        return (layer_output,) + outputs[1:]


def _inject_adapters(model: ViTForImageClassification, start_block: int, bottleneck: int):
    blocks = model.vit.encoder.layer
    hidden_dim = int(model.config.hidden_size)
    for idx in range(start_block, len(blocks)):
        blocks[idx] = ViTLayerWithAdapter(blocks[idx], hidden_dim=hidden_dim, bottleneck=bottleneck)


def _set_trainable_subset(model: ViTForImageClassification):
    for p in model.parameters():
        p.requires_grad = False
    for module in model.modules():
        if isinstance(module, ParallelFFNAdapter):
            for p in module.parameters():
                p.requires_grad = True
        elif isinstance(module, nn.LayerNorm):
            for p in module.parameters():
                p.requires_grad = True


def _iter_adaptive_named_params(model: nn.Module):
    for name, p in model.named_parameters():
        if p.requires_grad:
            yield name, p


def _extract_adaptive_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in _iter_adaptive_named_params(model)}


def _load_adaptive_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    with torch.no_grad():
        for name, p in _iter_adaptive_named_params(model):
            if name in state:
                p.data.copy_(state[name].to(p.device))


def _count_adaptive_params(model: nn.Module) -> int:
    return int(sum(p.numel() for _name, p in _iter_adaptive_named_params(model)))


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


@torch.no_grad()
def _extract_environment_embedding(model: ViTForImageClassification, x: torch.Tensor) -> torch.Tensor:
    vit_out = model.vit(pixel_values=x, output_hidden_states=True)
    shallow = vit_out.hidden_states[1]
    mean = shallow.mean(dim=1)
    var = shallow.var(dim=1, unbiased=False)
    emb = torch.cat([mean, var], dim=1)
    return emb


def _wasserstein_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    a_sorted = torch.sort(a.reshape(-1).float().cpu()).values
    b_sorted = torch.sort(b.reshape(-1).float().cpu()).values
    n = min(a_sorted.numel(), b_sorted.numel())
    if n == 0:
        return 0.0
    return float(torch.mean(torch.abs(a_sorted[:n] - b_sorted[:n])).item())


def _batch_confidence(model: nn.Module, x: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x).logits
        probs = torch.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
        return float((-ent.mean()).item())


def _make_tensor_loader(x: torch.Tensor, batch_size: int) -> DataLoader:
    dummy = torch.zeros(x.size(0), dtype=torch.long)
    ds = TensorDataset(x.cpu(), dummy)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)


def _adapt_one_epoch(
    model: nn.Module,
    x_window: torch.Tensor,
    device: torch.device,
    lr: float,
    batch_size: int,
):
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return 0.0
    loader = _make_tensor_loader(x_window, batch_size=batch_size)
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    last_loss = 0.0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).logits
        probs = torch.softmax(logits, dim=1)
        loss = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


def _estimate_upload_mb(num_samples: int, c: int = 3, h: int = 224, w: int = 224) -> float:
    return float(num_samples * c * h * w * 4 / (1024.0 * 1024.0))


def _estimate_download_mb(param_count: int) -> float:
    return float(param_count * 4 / (1024.0 * 1024.0))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "adashift-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)

    trigger_window = int(os.environ.get("DA_ADASHIFT_TRIGGER_WINDOW", "8"))
    trigger_th = float(os.environ.get("DA_ADASHIFT_TRIGGER_TH", "0.02"))
    adapter_bottleneck = int(os.environ.get("DA_ADASHIFT_ADAPTER_BOTTLENECK", "64"))
    adapter_lr = float(os.environ.get("DA_ADASHIFT_ADAPTER_LR", "1e-4"))
    max_states = int(os.environ.get("DA_ADASHIFT_MAX_STATES", "20"))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))

    model = _load_source_model(source_ckpt, device)
    _inject_adapters(model, start_block=1, bottleneck=adapter_bottleneck)
    model.to(device)
    _set_trainable_subset(model)
    adaptive_param_count = _count_adaptive_params(model)

    state_bank: List[Dict[str, torch.Tensor]] = [_extract_adaptive_state(model)]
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

    env_hist: Optional[torch.Tensor] = None
    emb_window: Deque[torch.Tensor] = deque(maxlen=trigger_window)
    x_window: Deque[torch.Tensor] = deque(maxlen=trigger_window)
    batches_since_trigger = trigger_window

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
        pre_round_state = deepcopy(model.state_dict())

        num_requests = 0
        num_restores = 0
        total_upload_mb = 0.0
        total_download_mb = 0.0
        request_distances: List[float] = []
        request_confidences: List[float] = []
        last_loss = 0.0

        t0 = time.time()
        monitor.start()
        for x, _y in train_loader:
            x = x.to(device, non_blocking=True)
            emb = _extract_environment_embedding(model, x).mean(dim=0).detach().cpu()
            emb_window.append(emb)
            x_window.append(x.detach().cpu())
            batches_since_trigger += 1

            if len(emb_window) < trigger_window:
                continue

            emb_cur = torch.stack(list(emb_window), dim=0).mean(dim=0)
            dis_e = float("inf") if env_hist is None else _wasserstein_1d(emb_cur, env_hist)
            triggered = env_hist is None or (dis_e > trigger_th and batches_since_trigger >= trigger_window)
            if not triggered:
                continue

            upload_x = torch.cat(list(x_window), dim=0)
            total_upload_mb += _estimate_upload_mb(upload_x.size(0))
            request_distances.append(0.0 if not np.isfinite(dis_e) else dis_e)

            best_state_idx = 0
            best_conf = float("-inf")
            upload_x_dev = upload_x.to(device, non_blocking=True)
            for s_idx, state in enumerate(state_bank):
                _load_adaptive_state(model, state)
                conf = _batch_confidence(model, upload_x_dev)
                if conf > best_conf:
                    best_conf = conf
                    best_state_idx = s_idx
            request_confidences.append(best_conf)
            _load_adaptive_state(model, state_bank[best_state_idx])
            if best_state_idx != len(state_bank) - 1:
                num_restores += 1

            last_loss = _adapt_one_epoch(model, upload_x, device, adapter_lr, bs)
            total_download_mb += _estimate_download_mb(adaptive_param_count)
            num_requests += 1
            batches_since_trigger = 0
            env_hist = emb_cur

            new_state = _extract_adaptive_state(model)
            if len(state_bank) < max_states:
                state_bank.append(new_state)
            else:
                state_bank = [state_bank[0]] + state_bank[2:] + [new_state]

            iteration_history.append(
                {
                    "round": int(rid),
                    "target_domain": domain_name,
                    "action": "AdaShift-req",
                    "adapt_iter": int(num_requests),
                    "trigger_distance": float(request_distances[-1]),
                    "trigger_threshold": float(trigger_th),
                    "selected_state_idx": int(best_state_idx),
                    "confidence": float(best_conf),
                    "loss_total": float(last_loss),
                    "iter_after_acc": float(_accuracy(model, eval_loader, device)),
                    "iter_clear_after_acc": float(_accuracy(model, clear_guard_loader, device)),
                    "rollback": 0,
                }
            )

        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_round_state)
            state_bank[-1] = _extract_adaptive_state(model)
            after_acc = _accuracy(model, eval_loader, device)
            clear_after = _accuracy(model, clear_guard_loader, device)
            rollback = 1

        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "AdaShift",
            "action_steps": int(num_requests),
            "num_requests": int(num_requests),
            "num_restores": int(num_restores),
            "trigger_window": int(trigger_window),
            "trigger_threshold": float(trigger_th),
            "mean_trigger_distance": float(np.mean(request_distances)) if len(request_distances) > 0 else 0.0,
            "mean_confidence": float(np.mean(request_confidences)) if len(request_confidences) > 0 else 0.0,
            "state_bank_size": int(len(state_bank)),
            "upload_mb": float(total_upload_mb),
            "download_mb": float(total_download_mb),
            "before_acc": float(before_acc),
            "after_acc": float(after_acc),
            "delta_acc": float(delta_acc),
            "clear_before_acc": float(clear_before),
            "clear_after_acc": float(clear_after),
            "rollback": int(rollback),
            "last_loss": float(last_loss),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} req={num_requests} restores={num_restores} "
            f"acc={before_acc:.4f}->{after_acc:.4f}"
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
        "avg_num_requests": float(sum(h["num_requests"] for h in history) / max(len(history), 1)),
        "total_upload_mb": float(sum(h["upload_mb"] for h in history)),
        "total_download_mb": float(sum(h["download_mb"] for h in history)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "adaptive_param_count": int(adaptive_param_count),
        "adapter_bottleneck": int(adapter_bottleneck),
        "max_states": int(max_states),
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
