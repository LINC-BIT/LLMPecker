"""
MCD-DD aligned online baseline for image classification.

Reference:
    "Online Drift Detection with Maximum Concept Discrepancy" (KDD 2024)

Alignment to this repository:
1) Each streaming round is treated as one sub-window in the target stream.
2) A lightweight MCD-DD detector is trained on recent round-level CLS features.
3) When drift is detected, reuse the repository's online unsupervised adaptation
   kernel (pseudo labels + source replay + parameter anchoring).
4) Results follow the same logging/output convention as other baselines here.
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


class MCDEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MCDDriftDetector:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        lr: float,
        epochs: int,
        k: int,
        m: int,
        eps_small: float,
        eps_big: float,
        temperature: float,
        lamb: float,
        percentile: float,
        device: torch.device,
    ):
        self.model = MCDEncoder(input_size=input_size, hidden_size=hidden_size, output_size=output_size).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = int(epochs)
        self.k = int(k)
        self.m = int(m)
        self.eps_small = float(eps_small)
        self.eps_big = float(eps_big)
        self.temperature = float(temperature)
        self.lamb = float(lamb)
        self.percentile = float(percentile)
        self.device = device

    def _generate_samples(self, sub_win_data: torch.Tensor) -> torch.Tensor:
        sub_win_size = sub_win_data.size(0)
        if sub_win_size <= 0:
            raise ValueError("sub-window has no features for MCD-DD.")
        indices = torch.randint(0, sub_win_size, (self.m * self.k,))
        samples = sub_win_data[indices].clone().detach().requires_grad_(True)
        return samples.view(self.k, self.m, -1).to(self.device)

    @staticmethod
    def _compute_positive_loss(embeddings: torch.Tensor):
        diff = embeddings.unsqueeze(1) - embeddings.unsqueeze(0)
        norm_diff = torch.norm(diff, p=2, dim=2)
        mask = torch.triu(torch.ones_like(norm_diff), diagonal=1).bool()
        masked = norm_diff.masked_select(mask)
        return masked.mean(), masked

    @staticmethod
    def _compute_negative_loss(embeddings1: torch.Tensor, embeddings2: torch.Tensor):
        diff = embeddings1.unsqueeze(1) - embeddings2.unsqueeze(0)
        norm_diff = torch.norm(diff, p=2, dim=2)
        mask = torch.eye(norm_diff.size(0), dtype=torch.bool, device=norm_diff.device)
        masked = norm_diff.masked_select(~mask)
        return masked.mean()

    def _contrastive_loss(self, pos_losses: List[torch.Tensor], neg_losses: List[torch.Tensor]) -> torch.Tensor:
        exp_pos = torch.exp(torch.stack(pos_losses) / max(self.temperature, 1e-6))
        exp_neg = torch.exp(torch.stack(neg_losses) / max(self.temperature, 1e-6))
        numerator = exp_pos.sum()
        denominator = numerator + exp_neg.sum()
        return torch.log(numerator / denominator)

    @staticmethod
    def _gradient_penalty(samples: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        gradients = torch.autograd.grad(
            outputs=output,
            inputs=samples,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.reshape(gradients.size(0), -1)
        gradients_norm = torch.sqrt(torch.sum(gradients ** 2, dim=1) + 1e-12)
        return ((gradients_norm - 1.0) ** 2).mean()

    def train_window(self, sub_windows: List[torch.Tensor]) -> float:
        self.model.train()
        sub_samples = [self._generate_samples(sw) for sw in sub_windows]
        for _ in range(self.epochs):
            pos_losses: List[torch.Tensor] = []
            weak_neg_losses: List[torch.Tensor] = []
            gp_ref_samples = None
            gp_ref_output = None

            for samples in sub_samples:
                embeddings = self.model(samples)
                embeddings_mean = embeddings.mean(dim=1)
                pos_loss, _ = self._compute_positive_loss(embeddings_mean)
                pos_losses.append(pos_loss)

                unchanged = samples[: self.k // 2]
                altered = samples[self.k // 2 :].clone() + torch.normal(
                    mean=0.0,
                    std=self.eps_small,
                    size=samples[self.k // 2 :].shape,
                    device=self.device,
                )
                emb_unchanged = self.model(unchanged).mean(dim=1)
                emb_altered = self.model(altered).mean(dim=1)
                weak_neg_losses.append(self._compute_negative_loss(emb_unchanged, emb_altered))

                gp_ref_samples = samples
                gp_ref_output = embeddings

            first_samples = sub_samples[0]
            last_samples = sub_samples[-1]
            last_altered = last_samples.clone() + torch.normal(
                mean=0.0,
                std=self.eps_big,
                size=last_samples.shape,
                device=self.device,
            )
            emb_first = self.model(first_samples).mean(dim=1)
            emb_last = self.model(last_altered).mean(dim=1)
            strong_neg_loss = self._compute_negative_loss(emb_first, emb_last)

            gp = self._gradient_penalty(gp_ref_samples, gp_ref_output)
            total_loss = self._contrastive_loss(pos_losses, weak_neg_losses + [strong_neg_loss]) + self.lamb * gp

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            self.optimizer.step()

        with torch.no_grad():
            self.model.eval()
            all_pos = []
            for sw in sub_windows:
                samples = self._generate_samples(sw)
                embeddings = self.model(samples).mean(dim=1)
                _, pos = self._compute_positive_loss(embeddings)
                all_pos.append(pos)
            threshold = torch.quantile(torch.cat(all_pos), self.percentile)
        return float(threshold.item())

    @torch.no_grad()
    def test_window(self, sub_windows: List[torch.Tensor]) -> List[float]:
        self.model.eval()
        embeddings = []
        for sw in sub_windows:
            samples = self._generate_samples(sw)
            embeddings.append(self.model(samples).mean(dim=1))
        last_embedding = embeddings[-1]
        distances = []
        for emb in embeddings[:-1]:
            distances.append(float(self._compute_negative_loss(emb, last_embedding).item()))
        return distances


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


def _sample_indices(total_n: int, n: int, seed: int):
    n = min(n, total_n)
    rng = np.random.RandomState(seed)
    return rng.choice(total_n, size=n, replace=False).tolist()


def _build_window_bundle(domain: str, train_n: int, eval_n: int, bs: int, workers: int, seed: int):
    train_tfm, eval_tfm = _build_tfms()
    droot = os.path.join(STREAM_ROOT, domain)
    train_ds_full = ImageFolder(droot, transform=train_tfm)
    eval_ds_full = ImageFolder(droot, transform=eval_tfm)
    train_idx = _sample_indices(len(train_ds_full), train_n, seed)
    eval_idx = _sample_indices(len(eval_ds_full), eval_n, seed + 13)
    train_loader = DataLoader(
        Subset(train_ds_full, train_idx),
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
    )
    detect_loader = DataLoader(
        Subset(eval_ds_full, train_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        Subset(eval_ds_full, eval_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, detect_loader, eval_loader


def _build_source_replay_loader(root: str, n_samples: int, bs: int, workers: int, seed: int):
    train_tfm, _ = _build_tfms()
    ds_full = ImageFolder(root, transform=train_tfm)
    ds = Subset(ds_full, _sample_indices(len(ds_full), n_samples, seed))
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


def _freeze_for_action(model: nn.Module, action_name: str):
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
        blocks = []
    for blk in blocks:
        for p in blk.parameters():
            p.requires_grad = True


def _unsupervised_adapt(
    model: nn.Module,
    train_loader: DataLoader,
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
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    round_id: int,
    domain_name: str,
    drift_score: float,
    drift_threshold: float,
    iteration_history: List[Dict],
):
    if action_name == "A0" or num_steps <= 0:
        return
    _freeze_for_action(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for x, _ in train_loader:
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
                iter_after_acc = _accuracy(model, eval_loader, device)
                iter_clear_after_acc = _accuracy(model, clear_guard_loader, device)
                iteration_history.append(
                    {
                        "round": int(round_id),
                        "target_domain": domain_name,
                        "action": action_name,
                        "adapt_iter": int(step),
                        "drift_score": float(drift_score),
                        "drift_threshold": float(drift_threshold),
                        "loss_total": float(loss.detach().item()),
                        "loss_t": float(loss_t.detach().item()),
                        "loss_src": float(loss_src.detach().item()),
                        "loss_l2": float(loss_l2.detach().item()),
                        "iter_after_acc": float(iter_after_acc),
                        "iter_clear_after_acc": float(iter_clear_after_acc),
                        "rollback": 0,
                    }
                )
            if step >= num_steps:
                break


def _build_action_steps(action_name: str) -> int:
    table = {
        "A0": int(os.environ.get("DA_A0_STEPS", "0")),
        "A1": int(os.environ.get("DA_A1_STEPS", "12")),
        "A2": int(os.environ.get("DA_A2_STEPS", "30")),
        "A3": int(os.environ.get("DA_A3_STEPS", "60")),
    }
    return int(table[action_name])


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
def _extract_window_features(model: ViTForImageClassification, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    feats = []
    for x, _y in loader:
        x = x.to(device, non_blocking=True)
        out = model.vit(pixel_values=x)
        feat = out.last_hidden_state[:, 0, :]
        feat = F.normalize(feat, dim=1)
        feats.append(feat.detach().cpu())
    if len(feats) == 0:
        return torch.empty((0, model.config.hidden_size), dtype=torch.float32)
    return torch.cat(feats, dim=0).float()


def _choose_action(detected: bool, ratio: float) -> str:
    if not detected:
        return "A0"
    a3_th = float(os.environ.get("DA_MCDDD_A3_RATIO", "1.8"))
    a2_th = float(os.environ.get("DA_MCDDD_A2_RATIO", "1.2"))
    if ratio >= a3_th:
        return "A3"
    if ratio >= a2_th:
        return "A2"
    return "A1"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "mcddd-da")
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "4096"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "1024"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)

    use_source_replay = os.environ.get("DA_USE_SOURCE_REPLAY", "1") == "1"
    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "2048"))
    source_replay_bs = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", "32"))
    lambda_src = float(os.environ.get("DA_LAMBDA_SRC", "0.7"))
    lambda_l2 = float(os.environ.get("DA_LAMBDA_L2", "1e-4"))
    pseudo_thresh = float(os.environ.get("DA_PSEUDO_THRESH", "0.70"))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "5"))

    mcddd_subwins = int(os.environ.get("DA_MCDDD_SUBWINDOW_NUM", "4"))
    mcddd_m = int(os.environ.get("DA_MCDDD_M", "30"))
    mcddd_k = int(os.environ.get("DA_MCDDD_K", "10"))
    mcddd_epochs = int(os.environ.get("DA_MCDDD_EPOCHS", "1"))
    mcddd_lr = float(os.environ.get("DA_MCDDD_LR", "0.005"))
    mcddd_hidden = int(os.environ.get("DA_MCDDD_HIDDEN_SIZE", "200"))
    mcddd_output = int(os.environ.get("DA_MCDDD_OUTPUT_SIZE", "150"))
    mcddd_eps_small = float(os.environ.get("DA_MCDDD_EPS_SMALL", "0.05"))
    mcddd_eps_big = float(os.environ.get("DA_MCDDD_EPS_BIG", "0.25"))
    mcddd_temperature = float(os.environ.get("DA_MCDDD_TEMPERATURE", "0.1"))
    mcddd_percentile = float(os.environ.get("DA_MCDDD_PERCENTILE", "0.95"))
    mcddd_lamb = float(os.environ.get("DA_MCDDD_LAMB", "1.0"))

    model = _load_source_model(source_ckpt, device)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    detector = MCDDriftDetector(
        input_size=int(model.config.hidden_size),
        hidden_size=mcddd_hidden,
        output_size=mcddd_output,
        lr=mcddd_lr,
        epochs=mcddd_epochs,
        k=mcddd_k,
        m=mcddd_m,
        eps_small=mcddd_eps_small,
        eps_big=mcddd_eps_big,
        temperature=mcddd_temperature,
        lamb=mcddd_lamb,
        percentile=mcddd_percentile,
        device=device,
    )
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

    _, _, clear_guard_loader = _build_window_bundle(
        domain="clear",
        train_n=min(train_samples, 2048),
        eval_n=int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(1024, eval_samples)))),
        bs=bs,
        workers=workers,
        seed=42,
    )

    feature_history: Deque[torch.Tensor] = deque(maxlen=mcddd_subwins)
    threshold_prev: Optional[float] = None

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f"GTSRB-{domain}"
        seed = 1000 + rid
        train_loader, detect_loader, eval_loader = _build_window_bundle(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
        )

        before_acc = _accuracy(model, eval_loader, device)
        clear_before = _accuracy(model, clear_guard_loader, device)
        round_features = _extract_window_features(model, detect_loader, device)
        feature_history.append(round_features)

        detected = False
        drift_score = 0.0
        drift_score_max = 0.0
        ratio = 0.0
        window_ready = len(feature_history) == mcddd_subwins

        if window_ready and threshold_prev is not None:
            distances = detector.test_window(list(feature_history))
            if len(distances) > 0:
                drift_score = float(distances[-1])
                drift_score_max = float(max(distances))
                ratio = float(drift_score / max(threshold_prev, 1e-6))
                detected = drift_score > threshold_prev

        action_name = _choose_action(detected=detected, ratio=ratio)
        action_steps = _build_action_steps(action_name)

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": action_name,
                "adapt_iter": 0,
                "drift_score": float(drift_score),
                "drift_threshold": float(threshold_prev or 0.0),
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
        _unsupervised_adapt(
            model=model,
            train_loader=train_loader,
            device=device,
            action_name=action_name,
            num_steps=action_steps,
            lr=lr,
            source_replay_iter=source_replay_iter,
            lambda_src=lambda_src,
            anchor_params=anchor_params,
            lambda_l2=lambda_l2,
            pseudo_thresh=pseudo_thresh,
            iter_eval_every=iter_eval_every,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            round_id=rid,
            domain_name=domain_name,
            drift_score=drift_score,
            drift_threshold=float(threshold_prev or 0.0),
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
                    "action": action_name,
                    "adapt_iter": -1,
                    "drift_score": float(drift_score),
                    "drift_threshold": float(threshold_prev or 0.0),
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

        threshold_next = threshold_prev
        if window_ready:
            threshold_next = detector.train_window(list(feature_history))
        threshold_prev = threshold_next

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": action_name,
            "action_steps": int(action_steps),
            "mcddd_ready": int(window_ready and threshold_prev is not None),
            "mcddd_detected": int(detected),
            "mcddd_subwindows": int(len(feature_history)),
            "drift_score": float(drift_score),
            "drift_score_max": float(drift_score_max),
            "drift_threshold_prev": float(0.0 if threshold_next is None else (threshold_prev if threshold_prev is not None else 0.0)),
            "drift_ratio": float(ratio),
            "before_acc": float(before_acc),
            "after_acc": float(after_acc),
            "delta_acc": float(delta_acc),
            "clear_before_acc": float(clear_before),
            "clear_after_acc": float(clear_after),
            "rollback": int(rollback),
            "retraining_time_s": float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} detect={int(detected)} action={action_name} "
            f"score={drift_score:.4f} th={float(threshold_prev or 0.0):.4f} "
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
        "num_detected_rounds": int(sum(h["mcddd_detected"] for h in history)),
        "avg_drift_ratio": float(sum(h["drift_ratio"] for h in history) / max(len(history), 1)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "mcddd_subwindow_num": int(mcddd_subwins),
        "mcddd_m": int(mcddd_m),
        "mcddd_k": int(mcddd_k),
        "mcddd_epochs": int(mcddd_epochs),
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
