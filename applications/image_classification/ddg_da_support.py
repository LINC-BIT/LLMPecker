"""
Shared DDG-DA components for image-classification domain adaptation.

This adapts the core idea of DDG-DA to the current ViT-based streaming setup:
1) summarize recent observed windows as compact concepts,
2) predict a resampling distribution over source-memory samples,
3) estimate a future drift strength for proactive data generation,
4) train a differentiable proxy classifier on the generated distribution.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class DDGRepresentationEncoder(nn.Module):
    def __init__(self, input_dim: int, concept_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, concept_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class DDGGenerator(nn.Module):
    def __init__(
        self,
        history_windows: int,
        concept_dim: int,
        context_hidden: int,
        sample_hidden: int,
    ):
        super().__init__()
        self.history_windows = int(history_windows)
        self.concept_dim = int(concept_dim)
        context_in = self.history_windows * self.concept_dim + self.concept_dim
        self.context_net = nn.Sequential(
            nn.Linear(context_in, context_hidden),
            nn.GELU(),
            nn.Linear(context_hidden, context_hidden),
            nn.GELU(),
        )
        self.sample_net = nn.Sequential(
            nn.Linear(self.history_windows + self.concept_dim + context_hidden, sample_hidden),
            nn.GELU(),
            nn.Linear(sample_hidden, 1),
        )
        self.strength_head = nn.Sequential(
            nn.Linear(context_hidden, sample_hidden),
            nn.GELU(),
            nn.Linear(sample_hidden, 1),
        )

    def encode_context(self, history_concepts: torch.Tensor) -> torch.Tensor:
        if history_concepts.dim() != 2:
            raise ValueError(f"history_concepts must be [K, D], got {tuple(history_concepts.shape)}")
        if history_concepts.shape[0] != self.history_windows:
            raise ValueError(
                f"expected {self.history_windows} history windows, got {history_concepts.shape[0]}"
            )
        delta = history_concepts[-1] - history_concepts[0]
        context_in = torch.cat([history_concepts.reshape(-1), delta], dim=0)
        return self.context_net(context_in)

    def forward(
        self,
        history_concepts: torch.Tensor,
        sample_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if sample_repr.dim() != 2:
            raise ValueError(f"sample_repr must be [N, D], got {tuple(sample_repr.shape)}")
        history_concepts = F.normalize(history_concepts, dim=-1)
        sample_repr = F.normalize(sample_repr, dim=-1)
        context = self.encode_context(history_concepts)
        sims = sample_repr @ history_concepts.T
        context_expand = context.unsqueeze(0).expand(sample_repr.shape[0], -1)
        weight_feat = torch.cat([sims, sample_repr, context_expand], dim=1)
        logits = self.sample_net(weight_feat).squeeze(-1)
        weights = torch.softmax(logits, dim=0)
        strength = torch.sigmoid(self.strength_head(context)).squeeze()
        return weights, strength, logits, sims


def random_drift_augment_batch(x: torch.Tensor, strength: float) -> torch.Tensor:
    strength = float(max(0.0, min(1.0, strength)))
    xa = x.clone()
    if strength <= 0.0:
        return xa
    if torch.rand(()) < 0.5:
        xa = torch.flip(xa, dims=[3])
    brightness = 1.0 + (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * (0.3 + 0.5 * strength)
    offset = (torch.rand((xa.shape[0], 1, 1, 1), device=xa.device) - 0.5) * (0.08 + 0.24 * strength)
    noise = (0.01 + 0.08 * strength) * torch.randn_like(xa)
    xa = xa * brightness + offset + noise
    if strength > 0.35:
        scale = 1.0 - 0.45 * strength
        xa = xa * scale + (1.0 - scale) * xa.mean(dim=1, keepdim=True)
    if strength > 0.65:
        xa = torch.roll(xa, shifts=int(2 * strength), dims=3)
    return xa.clamp(-3.0, 3.0)


@torch.no_grad()
def extract_sample_representation(
    model: nn.Module,
    x: torch.Tensor,
    encoder: DDGRepresentationEncoder,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vit_out = model.vit(pixel_values=x)
    cls = vit_out.last_hidden_state[:, 0, :]
    logits = model.classifier(cls)
    probs = torch.softmax(logits, dim=1)
    repr_in = torch.cat([cls, probs], dim=1)
    sample_repr = encoder(repr_in)
    return sample_repr, cls, probs


@torch.no_grad()
def encode_window_concept(
    model: nn.Module,
    loader,
    encoder: DDGRepresentationEncoder,
    device: torch.device,
    max_batches: int,
) -> torch.Tensor:
    encoder.eval()
    total = 0
    summed = None
    for batch_idx, (x, _y) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        sample_repr, _cls, _probs = extract_sample_representation(model, x, encoder)
        summed = sample_repr.sum(dim=0) if summed is None else summed + sample_repr.sum(dim=0)
        total += sample_repr.shape[0]
    if summed is None or total <= 0:
        raise RuntimeError("DDG window concept encoding received no samples")
    return F.normalize(summed / float(total), dim=0)


def stack_history_concepts(
    history: Sequence[torch.Tensor],
    history_windows: int,
) -> torch.Tensor:
    if len(history) == 0:
        raise ValueError("history must contain at least one concept")
    trimmed = list(history[-history_windows:])
    while len(trimmed) < history_windows:
        trimmed.insert(0, trimmed[0])
    return torch.stack(trimmed, dim=0)


def weighted_ridge_classifier(
    x: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    num_classes: int,
    reg: float,
) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError(f"x must be [N, D], got {tuple(x.shape)}")
    if y.dim() != 1:
        raise ValueError(f"y must be [N], got {tuple(y.shape)}")
    if weights.dim() != 1:
        raise ValueError(f"weights must be [N], got {tuple(weights.shape)}")
    if not (x.shape[0] == y.shape[0] == weights.shape[0]):
        raise ValueError("x, y, weights must share the same first dimension")
    x_aug = torch.cat([x, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)], dim=1)
    y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=x.dtype)
    w = weights / weights.sum().clamp_min(1e-8)
    lhs = x_aug.T @ (x_aug * w.unsqueeze(1))
    eye = torch.eye(lhs.shape[0], device=lhs.device, dtype=lhs.dtype)
    lhs = lhs + float(reg) * eye
    rhs = x_aug.T @ (y_onehot * w.unsqueeze(1))
    return torch.linalg.solve(lhs, rhs)


def apply_ridge_classifier(x: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    x_aug = torch.cat([x, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)], dim=1)
    return x_aug @ beta


def weight_entropy(weights: torch.Tensor) -> torch.Tensor:
    return -(weights * weights.clamp_min(1e-8).log()).sum()


def sample_strength_trajectory(
    history_windows: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    start = torch.rand((), device=device) * 0.45
    velocity = (torch.rand((), device=device) * 0.30) - 0.10
    noise = 0.03 * torch.randn((history_windows + 1,), device=device)
    steps = torch.arange(history_windows + 1, device=device, dtype=torch.float32)
    strengths = (start + velocity * steps + noise).clamp(0.0, 1.0)
    hist = strengths[:-1]
    future = strengths[-1]
    return hist, future


def average_history_delta(history_concepts: torch.Tensor) -> torch.Tensor:
    if history_concepts.shape[0] < 2:
        return torch.zeros_like(history_concepts[0])
    return (history_concepts[1:] - history_concepts[:-1]).mean(dim=0)


def cosine_to_history(sample_repr: torch.Tensor, history_concepts: torch.Tensor) -> torch.Tensor:
    return F.normalize(sample_repr, dim=-1) @ F.normalize(history_concepts, dim=-1).T


def detach_history(history: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    return [h.detach().clone() for h in history]
