from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class DDGRepresentationEncoder(nn.Module):
    def __init__(self, input_dim: int, concept_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, concept_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class DDGGenerator(nn.Module):
    def __init__(self, history_windows: int, concept_dim: int, context_hidden: int, sample_hidden: int):
        super().__init__()
        self.history_windows = int(history_windows)
        self.concept_dim = int(concept_dim)
        context_in = self.history_windows * self.concept_dim + self.concept_dim
        self.context_net = nn.Sequential(
            nn.Linear(context_in, context_hidden), nn.GELU(), nn.Linear(context_hidden, context_hidden), nn.GELU()
        )
        self.sample_net = nn.Sequential(
            nn.Linear(self.history_windows + self.concept_dim + context_hidden, sample_hidden), nn.GELU(), nn.Linear(sample_hidden, 1)
        )
        self.strength_head = nn.Sequential(
            nn.Linear(context_hidden, sample_hidden), nn.GELU(), nn.Linear(sample_hidden, 1)
        )

    def encode_context(self, history_concepts: torch.Tensor) -> torch.Tensor:
        if history_concepts.dim() != 2:
            raise ValueError(f'history_concepts must be [K, D], got {tuple(history_concepts.shape)}')
        if history_concepts.shape[0] != self.history_windows:
            raise ValueError(f'expected {self.history_windows} history windows, got {history_concepts.shape[0]}')
        delta = history_concepts[-1] - history_concepts[0]
        context_in = torch.cat([history_concepts.reshape(-1), delta], dim=0)
        return self.context_net(context_in)

    def forward(self, history_concepts: torch.Tensor, sample_repr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if sample_repr.dim() != 2:
            raise ValueError(f'sample_repr must be [N, D], got {tuple(sample_repr.shape)}')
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
    return xa.clamp(-5.0, 5.0)


@torch.no_grad()
def extract_sample_representation(model: nn.Module, batch: dict, encoder: DDGRepresentationEncoder, device: torch.device):
    out = model.backbone.vilt(
        input_ids=batch['input_ids'].to(device, non_blocking=True),
        attention_mask=batch['attention_mask'].to(device, non_blocking=True),
        pixel_values=batch['pixel_values'].to(device, non_blocking=True),
        pixel_mask=batch['pixel_mask'].to(device, non_blocking=True),
        return_dict=True,
    )
    pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
    logits = model.classifier(model.dropout(pooled))
    probs = torch.softmax(logits, dim=1)
    repr_in = torch.cat([pooled, probs], dim=1)
    sample_repr = encoder(repr_in)
    return sample_repr, pooled, probs


@torch.no_grad()
def encode_window_concept(model: nn.Module, loader, encoder: DDGRepresentationEncoder, device: torch.device, max_batches: int):
    encoder.eval()
    total = 0
    summed = None
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        sample_repr, _pooled, _probs = extract_sample_representation(model, batch, encoder, device)
        summed = sample_repr.sum(dim=0) if summed is None else summed + sample_repr.sum(dim=0)
        total += sample_repr.shape[0]
    if summed is None or total <= 0:
        raise RuntimeError('DDG window concept encoding received no samples')
    return F.normalize(summed / float(total), dim=0)


def stack_history_concepts(history: Sequence[torch.Tensor], history_windows: int) -> torch.Tensor:
    if len(history) == 0:
        raise ValueError('history must contain at least one concept')
    trimmed = list(history[-history_windows:])
    while len(trimmed) < history_windows:
        trimmed.insert(0, trimmed[0])
    return torch.stack(trimmed, dim=0)


def weight_entropy(weights: torch.Tensor) -> torch.Tensor:
    return -(weights * weights.clamp_min(1e-8).log()).sum()
