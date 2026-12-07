"""Text-classification implementation of the PROCEED online baseline.

It follows PROCEED's two-stage mechanism while keeping the interface shared by
CNN, recurrent, and Transformer classifiers: encode the previous/current
unlabelled windows, map their concept delta to class-wise affine modulation,
and proactively apply that modulation on the next window.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn


CONCEPT_INPUT_DIM = 8  # four logits + four class probabilities


class ProceedConceptEncoder(nn.Module):
    def __init__(self, concept_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CONCEPT_INPUT_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, concept_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProceedTextAdapter(nn.Module):
    """Drift delta -> class-wise logit FiLM coefficients (alpha, beta)."""
    def __init__(self, concept_dim: int = 32, bottleneck: int = 24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(concept_dim, bottleneck), nn.GELU(), nn.Linear(bottleneck, 8))
        # Identity initialization means the source model is initially unchanged.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def generate(self, delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coeff = self.net(delta)
        return coeff[:4] + 1.0, coeff[4:]

    def identity_penalty(self, device: torch.device) -> torch.Tensor:
        alpha, beta = self.generate(torch.zeros(self.net[0].in_features, device=device))
        return (alpha - 1.0).pow(2).mean() + beta.pow(2).mean()


def feature_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.cat([logits, logits.softmax(dim=1)], dim=1)


@torch.no_grad()
def encode_window(model, loader, encoder: ProceedConceptEncoder, device: torch.device, max_batches: int) -> torch.Tensor:
    model.eval(); encoder.eval(); summed = None; total = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch.pop("labels")
        logits = model(**{key: value.to(device) for key, value in batch.items()})
        features = encoder(feature_from_logits(logits))
        summed = features.sum(dim=0) if summed is None else summed + features.sum(dim=0)
        total += features.shape[0]
    if summed is None:
        raise RuntimeError("PROCEED concept encoder received an empty window")
    return summed / float(total)


@torch.no_grad()
def window_delta(model, previous_loader, current_loader, previous_encoder, current_encoder, device, max_batches):
    previous = encode_window(model, previous_loader, previous_encoder, device, max_batches)
    current = encode_window(model, current_loader, current_encoder, device, max_batches)
    return current - previous


def modulate(logits: torch.Tensor, scales: Tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
    if scales is None:
        return logits
    alpha, beta = scales
    return logits * alpha.to(logits) + beta.to(logits)
