"""
Shared PROCEED-style components for image-classification DA.

This module adapts the core ideas of PROCEED to the current ViT-based
image-classification setting:
1) estimate concept drift between two windows,
2) map the drift to compact layer-wise scaling coefficients,
3) apply the coefficients as proactive parameter modulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _sanitize_key(name: str) -> str:
    return name.replace(".", "__")


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    module = root
    for part in path.split("."):
        module = getattr(module, part)
    return module


def _set_module(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


@dataclass
class LayerSpec:
    key: str
    path: str
    in_features: int
    out_features: int


class ProceedLinear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self._alpha: Optional[torch.Tensor] = None
        self._beta: Optional[torch.Tensor] = None

    def set_scale(self, alpha: torch.Tensor, beta: torch.Tensor) -> None:
        self._alpha = alpha
        self._beta = beta

    def clear_scale(self) -> None:
        self._alpha = None
        self._beta = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._alpha is None or self._beta is None:
            return self.base(x)
        alpha = self._alpha.to(device=x.device, dtype=x.dtype)
        beta = self._beta.to(device=x.device, dtype=x.dtype)
        alpha = alpha.view(*([1] * (x.dim() - 1)), -1)
        beta = beta.view(*([1] * (x.dim() - 1)), -1)
        out = F.linear(x * alpha, self.base.weight, self.base.bias)
        return out * beta


def get_vit_target_linear_paths(model: nn.Module, last_n_blocks: int, include_classifier: bool = True) -> List[str]:
    num_blocks = len(model.vit.encoder.layer)
    start = max(0, num_blocks - max(1, int(last_n_blocks)))
    per_block = [
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ]
    paths: List[str] = []
    for idx in range(start, num_blocks):
        for suffix in per_block:
            paths.append(f"vit.encoder.layer.{idx}.{suffix}")
    if include_classifier:
        paths.append("classifier")
    return paths


def wrap_vit_with_proceed(
    model: nn.Module,
    last_n_blocks: int,
    include_classifier: bool = True,
) -> Tuple[List[LayerSpec], Dict[str, ProceedLinear]]:
    specs: List[LayerSpec] = []
    wrapped: Dict[str, ProceedLinear] = {}
    for path in get_vit_target_linear_paths(model, last_n_blocks=last_n_blocks, include_classifier=include_classifier):
        module = _resolve_module(model, path)
        if not isinstance(module, nn.Linear):
            continue
        wrapper = ProceedLinear(module)
        _set_module(model, path, wrapper)
        key = _sanitize_key(path)
        wrapped[key] = wrapper
        specs.append(
            LayerSpec(
                key=key,
                path=path,
                in_features=int(module.in_features),
                out_features=int(module.out_features),
            )
        )
    return specs, wrapped


def clear_proceed_scales(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, ProceedLinear):
            module.clear_scale()


def apply_proceed_scales(wrapped_layers: Dict[str, ProceedLinear], scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> None:
    for key, module in wrapped_layers.items():
        if key not in scales:
            module.clear_scale()
            continue
        alpha, beta = scales[key]
        module.set_scale(alpha=alpha, beta=beta)


class ProceedConceptEncoder(nn.Module):
    def __init__(self, input_dim: int, concept_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, concept_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProceedAdapter(nn.Module):
    def __init__(self, layer_specs: Iterable[LayerSpec], concept_dim: int, bottleneck_dim: int):
        super().__init__()
        self.layer_specs = list(layer_specs)
        self.shared_in = nn.Linear(concept_dim, bottleneck_dim)
        self.layer_bias = nn.ParameterDict()
        self.layer_out = nn.ModuleDict()
        for spec in self.layer_specs:
            self.layer_bias[spec.key] = nn.Parameter(torch.zeros(bottleneck_dim))
            head = nn.Linear(bottleneck_dim, spec.in_features + spec.out_features)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.layer_out[spec.key] = head

    def generate_scales(self, delta: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        if delta.dim() != 1:
            raise ValueError(f"delta must be 1D, got shape={tuple(delta.shape)}")
        hidden_base = self.shared_in(delta)
        scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for spec in self.layer_specs:
            hidden = torch.sigmoid(hidden_base + self.layer_bias[spec.key])
            coeff = self.layer_out[spec.key](hidden) + 1.0
            alpha = coeff[: spec.in_features]
            beta = coeff[spec.in_features :]
            scales[spec.key] = (alpha, beta)
        return scales

    def identity_penalty(self, device: torch.device) -> torch.Tensor:
        zero = torch.zeros(self.shared_in.in_features, device=device)
        penalty = torch.zeros((), device=device)
        scales = self.generate_scales(zero)
        for alpha, beta in scales.values():
            penalty = penalty + (alpha - 1.0).pow(2).mean() + (beta - 1.0).pow(2).mean()
        return penalty / max(len(scales), 1)


@torch.no_grad()
def forward_cls_and_probs(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    clear_proceed_scales(model)
    vit_out = model.vit(pixel_values=x)
    cls = vit_out.last_hidden_state[:, 0, :]
    logits = model.classifier(cls)
    probs = torch.softmax(logits, dim=1)
    return cls, probs


@torch.no_grad()
def encode_window_concept(
    model: nn.Module,
    loader,
    encoder: ProceedConceptEncoder,
    device: torch.device,
    max_batches: int,
) -> torch.Tensor:
    encoder.eval()
    total = 0
    summed: Optional[torch.Tensor] = None
    for batch_idx, (x, _y) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        cls, probs = forward_cls_and_probs(model, x)
        emb = encoder(torch.cat([cls, probs], dim=1))
        summed = emb.sum(dim=0) if summed is None else summed + emb.sum(dim=0)
        total += emb.shape[0]
    if summed is None or total <= 0:
        raise RuntimeError("window concept encoding received no samples")
    return summed / float(total)


def compute_window_delta(
    model: nn.Module,
    prev_loader,
    curr_loader,
    prev_encoder: ProceedConceptEncoder,
    curr_encoder: ProceedConceptEncoder,
    device: torch.device,
    max_batches: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_prev = encode_window_concept(model, prev_loader, prev_encoder, device=device, max_batches=max_batches)
    c_curr = encode_window_concept(model, curr_loader, curr_encoder, device=device, max_batches=max_batches)
    return c_curr - c_prev, c_prev, c_curr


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
