"""Learn baseline, scaled-inference, and post-retraining accuracy trajectories."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AccuracyPredictor(nn.Module):
    def __init__(self, feature_count, max_period, bounded_below=True):
        super().__init__()
        self.max_period = max_period
        self.bounded_below = bounded_below
        self.register_buffer("center", torch.zeros(feature_count))
        self.register_buffer("scale", torch.ones(feature_count))
        self.network = nn.Sequential(
            nn.Linear(feature_count + 3, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 6),
        )

    def forward(self, rows):
        features = (rows[:, :-3] - self.center) / self.scale
        values = self.network(torch.cat([features, rows[:, -3:] / self.max_period], dim=1))
        means = values[:, :3].sigmoid() if self.bounded_below else 1 - F.softplus(values[:, :3])
        return means, F.softplus(values[:, 3:]) + 1e-4

    def fit(self, x, y, epochs):
        rows = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        targets = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        self.center.copy_(rows[:, :-3].mean(0))
        self.scale.copy_(rows[:, :-3].std(0, unbiased=False).clamp_min(1e-3))
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.005)
        self.train()
        for _ in range(epochs):
            for batch in torch.randperm(len(rows)).split(128):
                mean, variance = self(rows[batch])
                # The updated-model trajectory starts at window completion.
                loss = F.gaussian_nll_loss(mean, torch.nan_to_num(targets[batch]), variance, reduction="none")
                loss = loss[targets[batch].isfinite()].mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    @torch.no_grad()
    def estimate(self, rows, passes=12):
        self.train()  # Keep dropout on for epistemic uncertainty.
        rows = torch.as_tensor(np.asarray(rows), dtype=torch.float32)
        means, noise = zip(*(self(rows) for _ in range(passes)))
        means = torch.stack(means)
        self.eval()
        return (means.mean(0).numpy(), torch.stack(noise).mean(0).numpy(),
                means.var(0, unbiased=False).numpy())

    def update_from_residual(self, features, accuracy):
        rows = torch.tensor([list(features) + [0, 0, 0]], dtype=torch.float32)
        self.eval()
        mean, _ = self(rows)
        optimizer = torch.optim.SGD(self.parameters(), lr=0.005)
        optimizer.zero_grad()
        (mean[0, 0] - accuracy).square().backward()
        optimizer.step()


def rows_for(features, offsets, window):
    return [list(features) + [offset, window.start, window.duration] for offset in offsets]


def uncertainty_components(predictor, rows):
    means, aleatoric, epistemic = predictor.estimate(rows)
    return means, aleatoric, epistemic


def calibration(predictor, x, y, tolerance):
    """Normalize both variances and calibrate a one-sided 95% upper MAE bound.

    Each row has a historical replay ID. Average within each replay before
    estimating the standard error so adjacent offsets are not separate trials.
    """
    from scipy.stats import t

    rows, replay_ids = x
    mean, aleatoric, epistemic = uncertainty_components(predictor, rows)
    targets = np.asarray(y)
    valid = np.isfinite(targets)
    errors = np.abs(mean - targets)
    combined = np.stack([aleatoric, epistemic], axis=-1)
    lo = combined[valid].min(axis=0)
    hi = np.maximum(combined[valid].max(axis=0), lo + 1e-8)
    normalized = np.clip((combined - lo) / (hi - lo), 0, 1)
    replay_ids = np.asarray(replay_ids)
    best = None
    for weight in (0.25, 0.5, 0.75):
        uncertainty = normalized @ [weight, 1 - weight]
        # Select a threshold from a conservative upper error bound for each
        # admitted prefix, so the final accepted prefix is also reliable.
        accepted, bounds = -1.0, []
        for threshold in sorted(set(np.quantile(uncertainty[valid], np.linspace(0, 1, 21)))):
            use = valid & (uncertainty <= threshold)
            samples = [errors[use & (replay_ids == i)[:, None]].mean() for i in np.unique(replay_ids)
                       if np.any(use & (replay_ids == i)[:, None])]
            if len(samples) < 2:
                continue
            upper = np.mean(samples) + t.ppf(0.95, len(samples) - 1) * np.std(samples, ddof=1) / np.sqrt(len(samples))
            if upper > tolerance:
                break
            accepted = float(threshold)
            bounds.append(float(upper))
        candidate = (accepted, weight, max(bounds, default=None))
        if best is None or candidate[0] > best[0]:
            best = candidate
    threshold, weight, bound = best
    return {"lo": lo.tolist(), "hi": hi.tolist(), "threshold": threshold, "weight": weight,
            "mae_upper_bound": bound, "tolerance": tolerance}


def combined_uncertainty(aleatoric, epistemic, calibration):
    lo, hi = np.asarray(calibration["lo"]), np.asarray(calibration["hi"])
    weight = calibration["weight"]
    variance = np.stack([aleatoric, epistemic], axis=-1)
    return np.clip((variance - lo) / (hi - lo), 0, 1) @ [weight, 1 - weight]
