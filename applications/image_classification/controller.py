"""
Drift-prediction-driven controller for Image-Classification DA rounds.

This module implements a lightweight offline->online controller:
  - offline prior: fit severity->degradation mapping (GBDT surrogate);
  - online risk: predicted degradation + uncertainty + novelty penalty;
  - action selection: minimize expected loss under cost/benefit trade-off.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


DEFAULT_PRIOR_PATH = Path('checkpoints/image_classification/offline_prior.json')


@dataclass
class ActionConfig:
    name: str
    rho: float
    cost: float
    num_iters: int
    scaling_points: list


ACTION_SPACE: Dict[str, ActionConfig] = {
    'A0': ActionConfig('A0', rho=0.00, cost=0.00, num_iters=8, scaling_points=[]),
    'A1': ActionConfig('A1', rho=0.25, cost=0.12, num_iters=32, scaling_points=[]),
    'A2': ActionConfig('A2', rho=0.50, cost=0.28, num_iters=56, scaling_points=[(20, ('s', 1))]),
    'A3': ActionConfig('A3', rho=0.72, cost=0.48, num_iters=88, scaling_points=[(15, ('s', 1)), (45, ('s', 2))]),
}


def fit_offline_prior(path: Path = DEFAULT_PRIOR_PATH) -> None:
    """
    Build a compact prior from pseudo historical points.
    In your final paper run, replace these points with real historical logs.
    """
    # pseudo samples: [severity, drift_slope, recent_fail_rate, gpu_load]
    x = np.array(
        [
            [0.08, 0.02, 0.05, 0.20],
            [0.18, 0.04, 0.08, 0.25],
            [0.30, 0.06, 0.12, 0.35],
            [0.42, 0.08, 0.18, 0.45],
            [0.58, 0.12, 0.25, 0.58],
            [0.72, 0.14, 0.33, 0.66],
            [0.86, 0.17, 0.41, 0.74],
        ],
        dtype=np.float32,
    )
    # pseudo degradation labels
    y = np.array([0.02, 0.04, 0.09, 0.15, 0.24, 0.33, 0.44], dtype=np.float32)

    model = GradientBoostingRegressor(random_state=1, n_estimators=120, max_depth=3)
    model.fit(x, y)
    pred = model.predict(x)
    resid = np.abs(pred - y)
    prior = {
        'coef_importance': model.feature_importances_.tolist(),
        'x_train': x.tolist(),
        'y_train': y.tolist(),
        'risk_upper_bias': float(np.quantile(resid, 0.9)),
        'beta_uncertainty': 1.0,
        'tau_delta': 0.12,
        'tau_novelty': 0.20,
        'lambda_novelty': 0.35,
        'lambda_cost': 0.65,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding='utf-8')


class DriftRiskController:
    def __init__(self, prior_path: Path = DEFAULT_PRIOR_PATH):
        if not prior_path.exists():
            fit_offline_prior(prior_path)
        self.prior_path = prior_path
        self.prior = json.loads(prior_path.read_text(encoding='utf-8'))
        self.model = GradientBoostingRegressor(random_state=1, n_estimators=120, max_depth=3)
        self.model.fit(np.array(self.prior['x_train']), np.array(self.prior['y_train']))
        self.known_domains = {'GTSRB-clear', 'GTSRB-fog', 'GTSRB-rain', 'GTSRB-night'}

    def estimate_severity(self, domain_name: str) -> float:
        # Domain-level base severities (can be replaced by real metric-based estimators).
        table = {
            'GTSRB-clear': 0.10,
            'GTSRB-fog': 0.33,
            'GTSRB-rain': 0.54,
            'GTSRB-night': 0.78,
        }
        return float(table.get(domain_name, 0.55))

    def estimate_novelty(self, domain_name: str, uncertainty: float) -> float:
        unknown = 0.28 if domain_name not in self.known_domains else 0.0
        return float(min(1.0, unknown + 0.4 * uncertainty))

    def predict_risk(self, severity: float, drift_slope: float, recent_fail_rate: float, gpu_load: float) -> Tuple[float, float, float]:
        x = np.array([[severity, drift_slope, recent_fail_rate, gpu_load]], dtype=np.float32)
        mu = float(self.model.predict(x)[0]) + float(self.prior['risk_upper_bias'])
        uncertainty = float(0.25 * severity + 0.20 * abs(drift_slope) + 0.30 * recent_fail_rate + 0.15 * gpu_load)
        risk = (mu + float(self.prior['beta_uncertainty']) * uncertainty) / (float(self.prior['tau_delta']) + 1e-6)
        return mu, uncertainty, float(max(0.0, risk))

    def robust_risk(self, risk: float, novelty: float) -> float:
        return float(risk + float(self.prior['lambda_novelty']) * novelty / (float(self.prior['tau_novelty']) + 1e-6))

    def select_action(self, robust_risk: float) -> ActionConfig:
        best_name = None
        best_loss = 1e9
        lam = float(self.prior['lambda_cost'])
        for name, cfg in ACTION_SPACE.items():
            loss = (1.0 - cfg.rho) * robust_risk + lam * cfg.cost
            if loss < best_loss:
                best_loss = loss
                best_name = name
        return ACTION_SPACE[best_name]
