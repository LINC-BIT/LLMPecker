"""
Drift-prediction controller for ASR domain-adaptation rounds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


DEFAULT_PRIOR_PATH = Path('checkpoints/speech_recognition/offline_prior.json')


@dataclass
class ActionConfig:
    name: str
    rho: float
    cost: float
    num_iters: int
    scaling_points: list


ACTION_SPACE: Dict[str, ActionConfig] = {
    'A0': ActionConfig('A0', rho=0.00, cost=0.00, num_iters=0, scaling_points=[]),
    'A1': ActionConfig('A1', rho=0.22, cost=0.12, num_iters=16, scaling_points=[]),
    'A2': ActionConfig('A2', rho=0.48, cost=0.30, num_iters=32, scaling_points=[]),
    'A3': ActionConfig('A3', rho=0.68, cost=0.52, num_iters=64, scaling_points=[]),
}


def fit_offline_prior(path: Path = DEFAULT_PRIOR_PATH) -> None:
    x = np.array(
        [
            [0.08, 0.02, 0.04, 0.20],
            [0.20, 0.04, 0.07, 0.25],
            [0.36, 0.07, 0.12, 0.35],
            [0.52, 0.10, 0.20, 0.45],
            [0.68, 0.13, 0.30, 0.58],
            [0.82, 0.17, 0.38, 0.68],
            [0.92, 0.20, 0.46, 0.76],
        ],
        dtype=np.float32,
    )
    y = np.array([0.01, 0.03, 0.07, 0.13, 0.22, 0.31, 0.40], dtype=np.float32)
    model = GradientBoostingRegressor(random_state=1, n_estimators=120, max_depth=3)
    model.fit(x, y)
    resid = np.abs(model.predict(x) - y)
    prior = {
        'x_train': x.tolist(),
        'y_train': y.tolist(),
        'risk_upper_bias': float(np.quantile(resid, 0.9)),
        'beta_uncertainty': 1.0,
        'tau_delta': 0.10,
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
        self.prior = json.loads(prior_path.read_text(encoding='utf-8'))
        self.model = GradientBoostingRegressor(random_state=1, n_estimators=120, max_depth=3)
        self.model.fit(np.array(self.prior['x_train']), np.array(self.prior['y_train']))
        self.known_domains = {
            'LibriSpeech-clean_speakers',
            'LibriSpeech-speed_perturb',
            'LibriSpeech-vehicle_noise',
            'LibriSpeech-volume_shift',
        }

    def estimate_severity(self, domain_name: str) -> float:
        table = {
            'LibriSpeech-clean_speakers': 0.12,
            'LibriSpeech-speed_perturb': 0.42,
            'LibriSpeech-vehicle_noise': 0.72,
            'LibriSpeech-volume_shift': 0.55,
        }
        return float(table.get(domain_name, 0.60))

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
        lam = float(self.prior['lambda_cost'])
        best_name = min(ACTION_SPACE, key=lambda n: (1.0 - ACTION_SPACE[n].rho) * robust_risk + lam * ACTION_SPACE[n].cost)
        return ACTION_SPACE[best_name]

