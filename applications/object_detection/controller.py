"""
Drift-prediction controller for object-detection DA.

This mirrors the classification/segmentation experiments while using detection
window features: image statistics, prediction density, confidence, class
histogram entropy, box geometry, and domain transitions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors


DEFAULT_PRIOR_PATH = Path('checkpoints/object_detection/offline_prior.json')
EPS = 1e-6


@dataclass
class ActionConfig:
    name: str
    rho: float
    cost: float
    num_iters: int
    budget: float
    candidates: List[str]


ACTION_SPACE: Dict[str, ActionConfig] = {
    'A0': ActionConfig('A0', rho=0.00, cost=0.00, num_iters=0, budget=0.0, candidates=[]),
    'A1': ActionConfig('A1', rho=0.20, cost=0.12, num_iters=4, budget=1.0, candidates=['roi_heads']),
    'A2': ActionConfig('A2', rho=0.44, cost=0.28, num_iters=10, budget=2.5, candidates=['roi_heads', 'rpn']),
    'A3': ActionConfig('A3', rho=0.64, cost=0.46, num_iters=18, budget=4.5, candidates=['roi_heads', 'rpn', 'backbone_fpn']),
}

DEFAULT_COMPONENT_PRIORS = {
    'roi_heads': {'gain': 0.035, 'cost': 1.00},
    'rpn': {'gain': 0.045, 'cost': 1.35},
    'backbone_fpn': {'gain': 0.050, 'cost': 2.10},
}

FEATURE_NAMES = [
    'img_mean_r', 'img_mean_g', 'img_mean_b', 'img_std_r', 'img_std_g', 'img_std_b',
    'pred_boxes_per_img', 'pred_confidence', 'pred_score_std', 'class_hist_entropy',
    'box_area_mean', 'box_area_std', 'aspect_mean', 'aspect_std',
]


def _as_2d(rows: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _make_synthetic_prior() -> Dict[str, object]:
    severity = np.array([0.00, 0.10, 0.24, 0.38, 0.54, 0.72, 0.90], dtype=np.float32)
    drift_slope = np.array([0.00, 0.03, 0.07, 0.10, 0.14, 0.18, 0.22], dtype=np.float32)
    uncertainty = np.array([0.05, 0.06, 0.09, 0.12, 0.16, 0.21, 0.26], dtype=np.float32)
    novelty = np.array([0.00, 0.02, 0.05, 0.09, 0.14, 0.22, 0.32], dtype=np.float32)
    risk_y = np.array([0.00, 0.01, 0.03, 0.07, 0.13, 0.21, 0.32], dtype=np.float32)
    x = np.stack([severity, drift_slope, uncertainty, novelty], axis=1)
    return {
        'version': 1,
        'source': 'synthetic_fallback',
        'feature_names': FEATURE_NAMES,
        'severity_train_x': x.tolist(),
        'severity_train_y': severity.tolist(),
        'risk_train_x': x.tolist(),
        'risk_train_y': risk_y.tolist(),
        'severity_upper_bias': 0.03,
        'risk_upper_bias': 0.02,
        'aleatoric_base': 0.05,
        'tau_delta': 0.08,
        'tau_novelty': 0.30,
        'lambda_novelty': 0.30,
        'lambda_cost': 0.70,
        'beta_uncertainty': 0.85,
        'feature_mean': [0.0] * len(FEATURE_NAMES),
        'feature_std': [1.0] * len(FEATURE_NAMES),
        'train_z': [[0.0] * len(FEATURE_NAMES)],
        'component_priors': DEFAULT_COMPONENT_PRIORS,
    }


def fit_offline_prior(path: Path = DEFAULT_PRIOR_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_make_synthetic_prior(), ensure_ascii=False, indent=2), encoding='utf-8')


class DriftRiskController:
    def __init__(self, prior_path: Path = DEFAULT_PRIOR_PATH):
        if not prior_path.exists():
            fit_offline_prior(prior_path)
        self.prior_path = prior_path
        self.prior = json.loads(prior_path.read_text(encoding='utf-8'))
        if 'severity_train_x' not in self.prior or 'risk_train_x' not in self.prior:
            fit_offline_prior(prior_path)
            self.prior = json.loads(prior_path.read_text(encoding='utf-8'))

        self.feature_names = list(self.prior.get('feature_names', FEATURE_NAMES))
        self.feature_mean = np.asarray(self.prior.get('feature_mean', [0.0] * len(self.feature_names)), dtype=np.float32)
        self.feature_std = np.maximum(np.asarray(self.prior.get('feature_std', [1.0] * len(self.feature_names)), dtype=np.float32), 1e-4)
        self.train_z = _as_2d(self.prior.get('train_z', [[0.0] * len(self.feature_names)]))
        self.train_z_norm = self._normalize_z(self.train_z)
        self.nn = NearestNeighbors(n_neighbors=min(3, max(1, len(self.train_z_norm))), metric='euclidean')
        self.nn.fit(self.train_z_norm)

        self.sev_model = GradientBoostingRegressor(random_state=11, n_estimators=120, max_depth=3)
        self.sev_model.fit(_as_2d(self.prior['severity_train_x']), np.asarray(self.prior['severity_train_y'], dtype=np.float32))
        self.risk_model = GradientBoostingRegressor(random_state=12, n_estimators=140, max_depth=3)
        self.risk_model.fit(_as_2d(self.prior['risk_train_x']), np.asarray(self.prior['risk_train_y'], dtype=np.float32))

        self.component_priors = dict(DEFAULT_COMPONENT_PRIORS)
        self.component_priors.update(self.prior.get('component_priors', {}))
        self.prev_z: Optional[np.ndarray] = None
        self.prev_severity = 0.0
        self.prev_uncertainty = float(self.prior.get('aleatoric_base', 0.05))
        self.prev_novelty = 0.0

    def _normalize_z(self, z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float32) - self.feature_mean) / self.feature_std

    def estimate_novelty_from_z(self, z: Sequence[float]) -> float:
        zn = self._normalize_z(np.asarray(z, dtype=np.float32).reshape(1, -1))
        dist, _ = self.nn.kneighbors(zn, return_distance=True)
        raw = float(dist.mean())
        tau = float(self.prior.get('tau_novelty', 0.30))
        return float(raw / (raw + tau + EPS))

    def estimate_severity_from_z(self, z: Sequence[float], domain_changed: bool) -> float:
        z_arr = np.asarray(z, dtype=np.float32)
        if self.prev_z is None:
            return 0.0
        cur = self._normalize_z(z_arr.reshape(1, -1))[0]
        prev = self._normalize_z(self.prev_z.reshape(1, -1))[0]
        feature_shift = float(np.linalg.norm(cur - prev) / np.sqrt(max(cur.size, 1)))
        pred_shift = float(abs(z_arr[6] - self.prev_z[6]) + abs(z_arr[7] - self.prev_z[7]) + abs(z_arr[9] - self.prev_z[9]))
        domain_bonus = 0.08 if domain_changed else 0.0
        severity = feature_shift / (feature_shift + 1.0) + 0.18 * min(1.0, pred_shift) + domain_bonus
        return float(np.clip(severity, 0.0, 1.0))

    def observe_window(self, z: Sequence[float], domain_changed: bool) -> Dict[str, float]:
        severity = self.estimate_severity_from_z(z, domain_changed=domain_changed)
        drift_slope = severity - self.prev_severity
        novelty = self.estimate_novelty_from_z(z)
        sev_x = np.array([[self.prev_severity, drift_slope, self.prev_uncertainty, self.prev_novelty]], dtype=np.float32)
        pred_sev = float(self.sev_model.predict(sev_x)[0]) + float(self.prior.get('severity_upper_bias', 0.0))
        severity_plus = float(np.clip(max(severity, pred_sev), 0.0, 1.0))
        risk_x = np.array([[severity_plus, drift_slope, self.prev_uncertainty, novelty]], dtype=np.float32)
        mu = max(0.0, float(self.risk_model.predict(risk_x)[0]) + float(self.prior.get('risk_upper_bias', 0.0)))
        aleatoric = float(self.prior.get('aleatoric_base', 0.05)) + 0.20 * max(0.0, drift_slope)
        uncertainty = float(np.clip(0.55 * aleatoric + 0.45 * novelty, 0.0, 1.0))
        risk = (mu + float(self.prior.get('beta_uncertainty', 0.85)) * uncertainty) / (float(self.prior.get('tau_delta', 0.08)) + EPS)
        robust = risk + float(self.prior.get('lambda_novelty', 0.30)) * novelty / (float(self.prior.get('tau_novelty', 0.30)) + EPS)
        return {
            'severity': severity,
            'pred_severity': severity_plus,
            'drift_slope': drift_slope,
            'risk_mean': mu,
            'uncertainty': uncertainty,
            'novelty': novelty,
            'risk_score': float(max(0.0, risk)),
            'robust_risk': float(max(0.0, robust)),
        }

    def select_action(self, robust_risk: float) -> ActionConfig:
        best_name = 'A0'
        best_loss = float('inf')
        lam = float(self.prior.get('lambda_cost', 0.70))
        for name, cfg in ACTION_SPACE.items():
            loss = (1.0 - cfg.rho) * robust_risk + lam * cfg.cost
            if loss < best_loss:
                best_loss = loss
                best_name = name
        return ACTION_SPACE[best_name]

    def select_components(self, action: ActionConfig, sensitivities: Dict[str, float]) -> List[str]:
        if action.name == 'A0':
            return []
        scored: List[Tuple[float, str, float]] = []
        for comp in action.candidates:
            prior = self.component_priors.get(comp, {'gain': 0.02, 'cost': 1.0})
            cost = max(float(prior.get('cost', 1.0)), EPS)
            score = float(prior.get('gain', 0.02)) * (0.25 + max(0.0, float(sensitivities.get(comp, 0.0)))) / cost
            scored.append((score, comp, cost))
        scored.sort(reverse=True)
        selected: List[str] = []
        used = 0.0
        for _, comp, cost in scored:
            if used + cost <= action.budget + EPS:
                selected.append(comp)
                used += cost
        return selected

    def commit_window(self, z: Sequence[float], risk_info: Dict[str, float]) -> None:
        self.prev_z = np.asarray(z, dtype=np.float32)
        self.prev_severity = float(risk_info.get('severity', 0.0))
        self.prev_uncertainty = float(risk_info.get('uncertainty', self.prev_uncertainty))
        self.prev_novelty = float(risk_info.get('novelty', 0.0))
