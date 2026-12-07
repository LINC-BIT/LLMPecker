
"""
Drift-prediction-driven controller for semantic-segmentation DA.

The controller implements the paper's offline-prior / online-scheduling idea in
an image-only semantic-segmentation setting:
- window features are treated as the single-source Agent representation z_t;
- severity combines feature drift, prediction-distribution drift, confidence
  drift, and domain transition drift;
- risk is a conservative prediction of future mIoU degradation;
- action selection minimizes posterior risk plus update cost;
- component selection ranks update units by recovery prior, cost, and current
  sensitivity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors


DEFAULT_PRIOR_PATH = Path('checkpoints/semantic_segmentation/offline_prior.json')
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
    'A1': ActionConfig('A1', rho=0.22, cost=0.10, num_iters=6, budget=1.0, candidates=['decode_head']),
    'A2': ActionConfig('A2', rho=0.46, cost=0.24, num_iters=14, budget=2.4, candidates=['decode_head', 'encoder_stage3']),
    'A3': ActionConfig('A3', rho=0.66, cost=0.42, num_iters=24, budget=4.2, candidates=['decode_head', 'encoder_stage3', 'encoder_stage2']),
}

DEFAULT_COMPONENT_PRIORS = {
    'decode_head': {'gain': 0.040, 'cost': 1.00},
    'encoder_stage3': {'gain': 0.060, 'cost': 1.55},
    'encoder_stage2': {'gain': 0.045, 'cost': 1.85},
}

FEATURE_NAMES = [
    'img_mean_r', 'img_mean_g', 'img_mean_b', 'img_std_r', 'img_std_g', 'img_std_b',
    'pred_entropy', 'pred_confidence', 'pred_margin', 'class_hist_entropy',
    'stage2_norm', 'stage3_norm', 'stage2_var', 'stage3_var',
]


def _as_2d(rows: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _safe_quantile(values: Sequence[float], q: float, default: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.quantile(arr, q))


def _make_synthetic_prior() -> Dict[str, object]:
    # Conservative fallback used only when offline prior has not been built yet.
    severity = np.array([0.00, 0.10, 0.22, 0.36, 0.52, 0.70, 0.90], dtype=np.float32)
    drift_slope = np.array([0.00, 0.04, 0.07, 0.10, 0.13, 0.16, 0.20], dtype=np.float32)
    uncertainty = np.array([0.04, 0.06, 0.08, 0.11, 0.15, 0.19, 0.24], dtype=np.float32)
    novelty = np.array([0.00, 0.02, 0.04, 0.08, 0.13, 0.20, 0.30], dtype=np.float32)
    risk_y = np.array([0.00, 0.01, 0.03, 0.07, 0.12, 0.20, 0.30], dtype=np.float32)
    x = np.stack([severity, drift_slope, uncertainty, novelty], axis=1)
    return {
        'version': 2,
        'source': 'synthetic_fallback',
        'feature_names': FEATURE_NAMES,
        'sev_feature_names': ['severity_prev', 'drift_slope', 'uncertainty_prev', 'novelty_prev'],
        'risk_feature_names': ['severity_plus', 'drift_slope', 'uncertainty', 'novelty'],
        'severity_train_x': x.tolist(),
        'severity_train_y': severity.tolist(),
        'risk_train_x': x.tolist(),
        'risk_train_y': risk_y.tolist(),
        'severity_upper_bias': 0.03,
        'risk_upper_bias': 0.02,
        'aleatoric_base': 0.04,
        'tau_delta': 0.08,
        'tau_novelty': 0.30,
        'lambda_novelty': 0.30,
        'lambda_cost': 0.70,
        'beta_uncertainty': 0.80,
        'feature_mean': [0.0] * len(FEATURE_NAMES),
        'feature_std': [1.0] * len(FEATURE_NAMES),
        'train_z': [[0.0] * len(FEATURE_NAMES)],
        'component_priors': DEFAULT_COMPONENT_PRIORS,
        'action_space': {k: cfg.__dict__ for k, cfg in ACTION_SPACE.items()},
    }


def fit_offline_prior(path: Path = DEFAULT_PRIOR_PATH) -> None:
    prior = _make_synthetic_prior()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding='utf-8')


class DriftRiskController:
    def __init__(self, prior_path: Path = DEFAULT_PRIOR_PATH):
        required_keys = {'severity_train_x', 'severity_train_y', 'risk_train_x', 'risk_train_y', 'train_z'}
        if not prior_path.exists():
            fit_offline_prior(prior_path)
        self.prior_path = prior_path
        self.prior = json.loads(prior_path.read_text(encoding='utf-8'))
        if not required_keys.issubset(set(self.prior.keys())):
            fit_offline_prior(prior_path)
            self.prior = json.loads(prior_path.read_text(encoding='utf-8'))
        self.feature_names = list(self.prior.get('feature_names', FEATURE_NAMES))
        self.feature_mean = np.asarray(self.prior.get('feature_mean', [0.0] * len(self.feature_names)), dtype=np.float32)
        self.feature_std = np.asarray(self.prior.get('feature_std', [1.0] * len(self.feature_names)), dtype=np.float32)
        self.feature_std = np.maximum(self.feature_std, 1e-4)
        self.train_z = _as_2d(self.prior.get('train_z', [[0.0] * len(self.feature_names)]))
        self.train_z_norm = self._normalize_z(self.train_z)
        self.nn = NearestNeighbors(n_neighbors=min(3, max(1, len(self.train_z_norm))), metric='euclidean')
        self.nn.fit(self.train_z_norm)

        self.sev_model = GradientBoostingRegressor(random_state=1, n_estimators=160, max_depth=3)
        self.sev_model.fit(_as_2d(self.prior['severity_train_x']), np.asarray(self.prior['severity_train_y'], dtype=np.float32))
        self.risk_model = GradientBoostingRegressor(random_state=2, n_estimators=180, max_depth=3)
        self.risk_model.fit(_as_2d(self.prior['risk_train_x']), np.asarray(self.prior['risk_train_y'], dtype=np.float32))

        self.component_priors = dict(DEFAULT_COMPONENT_PRIORS)
        self.component_priors.update(self.prior.get('component_priors', {}))
        self.prev_z: Optional[np.ndarray] = None
        self.prev_severity = 0.0
        self.prev_uncertainty = float(self.prior.get('aleatoric_base', 0.04))
        self.prev_novelty = 0.0

    def _normalize_z(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32)
        return (z - self.feature_mean) / self.feature_std

    def estimate_novelty_from_z(self, z: Sequence[float]) -> float:
        zn = self._normalize_z(np.asarray(z, dtype=np.float32).reshape(1, -1))
        dist, _ = self.nn.kneighbors(zn, return_distance=True)
        raw = float(dist.mean())
        tau = float(self.prior.get('tau_novelty', 0.30))
        return float(raw / (raw + tau + EPS))

    def estimate_severity_from_z(self, z: Sequence[float], domain_changed: bool) -> float:
        z_arr = np.asarray(z, dtype=np.float32)
        if self.prev_z is None:
            severity = 0.0
        else:
            cur = self._normalize_z(z_arr.reshape(1, -1))[0]
            prev = self._normalize_z(self.prev_z.reshape(1, -1))[0]
            feature_shift = float(np.linalg.norm(cur - prev) / np.sqrt(max(cur.size, 1)))
            hist_shift = float(abs(z_arr[9] - self.prev_z[9]) + abs(z_arr[6] - self.prev_z[6]) + abs(z_arr[7] - self.prev_z[7]))
            domain_bonus = 0.08 if domain_changed else 0.0
            severity = feature_shift / (feature_shift + 1.0) + 0.20 * min(1.0, hist_shift) + domain_bonus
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
        epistemic = novelty
        aleatoric = float(self.prior.get('aleatoric_base', 0.04)) + 0.20 * max(0.0, drift_slope)
        uncertainty = float(np.clip(0.55 * aleatoric + 0.45 * epistemic, 0.0, 1.0))
        risk = (mu + float(self.prior.get('beta_uncertainty', 0.8)) * uncertainty) / (float(self.prior.get('tau_delta', 0.08)) + EPS)
        robust = risk + float(self.prior.get('lambda_novelty', 0.3)) * novelty / (float(self.prior.get('tau_novelty', 0.30)) + EPS)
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
            prior = self.component_priors.get(comp, DEFAULT_COMPONENT_PRIORS.get(comp, {'gain': 0.02, 'cost': 1.0}))
            gain = float(prior.get('gain', 0.02))
            cost = max(float(prior.get('cost', 1.0)), EPS)
            sens = max(0.0, float(sensitivities.get(comp, 0.0)))
            score = gain * (0.25 + sens) / cost
            scored.append((score, comp, cost))
        scored.sort(reverse=True)
        selected: List[str] = []
        used = 0.0
        for _score, comp, cost in scored:
            if used + cost <= action.budget + EPS or not selected:
                selected.append(comp)
                used += cost
        return selected

    def update_after_round(self, z: Sequence[float], severity: float, uncertainty: float, novelty: float) -> None:
        self.prev_z = np.asarray(z, dtype=np.float32).copy()
        self.prev_severity = float(severity)
        self.prev_uncertainty = float(uncertainty)
        self.prev_novelty = float(novelty)
