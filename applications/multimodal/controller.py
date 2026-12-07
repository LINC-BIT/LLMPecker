from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor


DEFAULT_POLICY_PATH = Path("checkpoints/multimodal/driver_attention_policy.json")
FEATURE_NAMES = [
    "severity",
    "uncertainty",
    "mean_conf",
    "mean_entropy",
    "mean_margin",
    "meta_risk",
    "vehicle_density",
    "signal_density",
    "vru_density",
    "heavy_vehicle_density",
    "drift_slope",
    "recent_fail_rate",
]
ACTION_TO_ID = {"A0": 0, "A1": 1, "A2": 2, "A3": 3}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}


@dataclass
class ActionConfig:
    name: str
    rho: float
    cost: float
    num_iters: int
    block_budget: int


ACTION_SPACE: Dict[str, ActionConfig] = {
    "A0": ActionConfig("A0", rho=0.00, cost=0.00, num_iters=0, block_budget=0),
    "A1": ActionConfig("A1", rho=0.24, cost=0.10, num_iters=8, block_budget=1),
    "A2": ActionConfig("A2", rho=0.48, cost=0.22, num_iters=16, block_budget=2),
    "A3": ActionConfig("A3", rho=0.68, cost=0.38, num_iters=32, block_budget=4),
}


class DriftRiskController:
    def __init__(self, policy_path: Path = DEFAULT_POLICY_PATH):
        if not policy_path.exists():
            raise FileNotFoundError(
                f"offline policy not found: {policy_path}. "
                f"Please run profile_legacy_controller.py before the risk-controller runner"
            )
        self.policy_path = policy_path
        self.policy = json.loads(policy_path.read_text(encoding="utf-8"))
        self.risk_model = GradientBoostingRegressor(random_state=1, n_estimators=160, max_depth=3)
        self.risk_model.fit(np.array(self.policy["risk_x_train"], dtype=np.float32), np.array(self.policy["risk_y_train"], dtype=np.float32))
        self.single_action_name = self.policy.get("single_action_name")
        self.action_model = None
        if self.single_action_name is None:
            self.action_model = GradientBoostingClassifier(random_state=1)
            self.action_model.fit(np.array(self.policy["action_x_train"], dtype=np.float32), np.array(self.policy["action_y_train"], dtype=np.int64))
        self.domain_centroids = self.policy["domain_centroids"]
        self.block_profiles = self.policy["block_profiles"]
        self.known_domains = set(self.policy["known_domains"])
        self.risk_upper_bias = float(self.policy.get("risk_upper_bias", 0.0))
        self.beta_uncertainty = float(self.policy.get("beta_uncertainty", 1.0))
        self.tau_delta = float(self.policy.get("tau_delta", 0.10))
        self.tau_novelty = float(self.policy.get("tau_novelty", 0.18))
        self.lambda_novelty = float(self.policy.get("lambda_novelty", 0.25))
        self.action_low_risk = float(self.policy.get("action_low_risk", 0.35))
        self.action_high_risk = float(self.policy.get("action_high_risk", 2.10))
        self.novelty_scale = float(self.policy.get("novelty_scale", 0.20))

    def build_feature_vector(self, stats: Dict[str, float], drift_slope: float, recent_fail_rate: float) -> List[float]:
        return [
            float(stats.get("severity", 0.0)),
            float(stats.get("uncertainty", 0.0)),
            float(stats.get("mean_conf", 0.0)),
            float(stats.get("mean_entropy", 0.0)),
            float(stats.get("mean_margin", 0.0)),
            float(stats.get("meta_risk", 0.0)),
            float(stats.get("vehicle_density", 0.0)),
            float(stats.get("signal_density", 0.0)),
            float(stats.get("vru_density", 0.0)),
            float(stats.get("heavy_vehicle_density", 0.0)),
            float(drift_slope),
            float(recent_fail_rate),
        ]

    def estimate_severity(self, stats: Dict[str, float]) -> float:
        return float(stats.get("severity", 0.5))

    def estimate_novelty(self, domain_name: str, stats: Dict[str, float]) -> float:
        centroid = self.domain_centroids.get(domain_name, self.domain_centroids.get("__global__", {}))
        cur = np.array([
            float(stats.get("severity", 0.0)),
            float(stats.get("uncertainty", 0.0)),
            float(stats.get("mean_conf", 0.0)),
            float(stats.get("mean_entropy", 0.0)),
            float(stats.get("meta_risk", 0.0)),
            float(stats.get("vehicle_density", 0.0)),
            float(stats.get("signal_density", 0.0)),
            float(stats.get("vru_density", 0.0)),
        ], dtype=np.float32)
        ref = np.array(centroid.get("vector", [0.0] * 8), dtype=np.float32)
        dist = float(np.linalg.norm(cur - ref) / max(len(cur), 1))
        unknown_bonus = 0.10 if domain_name not in self.known_domains else 0.0
        return float(np.clip(dist / max(self.novelty_scale, 1e-6) + unknown_bonus, 0.0, 1.0))

    def predict_risk(self, stats: Dict[str, float], drift_slope: float, recent_fail_rate: float) -> Tuple[float, float, float]:
        x = np.array([self.build_feature_vector(stats, drift_slope, recent_fail_rate)], dtype=np.float32)
        mu = float(self.risk_model.predict(x)[0]) + self.risk_upper_bias
        uncertainty = float(
            np.clip(
                0.40 * float(stats.get("uncertainty", 0.0))
                + 0.20 * (1.0 - float(stats.get("mean_conf", 0.0)))
                + 0.20 * abs(float(drift_slope))
                + 0.20 * float(recent_fail_rate),
                0.0,
                1.0,
            )
        )
        risk = (mu + self.beta_uncertainty * uncertainty) / (self.tau_delta + 1e-6)
        return mu, uncertainty, float(max(0.0, risk))

    def robust_risk(self, risk: float, novelty: float) -> float:
        return float(risk + self.lambda_novelty * novelty / (self.tau_novelty + 1e-6))

    def select_action(self, stats: Dict[str, float], robust_risk: float, drift_slope: float, recent_fail_rate: float) -> ActionConfig:
        if robust_risk <= self.action_low_risk:
            return ACTION_SPACE["A0"]
        if self.single_action_name is not None:
            name = self.single_action_name
        else:
            x = np.array([self.build_feature_vector(stats, drift_slope, recent_fail_rate)], dtype=np.float32)
            pred_id = int(self.action_model.predict(x)[0])
            name = ID_TO_ACTION.get(pred_id, "A2")
        if robust_risk >= self.action_high_risk and name in {"A0", "A1"}:
            name = "A2"
        return ACTION_SPACE[name]

    def select_blocks(self, domain_name: str, robust_risk: float, budget: int) -> List[int]:
        if budget <= 0:
            return []
        profiles = self.block_profiles.get(domain_name, self.block_profiles.get("__global__", []))
        scored = []
        for p in profiles:
            gain = float(p.get("gain", 0.0))
            stability = float(p.get("stability", 1.0))
            cost = float(p.get("cost", 1.0))
            utility = (gain * (1.0 + 0.30 * min(robust_risk, 3.0)) * stability) / max(cost, 1e-6)
            scored.append((utility, int(p["idx"])))
        scored.sort(reverse=True)
        return sorted([idx for _, idx in scored[: int(budget)]])
