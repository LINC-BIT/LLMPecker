from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class ActionConfig:
    name: str
    rho: float
    cost: float


ACTION_SPACE: Dict[str, ActionConfig] = {
    'A0': ActionConfig('A0', rho=0.00, cost=0.00),
    'A1': ActionConfig('A1', rho=0.22, cost=0.12),
    'A2': ActionConfig('A2', rho=0.48, cost=0.30),
    'A3': ActionConfig('A3', rho=0.68, cost=0.52),
}


class DriftRiskController:
    def __init__(self):
        self.known_domains = {'MultiWOZ-hotel', 'MultiWOZ-restaurant', 'MultiWOZ-attraction', 'MultiWOZ-mixed_domain'}

    def estimate_severity(self, domain_name: str) -> float:
        table = {
            'MultiWOZ-hotel': 0.35,
            'MultiWOZ-restaurant': 0.48,
            'MultiWOZ-attraction': 0.58,
            'MultiWOZ-mixed_domain': 0.78,
        }
        return float(table.get(domain_name, 0.60))

    def estimate_novelty(self, domain_name: str, uncertainty: float) -> float:
        return float((0.25 if domain_name not in self.known_domains else 0.0) + 0.35 * uncertainty)

    def predict_risk(self, severity: float, drift_slope: float, recent_fail_rate: float, gpu_load: float) -> Tuple[float, float, float]:
        mu = 0.10 + 0.35 * severity + 0.15 * abs(drift_slope) + 0.30 * recent_fail_rate + 0.10 * gpu_load
        uncertainty = 0.20 * severity + 0.20 * abs(drift_slope) + 0.25 * recent_fail_rate + 0.10 * gpu_load
        risk = (mu + uncertainty) / 0.18
        return float(mu), float(uncertainty), float(risk)

    def robust_risk(self, risk: float, novelty: float) -> float:
        return float(risk + 0.8 * novelty)

    def select_action(self, robust_risk: float) -> ActionConfig:
        lam = 0.65
        return min(ACTION_SPACE.values(), key=lambda a: (1.0 - a.rho) * robust_risk + lam * a.cost)
