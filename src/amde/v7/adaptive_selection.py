"""Track 7.1: Cost-Aware Value-of-Information (VoI) Adaptive Selection & Stopping.

Prior art:
- Expected Improvement per unit cost (EI/c, Snoek et al. 2012)
- Non-myopic stopping on diminishing marginal VoI
- Explicitly preserves V7 Round 1 falsification finding: short-horizon 2-rung ASHA
  is NOT used by default because Round 1 showed ASHA hurt both throughput and OOD.

Hypothesis:
  Weighting acquisition (Expected Improvement + uncertainty + niche novelty +
  bottleneck task deficit) inversely by predicted rollout cost and halting low-value
  tails reduces wasted evaluations without harming validation/OOD generalization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def expected_improvement(mu: float, sigma: float, best_y: float, xi: float = 0.005) -> float:
    """Analytical Gaussian Expected Improvement (zero external dependencies)."""
    s = max(1e-6, float(sigma))
    imp = float(mu) - float(best_y) - float(xi)
    z = imp / s
    ei = imp * _norm_cdf(z) + s * _norm_pdf(z)
    return max(0.0, float(ei))


@dataclass
class CostModelPrediction:
    predicted_cost: float
    total_nodes: int
    has_heavy_ops: bool


class CostAwareVoISelector:
    """Ranks candidate pools by Expected Improvement + UCB normalized by predicted rollout cost."""

    def __init__(
        self,
        *,
        explore_kappa: float = 0.25,
        novelty_gamma: float = 0.06,
        deficit_gamma: float = 0.12,
        cost_alpha: float = 0.025,
        min_voi_threshold: float = 1e-4,
        stopping_patience: int = 8,
        min_evals_before_stop: int = 24,
    ) -> None:
        self.explore_kappa = float(explore_kappa)
        self.novelty_gamma = float(novelty_gamma)
        self.deficit_gamma = float(deficit_gamma)
        self.cost_alpha = float(cost_alpha)
        self.min_voi_threshold = float(min_voi_threshold)
        self.stopping_patience = int(stopping_patience)
        self.min_evals_before_stop = int(min_evals_before_stop)
        self.low_voi_streak: int = 0
        self.decisions_count: int = 0
        self.selected_vois: list[float] = []

    def predict_cost(self, total_nodes: int, features: Any) -> CostModelPrediction:
        nodes = max(3, int(total_nodes))
        # Structural complexity + expensive nonlinear/reduction op fraction in features[10..18]
        heavy_frac = 0.0
        try:
            if len(features) >= 16:
                heavy_frac = float(features[13]) + float(features[15])
        except Exception:
            heavy_frac = 0.0
        pred = 1.0 + self.cost_alpha * max(0, nodes - 8) + 0.15 * min(1.0, heavy_frac)
        return CostModelPrediction(
            predicted_cost=max(0.5, float(pred)),
            total_nodes=nodes,
            has_heavy_ops=heavy_frac > 0.15,
        )

    def score(
        self,
        *,
        mu: float,
        sigma: float,
        best_y: float,
        total_nodes: int,
        features: Any,
        deficit_bonus: float,
        is_empty_niche: bool,
    ) -> dict[str, float]:
        ei = expected_improvement(mu, sigma, best_y, xi=0.004)
        novelty = self.novelty_gamma if is_empty_niche else 0.0
        gain = ei + self.explore_kappa * float(sigma) + novelty + self.deficit_gamma * float(deficit_bonus)
        cost = self.predict_cost(total_nodes, features).predicted_cost
        voi = gain / cost
        return {
            "ei": float(ei),
            "predicted_cost": float(cost),
            "voi_score": float(voi),
        }

    def record_batch_top_voi(self, top_voi: float, evals_consumed: int) -> bool:
        """Track diminishing returns and signal whether remaining search has negligible VoI."""
        self.decisions_count += 1
        self.selected_vois.append(float(top_voi))
        if evals_consumed < self.min_evals_before_stop:
            return False
        if top_voi < self.min_voi_threshold:
            self.low_voi_streak += 1
        else:
            self.low_voi_streak = 0
        return self.low_voi_streak >= self.stopping_patience

    def summary(self) -> dict[str, Any]:
        mean_voi = sum(self.selected_vois) / max(1, len(self.selected_vois))
        return {
            "decisions": self.decisions_count,
            "mean_selected_voi": round(mean_voi, 6),
            "low_voi_streak": self.low_voi_streak,
        }
