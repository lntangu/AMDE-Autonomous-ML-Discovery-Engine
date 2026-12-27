"""SPEC-M3 (MODEL-005): Quality / Value-of-Information (VOI) Calibration Specialist.

Predicts probability of beating the current incumbent by at least `delta_min`
under strict statistical honesty:
  - Uses paired cluster-bootstrap upper bound on `Brier_model - Brier_const` on
    `P-DEV-CAL` / `P-HOLDOUT-LOCKED`.
  - Reports `calibration_status = "INSUFFICIENT_EVIDENCE_UNCALIBRATED"` whenever
    the 95% CI does NOT stay strictly below `0.0` (never forcing calibration!).
  - When uncalibrated, downstream callers must NOT treat probabilities as
    calibrated decision utilities.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde_v8.native_kernels import eval_tree_ensemble_f64

UNCALIBRATED_STATUS = "INSUFFICIENT_EVIDENCE_UNCALIBRATED"
CALIBRATED_STATUS = "CALIBRATED_BEATS_CONSTANT"


@dataclass(frozen=True)
class VOIPrediction:
    p_improve: float
    expected_net_voi: float
    calibration_status: str
    brier_delta_ci95_upper: float | None
    artifact_sha256: str | None = None
    backend: str = "constant_prior"

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_improve": round(self.p_improve, 6),
            "expected_net_voi": round(self.expected_net_voi, 6),
            "calibration_status": self.calibration_status,
            "brier_delta_ci95_upper": None if self.brier_delta_ci95_upper is None else round(self.brier_delta_ci95_upper, 6),
            "artifact_sha256": self.artifact_sha256,
            "backend": self.backend,
        }


def paired_brier_delta_bootstrap_ci95(
    model_probs: Sequence[float],
    const_prob: float,
    outcomes: Sequence[int],
    *,
    group_ids: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster-bootstrap 95% CI for Brier(model) - Brier(const); <0 means model beats constant."""
    import random

    n = len(outcomes)
    if n == 0 or len(model_probs) != n:
        raise ValueError("model_probs and outcomes must be equal non-zero lengths")
    if group_ids is not None and len(group_ids) != n:
        raise ValueError("group_ids length must match outcomes")
    groups: dict[str, list[float]] = {}
    for i in range(n):
        g = group_ids[i] if group_ids is not None else str(i)
        y = float(outcomes[i])
        pm = min(1.0, max(0.0, float(model_probs[i])))
        pc = min(1.0, max(0.0, float(const_prob)))
        diff = (pm - y) ** 2 - (pc - y) ** 2
        groups.setdefault(g, []).append(diff)
    keys = sorted(groups.keys())
    g_vals = [sum(groups[k]) / len(groups[k]) for k in keys]
    mean_diff = sum(g_vals) / len(g_vals)
    brier_model = sum((min(1.0, max(0.0, float(p))) - float(y)) ** 2 for p, y in zip(model_probs, outcomes, strict=True)) / n
    brier_const = sum((min(1.0, max(0.0, float(const_prob))) - float(y)) ** 2 for y in outcomes) / n
    rng = random.Random(seed)
    boot: list[float] = []
    m = len(g_vals)
    for _ in range(n_boot):
        s = sum(g_vals[rng.randrange(m)] for _ in range(m))
        boot.append(s / m)
    boot.sort()
    lo = boot[int(0.025 * (n_boot - 1))]
    hi = boot[int(0.975 * (n_boot - 1))]
    return {
        "brier_model": brier_model,
        "brier_const": brier_const,
        "mean_delta": mean_diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_groups": float(m),
    }


class QualityVOISpecialist:
    """SPEC-M3 calibrated VOI probability specialist (strictly non-forcing)."""

    model_id = "SPEC-M3"

    def __init__(self, artifact: Mapping[str, Any] | None = None, *, artifact_sha256: str | None = None) -> None:
        self._artifact = dict(artifact) if artifact is not None else None
        self._artifact_sha256 = artifact_sha256

    @classmethod
    def from_json_file(cls, path: Path) -> "QualityVOISpecialist":
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        return cls(data, artifact_sha256=hashlib.sha256(raw).hexdigest())

    def predict(
        self,
        features: Sequence[float],
        *,
        expected_gain_if_positive: float = 0.01,
        cost_penalty: float = 0.002,
    ) -> VOIPrediction:
        if not features or any(not math.isfinite(float(v)) for v in features):
            raise ValueError("features must be non-empty and finite")
        p_const = 0.5
        cal_status = UNCALIBRATED_STATUS
        ci_hi: float | None = None
        backend = "constant_prior"
        p_hat = p_const
        if self._artifact is not None:
            p_const = min(0.99, max(0.01, float(self._artifact.get("const_base_rate", 0.5))))
            ci_hi_raw = self._artifact.get("brier_delta_ci95_upper")
            if ci_hi_raw is not None:
                ci_hi = float(ci_hi_raw)
            reported_status = str(self._artifact.get("calibration_status", UNCALIBRATED_STATUS))
            mj = self._artifact.get("voi_tree_model_json")
            if isinstance(mj, str) and mj:
                raw_p = float(eval_tree_ensemble_f64(mj, [[float(v) for v in features]])[0])
                p_hat = min(0.99, max(0.01, raw_p))
                a = float(self._artifact.get("platt_a", 1.0))
                b = float(self._artifact.get("platt_b", 0.0))
                if a != 1.0 or b != 0.0:
                    logit = math.log(p_hat / (1.0 - p_hat))
                    z = max(-40.0, min(40.0, a * logit + b))
                    p_hat = 1.0 / (1.0 + math.exp(-z))
                backend = "amde_native_tree_json"
            if reported_status == CALIBRATED_STATUS and ci_hi is not None and ci_hi < 0.0:
                cal_status = CALIBRATED_STATUS
            else:
                cal_status = UNCALIBRATED_STATUS
                # Fail-safe: return conservative base-rate prior when uncalibrated.
                p_hat = p_const
        net_voi = p_hat * float(expected_gain_if_positive) - float(cost_penalty)
        return VOIPrediction(
            p_improve=p_hat,
            expected_net_voi=net_voi,
            calibration_status=cal_status,
            brier_delta_ci95_upper=ci_hi,
            artifact_sha256=self._artifact_sha256,
            backend=backend,
        )


__all__ = [
    "CALIBRATED_STATUS",
    "UNCALIBRATED_STATUS",
    "QualityVOISpecialist",
    "VOIPrediction",
    "paired_brier_delta_bootstrap_ci95",
]
