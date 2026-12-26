"""Stage III: Probability Calibration, Uncertainty & Distribution-Shift Monitoring.

Stdlib-only (`PR-010`). Prevents uncalibrated model scores from being presented as
trustworthy probabilities. Includes Brier score, log loss, ECE, train-only Platt
scaling, multiclass temperature scaling, PSI, and two-sample KS drift tests.
"""

from __future__ import annotations

import math
from typing import Sequence

from amde_v75.core import ValidationError


def _clamp_prob(p: float, eps: float = 1e-12) -> float:
    return eps if p < eps else (1.0 - eps if p > 1.0 - eps else p)


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    if not probs or len(probs) != len(outcomes):
        raise ValidationError("probs and outcomes must be non-empty and equal length")
    return sum((float(p) - float(y)) ** 2 for p, y in zip(probs, outcomes, strict=True)) / len(probs)


def log_loss_binary(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    if not probs or len(probs) != len(outcomes):
        raise ValidationError("probs and outcomes must be non-empty and equal length")
    acc = 0.0
    for p, y in zip(probs, outcomes, strict=True):
        cp = _clamp_prob(float(p))
        acc -= float(y) * math.log(cp) + (1.0 - float(y)) * math.log(1.0 - cp)
    return acc / len(probs)


def expected_calibration_error(probs: Sequence[float], outcomes: Sequence[int], *, n_bins: int = 10) -> float:
    if not probs or len(probs) != len(outcomes) or n_bins < 2:
        raise ValidationError("Invalid inputs for ECE")
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, outcomes, strict=True):
        idx = min(n_bins - 1, max(0, int(float(p) * n_bins)))
        buckets[idx].append((float(p), int(y)))
    n = len(probs)
    ece = 0.0
    for b in buckets:
        if not b:
            continue
        conf = sum(p for p, _ in b) / len(b)
        acc = sum(y for _, y in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
    return ece


class PlattCalibrator:
    """Train-only sigmoid calibrator: p = sigmoid(a * score + b)."""

    def __init__(self, *, lr: float = 0.1, steps: int = 300) -> None:
        self.lr = lr
        self.steps = steps
        self.a = 1.0
        self.b = 0.0
        self._fitted = False

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 35.0:
            return 1.0 - 1e-15
        if z <= -35.0:
            return 1e-15
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, scores: Sequence[float], outcomes: Sequence[int]) -> "PlattCalibrator":
        if len(scores) < 4 or len(scores) != len(outcomes):
            raise ValidationError("PlattCalibrator requires >= 4 paired samples")
        a, b = 1.0, 0.0
        n = float(len(scores))
        for _ in range(self.steps):
            ga = 0.0
            gb = 0.0
            for s, y in zip(scores, outcomes, strict=True):
                diff = self._sigmoid(a * float(s) + b) - float(y)
                ga += diff * float(s)
                gb += diff
            a -= self.lr * (ga / n + 1e-4 * a)
            b -= self.lr * (gb / n)
        self.a, self.b = a, b
        self._fitted = True
        return self

    def predict_proba(self, scores: Sequence[float]) -> list[float]:
        if not self._fitted:
            raise ValidationError("PlattCalibrator must be fitted before predict_proba")
        return [self._sigmoid(self.a * float(s) + self.b) for s in scores]


def temperature_scale_logits(logits_row: Sequence[float], temperature: float) -> list[float]:
    if temperature <= 0:
        raise ValidationError("temperature must be > 0")
    scaled = [float(z) / temperature for z in logits_row]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def population_stability_index(reference: Sequence[float], current: Sequence[float], *, n_bins: int = 8) -> float:
    """Compute PSI drift metric between reference and current numeric distributions."""
    if len(reference) < 4 or len(current) < 4 or n_bins < 2:
        raise ValidationError("PSI requires >= 4 samples per window and n_bins >= 2")
    lo = min(reference)
    hi = max(reference)
    span = hi - lo if hi > lo else 1.0
    eps = 1e-4

    def _hist(vals: Sequence[float]) -> list[float]:
        cnt = [0.0] * n_bins
        for v in vals:
            idx = min(n_bins - 1, max(0, int((float(v) - lo) / span * n_bins)))
            cnt[idx] += 1.0
        n = float(len(vals))
        return [max(eps, c / n) for c in cnt]

    p_ref = _hist(reference)
    p_cur = _hist(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(p_ref, p_cur, strict=True))


def ks_two_sample_stat(reference: Sequence[float], current: Sequence[float]) -> float:
    """Pure-Python exact two-sample Kolmogorov-Smirnov D statistic."""
    if not reference or not current:
        raise ValidationError("KS test requires non-empty samples")
    s1 = sorted(float(x) for x in reference)
    s2 = sorted(float(x) for x in current)
    n1, n2 = len(s1), len(s2)
    i = j = 0
    max_d = 0.0
    while i < n1 and j < n2:
        if s1[i] <= s2[j]:
            v = s1[i]
            while i < n1 and s1[i] == v:
                i += 1
        else:
            v = s2[j]
            while j < n2 and s2[j] == v:
                j += 1
        d = abs((i / n1) - (j / n2))
        if d > max_d:
            max_d = d
    return max_d


def detect_distribution_shift(reference: Sequence[float], current: Sequence[float]) -> dict[str, object]:
    psi = population_stability_index(reference, current)
    ks_d = ks_two_sample_stat(reference, current)
    level = "SEVERE" if (psi >= 0.25 or ks_d >= 0.35) else ("MODERATE" if (psi >= 0.10 or ks_d >= 0.20) else "STABLE")
    return {
        "psi": round(psi, 6),
        "ks_statistic": round(ks_d, 6),
        "shift_level": level,
        "n_reference": len(reference),
        "n_current": len(current),
    }


__all__ = [
    "PlattCalibrator",
    "brier_score",
    "detect_distribution_shift",
    "expected_calibration_error",
    "ks_two_sample_stat",
    "log_loss_binary",
    "population_stability_index",
    "temperature_scale_logits",
]
