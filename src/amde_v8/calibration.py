"""Stage III: Probability Calibration, Uncertainty & Distribution-Shift Monitoring.

Stdlib-only (`PR-010`). Prevents uncalibrated model scores from being presented as
trustworthy probabilities. Includes Brier score, log loss, ECE, train-only Platt
scaling, multiclass temperature scaling, PSI, and two-sample KS drift tests.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Sequence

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
        pf = float(p)
        if not math.isfinite(pf):
            raise ValidationError("ECE probabilities must be finite")
        if isinstance(y, bool):
            yi = 1 if y else 0
        else:
            yi = int(y)
        idx = min(n_bins - 1, max(0, int(pf * n_bins)))
        buckets[idx].append((pf, yi))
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
        if s1[i] < s2[j]:
            v = s1[i]
            while i < n1 and s1[i] == v:
                i += 1
        elif s2[j] < s1[i]:
            v = s2[j]
            while j < n2 and s2[j] == v:
                j += 1
        else:
            v = s1[i]
            while i < n1 and s1[i] == v:
                i += 1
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


def _validate_prob_matrix(probs: Sequence[Sequence[float]], *, eps: float = 1e-4) -> list[list[float]]:
    if not probs:
        raise ValidationError("Probability matrix must be non-empty")
    n_classes = len(probs[0])
    if n_classes < 2:
        raise ValidationError("Probability matrix requires >= 2 classes")
    out: list[list[float]] = []
    for row in probs:
        if len(row) != n_classes:
            raise ValidationError("Inconsistent class count in probability matrix")
        frow = [float(v) for v in row]
        if any(not math.isfinite(v) for v in frow):
            raise ValidationError("Non-finite probability value rejected")
        if any(v < -eps or v > 1.0 + eps for v in frow):
            raise ValidationError("Probability value out of [0, 1] bounds")
        s = sum(frow)
        if abs(s - 1.0) > 1e-2:
            raise ValidationError(f"Probability row sum {s:.6f} deviates from 1.0")
        clamped = [max(1e-12, v) for v in frow]
        cs = sum(clamped)
        out.append([v / cs for v in clamped])
    return out


def _multiclass_brier(probs: Sequence[Sequence[float]], y: Sequence[int]) -> float:
    n = len(y)
    k = len(probs[0])
    acc = 0.0
    for row, yi in zip(probs, y, strict=True):
        if yi < 0 or yi >= k:
            raise ValidationError(f"Class label index {yi} out of bounds for {k} classes")
        for c in range(k):
            target = 1.0 if c == yi else 0.0
            acc += (row[c] - target) ** 2
    return acc / n


def _multiclass_log_loss(probs: Sequence[Sequence[float]], y: Sequence[int]) -> float:
    n = len(y)
    acc = 0.0
    for row, yi in zip(probs, y, strict=True):
        p = _clamp_prob(row[yi])
        acc -= math.log(p)
    return acc / n


def _multiclass_ece(probs: Sequence[Sequence[float]], y: Sequence[int], *, n_bins: int = 10) -> float:
    confs = [max(row) for row in probs]
    correct = [1 if max(range(len(row)), key=lambda c: row[c]) == yi else 0 for row, yi in zip(probs, y, strict=True)]
    return expected_calibration_error(confs, correct, n_bins=n_bins)


def _stratified_kfold_indices(y: Sequence[int], n_folds: int, seed: int) -> list[tuple[list[int], list[int]]]:
    import random

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, yi in enumerate(y):
        by_class.setdefault(int(yi), []).append(idx)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for cls_key in sorted(by_class):
        idxs = by_class[cls_key][:]
        rng.shuffle(idxs)
        for pos, i in enumerate(idxs):
            folds[pos % n_folds].append(i)
    splits: list[tuple[list[int], list[int]]] = []
    for k in range(n_folds):
        val = sorted(folds[k])
        val_set = set(val)
        tr = [i for i in range(len(y)) if i not in val_set]
        splits.append((tr, val))
    return splits


class CalibratedPredictor:
    """Anti-leakage binary/multiclass probability calibrator (Platt or temperature scaling).

    Strict guarantees:
    - Never accepts final test labels during calibration fitting.
    - Supports dedicated calibration splits (`fit_from_calibration_split`) and
      stratified cross-fitting (`fit_oof`).
    - Evaluates Brier, log-loss, and ECE before vs after calibration; rejects calibration
      when reliability worsens beyond stated tolerances.
    - Pure stdlib JSON serialization (`to_dict` / `from_dict`, zero `pickle`).
    """

    SCHEMA_VERSION = "amde-v8-calibrated-predictor/1.0.0"

    def __init__(
        self,
        method: str = "auto",
        *,
        brier_tolerance: float = 0.0,
        ece_tolerance: float = 0.01,
        min_samples: int = 8,
    ) -> None:
        if method not in ("auto", "platt", "temperature"):
            raise ValidationError(f"Unsupported calibration method: {method!r}")
        if brier_tolerance < 0 or ece_tolerance < 0 or min_samples < 4:
            raise ValidationError("Invalid tolerance or min_samples configuration")
        self.method = method
        self.brier_tolerance = brier_tolerance
        self.ece_tolerance = ece_tolerance
        self.min_samples = min_samples
        self._resolved_method: str | None = None
        self._n_classes: int | None = None
        self._platt_a: float = 1.0
        self._platt_b: float = 0.0
        self._temperature: float = 1.0
        self.calibration_applied: bool = False
        self.reject_reason: str | None = None
        self.metadata: dict[str, Any] = {}
        self._fitted = False

    @staticmethod
    def _logits_from_probs(probs: Sequence[Sequence[float]]) -> list[list[float]]:
        return [[math.log(_clamp_prob(v)) for v in row] for row in probs]

    def _apply_raw(self, probs: list[list[float]]) -> list[list[float]]:
        if not self.calibration_applied or self._resolved_method is None:
            return probs
        if self._resolved_method == "platt":
            out: list[list[float]] = []
            for row in probs:
                p1 = _clamp_prob(row[1])
                logit = math.log(p1 / (1.0 - p1))
                c1 = PlattCalibrator._sigmoid(self._platt_a * logit + self._platt_b)
                out.append([1.0 - c1, c1])
            return out
        logits = self._logits_from_probs(probs)
        return [temperature_scale_logits(row, self._temperature) for row in logits]

    def _eval_metrics(self, probs: list[list[float]], y: list[int]) -> dict[str, float]:
        if len(probs[0]) == 2:
            p1 = [r[1] for r in probs]
            return {
                "brier": round(brier_score(p1, y), 6),
                "log_loss": round(log_loss_binary(p1, y), 6),
                "ece": round(expected_calibration_error(p1, y, n_bins=min(10, max(2, len(y) // 4))), 6),
            }
        return {
            "brier": round(_multiclass_brier(probs, y), 6),
            "log_loss": round(_multiclass_log_loss(probs, y), 6),
            "ece": round(_multiclass_ece(probs, y, n_bins=min(10, max(2, len(y) // 4))), 6),
        }

    def fit_from_calibration_split(
        self,
        cal_probs: Sequence[Sequence[float]],
        cal_y: Sequence[int],
        *,
        eval_probs: Sequence[Sequence[float]] | None = None,
        eval_y: Sequence[int] | None = None,
        fit_strategy: str = "dedicated_calibration_split",
        source_estimator: str = "unknown",
    ) -> "CalibratedPredictor":
        """Fit calibration parameters on a held-out calibration split (NEVER test data)."""
        cprobs = _validate_prob_matrix(cal_probs)
        cy = [int(v) for v in cal_y]
        if len(cprobs) != len(cy):
            raise ValidationError("Calibration probabilities and labels length mismatch")
        if len(cy) < self.min_samples:
            raise ValidationError(f"Need >= {self.min_samples} calibration samples, got {len(cy)}")
        n_classes = len(cprobs[0])
        if any(v < 0 or v >= n_classes for v in cy):
            raise ValidationError("Calibration class label out of valid range")
        distinct = set(cy)
        if len(distinct) < 2:
            raise ValidationError("Calibration split must contain at least 2 classes")

        resolved = ("platt" if n_classes == 2 else "temperature") if self.method == "auto" else self.method
        if resolved == "platt" and n_classes != 2:
            raise ValidationError("Platt scaling supports binary classification only; use 'temperature' for multiclass")

        self._n_classes = n_classes
        self._resolved_method = resolved

        if resolved == "platt":
            logits_1d = [math.log(_clamp_prob(r[1]) / (1.0 - _clamp_prob(r[1]))) for r in cprobs]
            pl = PlattCalibrator(lr=0.15, steps=350).fit(logits_1d, cy)
            self._platt_a, self._platt_b = pl.a, pl.b
        else:
            logits = self._logits_from_probs(cprobs)
            # Deterministic grid search over positive temperature avoiding SciPy dependency.
            grid = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 5.0)
            best_t = 1.0
            best_ll = math.inf
            for t in grid:
                scaled = [temperature_scale_logits(row, t) for row in logits]
                ll = _multiclass_log_loss(scaled, cy)
                if ll < best_ll:
                    best_ll = ll
                    best_t = t
            self._temperature = best_t

        # Evaluate reliability on separate validation subset if supplied, else calibration split.
        if (eval_probs is None) != (eval_y is None):
            raise ValidationError("Both eval_probs and eval_y must be provided together")
        ev_p = _validate_prob_matrix(eval_probs) if eval_probs is not None else cprobs
        ev_y = [int(v) for v in eval_y] if eval_y is not None else cy
        if len(ev_p) != len(ev_y):
            raise ValidationError("Calibration eval probabilities and labels length mismatch")
        if any(v < 0 or v >= n_classes for v in ev_y):
            raise ValidationError("Calibration eval class label out of valid range")

        self.calibration_applied = True
        pre = self._eval_metrics(ev_p, ev_y)
        post = self._eval_metrics(self._apply_raw(ev_p), ev_y)

        if post["brier"] > pre["brier"] + self.brier_tolerance:
            self.calibration_applied = False
            self.reject_reason = "REJECTED_WORSENED_BRIER"
        elif post["ece"] > pre["ece"] + self.ece_tolerance:
            self.calibration_applied = False
            self.reject_reason = "REJECTED_WORSENED_ECE"
        else:
            self.reject_reason = None

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "source_estimator": source_estimator,
            "fit_strategy": fit_strategy,
            "resolved_method": resolved,
            "n_classes": n_classes,
            "n_cal_samples": len(cy),
            "n_eval_samples": len(ev_y),
            "calibration_applied": self.calibration_applied,
            "reject_reason": self.reject_reason,
            "pre_metrics": pre,
            "post_metrics": post if self.calibration_applied else pre,
            "candidate_post_metrics": post,
            "platt_params": {"a": round(self._platt_a, 6), "b": round(self._platt_b, 6)} if resolved == "platt" else None,
            "temperature": round(self._temperature, 6) if resolved == "temperature" else None,
        }
        self._fitted = True
        return self

    def fit_oof(
        self,
        X: Sequence[Any],
        y: Sequence[int],
        estimator_factory: Callable[[int], Any],
        *,
        n_folds: int = 3,
        seed: int = 42,
        source_estimator: str = "oof_estimator",
    ) -> "CalibratedPredictor":
        """Fit calibration strictly on stratified out-of-fold predictions (zero train-label reuse)."""
        if n_folds < 2 or len(X) < max(self.min_samples, n_folds * 2):
            raise ValidationError("Insufficient samples for stratified OOF calibration")
        y_list = [int(v) for v in y]
        splits = _stratified_kfold_indices(y_list, n_folds, seed)
        oof_probs: list[list[float]] = []
        oof_y: list[int] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            est = estimator_factory(seed + fold_idx)
            X_tr = [X[i] for i in tr_idx]
            y_tr = [y_list[i] for i in tr_idx]
            X_va = [X[i] for i in va_idx]
            est.fit(X_tr, y_tr)
            p_va = est.predict_proba(X_va)
            for p_row, idx in zip(p_va, va_idx, strict=True):
                oof_probs.append([float(v) for v in p_row])
                oof_y.append(y_list[idx])
        return self.fit_from_calibration_split(
            oof_probs,
            oof_y,
            fit_strategy=f"stratified_oof_{n_folds}fold",
            source_estimator=source_estimator,
        )

    def calibrate(self, probs: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self._fitted:
            raise ValidationError("CalibratedPredictor must be fitted before calibrate()")
        validated = _validate_prob_matrix(probs)
        if len(validated[0]) != self._n_classes:
            raise ValidationError(f"Expected {self._n_classes} classes, got {len(validated[0])}")
        return self._apply_raw(validated)

    def to_dict(self) -> dict[str, Any]:
        if not self._fitted:
            raise ValidationError("Cannot serialize unfitted CalibratedPredictor")
        return {
            "schema_version": self.SCHEMA_VERSION,
            "method": self.method,
            "resolved_method": self._resolved_method,
            "brier_tolerance": self.brier_tolerance,
            "ece_tolerance": self.ece_tolerance,
            "min_samples": self.min_samples,
            "n_classes": self._n_classes,
            "platt_a": self._platt_a,
            "platt_b": self._platt_b,
            "temperature": self._temperature,
            "calibration_applied": self.calibration_applied,
            "reject_reason": self.reject_reason,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibratedPredictor":
        if data.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValidationError(f"Unsupported CalibratedPredictor schema: {data.get('schema_version')!r}")
        obj = cls(
            method=str(data["method"]),
            brier_tolerance=float(data["brier_tolerance"]),
            ece_tolerance=float(data["ece_tolerance"]),
            min_samples=int(data["min_samples"]),
        )
        obj._resolved_method = data["resolved_method"]
        obj._n_classes = int(data["n_classes"])
        obj._platt_a = float(data["platt_a"])
        obj._platt_b = float(data["platt_b"])
        obj._temperature = float(data["temperature"])
        obj.calibration_applied = bool(data["calibration_applied"])
        obj.reject_reason = data.get("reject_reason")
        obj.metadata = dict(data.get("metadata", {}))
        obj._fitted = True
        return obj


__all__ = [
    "CalibratedPredictor",
    "PlattCalibrator",
    "brier_score",
    "detect_distribution_shift",
    "expected_calibration_error",
    "ks_two_sample_stat",
    "log_loss_binary",
    "population_stability_index",
    "temperature_scale_logits",
]
