"""Phase AI: Real End-to-End CPU-First Modality Pipelines.

All pipelines are stdlib-only at import time (`PR-010`), validate `NDTensorContract`
semantics where applicable, return typed `ModalityResult` receipts with explicit
metrics and verification flags, and expose optional provider hooks honestly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import numbers
from typing import Any, Sequence

from amde_v75.core import ValidationError


def require_finite_real(
    value: Any,
    label: str = "value",
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Validate finite real scalar, rejecting bool/np.bool_/str/bytes/complex and catching overflow."""
    tv = type(value)
    if tv is float:
        if not math.isfinite(value):
            raise ValidationError(f"{label} must be finite, got {value!r}")
        if positive and value <= 0.0:
            raise ValidationError(f"{label} must be > 0, got {value!r}")
        if non_negative and value < 0.0:
            raise ValidationError(f"{label} must be >= 0, got {value!r}")
        return value
    if tv is int:
        try:
            fv = float(value)
        except OverflowError as exc:
            raise ValidationError(f"{label} cannot convert to finite float: {exc}") from exc
        if not math.isfinite(fv):
            raise ValidationError(f"{label} must be finite, got {fv!r}")
        if positive and value <= 0:
            raise ValidationError(f"{label} must be > 0, got {value!r}")
        if non_negative and value < 0:
            raise ValidationError(f"{label} must be >= 0, got {value!r}")
        return fv
    raw = value
    if isinstance(raw, (bool, str, bytes)):
        raise ValidationError(f"{label} must be a real number, got {type(value).__name__}")
    # Handle NumPy scalar bool/real without eagerly importing numpy
    if type(raw).__module__ == "numpy" and hasattr(raw, "item"):
        raw = raw.item()
    if isinstance(raw, (bool, str, bytes)) or not isinstance(raw, numbers.Real):
        raise ValidationError(f"{label} must be a real number, got {type(value).__name__}")
    try:
        fv = float(raw)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValidationError(f"{label} cannot convert to finite float: {exc}") from exc
    if not math.isfinite(fv):
        raise ValidationError(f"{label} must be finite, got {fv!r}")
    if positive and fv <= 0.0:
        raise ValidationError(f"{label} must be > 0, got {fv!r}")
    if non_negative and fv < 0.0:
        raise ValidationError(f"{label} must be >= 0, got {fv!r}")
    return fv


@dataclass(frozen=True)
class ModalityResult:
    modality: str
    task: str
    provider_id: str
    metrics: dict[str, Any]
    predictions: list[Any] = field(default_factory=list)
    feature_dim: int = 0
    verified_independently: bool = False
    optional_neural_provider_used: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def l2_normalize(vec: Sequence[float]) -> list[float]:
    vals = [float(x) for x in vec]
    if any(not math.isfinite(x) for x in vals):
        raise ValidationError("l2_normalize requires all vector entries to be finite")
    acc = sum(x * x for x in vals)
    norm = math.sqrt(acc)
    if norm == 0.0:
        return [0.0 for _ in vals]
    if not math.isfinite(norm):
        raise ValidationError("l2_normalize norm overflowed float64")
    return [x / norm for x in vals]


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    fa = [float(x) for x in a]
    fb = [float(y) for y in b]
    if any(not math.isfinite(x) for x in fa) or any(not math.isfinite(y) for y in fb):
        raise ValidationError("cosine_sim requires finite vectors")
    na = math.sqrt(sum(x * x for x in fa))
    nb = math.sqrt(sum(y * y for y in fb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(fa, fb, strict=True)) / (na * nb)


def macro_f1(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    labels = sorted({*y_true, *y_pred})
    if not labels:
        return 0.0
    scores: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else (2.0 * tp) / denom)
    return sum(scores) / len(scores)


def accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / len(y_true)


def nearest_centroid_fit(X: Sequence[Sequence[float]], y: Sequence[Any]) -> dict[Any, list[float]]:
    if not X or len(X) != len(y):
        raise ValidationError("nearest_centroid_fit requires non-empty equal-length X and y")
    buckets: dict[Any, list[Sequence[float]]] = {}
    for xi, yi in zip(X, y, strict=True):
        buckets.setdefault(yi, []).append(xi)
    centroids: dict[Any, list[float]] = {}
    for lbl, vecs in buckets.items():
        dim = len(vecs[0])
        if dim == 0 or any(len(v) != dim for v in vecs):
            raise ValidationError("nearest_centroid_fit requires non-empty equal-length feature vectors")
        c = [0.0] * dim
        for v in vecs:
            for j in range(dim):
                c[j] += float(v[j])
        centroids[lbl] = [val / len(vecs) for val in c]
    return centroids


def nearest_centroid_predict(X: Sequence[Sequence[float]], centroids: dict[Any, list[float]]) -> list[Any]:
    if not centroids:
        raise ValidationError("nearest_centroid_predict requires non-empty centroids")
    preds: list[Any] = []
    keys = sorted(centroids.keys(), key=str)
    for xi in X:
        best_lbl = keys[0]
        best_sim = -math.inf
        for lbl in keys:
            s = cosine_sim(xi, centroids[lbl])
            if s > best_sim:
                best_sim = s
                best_lbl = lbl
        preds.append(best_lbl)
    return preds


__all__ = [
    "ModalityResult",
    "accuracy",
    "cosine_sim",
    "l2_normalize",
    "macro_f1",
    "nearest_centroid_fit",
    "nearest_centroid_predict",
]
