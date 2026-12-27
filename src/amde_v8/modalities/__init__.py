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
    # Handle NumPy scalar bool/real without eagerly importing numpy (reject ndarrays cleanly).
    if type(raw).__module__ == "numpy":
        if type(raw).__name__ == "ndarray" or getattr(raw, "ndim", 0) != 0:
            raise ValidationError(f"{label} must be a scalar real number, got {type(value).__name__}")
        if hasattr(raw, "item"):
            try:
                raw = raw.item()
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"{label} must be a scalar real number, got {type(value).__name__}") from exc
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


def _scaled_mean(vals: Sequence[float]) -> float:
    clean = [require_finite_real(x, "_scaled_mean") for x in vals]
    if not clean:
        return 0.0
    max_abs = max(abs(x) for x in clean)
    if max_abs == 0.0:
        return 0.0
    return max_abs * (sum(x / max_abs for x in clean) / len(clean))


def _scaled_rms(vals: Sequence[float]) -> float:
    clean = [require_finite_real(x, "_scaled_rms") for x in vals]
    if not clean:
        return 0.0
    max_abs = max(abs(x) for x in clean)
    if max_abs == 0.0:
        return 0.0
    return max_abs * math.sqrt(sum((x / max_abs) ** 2 for x in clean) / len(clean))


def l2_normalize(vec: Sequence[float]) -> list[float]:
    vals = [require_finite_real(x, "l2_normalize") for x in vec]
    if not vals:
        return []
    max_abs = max(abs(x) for x in vals)
    if max_abs == 0.0:
        return [0.0 for _ in vals]
    # Scale-normalize by max(|x|) before squaring so both 1e-200 and 1e308 stay exact & finite.
    scaled = [x / max_abs for x in vals]
    scaled_norm = math.sqrt(sum(s * s for s in scaled))
    if scaled_norm == 0.0 or not math.isfinite(scaled_norm):
        raise ValidationError("l2_normalize norm is not representable in float64")
    return [s / scaled_norm for s in scaled]


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValidationError(f"cosine_sim dimension mismatch: {len(a)} != {len(b)}")
    fa = [require_finite_real(x, "cosine_sim.a") for x in a]
    fb = [require_finite_real(y, "cosine_sim.b") for y in b]
    if not fa:
        return 0.0
    ma = max(abs(x) for x in fa)
    mb = max(abs(y) for y in fb)
    if ma == 0.0 or mb == 0.0:
        return 0.0
    sa = [x / ma for x in fa]
    sb = [y / mb for y in fb]
    na = math.sqrt(sum(x * x for x in sa))
    nb = math.sqrt(sum(y * y for y in sb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    dot = sum((x / na) * (y / nb) for x, y in zip(sa, sb, strict=True))
    return max(-1.0, min(1.0, dot))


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
        scales = [0.0] * dim
        svals = [0.0] * dim
        for v in vecs:
            for j in range(dim):
                fv = require_finite_real(v[j], "nearest_centroid_fit")
                av = abs(fv)
                if av == 0.0:
                    continue
                if av > scales[j]:
                    svals[j] *= (scales[j] / av) if scales[j] > 0.0 else 0.0
                    scales[j] = av
                svals[j] += fv / scales[j]
        centroids[lbl] = [0.0 if scales[j] == 0.0 else scales[j] * (svals[j] / len(vecs)) for j in range(dim)]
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
    "require_finite_real",
]
