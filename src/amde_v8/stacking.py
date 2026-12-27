"""AMDE V8 Leak-Free Multi-Layer OOF Stacking (Optional, Acceptance-Gated).

Strictly avoids in-sample leakage:
- Every meta-layer trains exclusively on aligned out-of-fold (OOF) predictions from the
  lower layer using the exact same CV splits (nested cross-fitting).
- Additional layers are accepted ONLY when cross-fitted OOF loss strictly beats both
  the best single base model AND the 1-layer Caruana blend by `> min_gain_tol`.
- Records exact layer topology, member order, and SHA-256 digest for truthful replay.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from amde_v75.core import ValidationError
from amde_v8.adaptive_compute import CancellationToken
from amde_v8.replay_contract import canonical_digest_sha256


@dataclass(frozen=True)
class StackedEnsembleConfig:
    max_layers: int = 2
    meta_kind: str = "ridge_or_logreg"  # "ridge_or_logreg" (Caruana already runs at L0)
    l2: float = 1.0
    min_gain_tol: float = 1e-4

    def __post_init__(self) -> None:
        if isinstance(self.max_layers, bool) or not isinstance(self.max_layers, int) or not (1 <= self.max_layers <= 3):
            raise ValidationError("max_layers must be an integer in [1, 3]")
        if self.meta_kind != "ridge_or_logreg":
            raise ValidationError(f"Unsupported meta_kind: {self.meta_kind!r}; expected 'ridge_or_logreg'")
        if isinstance(self.l2, bool) or not math.isfinite(float(self.l2)) or float(self.l2) < 0.0:
            raise ValidationError("l2 must be finite and >= 0")
        if isinstance(self.min_gain_tol, bool) or not math.isfinite(float(self.min_gain_tol)) or float(self.min_gain_tol) < 0.0:
            raise ValidationError("min_gain_tol must be finite and >= 0")


def _safe_logits(probs: Any, eps: float = 1e-6) -> Any:
    import numpy as np

    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped)


def _multiclass_log_loss_np(probs: Any, y_idx: Any, eps: float = 1e-12) -> float:
    import numpy as np

    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    idx = np.asarray(y_idx, dtype=np.int64)
    return float(-np.mean(np.log(p[np.arange(len(idx)), idx])))


def _build_meta_matrix_clf(members: Sequence[str], oof_probs: dict[str, Any]) -> Any:
    import numpy as np

    # Use log-probabilities (well-conditioned linear space for logistic meta-learner).
    return np.hstack([_safe_logits(oof_probs[m]) for m in members])


def _build_meta_matrix_reg(members: Sequence[str], oof_preds: dict[str, Any]) -> Any:
    import numpy as np

    return np.column_stack([np.asarray(oof_preds[m], dtype=np.float64) for m in members])


def evaluate_crossfitted_stacking(
    *,
    task: str,
    members: Sequence[str],
    oof_by_member: dict[str, Any],
    y_true: Any,
    splits: Sequence[tuple[Any, Any]],
    n_classes: int | None = None,
    config: StackedEnsembleConfig | None = None,
    best_single_score: float,
    caruana_score: float,
    deadline_token: CancellationToken | None = None,
) -> dict[str, Any]:
    """Fit & cross-fit an L1 (and strictly nested inner-CV L2) meta-learner on aligned OOF outputs."""
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from amde_v8.compat import build_logistic_regression

    if task not in ("classification", "regression"):
        raise ValidationError(f"Unsupported stacking task: {task!r}")
    cfg = config or StackedEnsembleConfig()
    if len(members) < 2 or not splits:
        return {"accepted": False, "reason": "insufficient_members_or_splits", "layers_evaluated": 0, "oof_preds": None}
    if deadline_token is not None and deadline_token.is_cancelled():
        return {"accepted": False, "reason": "deadline_exhausted", "layers_evaluated": 0, "oof_preds": None}

    y_raw = np.asarray(y_true)
    n = len(y_raw)
    member_list = list(members)
    classes_list: list[Any] = []
    if task == "classification":
        uniq = np.unique(y_raw).tolist()
        if len(uniq) < 2:
            return {"accepted": False, "reason": "single_class_target", "layers_evaluated": 0, "oof_preds": None}
        if n_classes is None:
            n_classes = len(uniq)
        if n_classes < len(uniq):
            raise ValidationError(f"n_classes={n_classes} smaller than observed unique classes ({len(uniq)})")
        # Explicitly remap arbitrary class labels (e.g. [-1, 1]) to contiguous 0..K-1.
        if all(isinstance(v, (int, np.integer)) and 0 <= int(v) < n_classes for v in uniq):
            classes_list = list(range(n_classes))
            y_arr = y_raw.astype(np.int64)
        else:
            classes_list = sorted(uniq)
            c_map = {c: i for i, c in enumerate(classes_list)}
            y_arr = np.asarray([c_map[v] for v in y_raw.tolist()], dtype=np.int64)
        for m in member_list:
            arr = np.asarray(oof_by_member[m], dtype=np.float64)
            if arr.ndim != 2 or arr.shape != (n, n_classes):
                raise ValidationError(f"Member {m!r} OOF shape {arr.shape} != expected {(n, n_classes)}")
    else:
        y_arr = y_raw.astype(np.float64)
        for m in member_list:
            arr = np.asarray(oof_by_member[m], dtype=np.float64)
            if arr.ndim != 1 or len(arr) != n:
                raise ValidationError(f"Member {m!r} OOF shape {arr.shape} != expected {(n,)}")

    # Verify validation folds cover indices disjointly.
    seen_va: set[int] = set()
    for _tr, va in splits:
        va_list = [int(i) for i in va]
        if any(i < 0 or i >= n for i in va_list):
            raise ValidationError("Split validation index out of bounds")
        if seen_va.intersection(va_list):
            raise ValidationError("Overlapping validation indices in stacking splits")
        seen_va.update(va_list)

    baseline_best = min(float(best_single_score), float(caruana_score))
    meta_c = max(0.05, 1.0 / max(1e-3, float(cfg.l2)))

    def _fit_meta(X_tr: Any, y_tr: Any) -> Any:
        if task == "classification":
            est = make_pipeline(StandardScaler(), build_logistic_regression(c_value=meta_c, max_iter=400))
            est.fit(X_tr, y_tr)
            return est
        est = make_pipeline(StandardScaler(), Ridge(alpha=max(1e-4, float(cfg.l2))))
        est.fit(X_tr, y_tr)
        return est

    def _predict_meta(est: Any, X_va: Any) -> Any:
        if task == "classification":
            assert n_classes is not None
            raw = est.predict_proba(X_va)
            out = np.zeros((X_va.shape[0], n_classes), dtype=np.float64)
            classes_seen = est.classes_ if hasattr(est, "classes_") else est[-1].classes_
            for ci, cls_v in enumerate(classes_seen):
                out[:, int(cls_v)] = raw[:, ci]
            row_s = np.sum(out, axis=1, keepdims=True)
            return np.where(row_s > 0.0, out / np.where(row_s > 0.0, row_s, 1.0), 1.0 / n_classes)
        return np.asarray(est.predict(X_va), dtype=np.float64)

    def _score_meta(preds: Any) -> float:
        if task == "classification":
            return _multiclass_log_loss_np(preds, y_arr)
        return float(np.sqrt(np.mean((y_arr.astype(np.float64) - np.asarray(preds, dtype=np.float64)) ** 2)))

    # Layer 1 meta-matrix from L0 OOF predictions.
    Z_l1 = _build_meta_matrix_clf(member_list, oof_by_member) if task == "classification" else _build_meta_matrix_reg(member_list, oof_by_member)
    if not bool(np.all(np.isfinite(Z_l1))):
        return {"accepted": False, "reason": "non_finite_l0_oof", "layers_evaluated": 0, "oof_preds": None}

    oof_l1 = np.zeros((n, n_classes), dtype=np.float64) if (task == "classification" and n_classes is not None) else np.zeros(n, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    for tr, va in splits:
        if deadline_token is not None and deadline_token.is_cancelled():
            return {"accepted": False, "reason": "deadline_exhausted_mid_l1", "layers_evaluated": 0, "oof_preds": None}
        if task == "classification" and len(np.unique(y_arr[tr])) < 2:
            return {"accepted": False, "reason": "single_class_fold", "layers_evaluated": 0, "oof_preds": None}
        m_est = _fit_meta(Z_l1[tr], y_arr[tr])
        oof_l1[va] = _predict_meta(m_est, Z_l1[va])
        seen[va] = True

    if not bool(np.all(seen)):
        return {"accepted": False, "reason": "incomplete_oof_coverage", "layers_evaluated": 0, "oof_preds": None}
    l1_score = _score_meta(oof_l1)
    best_layer = 1
    best_score = l1_score
    best_oof = oof_l1
    layers_evaluated = 1
    l2_score: float | None = None

    # Optional Layer 2: TRUE NESTED inner cross-fitting strictly inside each outer `tr` fold
    # (never reuses outer `oof_l1[tr]`, eliminating cross-fold target leakage!).
    if cfg.max_layers >= 2 and (deadline_token is None or not deadline_token.is_cancelled()):
        oof_l2 = np.zeros_like(oof_l1)
        l2_ok = True
        for tr, va in splits:
            if deadline_token is not None and deadline_token.is_cancelled():
                l2_ok = False
                break
            tr_arr = np.asarray(tr, dtype=np.int64)
            va_arr = np.asarray(va, dtype=np.int64)
            if len(tr_arr) < 6 or (task == "classification" and len(np.unique(y_arr[tr_arr])) < 2):
                l2_ok = False
                break
            # Build deterministic inner 3-fold splits strictly over outer `tr_arr`.
            inner_k = min(3, len(tr_arr) // 2)
            if inner_k < 2:
                l2_ok = False
                break
            inner_oof_l1 = (
                np.zeros((len(tr_arr), n_classes), dtype=np.float64)
                if (task == "classification" and n_classes is not None)
                else np.zeros(len(tr_arr), dtype=np.float64)
            )
            inner_ok = True
            for ik in range(inner_k):
                i_va_pos = np.arange(ik, len(tr_arr), inner_k)
                i_tr_pos = np.setdiff1d(np.arange(len(tr_arr)), i_va_pos, assume_unique=True)
                if task == "classification" and len(np.unique(y_arr[tr_arr[i_tr_pos]])) < 2:
                    inner_ok = False
                    break
                in_est = _fit_meta(Z_l1[tr_arr[i_tr_pos]], y_arr[tr_arr[i_tr_pos]])
                inner_oof_l1[i_va_pos] = _predict_meta(in_est, Z_l1[tr_arr[i_va_pos]])
            if not inner_ok:
                l2_ok = False
                break
            Z_l2_tr = (
                np.hstack([Z_l1[tr_arr], _safe_logits(inner_oof_l1)])
                if task == "classification"
                else np.column_stack([Z_l1[tr_arr], inner_oof_l1])
            )
            outer_l1_est = _fit_meta(Z_l1[tr_arr], y_arr[tr_arr])
            outer_l1_va = _predict_meta(outer_l1_est, Z_l1[va_arr])
            Z_l2_va = (
                np.hstack([Z_l1[va_arr], _safe_logits(outer_l1_va)])
                if task == "classification"
                else np.column_stack([Z_l1[va_arr], outer_l1_va])
            )
            est2 = _fit_meta(Z_l2_tr, y_arr[tr_arr])
            oof_l2[va_arr] = _predict_meta(est2, Z_l2_va)
        if l2_ok:
            layers_evaluated = 2
            l2_score = _score_meta(oof_l2)
            # Only prefer Layer 2 over Layer 1 when strictly better by min_gain_tol.
            if l2_score < l1_score - float(cfg.min_gain_tol):
                best_layer = 2
                best_score = l2_score
                best_oof = oof_l2

    accepted = best_score < baseline_best - float(cfg.min_gain_tol)
    final_model = None
    final_model_l2 = None
    if accepted:
        final_model = _fit_meta(Z_l1, y_arr)
        if best_layer == 2:
            Z_l2_full = (
                np.hstack([Z_l1, _safe_logits(oof_l1)])
                if task == "classification"
                else np.column_stack([Z_l1, oof_l1])
            )
            final_model_l2 = _fit_meta(Z_l2_full, y_arr)

    topo_sha = canonical_digest_sha256(
        {
            "task": task,
            "members": member_list,
            "max_layers": cfg.max_layers,
            "selected_layers": best_layer if accepted else 0,
            "l2": cfg.l2,
        }
    )
    return {
        "accepted": bool(accepted),
        "reason": "accepted_improves_over_single_and_caruana" if accepted else "rejected_no_robust_gain",
        "layers_evaluated": layers_evaluated,
        "selected_layers": best_layer if accepted else 0,
        "l1_oof_score": round(l1_score, 6),
        "l2_oof_score": round(l2_score, 6) if l2_score is not None else None,
        "baseline_best_score": round(baseline_best, 6),
        "best_stack_score_raw": float(best_score),
        "topology_sha256": topo_sha,
        "oof_preds": best_oof if accepted else None,
        "fit_l1": final_model,
        "fit_l2": final_model_l2,
        "predict_test_fn": (
            lambda test_by_member: _predict_stack_test(
                task=task,
                members=member_list,
                test_by_member=test_by_member,
                fit_l1=final_model,
                fit_l2=final_model_l2,
                n_classes=n_classes,
            )
        )
        if accepted
        else None,
    }


def _predict_stack_test(
    *,
    task: str,
    members: Sequence[str],
    test_by_member: dict[str, Any],
    fit_l1: Any,
    fit_l2: Any,
    n_classes: int | None,
) -> Any:
    import numpy as np

    Z1 = _build_meta_matrix_clf(members, test_by_member) if task == "classification" else _build_meta_matrix_reg(members, test_by_member)

    def _pred(est: Any, Z: Any) -> Any:
        if task == "classification":
            assert n_classes is not None
            raw = est.predict_proba(Z)
            out = np.zeros((Z.shape[0], n_classes), dtype=np.float64)
            classes_seen = est.classes_ if hasattr(est, "classes_") else est[-1].classes_
            for ci, cls_v in enumerate(classes_seen):
                out[:, int(cls_v)] = raw[:, ci]
            rs = np.sum(out, axis=1, keepdims=True)
            return np.where(rs > 0.0, out / np.where(rs > 0.0, rs, 1.0), 1.0 / n_classes)
        return np.asarray(est.predict(Z), dtype=np.float64)

    p1 = _pred(fit_l1, Z1)
    if fit_l2 is None:
        return p1
    Z2 = np.hstack([Z1, _safe_logits(p1)]) if task == "classification" else np.column_stack([Z1, p1])
    return _pred(fit_l2, Z2)


__all__ = [
    "StackedEnsembleConfig",
    "evaluate_crossfitted_stacking",
]
