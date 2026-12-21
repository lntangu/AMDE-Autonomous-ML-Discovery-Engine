"""Pre-registered GC2 evaluation metrics, fixed-baseline skill scoring, two-part failure accounting, and 8-board ranking."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from ..statistics.bootstrap import clustered_bootstrap_mean_ci
from ..statistics.multiple_comparisons import adjust_holm
from ..statistics.paired_tests import paired_cluster_comparison
from .protocol import (
    ALLOWED_CONTINGENCY_FAILURE_CLASSES,
    CampaignStage,
    FailureClass,
    GC2Verdict,
    RecordOutcomeKind,
)


_INFRA_FAILURE_NAMES: frozenset[str] = frozenset(fc.value for fc in ALLOWED_CONTINGENCY_FAILURE_CLASSES)


def _compute_ece(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true_bin))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true_bin[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_fixed_skill_score(
    *,
    metric_name: str,
    raw_value: float,
    baseline_value: float | None = None,
    n_classes: int | None = None,
    baseline_source: str = "fixed_reference",
) -> dict[str, Any]:
    """Convert a raw metric into a strictly cohort-independent skill score in [-1.0, 1.0].

    `0.0` denotes the fixed dataset/task naive reference baseline; `1.0` denotes perfection;
    negative values indicate performance strictly worse than the naive baseline.
    """
    if not math.isfinite(float(raw_value)):
        return {"skill_score": None, "baseline_score": baseline_value, "baseline_source": baseline_source}

    m = str(metric_name).strip().lower()
    val = float(raw_value)

    if m == "roc_auc":
        skill = float(np.clip(2.0 * (val - 0.5), -1.0, 1.0))
        return {"skill_score": round(skill, 6), "baseline_score": 0.5, "baseline_source": "fixed_chance_0.5"}

    if m == "pr_auc":
        pi = float(baseline_value) if baseline_value is not None else 0.5
        if not math.isfinite(pi) or pi <= 1e-12 or pi >= 1.0 - 1e-12:
            return {"skill_score": None, "baseline_score": baseline_value, "baseline_source": "degenerate_prevalence"}
        if val >= pi:
            skill = (val - pi) / (1.0 - pi)
        else:
            skill = (val - pi) / pi
        return {
            "skill_score": round(float(np.clip(skill, -1.0, 1.0)), 6),
            "baseline_score": round(pi, 6),
            "baseline_source": baseline_source,
        }

    if m in ("neg_log_loss", "log_loss"):
        model_loss = -val if m == "neg_log_loss" else val
        model_loss = max(0.0, float(model_loss))
        if baseline_value is not None and math.isfinite(float(baseline_value)):
            dummy_loss = float(baseline_value)
            if m == "neg_log_loss" and dummy_loss < 0.0:
                dummy_loss = -dummy_loss
        else:
            k = max(2, int(n_classes or 2))
            dummy_loss = math.log(k)
            baseline_source = "uniform_prior_fallback"
        if dummy_loss <= 1e-12:
            skill = 1.0 if model_loss <= 1e-12 else -1.0
        else:
            skill = 1.0 - (model_loss / dummy_loss)
        return {
            "skill_score": round(float(np.clip(skill, -1.0, 1.0)), 6),
            "baseline_score": round(float(dummy_loss), 6),
            "baseline_source": baseline_source,
        }

    if m == "norm_rmse_skill":
        return {
            "skill_score": round(float(np.clip(val, -1.0, 1.0)), 6),
            "baseline_score": 0.0,
            "baseline_source": baseline_source if baseline_source != "fixed_reference" else "train_mean_dummy_0.0",
        }

    if m == "balanced_accuracy":
        k = max(2, int(n_classes or 2))
        chance = 1.0 / k
        skill = (val - chance) / max(1e-12, 1.0 - chance)
        return {
            "skill_score": round(float(np.clip(skill, -1.0, 1.0)), 6),
            "baseline_score": round(chance, 6),
            "baseline_source": "uniform_chance_1_over_c",
        }

    if m == "accuracy":
        maj = float(baseline_value) if baseline_value is not None else (1.0 / max(2, int(n_classes or 2)))
        if val >= maj:
            skill = (val - maj) / max(1e-12, 1.0 - maj)
        else:
            skill = (val - maj) / max(1e-12, maj)
        return {
            "skill_score": round(float(np.clip(skill, -1.0, 1.0)), 6),
            "baseline_score": round(maj, 6),
            "baseline_source": baseline_source,
        }

    if m in ("f1_macro", "f1", "r2"):
        return {
            "skill_score": round(float(np.clip(val, -1.0, 1.0)), 6),
            "baseline_score": 0.0,
            "baseline_source": baseline_source,
        }

    if m == "neg_rmse":
        if baseline_value is not None and float(baseline_value) > 1e-12:
            rmse = max(0.0, -val)
            skill = 1.0 - rmse / float(baseline_value)
            return {
                "skill_score": round(float(np.clip(skill, -1.0, 1.0)), 6),
                "baseline_score": round(float(baseline_value), 6),
                "baseline_source": baseline_source,
            }
        return {"skill_score": None, "baseline_score": baseline_value, "baseline_source": "missing_rmse_baseline"}

    return {"skill_score": round(float(np.clip(val, -1.0, 1.0)), 6), "baseline_score": baseline_value, "baseline_source": baseline_source}


_STRICT_INT_LIKE_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.0*)?$")


class LabelDomainCollisionError(ValueError):
    """Raised when distinct original class labels collapse onto the same canonical token."""


def _is_bool_scalar(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _is_int_scalar(val: Any) -> bool:
    return not _is_bool_scalar(val) and isinstance(val, (int, np.integer))


def _is_float_scalar(val: Any) -> bool:
    return isinstance(val, (float, np.floating))


def _is_str_scalar(val: Any) -> bool:
    return isinstance(val, (str, np.str_))


def _typed_label_key(val: Any, *, numeric_schema: bool = False) -> tuple[str, Any]:
    """Build a collision-free identity key preserving distinct string representations."""
    if _is_bool_scalar(val):
        return ("bool", bool(val))
    if _is_int_scalar(val):
        return ("num", float(int(val))) if numeric_schema else ("int", int(val))
    if _is_float_scalar(val):
        fv = float(val)
        if not math.isfinite(fv):
            return ("nonfinite", str(val))
        norm = 0.0 if fv == 0.0 else fv
        if numeric_schema:
            return ("num", norm)
        return ("int", int(norm)) if norm.is_integer() else ("float", norm)
    if _is_str_scalar(val):
        return ("str", str(val))
    return ("obj", repr(val))


def _strict_numeric_equiv_token(val: Any) -> str | None:
    """Return a canonical integer string ONLY for unambiguous numeric representations.

    Leading-zero categorical strings such as '001' or '01', booleans, and non-integer
    floats such as '1.5' return None and are never coerced.
    """
    if _is_bool_scalar(val):
        return None
    if _is_int_scalar(val):
        return str(int(val))
    if _is_float_scalar(val):
        fv = float(val)
        if math.isfinite(fv) and fv.is_integer():
            return "0" if fv == 0.0 else str(int(fv))
        return None
    if _is_str_scalar(val):
        s = str(val).strip()
        if not _STRICT_INT_LIKE_STR_RE.match(s):
            return None
        try:
            fv = float(s)
        except ValueError:
            return None
        if math.isfinite(fv) and fv.is_integer():
            return "0" if fv == 0.0 else str(int(fv))
    return None


def _build_strict_numeric_token_map(labels: Sequence[Any]) -> dict[str, Any]:
    """Build a bijective numeric-equivalence token map or fail closed on collision.

    Returns an empty dict when the vocabulary is not wholly numeric-canonical.
    Raises LabelDomainCollisionError if two distinct original classes map to one token.
    """
    # Deduplicate exact string/value identity first without collapsing distinct strings.
    unique_by_exact: dict[tuple[str, Any], Any] = {}
    for lbl in labels:
        ek = _typed_label_key(lbl, numeric_schema=False)
        if ek not in unique_by_exact:
            unique_by_exact[ek] = lbl

    tok_map: dict[str, Any] = {}
    tok_src_key: dict[str, tuple[str, Any]] = {}
    for ek, lbl in unique_by_exact.items():
        tok = _strict_numeric_equiv_token(lbl)
        if tok is None:
            return {}
        if tok in tok_map and tok_src_key[tok] != ek:
            raise LabelDomainCollisionError(
                f"Ambiguous canonical label collision: {tok_map[tok]!r} and {lbl!r} both map to token {tok!r}."
            )
        tok_map[tok] = lbl
        tok_src_key[tok] = ek
    return tok_map


def _canonical_label_token(val: Any) -> str:
    """Return a lossless typed representation token without collapsing distinct string classes."""
    kind, inner = _typed_label_key(val, numeric_schema=False)
    return f"{kind}:{inner}"


def _reconcile_classification_labels(
    y_t: np.ndarray,
    y_p: np.ndarray,
    y_train: np.ndarray | None,
    *,
    target_dtype_kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Reconcile classification label representations strictly and bijectively.

    Rules:
    1. Preserve distinct string labels verbatim ('001', '1', '1.0', '1.' never collide).
    2. Under an authoritative numeric target schema (int/uint/float), int and float
       values representing the same number (e.g. 1 and 1.0) are treated as equivalent.
    3. Cross-representation normalization (e.g. '0'/'1' vs 0/1, H2O '1.'/'2.'/'3.' vs
       '1'/'2'/'3') is allowed ONLY when the reference training vocabulary maps 1-to-1
       onto unambiguous numeric tokens with zero collisions and zero leading-zero codes.
    4. Any canonical-token collision raises LabelDomainCollisionError (fail closed).
    5. Evaluation labels (y_true) absent from y_train are preserved intact, never dropped.
    """
    ytr_arr = np.asarray(y_train) if y_train is not None and len(y_train) > 0 else None
    ref_arr = ytr_arr if ytr_arr is not None else y_t
    inferred_kind = target_dtype_kind or ref_arr.dtype.kind
    ref_vals = ref_arr.tolist()
    yt_vals = y_t.tolist()
    yp_vals = y_p.tolist()

    # Check if authoritative target schema is purely numeric (int/uint/float, no bools/strings).
    numeric_schema = inferred_kind in ("i", "u", "f") or (
        inferred_kind == "O"
        and len(ref_vals) > 0
        and all((_is_int_scalar(x) or _is_float_scalar(x)) for x in ref_vals)
    )
    if numeric_schema:
        ref_num_keys = {_typed_label_key(x, numeric_schema=True) for x in ref_vals}
        yt_num_keys = {_typed_label_key(x, numeric_schema=True) for x in yt_vals}
        yp_num_keys = {_typed_label_key(x, numeric_schema=True) for x in yp_vals}
        # Only coerce numeric/numeric directly; mixed string preds go through collision-checked token map below.
        if all(k[0] == "num" for k in ref_num_keys | yp_num_keys) and all(
            k[0] == "num" for k in yt_num_keys
        ):
            return (
                np.asarray([float(x) for x in yt_vals], dtype=np.float64),
                np.asarray([float(x) for x in yp_vals], dtype=np.float64),
                (np.asarray([float(x) for x in ref_vals], dtype=np.float64) if ytr_arr is not None else None),
            )

    # Exact typed match: preserve distinct string labels ('001', '1', '1.0', '1.') verbatim.
    ref_exact_keys = {_typed_label_key(x, numeric_schema=False) for x in ref_vals}
    yt_exact_keys = {_typed_label_key(x, numeric_schema=False) for x in yt_vals}
    yp_exact_keys = {_typed_label_key(x, numeric_schema=False) for x in yp_vals}
    if yp_exact_keys.issubset(ref_exact_keys) and (
        all(k[0] == "str" for k in ref_exact_keys | yt_exact_keys | yp_exact_keys)
        or all(k[0] == "bool" for k in ref_exact_keys | yt_exact_keys | yp_exact_keys)
        or all(k[0] == "int" for k in ref_exact_keys | yt_exact_keys | yp_exact_keys)
    ):
        return y_t, y_p, ytr_arr

    # Strict bijective numeric-equivalence normalization for known cross-representation cases
    # (e.g., string '0'/'1' vs int 0/1, H2O '1'/'2'/'3' vs '1.'/'2.'/'3.', mixed int/str under numeric schema).
    # First check canonical-token collisions across the full reference vocabulary (fail closed!).
    tok_map = _build_strict_numeric_token_map(ref_vals)
    if not tok_map:
        return y_t, y_p, ytr_arr

    # Also verify every prediction token is unambiguous and present in tok_map.
    yp_toks = [_strict_numeric_equiv_token(x) for x in yp_vals]
    if any(t is None or t not in tok_map for t in yp_toks):
        return y_t, y_p, ytr_arr

    # Map predictions onto the authoritative reference vocabulary; preserve any unseen y_test labels verbatim.
    y_p_restored = np.asarray([tok_map[t] for t in yp_toks], dtype=ref_arr.dtype if ref_arr.dtype.kind != "O" else object)
    yt_restored_list: list[Any] = []
    for x in yt_vals:
        if _typed_label_key(x, numeric_schema=False) in ref_exact_keys:
            yt_restored_list.append(x)
        else:
            tx = _strict_numeric_equiv_token(x)
            yt_restored_list.append(tok_map[tx] if (tx is not None and tx in tok_map) else x)
    # If unseen y_test labels have a different Python type than ref_arr, promote to object/str safely.
    try:
        y_t_restored = np.asarray(yt_restored_list, dtype=ref_arr.dtype if ref_arr.dtype.kind != "O" else object)
    except (TypeError, ValueError):
        y_t_restored = np.asarray([str(x) for x in yt_restored_list], dtype=str)
        y_p_restored = np.asarray([str(x) for x in y_p_restored.tolist()], dtype=str)
        ytr_arr = np.asarray([str(x) for x in ref_vals], dtype=str) if ytr_arr is not None else None
    return y_t_restored, y_p_restored, ytr_arr


def evaluate_gc2_predictions(
    *,
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    y_train: np.ndarray | None = None,
    primary_metric: str | None = None,
    require_train_baseline: bool = False,
    target_dtype_kind: str | None = None,
) -> dict[str, Any]:
    """Compute GC2 metrics, cohort-independent fixed skill score, and strict no-substitution status."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if y_t.ndim != 1 or y_p.ndim != 1 or len(y_t) == 0 or len(y_p) != len(y_t):
        return {
            "status": "invalid_artifact",
            "failure_class": FailureClass.INVALID_ARTIFACT.value,
            "error": f"Prediction shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}",
            "primary_metric_name": primary_metric,
            "primary_score": None,
            "skill_score": None,
            "baseline_score": None,
            "baseline_source": None,
        }

    if task_type == "regression":
        try:
            y_tf = y_t.astype(np.float64)
            y_pf = y_p.astype(np.float64)
        except (TypeError, ValueError) as exc:
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": f"Non-numeric regression prediction: {exc}",
                "primary_metric_name": primary_metric or "norm_rmse_skill",
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
        if not np.all(np.isfinite(y_tf)) or not np.all(np.isfinite(y_pf)):
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": "Non-finite (NaN/Inf) values in regression predictions.",
                "primary_metric_name": primary_metric or "norm_rmse_skill",
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
        if require_train_baseline and (y_train is None or len(y_train) == 0):
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": "y_train baseline is required for official regression evaluation.",
                "primary_metric_name": primary_metric or "norm_rmse_skill",
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
        rmse = float(root_mean_squared_error(y_tf, y_pf))
        mae = float(mean_absolute_error(y_tf, y_pf))
        r2 = float(r2_score(y_tf, y_pf)) if len(y_tf) >= 2 and np.std(y_tf) > 1e-12 else 0.0
        if y_train is not None and len(y_train) > 0:
            baseline_mean = float(np.mean(np.asarray(y_train, dtype=np.float64)))
            baseline_source = "train_mean_dummy"
        else:
            baseline_mean = float(np.mean(y_tf))
            baseline_source = "test_mean_fallback"
        rmse_dummy = float(np.sqrt(np.mean((y_tf - baseline_mean) ** 2)))
        if rmse_dummy <= 1e-12:
            norm_rmse_skill = 1.0 if rmse <= 1e-12 else -1.0
        else:
            norm_rmse_skill = float(np.clip(1.0 - rmse / rmse_dummy, -1.0, 1.0))

        eff_metric = primary_metric or "norm_rmse_skill"
        primary_val = norm_rmse_skill if eff_metric == "norm_rmse_skill" else (-rmse if eff_metric == "neg_rmse" else r2)
        skill_info = compute_fixed_skill_score(
            metric_name=eff_metric,
            raw_value=float(primary_val),
            baseline_value=rmse_dummy if eff_metric == "neg_rmse" else 0.0,
            baseline_source=baseline_source,
        )
        return {
            "status": "ok",
            "primary_metric_name": eff_metric,
            "primary_score": round(float(primary_val), 6),
            "skill_score": skill_info["skill_score"],
            "baseline_score": round(rmse_dummy, 6) if eff_metric == "neg_rmse" else 0.0,
            "baseline_source": baseline_source,
            "norm_rmse_skill": round(norm_rmse_skill, 6),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "r2": round(r2, 6),
        }

    eff_metric = primary_metric or ("roc_auc" if task_type == "binary" else "neg_log_loss")
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in y_p.tolist()):
        return {
            "status": "invalid_artifact",
            "failure_class": FailureClass.INVALID_ARTIFACT.value,
            "error": "Classification y_pred contains null or non-finite values.",
            "primary_metric_name": eff_metric,
            "primary_score": None,
            "skill_score": None,
            "baseline_score": None,
            "baseline_source": None,
        }
    if y_proba is not None:
        try:
            raw_probs = np.asarray(y_proba, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": f"Non-numeric y_proba artifact: {exc}",
                "primary_metric_name": eff_metric,
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
        if (
            raw_probs.ndim != 2
            or raw_probs.shape[0] != len(y_t)
            or raw_probs.shape[1] < 2
            or not np.all(np.isfinite(raw_probs))
            or np.any(raw_probs < -1e-6)
            or np.any(raw_probs > 1.0 + 1e-6)
            or np.any(np.abs(np.sum(raw_probs, axis=1) - 1.0) > 1e-2)
        ):
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": f"Invalid y_proba artifact shape/domain/normalization: shape={raw_probs.shape}",
                "primary_metric_name": eff_metric,
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
    y_train_eff: np.ndarray | None = np.asarray(y_train) if y_train is not None else None
    try:
        y_t, y_p, y_train_eff = _reconcile_classification_labels(
            y_t,
            y_p,
            y_train_eff,
            target_dtype_kind=target_dtype_kind,
        )
    except LabelDomainCollisionError as exc:
        return {
            "status": "invalid_artifact",
            "failure_class": FailureClass.INVALID_ARTIFACT.value,
            "error": str(exc),
            "primary_metric_name": eff_metric,
            "primary_score": None,
            "skill_score": None,
            "baseline_score": None,
            "baseline_source": None,
        }
    y_train = y_train_eff
    inferred_num_schema = (target_dtype_kind or (y_train.dtype.kind if y_train is not None and len(y_train) > 0 else y_t.dtype.kind)) in ("i", "u", "f")
    if y_train is not None and len(y_train) > 0:
        allowed_keys = {_typed_label_key(x, numeric_schema=inferred_num_schema) for x in y_train.tolist()}
        pred_keys = {_typed_label_key(x, numeric_schema=inferred_num_schema) for x in y_p.tolist()}
        if not pred_keys.issubset(allowed_keys):
            unknown_display = sorted({repr(x) for x in y_p.tolist() if _typed_label_key(x, numeric_schema=inferred_num_schema) not in allowed_keys})
            return {
                "status": "invalid_artifact",
                "failure_class": FailureClass.INVALID_ARTIFACT.value,
                "error": f"Classification y_pred contains unknown class labels not present in y_train: {unknown_display[:6]}",
                "primary_metric_name": eff_metric,
                "primary_score": None,
                "skill_score": None,
                "baseline_score": None,
                "baseline_source": None,
            }
    try:
        acc = float(accuracy_score(y_t, y_p))
        bal_acc = float(balanced_accuracy_score(y_t, y_p))
        f1_mac = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    except (TypeError, ValueError) as exc:
        return {
            "status": "invalid_artifact",
            "failure_class": FailureClass.INVALID_ARTIFACT.value,
            "error": f"Classification label compatibility error: {exc}",
            "primary_metric_name": eff_metric,
            "primary_score": None,
            "skill_score": None,
            "baseline_score": None,
            "baseline_source": None,
        }

    classes_test = np.unique(y_t)
    classes_ref = np.unique(y_train) if y_train is not None and len(y_train) > 0 else classes_test
    ref_key_set = {_typed_label_key(x, numeric_schema=inferred_num_schema) for x in classes_ref.tolist()}
    unseen_test_labels = sorted(
        {str(x) for x in classes_test.tolist() if _typed_label_key(x, numeric_schema=inferred_num_schema) not in ref_key_set}
    )
    has_unseen_test_labels = len(unseen_test_labels) > 0
    n_classes = max(2, int(len(classes_ref)))

    roc_auc: float | None = None
    pr_auc: float | None = None
    ll: float | None = None
    brier: float | None = None
    ece: float | None = None

    pos_prevalence = (
        float(np.mean((y_t == classes_test[-1]).astype(np.float64)))
        if (task_type == "binary" and len(classes_test) == 2 and not has_unseen_test_labels)
        else None
    )

    if y_proba is not None and not has_unseen_test_labels:
        probs = np.asarray(y_proba, dtype=np.float64)
        if probs.ndim == 2 and probs.shape[1] >= 2 and np.all(np.isfinite(probs)):
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            try:
                if len(classes_ref) == probs.shape[1]:
                    ll_labels: Any = classes_ref
                elif (
                    np.issubdtype(y_t.dtype, np.integer)
                    and int(np.max(y_t)) < probs.shape[1]
                    and int(np.min(y_t)) >= 0
                ):
                    ll_labels = np.arange(probs.shape[1])
                else:
                    ll_labels = classes_test
                ll = float(log_loss(y_t, probs, labels=ll_labels))
            except Exception:
                ll = None
            if task_type == "binary" and probs.shape[1] == 2 and len(classes_test) == 2:
                pos_label = classes_test[-1]
                y_bin = (y_t == pos_label).astype(np.int64)
                try:
                    roc_auc = float(roc_auc_score(y_bin, probs[:, 1]))
                except Exception:
                    roc_auc = None
                try:
                    pr_auc = float(average_precision_score(y_bin, probs[:, 1]))
                except Exception:
                    pr_auc = None
                try:
                    brier = float(brier_score_loss(y_bin, probs[:, 1]))
                    ece = _compute_ece(y_bin, probs[:, 1])
                except Exception:
                    brier = None
                    ece = None
            elif probs.shape[1] > 2 and len(classes_test) >= 2:
                try:
                    roc_labels = classes_ref if len(classes_ref) == probs.shape[1] else None
                    roc_auc = (
                        float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro", labels=roc_labels))
                        if roc_labels is not None
                        else float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro"))
                    )
                    if roc_auc is not None and not math.isfinite(roc_auc):
                        roc_auc = None
                except Exception:
                    roc_auc = None

    # Constant-probability prior dummy baseline for log-loss & majority class for accuracy
    if y_train is not None and len(y_train) > 0:
        uniq_tr, cnts_tr = np.unique(y_train, return_counts=True)
        # Laplace smoothing (alpha=1e-3) prevents log(0) when an unseen rare label occurs
        prob_map = {lbl: (cnt + 1e-3) / (float(len(y_train)) + 1e-3 * max(n_classes, len(uniq_tr))) for lbl, cnt in zip(uniq_tr, cnts_tr)}
        default_p = 1e-3 / (float(len(y_train)) + 1e-3 * max(n_classes, len(uniq_tr)))
        dummy_ll = float(-np.mean([math.log(max(1e-7, prob_map.get(lbl, default_p))) for lbl in y_t]))
        ll_source = "train_prior_dummy"
        maj_rate = float(np.max(cnts_tr) / len(y_train))
        maj_source = "train_majority_class"
    else:
        dummy_ll = math.log(max(2, probs.shape[1] if (y_proba is not None and np.asarray(y_proba).ndim == 2) else n_classes))
        ll_source = "uniform_prior_fallback"
        maj_rate = 1.0 / n_classes
        maj_source = "uniform_fallback"

    # Strict no-substitution rule: probabilistic pre-registered metrics fail cleanly if probabilities missing
    metric_lookup: dict[str, float | None] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "neg_log_loss": (-ll if ll is not None else None),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_macro": f1_mac,
    }
    primary_val = metric_lookup.get(eff_metric)
    if primary_val is None or not math.isfinite(primary_val):
        if has_unseen_test_labels and y_proba is not None:
            fail_status = "undefined_metric_unseen_test_labels"
            fail_class = FailureClass.UNSUPPORTED_TASK.value
            fail_err = (
                f"Evaluation set contains authentic class labels absent from y_train ({unseen_test_labels[:6]}); "
                f"probability-domain metric {eff_metric!r} is undefined without discarding rows."
            )
        else:
            fail_status = "undefined_metric" if y_proba is not None else "missing_probabilities"
            fail_class = (
                FailureClass.MISSING_PROBABILITIES.value
                if fail_status == "missing_probabilities"
                else FailureClass.INVALID_ARTIFACT.value
            )
            fail_err = f"Pre-registered metric {eff_metric!r} failed ({fail_status})."
        return {
            "status": fail_status,
            "failure_class": fail_class,
            "error": fail_err,
            "has_unseen_test_labels": has_unseen_test_labels,
            "unseen_test_labels": unseen_test_labels,
            "primary_metric_name": eff_metric,
            "primary_score": None,
            "skill_score": None,
            "baseline_score": None,
            "baseline_source": None,
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "f1_macro": round(f1_mac, 6),
            "roc_auc": round(roc_auc, 6) if (roc_auc is not None and math.isfinite(roc_auc)) else None,
            "pr_auc": round(pr_auc, 6) if (pr_auc is not None and math.isfinite(pr_auc)) else None,
            "log_loss": round(ll, 6) if (ll is not None and math.isfinite(ll)) else None,
            "brier_score": round(brier, 6) if (brier is not None and math.isfinite(brier)) else None,
            "ece": round(ece, 6) if (ece is not None and math.isfinite(ece)) else None,
        }

    b_val: float | None = None
    b_src = "fixed_reference"
    if eff_metric == "pr_auc":
        b_val = pos_prevalence
        b_src = "test_positive_prevalence"
    elif eff_metric == "neg_log_loss":
        b_val = dummy_ll
        b_src = ll_source
    elif eff_metric == "accuracy":
        b_val = maj_rate
        b_src = maj_source

    skill_info = compute_fixed_skill_score(
        metric_name=eff_metric,
        raw_value=float(primary_val),
        baseline_value=b_val,
        n_classes=n_classes,
        baseline_source=b_src,
    )

    return {
        "status": "ok",
        "has_unseen_test_labels": has_unseen_test_labels,
        "unseen_test_labels": unseen_test_labels,
        "primary_metric_name": eff_metric,
        "primary_score": round(float(primary_val), 6),
        "skill_score": skill_info["skill_score"],
        "baseline_score": skill_info["baseline_score"],
        "baseline_source": skill_info["baseline_source"],
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "f1_macro": round(f1_mac, 6),
        "roc_auc": round(roc_auc, 6) if (roc_auc is not None and math.isfinite(roc_auc)) else None,
        "pr_auc": round(pr_auc, 6) if (pr_auc is not None and math.isfinite(pr_auc)) else None,
        "log_loss": round(ll, 6) if (ll is not None and math.isfinite(ll)) else None,
        "brier_score": round(brier, 6) if (brier is not None and math.isfinite(brier)) else None,
        "ece": round(ece, 6) if (ece is not None and math.isfinite(ece)) else None,
    }


def compute_bradley_terry_mle(
    pairwise_wins: Mapping[str, Mapping[str, float]],
    *,
    max_iter: int = 500,
    tol: float = 1e-10,
    laplace: float = 1e-4,
) -> dict[str, float]:
    """Compute strictly order-invariant Bradley-Terry ratings via MM fixed-point iteration."""
    entrants = sorted(pairwise_wins.keys())
    n = len(entrants)
    if n == 0:
        return {}
    if n == 1:
        return {entrants[0]: 1500.0}

    idx = {e: i for i, e in enumerate(entrants)}
    w = np.zeros((n, n), dtype=np.float64)
    for a in entrants:
        for b, val in pairwise_wins.get(a, {}).items():
            if b in idx and a != b:
                w[idx[a], idx[b]] = float(val) + laplace
    n_matches = w + w.T
    wins_i = np.sum(w, axis=1)

    pi = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        pi_old = pi.copy()
        denom_mat = pi[:, None] + pi[None, :]
        np.fill_diagonal(denom_mat, 1.0)
        inv_sum = np.sum(n_matches / denom_mat, axis=1)
        pi = wins_i / np.maximum(inv_sum, 1e-15)
        pi = pi / np.exp(np.mean(np.log(np.maximum(pi, 1e-15))))
        if np.max(np.abs(pi - pi_old)) < tol:
            break

    ratings = 1500.0 + 400.0 * np.log10(np.maximum(pi, 1e-15))
    ratings = ratings - np.mean(ratings) + 1500.0
    return {e: round(float(ratings[idx[e]]), 1) for e in entrants}


def classify_record_outcome(rec: Mapping[str, Any]) -> tuple[RecordOutcomeKind, str]:
    """Classify a single execution record into VALID, ENTRANT_FAILURE, or INFRA_INVALID."""
    err_cls = str(rec.get("failure_class") or rec.get("error_class") or "").strip().upper()
    if err_cls in _INFRA_FAILURE_NAMES:
        return RecordOutcomeKind.INFRA_INVALID, err_cls

    raw_status = str(rec.get("status") or "").strip().lower()
    raw_state = str(rec.get("state") or "").strip().lower()
    status = raw_status or ("ok" if raw_state == "completed" else raw_state)
    if status == "ok":
        # Must carry a finite metric/skill score to be counted valid
        raw = rec.get("skill_score")
        if raw is None:
            raw = rec.get("score")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            return RecordOutcomeKind.VALID, FailureClass.NONE.value
        return RecordOutcomeKind.ENTRANT_FAILURE, FailureClass.INVALID_ARTIFACT.value

    if err_cls:
        return RecordOutcomeKind.ENTRANT_FAILURE, err_cls
    status_map = {
        "timeout": FailureClass.TIMEOUT.value,
        "cancelled": FailureClass.CANCELLED.value,
        "missing_probabilities": FailureClass.MISSING_PROBABILITIES.value,
        "unsupported_task": FailureClass.UNSUPPORTED_TASK.value,
        "not_installed": FailureClass.INSTALL_FAILURE.value,
        "incompatible": FailureClass.UNSUPPORTED_TASK.value,
    }
    return RecordOutcomeKind.ENTRANT_FAILURE, status_map.get(status, FailureClass.MODEL_FAILURE.value)


def _record_fixed_skill(rec: Mapping[str, Any]) -> float | None:
    """Extract cohort-independent fixed-baseline skill score for a VALID record."""
    if isinstance(rec.get("skill_score"), (int, float)) and math.isfinite(float(rec["skill_score"])):
        return float(np.clip(float(rec["skill_score"]), -1.0, 1.0))

    raw = rec.get("score")
    if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        return None
    val = float(raw)

    pm = rec.get("primary_metric_name") or rec.get("primary_metric")
    if pm is None:
        tt = str(rec.get("task_type", "")).lower()
        if tt == "regression":
            pm = "norm_rmse_skill"
        elif tt == "multiclass" and val <= 0.0:
            pm = "neg_log_loss"
        elif tt in ("binary", "multiclass") and val >= 0.0:
            pm = "roc_auc"
        else:
            pm = "norm_rmse_skill"

    info = compute_fixed_skill_score(
        metric_name=str(pm),
        raw_value=val,
        baseline_value=rec.get("baseline_score"),
        n_classes=rec.get("n_classes"),
        baseline_source=str(rec.get("baseline_source") or "fixed_reference"),
    )
    return float(info["skill_score"]) if info["skill_score"] is not None else None


def _compute_viz_cohort_percentiles(
    ds_skill_by_ent: Mapping[str, Mapping[str, float]],
    all_entrants: Sequence[str],
    datasets: Sequence[str],
) -> dict[str, float | None]:
    """Optional cohort-relative percentile strictly for visualization; NEVER used in official scoring/inference."""
    pcts: dict[str, list[float]] = defaultdict(list)
    for ds in datasets:
        vals: list[tuple[str, float]] = []
        for ent in all_entrants:
            v = ds_skill_by_ent.get(ent, {}).get(ds)
            if v is not None:
                vals.append((ent, v))
        if not vals:
            continue
        lo = min(v for _, v in vals)
        hi = max(v for _, v in vals)
        for ent, v in vals:
            p = 1.0 if abs(hi - lo) <= 1e-12 else (v - lo) / (hi - lo)
            pcts[ent].append(p)
    return {ent: (round(mean(pcts[ent]), 6) if pcts[ent] else None) for ent in all_entrants}


def _rank_board(
    records: Sequence[Mapping[str, Any]],
    *,
    eligible_entrants: Sequence[str] | None = None,
    expected_datasets: Sequence[str] | None = None,
    score_extractor: Callable[[Mapping[str, Any]], float | None],
    higher_is_better: bool = True,
    alpha: float = 0.05,
    bootstrap_reps: int = 1000,
    seed: int = 42,
    include_viz_percentile: bool = True,
    score_failures_with_extractor: bool = False,
) -> dict[str, Any]:
    """Rank entrants using cohort-independent valid scores and two-part failure accounting.

    Queued / not-yet-dispatched datasets (where an entrant has neither a valid execution,
    an entrant failure, nor an infra invalidation) are excluded from ordinal failure ranks
    and pairwise losses.
    """
    all_entrants = sorted(set(eligible_entrants or []) | {str(r["entrant_id"]) for r in records})
    if not all_entrants:
        return {"standings": [], "bradley_terry": {}, "n_datasets": 0, "ds_means_per_ent": {}}

    observed_datasets = sorted({str(r["dataset_id"]) for r in records})
    all_datasets = sorted(set(expected_datasets or ()) | set(observed_datasets))
    valid_by_ds_ent: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fail_by_ds_ent: dict[str, set[str]] = defaultdict(set)
    infra_only_by_ds_ent: dict[str, set[str]] = defaultdict(set)
    observed_ds_set = set(observed_datasets)

    valid_counts: dict[str, int] = defaultdict(int)
    entrant_fail_counts: dict[str, int] = defaultdict(int)
    infra_invalid_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)
    failure_breakdown: dict[str, Counter[str]] = defaultdict(Counter)
    wall_times: dict[str, list[float]] = defaultdict(list)
    wall_times_all: dict[str, list[float]] = defaultdict(list)
    peak_rss: dict[str, list[float]] = defaultdict(list)
    pending_ds_counts: dict[str, int] = defaultdict(int)

    for r in records:
        ent = str(r["entrant_id"])
        ds = str(r["dataset_id"])
        outcome, fclass = classify_record_outcome(r)
        total_counts[ent] += 1
        if isinstance(r.get("train_time_s"), (int, float)) and math.isfinite(float(r["train_time_s"])) and float(r["train_time_s"]) >= 0.0:
            wall_times_all[ent].append(float(r["train_time_s"]))

        if outcome == RecordOutcomeKind.INFRA_INVALID:
            infra_invalid_counts[ent] += 1
            failure_breakdown[ent][fclass] += 1
            infra_only_by_ds_ent[ds].add(ent)
            continue

        if outcome == RecordOutcomeKind.VALID:
            val = score_extractor(r)
            if val is not None and math.isfinite(float(val)):
                valid_counts[ent] += 1
                valid_by_ds_ent[ds][ent].append(float(val))
                if isinstance(r.get("train_time_s"), (int, float)) and float(r["train_time_s"]) >= 0.0:
                    wall_times[ent].append(float(r["train_time_s"]))
                if isinstance(r.get("peak_rss_mb"), (int, float)) and float(r["peak_rss_mb"]) > 0.0:
                    peak_rss[ent].append(float(r["peak_rss_mb"]))
            else:
                entrant_fail_counts[ent] += 1
                failure_breakdown[ent][FailureClass.INVALID_ARTIFACT.value] += 1
                fail_by_ds_ent[ds].add(ent)
        else:
            entrant_fail_counts[ent] += 1
            failure_breakdown[ent][fclass] += 1
            if score_failures_with_extractor:
                fval = score_extractor(r)
                if fval is not None and math.isfinite(float(fval)):
                    valid_by_ds_ent[ds][ent].append(float(fval))
                else:
                    fail_by_ds_ent[ds].add(ent)
            else:
                fail_by_ds_ent[ds].add(ent)

    ranks_per_ent: dict[str, list[float]] = defaultdict(list)
    ds_valid_means: dict[str, dict[str, float]] = defaultdict(dict)
    pairwise_wins: dict[str, dict[str, float]] = {a: {b: 0.0 for b in all_entrants if b != a} for a in all_entrants}

    for ds in all_datasets:
        if ds not in observed_ds_set:
            # Expected dataset has not been executed yet; preserve in denominator without fabricating ranks.
            continue
        valid_entries: list[tuple[str, float]] = []
        failed_ents: list[str] = []
        for ent in all_entrants:
            vals = valid_by_ds_ent[ds].get(ent)
            if vals:
                m = sum(vals) / len(vals)
                ds_valid_means[ent][ds] = m
                valid_entries.append((ent, m))
            elif ent in fail_by_ds_ent[ds]:
                failed_ents.append(ent)
            else:
                # Pending / unscheduled / infra-exempt cell: exclude from dataset ranks and pairwise losses
                pending_ds_counts[ent] += 1
                continue

        ordered = sorted(valid_entries, key=lambda kv: kv[1], reverse=higher_is_better)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and abs(ordered[i][1] - ordered[j][1]) <= 1e-9:
                j += 1
            avg_rank = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_per_ent[ordered[k][0]].append(avg_rank)
            i = j

        if failed_ents:
            start_r = len(ordered) + 1
            end_r = len(ordered) + len(failed_ents)
            fail_avg_rank = sum(range(start_r, end_r + 1)) / len(failed_ents)
            for ent in failed_ents:
                ranks_per_ent[ent].append(fail_avg_rank)

        # Pairwise ordinal outcomes per dataset: valid beats failed; valid ties excluded infra cells
        participating = [e for e, _ in ordered] + failed_ents
        valid_lookup = {e: v for e, v in ordered}
        for idx_a, a in enumerate(participating):
            for b in participating[idx_a + 1 :]:
                va = valid_lookup.get(a)
                vb = valid_lookup.get(b)
                if va is not None and vb is not None:
                    diff = (va - vb) if higher_is_better else (vb - va)
                    if diff > 1e-9:
                        pairwise_wins[a][b] += 1.0
                    elif diff < -1e-9:
                        pairwise_wins[b][a] += 1.0
                    else:
                        pairwise_wins[a][b] += 0.5
                        pairwise_wins[b][a] += 0.5
                elif va is not None and vb is None:
                    pairwise_wins[a][b] += 1.0
                elif va is None and vb is not None:
                    pairwise_wins[b][a] += 1.0
                else:
                    pairwise_wins[a][b] += 0.5
                    pairwise_wins[b][a] += 0.5

    bt_ratings = compute_bradley_terry_mle(pairwise_wins)
    viz_pct = _compute_viz_cohort_percentiles(ds_valid_means, all_entrants, all_datasets) if include_viz_percentile else {}
    n_expected_ds = len(all_datasets)

    standings: list[dict[str, Any]] = []
    for ent in all_entrants:
        v_map = ds_valid_means.get(ent, {})
        if v_map:
            ci = clustered_bootstrap_mean_ci(
                {ds: [val] for ds, val in v_map.items()},
                repetitions=bootstrap_reps,
                seed=seed,
                confidence=1.0 - alpha,
            )
            mean_sc: float | None = float(ci["mean"])
            ci_low: float | None = float(ci["ci_low"])
            ci_high: float | None = float(ci["ci_high"])
            status_str = "OK"
        else:
            mean_sc = None
            ci_low = None
            ci_high = None
            status_str = (
                "NO_RECORDS"
                if total_counts[ent] == 0
                else ("INFRA_INVALID_ONLY" if entrant_fail_counts[ent] == 0 else "NO_VALID_RUNS")
            )

        v_cnt = valid_counts[ent]
        ef_cnt = entrant_fail_counts[ent]
        denom = v_cnt + ef_cnt
        comp_rate = (v_cnt / denom) if denom > 0 else 0.0
        rel_adj_skill = round(mean_sc * comp_rate, 6) if mean_sc is not None else 0.0

        r_list = ranks_per_ent.get(ent)
        m_rank: float | None = round(mean(r_list), 4) if r_list else None
        med_rank: float | None = round(median(r_list), 4) if r_list else None

        wt = sorted(wall_times[ent])
        p95_wt = float(np.percentile(wt, 95)) if wt else 0.0
        standings.append(
            {
                "entrant_id": ent,
                "status": status_str,
                "mean_rank": m_rank,
                "median_rank": med_rank,
                "mean_score": mean_sc,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "reliability_adjusted_skill": rel_adj_skill,
                "viz_cohort_percentile": viz_pct.get(ent),
                "bradley_terry_rating": bt_ratings.get(ent, 1500.0),
                "completion_rate": round(comp_rate, 4),
                "valid_runs": v_cnt,
                "valid_completed_runs": v_cnt,
                "failures": ef_cnt,
                "infra_invalid_runs": infra_invalid_counts[ent],
                "total_runs": total_counts[ent],
                "pending_datasets": pending_ds_counts[ent] + max(0, n_expected_ds - len(observed_ds_set)),
                "valid_datasets": len(v_map),
                "expected_datasets": n_expected_ds,
                "dataset_coverage": round(len(v_map) / max(1, n_expected_ds), 4) if n_expected_ds > 0 else 0.0,
                "failure_breakdown": dict(sorted(failure_breakdown[ent].items())),
                "mean_train_time_s": round(mean(wt), 3) if wt else 0.0,
                "median_train_time_s": round(median(wt), 3) if wt else 0.0,
                "p95_train_time_s": round(p95_wt, 3),
                "mean_wall_time_all_attempts_s": round(mean(wall_times_all[ent]), 3) if wall_times_all[ent] else 0.0,
                "mean_peak_rss_mb": round(mean(peak_rss[ent]), 2) if peak_rss[ent] else 0.0,
                "n_datasets": len(v_map),
            }
        )

    standings.sort(
        key=lambda row: (
            row["valid_runs"] == 0,
            row["failures"] > 0 and row["valid_runs"] == 0,
            row["mean_rank"] if row["mean_rank"] is not None else float(len(all_entrants)),
            -(row["mean_score"] if row["mean_score"] is not None else -999.0),
            -row["bradley_terry_rating"],
            -row["completion_rate"],
            row["entrant_id"],
        )
    )
    for rank_pos, row in enumerate(standings, start=1):
        row["rank"] = rank_pos

    return {
        "standings": standings,
        "bradley_terry": bt_ratings,
        "n_datasets": n_expected_ds,
        "ds_means_per_ent": ds_valid_means,
    }


def _build_boards_and_overall(
    primary_recs: Sequence[Mapping[str, Any]],
    rob_recs: Sequence[Mapping[str, Any]],
    *,
    entrants_present: Sequence[str],
    eff_expected_primary_ds: Sequence[str] | None,
    has_invalid_stage: bool,
    has_stage_b: bool,
    exploratory_only: bool,
    alpha: float,
    bootstrap_reps: int,
    seed: int,
) -> dict[str, Any]:
    """Build all 8 GC2 boards and 5-component overall composite without renormalization."""

    def _compute_eff_score(r: Mapping[str, Any]) -> float | None:
        sk = _record_fixed_skill(r)
        if sk is None:
            return None
        t = max(0.01, float(r.get("train_time_s", 1.0)))
        b = max(1.0, float(r.get("budget_s", 60.0)))
        speed_bonus = max(0.0, 1.0 - t / b)
        return round(0.7 * max(0.0, sk) + 0.3 * speed_bonus, 6)

    def _reliability_extractor(r: Mapping[str, Any]) -> float | None:
        outcome, _ = classify_record_outcome(r)
        if outcome == RecordOutcomeKind.VALID:
            return 1.0
        if outcome == RecordOutcomeKind.ENTRANT_FAILURE:
            return 0.0
        return None

    pq_board = _rank_board(
        primary_recs,
        eligible_entrants=entrants_present,
        expected_datasets=eff_expected_primary_ds,
        score_extractor=_record_fixed_skill,
        alpha=alpha,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )
    cls_recs = [r for r in primary_recs if r.get("task_type") in ("binary", "multiclass")]
    reg_recs = [r for r in primary_recs if r.get("task_type") == "regression"]
    gen_recs = [r for r in primary_recs if r.get("split_kind") in ("temporal", "grouped", "shift") or r.get("track_scope") == "beyond_iid"]

    cls_board = (
        _rank_board(cls_recs, eligible_entrants=entrants_present, score_extractor=_record_fixed_skill, alpha=alpha, bootstrap_reps=bootstrap_reps, seed=seed)
        if cls_recs
        else {"standings": [], "n_datasets": 0}
    )
    reg_board = (
        _rank_board(reg_recs, eligible_entrants=entrants_present, score_extractor=_record_fixed_skill, alpha=alpha, bootstrap_reps=bootstrap_reps, seed=seed)
        if reg_recs
        else {"standings": [], "n_datasets": 0}
    )
    gen_board = (
        _rank_board(gen_recs, eligible_entrants=entrants_present, score_extractor=_record_fixed_skill, alpha=alpha, bootstrap_reps=bootstrap_reps, seed=seed)
        if gen_recs
        else {"standings": [], "n_datasets": 0}
    )
    ce_board = (
        _rank_board(
            primary_recs,
            eligible_entrants=entrants_present,
            score_extractor=_compute_eff_score,
            alpha=alpha,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
            include_viz_percentile=False,
        )
        if primary_recs
        else {"standings": [], "n_datasets": 0}
    )
    rel_recs = (
        list(primary_recs) + (list(rob_recs) if rob_recs else [])
        if (has_stage_b and not has_invalid_stage)
        else list(primary_recs)
    )
    rel_board = _rank_board(
        rel_recs,
        eligible_entrants=entrants_present,
        score_extractor=_reliability_extractor,
        alpha=alpha,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
        include_viz_percentile=False,
        score_failures_with_extractor=True,
    )
    rob_board = (
        _rank_board(rob_recs, eligible_entrants=entrants_present, score_extractor=_record_fixed_skill, alpha=alpha, bootstrap_reps=bootstrap_reps, seed=seed)
        if rob_recs
        else {"standings": [], "n_datasets": 0}
    )

    def _lookup_valid(board: Mapping[str, Any], *, use_completion: bool = False) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for row in board.get("standings", []):
            eid = row["entrant_id"]
            if use_completion:
                out[eid] = (
                    float(row["completion_rate"])
                    if (int(row.get("valid_runs", 0)) + int(row.get("failures", 0))) > 0
                    else None
                )
            else:
                out[eid] = float(row["mean_score"]) if row.get("mean_score") is not None else None
        return out

    pq_map = _lookup_valid(pq_board)
    gen_map = _lookup_valid(gen_board)
    rel_map = _lookup_valid(rel_board, use_completion=True)
    rob_map = _lookup_valid(rob_board)
    ce_map = _lookup_valid(ce_board)

    weighted_components = [
        ("predictive_quality", 0.45, pq_map),
        ("generalization", 0.20, gen_map),
        ("reliability", 0.15, rel_map),
        ("robustness", 0.10, rob_map),
        ("compute_efficiency", 0.10, ce_map),
    ]

    overall_rows: list[dict[str, Any]] = []
    pq_by_ent = {row["entrant_id"]: row for row in pq_board["standings"]}
    for ent in entrants_present:
        comp_values = {name: mp.get(ent) for name, _, mp in weighted_components}
        missing_components = [name for name, val in comp_values.items() if val is None]
        avail_w = sum(w for name, w, _ in weighted_components if comp_values[name] is not None)
        weighted_sum = sum(w * float(comp_values[name]) for name, w, _ in weighted_components if comp_values[name] is not None)
        is_complete = len(missing_components) == 0

        base_row = dict(
            pq_by_ent.get(
                ent,
                {
                    "entrant_id": ent,
                    "status": "NO_RECORDS",
                    "mean_rank": None,
                    "completion_rate": 0.0,
                    "total_runs": 0,
                    "valid_runs": 0,
                    "valid_completed_runs": 0,
                    "failures": 0,
                    "pending_datasets": 0,
                    "valid_datasets": 0,
                    "expected_datasets": 0,
                    "dataset_coverage": 0.0,
                    "mean_train_time_s": 0.0,
                },
            )
        )
        base_row["composite_complete"] = is_complete
        base_row["composite_status"] = (
            ("PROVISIONAL_EXPLORATORY" if exploratory_only else "COMPLETE")
            if is_complete
            else "INCOMPLETE_COMPONENTS"
        )
        base_row["composite_score"] = round(weighted_sum, 6) if is_complete else None
        base_row["provisional_weighted_contribution"] = round(weighted_sum, 6)
        base_row["available_weight_coverage"] = round(avail_w, 4)
        base_row["missing_components"] = missing_components
        base_row["components"] = comp_values
        overall_rows.append(base_row)

    overall_rows.sort(
        key=lambda r: (
            not bool(r["composite_complete"]),
            -(r["composite_score"] if r["composite_score"] is not None else r["provisional_weighted_contribution"]),
            r["mean_rank"] if r["mean_rank"] is not None else float(len(entrants_present)),
            -float(r.get("completion_rate", 0.0)),
            r["entrant_id"],
        )
    )
    for pos, row in enumerate(overall_rows, start=1):
        row["rank"] = pos

    leaderboards = {
        "predictive_quality": pq_board["standings"],
        "classification": cls_board["standings"],
        "regression": reg_board["standings"],
        "generalization": gen_board["standings"],
        "compute_efficiency": ce_board["standings"],
        "reliability": rel_board["standings"],
        "robustness": rob_board["standings"],
        "overall_complete_automl": overall_rows,
    }
    return {"leaderboards": leaderboards, "pq_board": pq_board, "overall_rows": overall_rows}


def compute_gc2_leaderboards_and_verdict(
    records: Sequence[Mapping[str, Any]],
    *,
    eligible_entrants: Sequence[str] | None = None,
    expected_stage_b_datasets: Sequence[str] | None = None,
    scheduled_runs_by_entrant: Mapping[str, int] | None = None,
    pending_runs_by_entrant: Mapping[str, int] | None = None,
    alpha: float = 0.05,
    rope_delta: float = 0.01,
    min_rank_gap: float = 0.25,
    min_completion_rate: float = 0.75,
    bootstrap_reps: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Produce all 8 GC2 leaderboards with common-cohort provisional comparability, fixed skills, and Holm inference."""
    if any(
        r.get("leakage_audit_passed") is False
        or str(r.get("error_class") or r.get("failure_class") or "").upper() == FailureClass.LEAKAGE_VIOLATION.value
        or r.get("invalidated") is True
        or str(r.get("execution_kind") or "") == "SYNTHETIC_CONNECTIVITY_PING"
        or r.get("synthetic_demo_only") is True
        for r in records
    ):
        return {
            "verdict": GC2Verdict.INVALIDATED.value,
            "reason": "One or more records failed leakage audit, evidence verification, or contained synthetic ping telemetry.",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }

    entrants_present = sorted(set(eligible_entrants or []) | {str(r["entrant_id"]) for r in records})
    if eligible_entrants is not None and len(eligible_entrants) < 2:
        return {
            "verdict": GC2Verdict.NOT_ELIGIBLE.value,
            "reason": f"Fewer than 2 eligible entrants ({len(eligible_entrants)}).",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }
    if len(entrants_present) < 2:
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": f"Need at least 2 entrants, got {len(entrants_present)}.",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }

    # Fail-closed stage attribution:
    # - Untagged, malformed, or unknown stages NEVER enter confirmatory inference and NEVER declare a winner.
    # - Stage A, Stage C, and Stage D alone (or combined without Stage B) remain exploratory/non-confirmatory.
    # - Only explicit Stage B ("stage_b_confirmatory") records participate in primary confirmatory inference.
    valid_stages = {s.value for s in CampaignStage}
    invalid_stage_recs = [r for r in records if r.get("stage") not in valid_stages]
    valid_split_kinds = frozenset({"iid", "temporal", "grouped", "shift"})
    invalid_split_kind_recs = [
        r
        for r in records
        if r.get("split_kind") is not None
        and str(r.get("split_kind")).strip() != ""
        and str(r.get("split_kind")).strip().lower() not in valid_split_kinds
    ]
    if invalid_split_kind_recs:
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": (
                f"Detected {len(invalid_split_kind_recs)} record(s) with unrecognized or UNKNOWN split_kind; "
                "fail-closed statistical protocol refuses to default them to 'iid' or run confirmatory scoring."
            ),
            "exploratory_only": True,
            "has_invalid_split_kind_records": True,
            "invalid_split_kind_record_count": len(invalid_split_kind_recs),
            "leader": None,
            "runner_up": None,
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }
    stage_b_recs = [r for r in records if r.get("stage") == CampaignStage.CONFIRMATORY.value]
    stage_a_recs = [r for r in records if r.get("stage") == CampaignStage.SCREENING.value]
    non_confirmatory_only = False
    has_invalid_stage = len(invalid_stage_recs) > 0

    if stage_b_recs and not has_invalid_stage:
        from .datasets import FROZEN_STAGE_B_DATASET_IDS

        primary_recs = stage_b_recs
        exploratory_only = False
        eff_expected_primary_ds: Sequence[str] | None = (
            tuple(expected_stage_b_datasets)
            if expected_stage_b_datasets is not None
            else FROZEN_STAGE_B_DATASET_IDS
        )
    elif stage_a_recs and not has_invalid_stage:
        primary_recs = stage_a_recs
        exploratory_only = True
        non_confirmatory_only = False
        eff_expected_primary_ds = None
    else:
        primary_recs = [r for r in records if r.get("stage") in valid_stages] or list(records)
        exploratory_only = True
        non_confirmatory_only = True
        eff_expected_primary_ds = None

    rob_recs = [r for r in records if r.get("stage") == "stage_c_robustness"]
    full_bundle = _build_boards_and_overall(
        primary_recs,
        rob_recs,
        entrants_present=entrants_present,
        eff_expected_primary_ds=eff_expected_primary_ds,
        has_invalid_stage=has_invalid_stage,
        has_stage_b=bool(stage_b_recs),
        exploratory_only=exploratory_only,
        alpha=alpha,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )
    pq_board = full_bundle["pq_board"]
    leaderboards = full_bundle["leaderboards"]
    overall_rows = full_bundle["overall_rows"]

    composite_leader = overall_rows[0]["entrant_id"] if overall_rows else None
    pq_standings = pq_board["standings"]
    pq_leader = pq_standings[0]["entrant_id"] if pq_standings else None
    estimand_divergence = (
        f"Overall descriptive composite leader ({composite_leader}) differs from primary Stage B predictive-quality leader ({pq_leader})."
        if (composite_leader and pq_leader and composite_leader != pq_leader)
        else None
    )
    finite_suite_metadata = {
        "estimand_scope": "finite_benchmark_suite_option_a",
        "generalization_scope": "Claims apply strictly to the predeclared 62-task finite OpenML benchmark suite (32 Stage A + 30 Stage B); no population-wide superiority or 1% selection-error guarantee is claimed.",
        "primary_inference_target": "stage_b_predictive_quality_fixed_skill",
        "composite_is_descriptive_index": True,
        "composite_scale_note": "predictive_quality, generalization, and robustness use [-1, 1] fixed skill; reliability and compute_efficiency use [0, 1].",
        "composite_leader": composite_leader,
        "estimand_divergence_warning": estimand_divergence,
    }
    # Confirmatory paired inference strictly on shared valid datasets (no arbitrary -0.05 floor)
    standings = pq_board["standings"]
    ds_means = pq_board["ds_means_per_ent"]
    n_primary_ds = pq_board["n_datasets"]

    seeds_by_ent_ds: dict[tuple[str, str], set[int]] = defaultdict(set)
    for r in primary_recs:
        if classify_record_outcome(r)[0] == RecordOutcomeKind.VALID and r.get("seed") is not None:
            seeds_by_ent_ds[(str(r["entrant_id"]), str(r["dataset_id"]))].add(int(r["seed"]))

    qualified = [
        r
        for r in standings
        if r.get("valid_datasets", 0) >= 2 and float(r["completion_rate"]) >= min_completion_rate
    ]
    multi_seed_ds_counts = {
        str(row["entrant_id"]): sum(
            1
            for ds in ds_means[str(row["entrant_id"])]
            if len(seeds_by_ent_ds[(str(row["entrant_id"]), str(ds))]) >= 2
        )
        for row in qualified
    }
    min_multi_seed_ds = min(multi_seed_ds_counts.values(), default=0)
    min_multi_seed_rate = min(
        (cnt / max(1, n_primary_ds) for cnt in multi_seed_ds_counts.values()),
        default=0.0,
    )
    all_ent_ds_seed_counts = [
        len(seeds_by_ent_ds[(str(row["entrant_id"]), str(ds))])
        for row in qualified
        for ds in ds_means[str(row["entrant_id"])]
    ]
    min_seeds_observed = (
        max(1, int(median(all_ent_ds_seed_counts)))
        if (
            qualified
            and min_multi_seed_ds >= 2
            and min_multi_seed_rate >= min_completion_rate
            and all_ent_ds_seed_counts
        )
        else min(all_ent_ds_seed_counts, default=0)
    )
    is_incomplete_verdict = bool(
        has_invalid_stage
        or exploratory_only
        or non_confirmatory_only
        or len(qualified) < 2
        or n_primary_ds < 2
        or min_multi_seed_ds < 2
        or min_multi_seed_rate < min_completion_rate
        or min_seeds_observed < 2
    )

    # Full-cohort (potentially uneven/partial) per-entrant metrics retained for transparency
    full_pq_by_ent = {r["entrant_id"]: r for r in pq_board["standings"]}
    exec_cells_by_ent: dict[str, set[tuple[str, Any]]] = {e: set() for e in entrants_present}
    all_valid_runs_by_ent: dict[str, int] = defaultdict(int)
    all_fail_runs_by_ent: dict[str, int] = defaultdict(int)
    all_observed_cells: set[tuple[str, Any]] = set()
    for r in primary_recs:
        ent = str(r["entrant_id"])
        outcome, _ = classify_record_outcome(r)
        cell = (str(r["dataset_id"]), r.get("seed"))
        if outcome == RecordOutcomeKind.VALID:
            exec_cells_by_ent[ent].add(cell)
            all_observed_cells.add(cell)
        elif outcome == RecordOutcomeKind.ENTRANT_FAILURE:
            exec_cells_by_ent[ent].add(cell)
            all_observed_cells.add(cell)
    for r in records:
        ent = str(r["entrant_id"])
        outcome, _ = classify_record_outcome(r)
        if outcome == RecordOutcomeKind.VALID:
            all_valid_runs_by_ent[ent] += 1
        elif outcome == RecordOutcomeKind.ENTRANT_FAILURE:
            all_fail_runs_by_ent[ent] += 1

    cohort_participants = [e for e in entrants_present if len(exec_cells_by_ent[e]) > 0]
    cohort_participant_set = set(cohort_participants)
    if cohort_participants:
        common_cells = sorted(
            set.intersection(*(exec_cells_by_ent[e] for e in cohort_participants)),
            key=lambda x: (x[0], str(x[1])),
        )
    else:
        common_cells = []
    common_cell_set = set(common_cells)
    common_datasets = sorted({ds for ds, _ in common_cells})
    common_seeds = sorted({s for _, s in common_cells if s is not None})
    common_dataset_count = len(common_datasets)
    common_seed_count = len(common_seeds) if common_seeds else (1 if common_cells else 0)
    common_cell_count = len(common_cells)
    excluded_partial_runs = sum(1 for r in primary_recs if (str(r["dataset_id"]), r.get("seed")) not in common_cell_set)

    if is_incomplete_verdict:
        common_primary_recs = [r for r in primary_recs if (str(r["dataset_id"]), r.get("seed")) in common_cell_set]
        rob_exec_cells: dict[str, set[tuple[str, Any]]] = {e: set() for e in entrants_present}
        for r in rob_recs:
            ent = str(r["entrant_id"])
            if classify_record_outcome(r)[0] in (RecordOutcomeKind.VALID, RecordOutcomeKind.ENTRANT_FAILURE):
                rob_exec_cells[ent].add((str(r["dataset_id"]), r.get("seed")))
        if cohort_participants and all(rob_exec_cells[e] for e in cohort_participants):
            common_rob_cells = set.intersection(*(rob_exec_cells[e] for e in cohort_participants))
        else:
            common_rob_cells = set()
        common_rob_recs = [r for r in rob_recs if (str(r["dataset_id"]), r.get("seed")) in common_rob_cells]

        active_bundle = _build_boards_and_overall(
            common_primary_recs,
            common_rob_recs,
            entrants_present=entrants_present,
            eff_expected_primary_ds=tuple(common_datasets) if common_datasets else None,
            has_invalid_stage=has_invalid_stage,
            has_stage_b=bool(stage_b_recs),
            exploratory_only=exploratory_only,
            alpha=alpha,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
        )
        leaderboards = active_bundle["leaderboards"]
        pq_board = active_bundle["pq_board"]
        overall_rows = active_bundle["overall_rows"]

        if common_cell_count == 0:
            # Disjoint/staggered runs with zero shared (dataset, seed) cohort: forbid subset-mean comparison
            for row in leaderboards["predictive_quality"]:
                e = row["entrant_id"]
                row["status"] = "NO_COMMON_COHORT" if e in cohort_participant_set else "NO_RECORDS"
                row["mean_score"] = None
                row["ci_low"] = None
                row["ci_high"] = None
                row["mean_rank"] = None
                row["median_rank"] = None
            leaderboards["predictive_quality"].sort(
                key=lambda r: (
                    all_valid_runs_by_ent[r["entrant_id"]] == 0,
                    all_fail_runs_by_ent[r["entrant_id"]] > 0 and all_valid_runs_by_ent[r["entrant_id"]] == 0,
                    -all_valid_runs_by_ent[r["entrant_id"]],
                    r["entrant_id"],
                )
            )
            for pos, row in enumerate(leaderboards["predictive_quality"], 1):
                row["rank"] = pos
            for row in overall_rows:
                e = row["entrant_id"]
                row["status"] = "NO_COMMON_COHORT" if e in cohort_participant_set else "NO_RECORDS"
                row["provisional_weighted_contribution"] = None
                row["mean_score"] = None
                row["mean_rank"] = None
            overall_rows.sort(
                key=lambda r: (
                    all_valid_runs_by_ent[r["entrant_id"]] == 0,
                    all_fail_runs_by_ent[r["entrant_id"]] > 0 and all_valid_runs_by_ent[r["entrant_id"]] == 0,
                    -all_valid_runs_by_ent[r["entrant_id"]],
                    r["entrant_id"],
                )
            )
            for pos, row in enumerate(overall_rows, 1):
                row["rank"] = pos
        else:
            # Common cohort exists: executed cohort entrants rank above unexecuted/queued entrants
            overall_rows.sort(
                key=lambda r: (
                    r["entrant_id"] not in cohort_participant_set,
                    int(r.get("valid_runs", 0)) == 0,
                    not bool(r["composite_complete"]),
                    -(r["composite_score"] if r["composite_score"] is not None else float(r["provisional_weighted_contribution"] or 0.0)),
                    r["mean_rank"] if r["mean_rank"] is not None else float(len(entrants_present)),
                    -float(r.get("completion_rate", 0.0)),
                    r["entrant_id"],
                )
            )
            for pos, row in enumerate(overall_rows, 1):
                row["rank"] = pos

    ranking_basis = (
        "FINAL_CONFIRMATORY"
        if not is_incomplete_verdict
        else ("COMMON_EXECUTED_COHORT" if common_cell_count > 0 else "INSUFFICIENT_COMMON_COHORT")
    )
    statistical_status = (
        "SUFFICIENT_CONFIRMATORY"
        if not is_incomplete_verdict
        else ("NO_COMMON_COHORT" if common_cell_count == 0 else ("EXPLORATORY_INSUFFICIENT_COHORT" if (common_dataset_count < 5 or exploratory_only) else "PROVISIONAL_STAGE_B_COHORT"))
    )
    common_cohort_meta = {
        "cohort_mode": ranking_basis,
        "ranking_implementation_version": "2.1.0-common-cohort",
        "common_dataset_count": common_dataset_count,
        "common_seed_count": common_seed_count,
        "common_cell_count": common_cell_count,
        "common_datasets": common_datasets,
        "common_seeds": common_seeds,
        "common_cells": [[ds, s] for ds, s in common_cells],
        "participant_count": len(cohort_participants),
        "participant_entrants": cohort_participants,
        "excluded_partial_runs": excluded_partial_runs if is_incomplete_verdict else 0,
        "sufficient_for_conclusions": bool(not is_incomplete_verdict and common_dataset_count >= 5),
        "statistical_status": statistical_status,
    }

    # Enrich all 8 boards with explicit common-cohort, total-completed, pending, and partial-coverage metadata
    for board_rows in leaderboards.values():
        for row in board_rows:
            ent = str(row["entrant_id"])
            full_pq = full_pq_by_ent.get(ent, {})
            valid_total = int(all_valid_runs_by_ent[ent])
            fail_total = int(all_fail_runs_by_ent[ent])
            sched_ent = int(scheduled_runs_by_entrant[ent]) if (scheduled_runs_by_entrant and ent in scheduled_runs_by_entrant) else 0
            if pending_runs_by_entrant and ent in pending_runs_by_entrant:
                pending_ent = int(pending_runs_by_entrant[ent])
            elif sched_ent > 0:
                pending_ent = max(0, sched_ent - valid_total - fail_total)
            else:
                pending_ent = max(0, len(all_observed_cells) - len(exec_cells_by_ent[ent]))
            denom = sched_ent if sched_ent > 0 else max(1, len(all_observed_cells))
            cov_pct = round(100.0 * valid_total / denom, 2) if (all_observed_cells or sched_ent > 0) else 0.0
            in_cohort = ent in cohort_participant_set and common_cell_count > 0
            row["common_dataset_count"] = common_dataset_count if in_cohort else 0
            row["common_seed_count"] = common_seed_count if in_cohort else 0
            row["common_cell_count"] = common_cell_count if in_cohort else 0
            row["common_valid_runs"] = int(row.get("valid_runs", 0))
            row["valid_completed_runs"] = valid_total
            row["failures"] = fail_total if is_incomplete_verdict else int(row.get("failures", 0))
            row["pending_executions"] = pending_ent
            row["stage_b_completion_rate"] = row.get("completion_rate")
            row["coverage_pct"] = cov_pct
            row["all_stage_coverage_pct"] = cov_pct
            row["in_common_cohort"] = in_cohort
            row["ranking_basis"] = ranking_basis
            row["partial_coverage_valid_runs"] = int(full_pq.get("valid_runs", valid_total))
            row["partial_coverage_datasets"] = int(full_pq.get("valid_datasets", 0))
            row["partial_coverage_mean_score"] = full_pq.get("mean_score")

    if is_incomplete_verdict:
        standings = pq_board["standings"]
        reason_msg = (
            f"Untagged, malformed, or unknown stage provenance detected on {len(invalid_stage_recs)} record(s); fail-closed to INCOMPLETE."
            if has_invalid_stage
            else (
                "Non-confirmatory stages only (Stage A screening / Stage C robustness / Stage D replay cannot declare a winner)."
                if (exploratory_only or non_confirmatory_only)
                else (
                    f"Insufficient qualified entrants ({len(qualified)}), datasets ({n_primary_ds}), "
                    f"or multi-seed coverage (min_seeds={min_seeds_observed}, min_multi_seed_ds={min_multi_seed_ds}) "
                    f"per (entrant, dataset) for statistical verdict."
                )
            )
        )
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": reason_msg,
            "exploratory_only": True,
            "provisional_ranking_mode": True,
            "composite_all_complete": False,
            "ranking_implementation_version": "2.1.0-common-cohort",
            "common_cohort": common_cohort_meta,
            "has_invalid_stage_records": has_invalid_stage,
            "invalid_stage_record_count": len(invalid_stage_recs),
            "leader": None if (has_invalid_stage or common_cell_count == 0) else (standings[0]["entrant_id"] if standings else None),
            "runner_up": None if (has_invalid_stage or common_cell_count == 0) else (standings[1]["entrant_id"] if len(standings) > 1 else None),
            "normalization_method": "fixed_reference_baseline_skill",
            "leaderboards": leaderboards,
            "pairwise_vs_leader": {},
            **finite_suite_metadata,
        }

    leader_row = qualified[0]
    runner_up_row = qualified[1]
    leader_id = leader_row["entrant_id"]
    runner_up_id = runner_up_row["entrant_id"]
    leader_units = ds_means[leader_id]

    pairwise: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for opp in qualified[1:]:
        opp_id = opp["entrant_id"]
        opp_units = ds_means[opp_id]
        shared = sorted(set(leader_units) & set(opp_units))
        paired_cov = len(shared) / max(1, n_primary_ds)
        n_leader_only = len(set(leader_units) - set(opp_units))
        n_opp_only = len(set(opp_units) - set(leader_units))

        pair_seed_counts = [
            min(
                len(seeds_by_ent_ds[(leader_id, ds)]),
                len(seeds_by_ent_ds[(opp_id, ds)]),
            )
            for ds in shared
        ]
        shared_multi_seed = sum(1 for c in pair_seed_counts if c >= 2)
        pair_min_seeds = (
            max(2, int(median(pair_seed_counts)))
            if (pair_seed_counts and shared_multi_seed >= 2 and (shared_multi_seed / max(1, len(shared))) >= min_completion_rate)
            else min(pair_seed_counts, default=1)
        )
        comp = paired_cluster_comparison(leader_units, opp_units, n_seeds=max(1, pair_min_seeds), seed=seed)
        diffs = [leader_units[u] - opp_units[u] for u in shared]
        if shared:
            diff_ci = clustered_bootstrap_mean_ci(
                {u: [leader_units[u] - opp_units[u]] for u in shared},
                repetitions=bootstrap_reps,
                seed=seed,
                confidence=1.0 - alpha,
            )
            med_diff = float(median(diffs))
            sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
            cohens_dz = (float(mean(diffs)) / sd_diff) if sd_diff > 1e-12 else (99.0 if abs(mean(diffs)) > 1e-12 else 0.0)
        else:
            diff_ci = {"ci_low": 0.0, "ci_high": 0.0}
            med_diff = 0.0
            cohens_dz = 0.0

        try:
            _, w_p = stats.wilcoxon(diffs) if len(diffs) >= 2 and any(abs(d) > 1e-12 for d in diffs) else (0.0, 1.0)
        except Exception:
            w_p = 1.0

        comp["ci_low"] = diff_ci["ci_low"]
        comp["ci_high"] = diff_ci["ci_high"]
        comp["median_diff"] = round(med_diff, 6)
        comp["cohens_dz"] = round(float(cohens_dz), 4)
        comp["wilcoxon_p"] = round(float(w_p), 6) if math.isfinite(float(w_p)) else 1.0
        comp["rank_gap"] = round(abs(float(opp["mean_rank"]) - float(leader_row["mean_rank"])), 4)
        comp["n_total_datasets"] = n_primary_ds
        comp["paired_coverage"] = round(paired_cov, 4)
        comp["n_leader_only_valid"] = n_leader_only
        comp["n_opp_only_valid"] = n_opp_only
        comp["completion_delta"] = round(float(leader_row["completion_rate"]) - float(opp["completion_rate"]), 4)
        comp["practical_significance"] = bool(abs(float(comp["mean_diff"])) >= rope_delta)
        pairwise[opp_id] = comp
        if comp["significance_valid"]:
            raw_p[opp_id] = float(comp["p_value"])

    holm = adjust_holm(raw_p, alpha=alpha)
    for opp_id, adj in holm.items():
        pairwise[opp_id].update(adj)

    if exploratory_only:
        if has_invalid_stage:
            msg = (
                f"Found {len(invalid_stage_recs)} record(s) with missing or unknown stage attribution; "
                "fail-closed statistical protocol blocks confirmatory inference."
            )
            out_leader = None
            out_runner_up = None
        elif non_confirmatory_only:
            msg = "Stage C/D-only runs cannot declare a championship winner; Stage B confirmatory runs are required."
            out_leader = leader_id
            out_runner_up = runner_up_id
        else:
            msg = (
                f"Stage A screening ({n_primary_ds} datasets) is exploratory only and cannot declare "
                "a winner; Stage B confirmatory runs are required."
            )
            out_leader = leader_id
            out_runner_up = runner_up_id
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": msg,
            "exploratory_only": True,
            "has_invalid_stage_records": has_invalid_stage,
            "invalid_stage_record_count": len(invalid_stage_recs),
            "normalization_method": "fixed_reference_baseline_skill",
            "leader": out_leader,
            "runner_up": out_runner_up,
            "alpha": alpha,
            "rope_delta": rope_delta,
            "min_rank_gap": min_rank_gap,
            "n_datasets": n_primary_ds,
            "min_seeds_observed": min_seeds_observed,
            "leaderboards": leaderboards,
            "pairwise_vs_leader": pairwise,
            **finite_suite_metadata,
        }

    top_comp = pairwise[runner_up_id]
    p_adj = float(top_comp.get("p_adjusted", 1.0))
    mean_diff = float(top_comp.get("mean_diff", 0.0))
    ci_low = float(top_comp.get("ci_low", 0.0))
    ci_high = float(top_comp.get("ci_high", 0.0))
    rank_gap = float(top_comp.get("rank_gap", 0.0))

    beats_all_opponents = all(
        bool(c.get("significance_valid"))
        and float(c.get("paired_coverage", 0.0)) >= min_completion_rate
        and float(c.get("completion_delta", 0.0)) >= -0.10
        and float(c.get("p_adjusted", 1.0)) <= alpha
        and float(c.get("mean_diff", 0.0)) > 0.0
        and float(c.get("ci_low", 0.0)) > 0.0
        for c in pairwise.values()
    )

    if beats_all_opponents and p_adj <= alpha and mean_diff >= rope_delta and ci_low > 0.0 and rank_gap >= min_rank_gap:
        verdict = GC2Verdict.VERIFIED_WINNER.value
        reason = (
            f"{leader_id} beats {runner_up_id} (and all qualified entrants) across {top_comp['n_units']} shared valid datasets "
            f"(mean_diff={mean_diff:+.4f}, d_z={top_comp['cohens_dz']:+.2f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}], "
            f"Holm p_adj={p_adj:.4f} <= {alpha}, rank_gap={rank_gap:.4f})."
        )
    elif (
        float(top_comp.get("paired_coverage", 0.0)) >= min_completion_rate
        and max(abs(ci_low), abs(ci_high)) <= rope_delta
        and rank_gap < min_rank_gap
    ):
        verdict = GC2Verdict.VERIFIED_TIE.value
        reason = (
            f"{leader_id} and {runner_up_id} 95% CI [{ci_low:+.4f}, {ci_high:+.4f}] lies strictly within "
            f"pre-registered ROPE +/-{rope_delta} and rank_gap={rank_gap:.4f} < {min_rank_gap}."
        )
    else:
        verdict = GC2Verdict.INCONCLUSIVE.value
        reason = (
            f"{leader_id} leads {runner_up_id} numerically, but confirmatory Holm/ROPE/coverage criteria are not met "
            f"(mean_diff={mean_diff:+.4f}, paired_cov={top_comp.get('paired_coverage', 0.0):.2f}, "
            f"Holm p_adj={p_adj:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}])."
        )

    all_composite_complete = bool(overall_rows) and all(bool(r.get("composite_complete")) for r in overall_rows)
    return {
        "verdict": verdict,
        "reason": reason,
        "exploratory_only": False,
        "provisional_ranking_mode": not all_composite_complete,
        "composite_all_complete": all_composite_complete,
        "ranking_implementation_version": "2.1.0-common-cohort",
        "common_cohort": common_cohort_meta,
        "has_invalid_stage_records": has_invalid_stage,
        "invalid_stage_record_count": len(invalid_stage_recs),
        "normalization_method": "fixed_reference_baseline_skill",
        "leader": leader_id,
        "runner_up": runner_up_id,
        "alpha": alpha,
        "rope_delta": rope_delta,
        "min_rank_gap": min_rank_gap,
        "n_datasets": n_primary_ds,
        "min_seeds_observed": min_seeds_observed,
        "leaderboards": leaderboards,
        "pairwise_vs_leader": pairwise,
        **finite_suite_metadata,
    }
