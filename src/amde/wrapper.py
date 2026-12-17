"""Scikit-Learn Compatible API Wrapper for AMDE AutoML.

Provides:
- AMDEClassifier: Production-grade, 3-line AutoML classifier adhering strictly
  to the Scikit-Learn BaseEstimator & ClassifierMixin contract.
- DynamicStackingEnsemble: SOTA Super Learner combining diverse Pareto-optimal
  base models into a unified meta-learning ensemble.
"""

from __future__ import annotations

import copy
import inspect
import logging
import multiprocessing
import os
from pathlib import Path
import math
import time
import traceback
from typing import Any, Mapping, Optional, Sequence, Union
import warnings

from amde._native_runtime import preload_lightgbm_runtime

# Initialize the Windows LightGBM/OpenMP dependency before importing sklearn.
_LIGHTGBM_RUNTIME_PRELOAD_ERROR = preload_lightgbm_runtime()

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.multiclass import type_of_target, unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y, column_or_1d

from amde.core.contracts import Candidate, EvaluationRequest, FidelityLevel, ResourceBudget, utc_now_iso
from amde.core.identity import compute_candidate_hash, compute_data_split_hash
from amde.engine import AMDE4Engine
from amde.evaluation.pipeline import StandardEvaluationPipeline, build_logistic_regression
from amde.models.capabilities import (
    GPUUnavailableError,
    get_backend_capabilities,
    require_cuda_gpu_backends,
    resolve_backend_capability,
)
from amde.preprocessing.tabular import TabularPreprocessor, _reject_complex_input, _reject_sparse_input
from amde.validation.split import compute_duplicate_groups, duplicate_aware_train_val_split, get_split_native_telemetry

logger = logging.getLogger(__name__)


class _ConstantClassEstimator:
    """Pickle-safe constant-target classifier for single-class inputs or CV folds."""

    def __init__(self, class_label: int = 0):
        self.classes_ = np.array([int(class_label)], dtype=np.int64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.classes_[0], dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones((len(X), 1), dtype=np.float32)


class _ConstantRegressorEstimator:
    """Pickle-safe constant-target regressor for zero-variance targets or explosive fallbacks."""

    def __init__(self, value: float = 0.0):
        self.value_ = float(value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value_, dtype=np.float64)


def _align_proba_columns(
    proba: np.ndarray,
    source_classes: Optional[Sequence[Any]],
    target_classes: np.ndarray,
) -> np.ndarray:
    """Aligns predicted probability columns strictly by class label into target_classes."""
    proba_arr = np.asarray(proba, dtype=np.float32)
    n_samples = proba_arr.shape[0]
    target_arr = np.asarray(target_classes)
    n_target = len(target_arr)

    if n_target <= 1:
        return np.ones((n_samples, max(1, n_target)), dtype=np.float32)

    if proba_arr.ndim == 1:
        p1 = np.clip(np.nan_to_num(proba_arr, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
        proba_arr = np.column_stack([1.0 - p1, p1]).astype(np.float32)

    if source_classes is not None:
        src_arr = np.asarray(source_classes)
        aligned = np.zeros((n_samples, n_target), dtype=np.float32)
        class_to_idx = {c: idx for idx, c in enumerate(target_arr.tolist())}
        for col_idx, cls_val in enumerate(src_arr.tolist()):
            if col_idx >= proba_arr.shape[1]:
                break
            dst_idx = class_to_idx.get(cls_val)
            if dst_idx is not None:
                aligned[:, dst_idx] = proba_arr[:, col_idx]
    elif proba_arr.shape[1] == n_target:
        aligned = proba_arr.copy()
    else:
        aligned = np.zeros((n_samples, n_target), dtype=np.float32)
        k = min(proba_arr.shape[1], n_target)
        aligned[:, :k] = proba_arr[:, :k]

    aligned = np.nan_to_num(aligned, nan=0.0, posinf=1.0, neginf=0.0)
    aligned = np.clip(aligned, 0.0, 1.0)
    sums = aligned.sum(axis=1, keepdims=True)
    zero_rows = (sums[:, 0] <= 0.0)
    if np.any(zero_rows):
        aligned[zero_rows] = 1.0 / float(n_target)
        sums = aligned.sum(axis=1, keepdims=True)
    return (aligned / sums).astype(np.float32)


def _select_fallback_incumbent(
    engine: Any,
    pareto_frontier: Sequence[Any],
    X_sample: np.ndarray,
    budget: int,
    n_classes: int,
    timeout_seconds: float,
) -> Any:
    """Deterministically selects an incumbent candidate when search produced none."""
    if pareto_frontier:
        item = pareto_frontier[0]
        return item.get("candidate") if isinstance(item, dict) else item
    build_warmup = getattr(engine, "_build_warmup_candidates", None)
    if callable(build_warmup):
        warmup = build_warmup(
            X_sample,
            budget=max(4, int(budget)),
            n_classes=n_classes,
            timeout_seconds=min(float(timeout_seconds), 2.5),
        )
        if warmup:
            return warmup[0]
    return engine.search_space.sample_random(engine.rng)


class _UniformProbabilityMetaLearner:
    """Pickle-safe uniform/weighted probability combiner for large-dataset ensembles."""

    def __init__(
        self,
        classes: np.ndarray,
        weights: Optional[np.ndarray] = None,
        n_features_in: Optional[int] = None,
    ):
        self.classes_ = np.asarray(classes)
        self.weights = weights
        if n_features_in is not None:
            self.n_features_in_ = int(n_features_in)
        elif weights is not None:
            self.n_features_in_ = int(len(self.classes_) * len(weights))

    def predict_proba(self, meta_feats: np.ndarray) -> np.ndarray:
        if not hasattr(self, "n_features_in_"):
            self.n_features_in_ = int(meta_feats.shape[1])
        n_classes = len(self.classes_)
        n_models = max(1, meta_feats.shape[1] // max(1, n_classes))
        reshaped = meta_feats.reshape(len(meta_feats), n_models, n_classes)
        if self.weights is not None and len(self.weights) == n_models:
            w = np.asarray(self.weights, dtype=np.float32).reshape(1, n_models, 1)
            avg = np.sum(reshaped * w, axis=1) / max(1e-8, float(w.sum()))
        else:
            avg = np.mean(reshaped, axis=1)
        return avg.astype(np.float32)

    def predict(self, meta_feats: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(meta_feats)
        return self.classes_[np.argmax(proba, axis=1)]


class _SafeSelectKBest:
    """Column-selector wrapper that filters zero-variance features before univariate scoring."""

    def __init__(self, score_func: Any, k: int):
        self.score_func = score_func
        self.k = int(k)
        self.selected_indices_: np.ndarray = np.array([], dtype=np.int64)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        n_cols = X.shape[1]
        eff_k = min(n_cols, max(1, self.k))
        variances = np.var(X, axis=0)
        non_const_idx = np.flatnonzero(np.isfinite(variances) & (variances > 1e-12))
        if len(non_const_idx) == 0:
            self.selected_indices_ = np.arange(eff_k, dtype=np.int64)
            return X[:, self.selected_indices_]
        if len(non_const_idx) <= eff_k:
            self.selected_indices_ = non_const_idx
            return X[:, self.selected_indices_]
        y_arr = np.asarray(y)
        is_const_y = len(np.unique(y_arr)) < 2
        if not is_const_y and np.issubdtype(y_arr.dtype, np.number):
            is_const_y = bool(np.ptp(y_arr) == 0)
        if is_const_y:
            self.selected_indices_ = non_const_idx[:eff_k]
            return X[:, self.selected_indices_]
        from sklearn.feature_selection import SelectKBest
        sel = SelectKBest(score_func=self.score_func, k=eff_k)
        # Perfectly separating features have an infinite ANOVA F score. Keep
        # that valid ranking while containing NumPy's expected divide-by-zero
        # warning at this specific scoring operation.
        with np.errstate(divide="ignore"):
            Xt_sub = sel.fit_transform(X[:, non_const_idx], y)
        local_support = sel.get_support(indices=True)
        self.selected_indices_ = non_const_idx[local_support]
        return Xt_sub

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.selected_indices_]


class _FittedAMDEPipeline:
    """Encapsulates a fully fitted preprocessing and estimation pipeline."""

    def __init__(
        self,
        genome: dict[str, Any],
        estimator: Any,
        imputer: Optional[Any] = None,
        scaler: Optional[Any] = None,
        feature_selector: Optional[Any] = None,
        dummy_columns: Optional[list[str]] = None,
        convergence_info: Optional[dict[str, Any]] = None,
        classes: Optional[np.ndarray] = None,
        label_map: Optional[np.ndarray] = None,
    ):
        self.genome = genome
        self.estimator = estimator
        self.imputer = imputer
        self.scaler = scaler
        self.feature_selector = feature_selector
        self.dummy_columns = dummy_columns
        self.convergence_info = convergence_info or {"converged": None, "warnings": []}
        self.label_map = np.asarray(label_map) if label_map is not None else None
        if classes is not None:
            self.classes_ = np.asarray(classes)
        else:
            est_classes = getattr(estimator, "classes_", None)
            if est_classes is not None and len(est_classes) > 0:
                est_arr = np.asarray(est_classes)
                self.classes_ = self.label_map[est_arr.astype(np.int64)] if self.label_map is not None else est_arr
            else:
                self.classes_ = None

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        """Applies fitted preprocessors to X."""
        Xt = np.array(X, dtype=np.float32, copy=True)
        if self.imputer is not None:
            Xt = self.imputer.transform(Xt)
        if self.scaler is not None:
            Xt = self.scaler.transform(Xt)
        if self.feature_selector is not None:
            Xt = self.feature_selector.transform(Xt)
        return np.ascontiguousarray(Xt, dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if (
            self.classes_ is not None
            and len(self.classes_) > 0
            and getattr(self.estimator, "_estimator_type", None) != "regressor"
        ):
            proba = self.predict_proba(X)
            return np.asarray(self.classes_[np.argmax(proba, axis=1)])
        Xt = self.transform_X(X)
        preds = np.asarray(self.estimator.predict(Xt)).ravel()
        label_map = getattr(self, "label_map", None)
        if label_map is not None:
            return label_map[preds.astype(np.int64)]
        return preds

    def _raw_predict_proba(self, Xt: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        est_classes = getattr(self.estimator, "classes_", None)
        label_map = getattr(self, "label_map", None)
        if est_classes is not None and label_map is not None:
            actual_classes = label_map[np.asarray(est_classes, dtype=np.int64)]
        elif est_classes is not None:
            actual_classes = np.asarray(est_classes)
        else:
            actual_classes = label_map

        if hasattr(self.estimator, "predict_proba"):
            try:
                proba = np.asarray(self.estimator.predict_proba(Xt), dtype=np.float32)
                if proba.ndim == 2:
                    return proba, actual_classes
            except Exception as exc:
                logger.warning("Estimator predict_proba failed, falling back: %s", exc)
        if hasattr(self.estimator, "decision_function"):
            try:
                df = np.asarray(self.estimator.decision_function(Xt), dtype=np.float64)
                if df.ndim == 1:
                    p1 = (1.0 / (1.0 + np.exp(-np.clip(df, -25.0, 25.0)))).astype(np.float32)
                    return np.column_stack([1.0 - p1, p1]).astype(np.float32), actual_classes
                exp_df = np.exp(df - np.max(df, axis=1, keepdims=True))
                return (exp_df / np.sum(exp_df, axis=1, keepdims=True)).astype(np.float32), actual_classes
            except Exception as exc:
                logger.warning("Estimator decision_function fallback failed: %s", exc)
        preds = np.asarray(self.estimator.predict(Xt)).ravel()
        if label_map is not None:
            preds = label_map[preds.astype(np.int64)]
        classes = actual_classes if actual_classes is not None else np.unique(preds)
        if len(classes) <= 1:
            return np.ones((len(Xt), 1), dtype=np.float32), np.asarray(classes)
        proba = np.zeros((len(Xt), len(classes)), dtype=np.float32)
        for i, c in enumerate(classes):
            proba[preds == c, i] = 1.0
        return proba, np.asarray(classes)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xt = self.transform_X(X)
        proba, actual_classes = self._raw_predict_proba(Xt)
        target_classes = getattr(self, "classes_", None)
        if target_classes is not None:
            return _align_proba_columns(proba, actual_classes, target_classes)
        return proba


class DynamicStackingEnsemble:
    """Dynamic Stacking Ensemble (Super Learner) for AMDE 5.0.

    Combines diverse Pareto-optimal base models (LGBM, XGBoost, CatBoost, RandomForest, Linear/MLP)
    using a regularized Meta-Learner trained on out-of-sample probability distributions.
    """

    def __init__(
        self,
        base_pipelines: list[_FittedAMDEPipeline],
        meta_learner: Any,
        classes: np.ndarray,
        dummy_columns: Optional[list[str]] = None,
    ):
        self.base_pipelines = base_pipelines
        self.meta_learner = meta_learner
        self.classes_ = np.asarray(classes)
        self.dummy_columns = dummy_columns

    def _get_base_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Extracts and concatenates probability predictions aligned strictly to self.classes_."""
        all_probas = []
        for pipe in self.base_pipelines:
            proba = pipe.predict_proba(X)
            pipe_classes = getattr(pipe, "classes_", None)
            if pipe_classes is None:
                pipe_classes = getattr(getattr(pipe, "estimator", None), "classes_", None)
            aligned = _align_proba_columns(proba, pipe_classes, self.classes_)
            all_probas.append(aligned)
        return np.concatenate(all_probas, axis=1).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels strictly derived from calibrated predict_proba."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predicts calibrated class probabilities using the meta-learner aligned to self.classes_."""
        meta_feats = self._get_base_meta_features(X)
        n_classes = len(self.classes_)
        n_models = max(1, len(self.base_pipelines))
        proba = None
        meta_classes = None
        if hasattr(self.meta_learner, "predict_proba"):
            try:
                proba = self.meta_learner.predict_proba(meta_feats)
                meta_classes = getattr(self.meta_learner, "classes_", None)
            except Exception as exc:
                logger.warning("Meta-learner predict_proba fallback to base mean: %s", exc)
        if proba is None:
            reshaped = meta_feats.reshape(len(X), n_models, n_classes)
            return np.mean(reshaped, axis=1).astype(np.float32)
        return _align_proba_columns(proba, meta_classes, self.classes_)


def _safe_train_test_split(
    X: Any, y: Any, test_size: float | int, random_state: int = 42
) -> tuple[Any, Any, Any, Any]:
    """Safely splits data using stratification when possible and mathematically valid."""
    unique, counts = np.unique(y, return_counts=True)
    n_classes = len(unique)
    n_samples = len(y)

    can_stratify = True
    if n_classes < 2 or np.min(counts) < 2:
        can_stratify = False
    else:
        n_test = int(np.ceil(n_samples * test_size)) if isinstance(test_size, float) else int(test_size)
        n_train = n_samples - n_test
        if n_test < n_classes or n_train < n_classes:
            can_stratify = False

    strat = y if can_stratify else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)


def _duplicate_aware_holdout_split(
    X: Any,
    y: Any,
    test_size: float | int,
    random_state: int = 42,
    *,
    stratify: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """Splits off a sealed holdout while keeping identical feature rows in one partition.

    Exact duplicate rows receive the same group id, so a duplicate can never appear in
    both the development partition and the sealed holdout partition.
    """
    groups = compute_duplicate_groups(X)
    y_arr = np.asarray(y)
    n_splits = 20 if stratify else 10
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    all_classes = set(np.unique(y_arr)) if stratify else set()

    def _slice_split(tr_i: np.ndarray, te_i: np.ndarray) -> tuple[Any, Any, Any, Any]:
        if isinstance(X, pd.DataFrame):
            X_train, X_test = X.iloc[tr_i], X.iloc[te_i]
        else:
            X_arr = np.asarray(X)
            X_train, X_test = X_arr[tr_i], X_arr[te_i]
        return X_train, X_test, y_arr[tr_i], y_arr[te_i]

    best_train_only: Optional[tuple[np.ndarray, np.ndarray]] = None
    first_valid: Optional[tuple[np.ndarray, np.ndarray]] = None
    for train_idx, test_idx in gss.split(X, y_arr, groups):
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        if not stratify:
            return _slice_split(train_idx, test_idx)
        tr_classes = set(np.unique(y_arr[train_idx]))
        te_classes = set(np.unique(y_arr[test_idx]))
        if tr_classes == all_classes and (len(test_idx) < len(all_classes) or te_classes == all_classes):
            return _slice_split(train_idx, test_idx)
        if best_train_only is None and tr_classes == all_classes:
            best_train_only = (train_idx, test_idx)
        if first_valid is None:
            first_valid = (train_idx, test_idx)

    chosen = best_train_only or first_valid
    if chosen is not None:
        return _slice_split(chosen[0], chosen[1])
    raise ValueError(
        "Unable to construct a duplicate-aware holdout split: every candidate split left one "
        "partition empty. Reduce holdout_size or provide more distinct feature rows."
    )


_ALIAS_PARAM_PAIRS = {
    "time_budget_s": "time_budget",
    "time_budget": "time_budget_s",
    "random_state": "seed",
    "seed": "random_state",
}


def _params_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(a, b))
        except Exception:
            return False
    try:
        return bool(a == b)
    except Exception:
        return False


def _resolve_alias_pair(
    primary_name: str,
    primary_val: Any,
    alias_name: str,
    alias_val: Any,
    default: Any,
) -> Any:
    if primary_val is not None and alias_val is not None and not _params_equal(primary_val, alias_val):
        raise ValueError(
            f"Conflicting alias parameters: {primary_name}={primary_val!r} != {alias_name}={alias_val!r}"
        )
    if primary_val is not None:
        return primary_val
    if alias_val is not None:
        return alias_val
    return default


def _synchronize_alias_params(params: dict[str, Any]) -> dict[str, Any]:
    for key in list(params):
        alias = _ALIAS_PARAM_PAIRS.get(key)
        if alias is not None and alias not in params:
            params[alias] = params[key]
    return params


_VALID_DEVICES = ("cpu", "auto", "gpu", "hybrid")


def _validate_device(device: Any) -> str:
    if device is None:
        return "cpu"
    if not isinstance(device, str):
        raise ValueError(f"Unsupported device {device!r}; expected one of {_VALID_DEVICES}.")
    norm = device.strip().lower()
    if norm not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {_VALID_DEVICES}.")
    return norm


def _build_engine_kwargs(
    n_features: int,
    is_classification: bool,
    seed: int,
    ledger_path: Optional[Path],
    use_multi_fidelity: bool,
    enable_controller: bool,
    stacking_k: int,
    metric: str,
    n_jobs: int,
    device: str = "cpu",
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "n_features": n_features,
        "is_classification": is_classification,
        "seed": seed,
        "ledger_path": ledger_path,
        "use_multi_fidelity": use_multi_fidelity,
        "enable_controller": enable_controller,
        "stacking_k": stacking_k,
        "metric": metric,
    }
    try:
        sig = inspect.signature(AMDE4Engine.__init__)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "n_jobs" in params or has_varkw:
            kwargs["n_jobs"] = n_jobs
        if "device" in params or has_varkw:
            kwargs["device"] = device
    except (TypeError, ValueError):
        pass
    return kwargs


def _populate_polyglot_telemetry(
    estimator: Any,
    *,
    split_tel_before: Mapping[str, int],
    preprocessor: Any,
    engine: Any,
    search_res: Optional[Mapping[str, Any]],
    device_norm: str,
    n_jobs: Any,
) -> None:
    split_tel_after = get_split_native_telemetry()
    split_delta = {
        k: max(0, int(split_tel_after.get(k, 0)) - int(split_tel_before.get(k, 0)))
        for k in ("rust_f64_calls", "rust_u64_calls", "python_fallback_calls")
    }
    c99_calls = int(getattr(preprocessor, "c99_kernel_calls_", 0)) if preprocessor is not None else 0
    c99_provider = str(getattr(preprocessor, "c99_provider_", "numpy_fallback")) if preprocessor is not None else "numpy_fallback"

    engine_poly = getattr(engine, "polyglot_telemetry_", None) if engine is not None else None
    evals_done = int(search_res.get("evaluations_completed", 0)) if isinstance(search_res, Mapping) else 0
    if isinstance(engine_poly, Mapping):
        poly_dict = dict(engine_poly)
    else:
        poly_dict = {
            "acr_runtime": None,
            "execution_level": "L0",
            "gpu_candidates_executed": 0,
            "cpu_candidates_executed": evals_done,
            "cpu_gpu_overlap_ms": 0.0,
        }

    estimator.native_execution_trace_ = {
        "split_grouping": split_delta,
        "rust_grouping_calls": split_delta["rust_f64_calls"] + split_delta["rust_u64_calls"],
        "python_grouping_fallback_calls": split_delta["python_fallback_calls"],
        "c99_sanitize_calls": c99_calls,
        "c99_provider": c99_provider,
        "acr_runtime": poly_dict.get("acr_runtime"),
        "execution_level": poly_dict.get("execution_level", "L0"),
        "requested_device": device_norm,
    }
    hw_tel: dict[str, Any] = {
        "requested_device": device_norm,
        "execution_level": poly_dict.get("execution_level", "L0"),
        "gpu_candidates_executed": int(poly_dict.get("gpu_candidates_executed", 0)),
        "cpu_candidates_executed": int(poly_dict.get("cpu_candidates_executed", evals_done)),
        "cpu_gpu_overlap_ms": float(poly_dict.get("cpu_gpu_overlap_ms", 0.0)),
        "acr_runtime": poly_dict.get("acr_runtime"),
        "n_jobs": n_jobs,
    }
    for k, v in poly_dict.items():
        if k not in hw_tel:
            hw_tel[k] = v
    estimator.hardware_telemetry_ = hw_tel


def _fit_with_state_guard(estimator: Any, fit_impl: Any, X: Any, y: Any) -> Any:
    """Preserves prior fitted estimator state atomically if a repeated fit fails at any phase."""
    was_fitted = bool(getattr(estimator, "is_fitted_", False))
    prev_state = estimator.__dict__.copy() if was_fitted else None
    try:
        return fit_impl(X, y)
    except Exception:
        if was_fitted and prev_state is not None:
            new_engine = estimator.__dict__.get("engine_")
            old_engine = prev_state.get("engine_")
            if new_engine is not None and new_engine is not old_engine and hasattr(new_engine, "close"):
                try:
                    new_engine.close()
                except Exception:
                    pass
            estimator.__dict__.clear()
            estimator.__dict__.update(prev_state)
        raise


def _validate_fit_inputs(
    estimator: Any, X: Any, y: Any, *, is_classification: bool
) -> tuple[Any, np.ndarray]:
    if y is None:
        raise ValueError(f"{estimator.__class__.__name__} requires y to be passed, but the target y is None.")
    _reject_sparse_input(X)
    if isinstance(X, pd.Series):
        X = X.to_frame()

    if isinstance(X, pd.DataFrame):
        if X.shape[0] == 0:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={X.shape}) while a minimum of 1 is required by {estimator.__class__.__name__}."
            )
        if X.shape[1] == 0:
            raise ValueError(
                f"Found array with 0 feature(s) (shape={X.shape}) while a minimum of 1 is required by {estimator.__class__.__name__}."
            )
        _reject_complex_input(X)
        n_samples = len(X)
    else:
        try:
            X = check_array(X, dtype=None, accept_sparse=False, ensure_all_finite=False)
        except TypeError:
            X = check_array(X, dtype=None, accept_sparse=False, force_all_finite=False)
        _reject_complex_input(X)
        n_samples = int(X.shape[0])

    y_1d = column_or_1d(y, warn=True)
    if np.iscomplexobj(y_1d):
        raise ValueError("Complex data not supported")
    if len(y_1d) != n_samples:
        raise ValueError(
            f"Found input variables with inconsistent numbers of samples: [{n_samples}, {len(y_1d)}]"
        )

    try:
        has_na = bool(np.any(pd.isna(y_1d)))
    except Exception:
        has_na = False
    if has_na:
        raise ValueError("Target y contains NaN or None values.")

    if np.issubdtype(y_1d.dtype, np.number):
        if not np.all(np.isfinite(y_1d)):
            raise ValueError("Target y contains NaN or infinite values.")
    elif y_1d.dtype == object:
        for v in y_1d:
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                raise ValueError("Target y contains NaN or infinite values.")

    if is_classification:
        target_type = type_of_target(y_1d, raise_unknown=True)
        if target_type not in ("binary", "multiclass"):
            raise ValueError(
                f"AMDEClassifier requires a discrete classification target, but type_of_target(y)="
                f"{target_type!r}. Use AMDERegressor for continuous targets."
            )
    else:
        try:
            y_1d = np.asarray(y_1d, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Regression target y must be numeric: {exc}") from exc
        if not np.all(np.isfinite(y_1d)):
            raise ValueError("Regression target y contains NaN or infinite values.")

    return X, y_1d


def _validate_predict_X(estimator: Any, X: Any) -> Any:
    _reject_sparse_input(X)
    if isinstance(X, pd.Series):
        X = X.to_frame()
    if isinstance(X, pd.DataFrame):
        if X.shape[0] == 0:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={X.shape}) while a minimum of 1 is required by {estimator.__class__.__name__}."
            )
        _reject_complex_input(X)
        if hasattr(estimator, "n_features_in_") and int(X.shape[1]) != int(estimator.n_features_in_):
            if getattr(getattr(estimator, "preprocessor_", None), "feature_names_in_", None) is None:
                raise ValueError(
                    f"X has {X.shape[1]} features, but {estimator.__class__.__name__} is expecting "
                    f"{estimator.n_features_in_} features as input."
                )
        return X
    try:
        X_chk = check_array(X, dtype=None, accept_sparse=False, ensure_all_finite=False)
    except TypeError:
        X_chk = check_array(X, dtype=None, accept_sparse=False, force_all_finite=False)
    _reject_complex_input(X_chk)
    if hasattr(estimator, "n_features_in_") and int(X_chk.shape[1]) != int(estimator.n_features_in_):
        raise ValueError(
            f"X has {X_chk.shape[1]} features, but {estimator.__class__.__name__} is expecting "
            f"{estimator.n_features_in_} features as input."
        )
    return X_chk


def _score_cls_predictions(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric in ("macro_f1", "f1_macro", "f1"):
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(balanced_accuracy_score(y_true, y_pred))


def _finalize_convergence_diagnostics(
    search_history: Sequence[Mapping[str, Any]], best_estimator: Any
) -> tuple[dict[str, Any], Optional[bool]]:
    """Collect trial and final-refit convergence evidence without guessing."""
    search_trials: list[dict[str, Any]] = []
    for trial in search_history:
        if not isinstance(trial, Mapping):
            continue
        raw = trial.get("diagnostics")
        if not isinstance(raw, Mapping) or not raw:
            continue
        entry: dict[str, Any] = {
            "trial_id": trial.get("trial_id"),
            "candidate_hash": trial.get("candidate_hash"),
        }
        entry.update(copy.deepcopy(dict(raw)))
        search_trials.append(entry)

    raw_final = getattr(best_estimator, "convergence_info", None)
    if isinstance(raw_final, Mapping):
        final_model = copy.deepcopy(dict(raw_final))
    else:
        fitted_estimator = getattr(best_estimator, "estimator", None)
        final_model = {
            "family": type(fitted_estimator).__name__ if fitted_estimator is not None else None,
            "converged": None,
            "warnings": [],
            "n_iter": None,
            "max_iter": getattr(fitted_estimator, "max_iter", None),
        }

    raw_converged = final_model.get("converged")
    best_converged = bool(raw_converged) if isinstance(raw_converged, (bool, np.bool_)) else None
    final_model["status"] = (
        "converged" if best_converged is True
        else "not_converged" if best_converged is False
        else "not_reported"
    )
    return {"search_trials": search_trials, "final_model": final_model}, best_converged


def select_top_diverse_candidates(
    pareto_frontier: Sequence[Candidate],
    trial_history: Sequence[dict[str, Any]],
    incumbent: Optional[Candidate] = None,
    k: int = 5,
    *,
    allow_negative_scores: bool = False,
) -> list[Candidate]:
    """Selects up to k top-performing and diverse candidates across distinct model families."""
    selected: list[Candidate] = []
    seen_hashes: set[str] = set()
    family_counts: dict[str, int] = {}

    if incumbent is not None:
        selected.append(incumbent)
        seen_hashes.add(incumbent.canonical_hash)
        fam = incumbent.genome.get("model", {}).get("family", "unknown")
        family_counts[fam] = 1

    valid_trials = [
        t for t in trial_history
        if t.get("status") == "completed"
        and math.isfinite(float(t.get("val_score", float("nan"))))
        and (allow_negative_scores or float(t.get("val_score", 0.0)) > 0.0)
    ]
    valid_trials.sort(key=lambda t: float(t.get("val_score", -float("inf"))), reverse=True)

    # First pass: 1 candidate per distinct family for maximum ensemble decorrelation
    for t in valid_trials:
        if len(selected) >= k:
            break
        cand = t.get("candidate")
        if cand is None or cand.canonical_hash in seen_hashes:
            continue
        fam = cand.genome.get("model", {}).get("family", "unknown")
        if family_counts.get(fam, 0) == 0:
            selected.append(cand)
            seen_hashes.add(cand.canonical_hash)
            family_counts[fam] = 1

    # Second pass: fill up to 2 per family if slots remain
    if len(selected) < k:
        for t in valid_trials:
            if len(selected) >= k:
                break
            cand = t.get("candidate")
            if cand is None or cand.canonical_hash in seen_hashes:
                continue
            fam = cand.genome.get("model", {}).get("family", "unknown")
            if family_counts.get(fam, 0) < 2:
                selected.append(cand)
                seen_hashes.add(cand.canonical_hash)
                family_counts[fam] = family_counts.get(fam, 0) + 1

    # Third pass: fill remaining slots from trial history
    if len(selected) < k:
        for t in valid_trials:
            if len(selected) >= k:
                break
            cand = t.get("candidate")
            if cand is None or cand.canonical_hash in seen_hashes:
                continue
            selected.append(cand)
            seen_hashes.add(cand.canonical_hash)

    # Fourth pass: fallback to pareto_frontier
    if len(selected) < k:
        for item in pareto_frontier:
            if len(selected) >= k:
                break
            cand = item.get("candidate") if isinstance(item, dict) else item
            if cand is None:
                continue
            c_hash = getattr(cand, "canonical_hash", None) or (item.get("candidate_hash") if isinstance(item, dict) else None)
            if c_hash and c_hash not in seen_hashes:
                selected.append(cand)
                seen_hashes.add(c_hash)

    return selected


def _isolated_pipeline_fit_worker(
    data_conn: Any,
    conn: Any,
    cand: Candidate,
    seed: int,
    pipe_builder: StandardEvaluationPipeline,
    dummy_columns: Optional[list[str]],
    timeout_seconds: Optional[float],
    n_jobs_override: Optional[int],
    expected_classes: Optional[np.ndarray],
) -> None:
    """Spawned OS-killable worker for _build_and_fit_single_pipeline."""
    errs: list[dict[str, Any]] = []
    try:
        fit_X, fit_y = data_conn.recv()
        try:
            data_conn.close()
        except Exception:
            pass
        pipe = _build_and_fit_single_pipeline_inprocess(
            cand=cand,
            fit_X=fit_X,
            fit_y=fit_y,
            seed=seed,
            pipe_builder=pipe_builder,
            dummy_columns=dummy_columns,
            timeout_seconds=timeout_seconds,
            n_jobs_override=n_jobs_override,
            errors_out=errs,
            expected_classes=expected_classes,
        )
        conn.send({"ok": pipe is not None, "pipeline": pipe, "errors": errs})
    except Exception as exc:
        try:
            conn.send({
                "ok": False,
                "pipeline": None,
                "errors": errs + [{
                    "candidate_hash": getattr(cand, "canonical_hash", None),
                    "family": cand.genome.get("model", {}).get("family", "unknown"),
                    "stage": "isolated_pipeline_fit_worker",
                    "exception_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc()[-1000:],
                }],
            })
        except Exception:
            pass
    finally:
        try:
            data_conn.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


def _build_and_fit_single_pipeline_inprocess(
    cand: Candidate,
    fit_X: np.ndarray,
    fit_y: np.ndarray,
    seed: int,
    pipe_builder: StandardEvaluationPipeline,
    dummy_columns: Optional[list[str]] = None,
    timeout_seconds: Optional[float] = None,
    n_jobs_override: Optional[int] = None,
    errors_out: Optional[list[dict[str, Any]]] = None,
    expected_classes: Optional[np.ndarray] = None,
) -> Optional[_FittedAMDEPipeline]:
    """Fits preprocessor and model for a candidate pipeline in-process with error telemetry."""
    t_start = time.monotonic()
    fam = cand.genome.get("model", {}).get("family", "unknown")
    try:
        if timeout_seconds is not None and float(timeout_seconds) <= 0.12:
            if errors_out is not None:
                errors_out.append({
                    "candidate_hash": getattr(cand, "canonical_hash", None),
                    "family": fam,
                    "stage": "build_and_fit_pipeline",
                    "exception_type": "TimeoutError",
                    "error_message": f"Insufficient remaining timeout ({timeout_seconds:.3f}s)",
                    "elapsed_s": 0.0,
                })
            return None

        genome = cand.genome
        prep_spec = genome.get("preprocessing", {})
        model_spec = genome.get("model", {})
        is_clf = getattr(pipe_builder, "task_type", "classification") == "classification"

        sensitive_linear = fam in ("linear", "mlp", "kernel_svc", "kernel_ridge")
        X_step = np.asarray(fit_X, dtype=np.float64 if sensitive_linear else np.float32)
        if sensitive_linear:
            X_step = np.clip(np.where(np.isinf(X_step), np.nan, X_step), -1e12, 1e12)

        imputer = None
        imp_strat = prep_spec.get("imputer", "mean")
        has_nans = bool(np.isnan(X_step).any())
        if imp_strat != "none" or has_nans:
            from sklearn.impute import SimpleImputer
            actual_strat = imp_strat if imp_strat != "none" else "mean"
            imputer = SimpleImputer(strategy=actual_strat)
            X_step = imputer.fit_transform(X_step)

        scaler = None
        scaler_name = prep_spec.get("scaler", "standard")
        if sensitive_linear and X_step.size > 0:
            finite_vals = X_step[np.isfinite(X_step)]
            if finite_vals.size > 0 and float(np.max(np.abs(finite_vals))) > 1e5:
                scaler_name = "robust"
        if scaler_name == "standard":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_step = scaler.fit_transform(X_step)
        elif scaler_name == "robust":
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
            X_step = scaler.fit_transform(X_step)
        elif scaler_name == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_step = scaler.fit_transform(X_step)

        selector = None
        feat_sel = prep_spec.get("feature_selection", "none")
        k_feat = int(prep_spec.get("k_features", X_step.shape[1]))
        # Ultra-wide dimensionality cost cap when budget is bounded
        if (
            X_step.shape[1] >= 500
            and feat_sel == "none"
            and timeout_seconds is not None
            and float(timeout_seconds) < 20.0
            and fam in ("kernel_svc", "mlp", "catboost", "tree_ensemble")
        ):
            feat_sel = "select_k_best"
            k_feat = min(X_step.shape[1], 256)

        if feat_sel == "select_k_best" and k_feat < X_step.shape[1] and k_feat > 0:
            if is_clf:
                from sklearn.feature_selection import f_classif
                score_fn = f_classif
            else:
                from sklearn.feature_selection import f_regression
                score_fn = f_regression
            selector = _SafeSelectKBest(score_func=score_fn, k=k_feat)
            X_step = selector.fit_transform(X_step, fit_y)

        # Constant-target & non-contiguous class label guard
        label_map: Optional[np.ndarray] = None
        fit_y_used = fit_y
        if is_clf:
            unique_cls, y_inv = np.unique(fit_y, return_inverse=True)
            if len(unique_cls) == 1:
                const_est = _ConstantClassEstimator(int(unique_cls[0]))
                return _FittedAMDEPipeline(
                    genome=genome,
                    estimator=const_est,
                    imputer=imputer,
                    scaler=scaler,
                    feature_selector=selector,
                    dummy_columns=dummy_columns,
                    convergence_info={"family": fam, "converged": True, "warnings": [], "n_iter": 0, "max_iter": 0},
                    classes=expected_classes,
                )
            if not np.array_equal(unique_cls, np.arange(len(unique_cls))):
                label_map = unique_cls
                fit_y_used = y_inv.astype(np.int64)
        else:
            if len(fit_y) > 0 and float(np.ptp(fit_y)) == 0.0:
                const_reg = _ConstantRegressorEstimator(float(fit_y[0]))
                return _FittedAMDEPipeline(
                    genome=genome,
                    estimator=const_reg,
                    imputer=imputer,
                    scaler=scaler,
                    feature_selector=selector,
                    dummy_columns=dummy_columns,
                    convergence_info={"family": fam, "converged": True, "warnings": [], "n_iter": 0, "max_iter": 0},
                )

        rem_s = None
        if timeout_seconds is not None:
            rem_s = float(timeout_seconds) - (time.monotonic() - t_start)
            if rem_s <= 0.12:
                if errors_out is not None:
                    errors_out.append({
                        "candidate_hash": getattr(cand, "canonical_hash", None),
                        "family": fam,
                        "stage": "build_and_fit_pipeline",
                        "exception_type": "TimeoutError",
                        "error_message": "Budget exhausted during preprocessing",
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                    })
                return None
            rem_s = max(0.35, rem_s)

        if n_jobs_override is not None:
            eff_n_jobs = int(n_jobs_override)
        elif len(X_step) < 3000:
            eff_n_jobs = 1
        else:
            eff_n_jobs = min(4, max(1, os.cpu_count() or 1))

        pipe_device = getattr(pipe_builder, "device", "cpu")
        use_gpu = False
        if pipe_device == "gpu":
            if fam not in ("xgboost", "catboost"):
                raise GPUUnavailableError(
                    f"GPU execution requested (device='gpu'), but family '{fam}' has no CUDA GPU backend."
                )
            require_cuda_gpu_backends()
            caps = get_backend_capabilities()
            cap = resolve_backend_capability(fam, model_spec.get("ensemble_type", ""), caps)
            if cap is None or not cap.supports_gpu:
                raise GPUUnavailableError(
                    f"GPU execution requested (device='gpu'), but backend '{fam}' does not have "
                    "verified CUDA GPU support on this host."
                )
            use_gpu = True
        elif pipe_device in ("auto", "hybrid") and fam in ("xgboost", "catboost"):
            caps = get_backend_capabilities()
            cap = resolve_backend_capability(fam, model_spec.get("ensemble_type", ""), caps)
            use_gpu = bool(cap is not None and cap.supports_gpu)

        estimator = pipe_builder._build_model(
            model_spec,
            FidelityLevel.full_fidelity(),
            seed,
            timeout_seconds=rem_s,
            n_samples=len(X_step),
            n_jobs_override=eff_n_jobs,
            use_gpu=use_gpu,
        )

        conv_msgs: list[str] = []
        with warnings.catch_warnings(record=True) as caught_fit_w:
            warnings.simplefilter("always", ConvergenceWarning)
            if fam == "lgbm" and timeout_seconds is not None:
                fit_deadline = t_start + max(0.35, float(timeout_seconds))
                def _lgbm_refit_cb(env: Any) -> None:
                    if time.monotonic() >= fit_deadline:
                        import lightgbm as lgb
                        raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
                try:
                    estimator.fit(X_step, fit_y_used, callbacks=[_lgbm_refit_cb])
                except Exception as exc:
                    if "EarlyStopException" not in type(exc).__name__ or not hasattr(estimator, "booster_"):
                        raise
            else:
                try:
                    estimator.fit(X_step, fit_y_used)
                except Exception:
                    if use_gpu and pipe_device in ("auto", "hybrid"):
                        use_gpu = False
                        estimator = pipe_builder._build_model(
                            model_spec,
                            FidelityLevel.full_fidelity(),
                            seed,
                            timeout_seconds=rem_s,
                            n_samples=len(X_step),
                            n_jobs_override=eff_n_jobs,
                            use_gpu=False,
                        )
                        estimator.fit(X_step, fit_y_used)
                    else:
                        raise
        for w in caught_fit_w:
            if issubclass(w.category, ConvergenceWarning):
                conv_msgs.append(str(w.message))
            else:
                warnings.warn(w.message, w.category, stacklevel=2)

        raw_n_iter = getattr(estimator, "n_iter_", None)
        n_iter_val: Optional[int] = None
        if raw_n_iter is not None:
            try:
                n_iter_val = int(np.max(raw_n_iter))
            except Exception:
                n_iter_val = int(raw_n_iter)
        conv_info = {
            "family": fam,
            "converged": (len(conv_msgs) == 0) if raw_n_iter is not None or conv_msgs else None,
            "warnings": conv_msgs,
            "n_iter": n_iter_val,
            "max_iter": getattr(estimator, "max_iter", None),
        }

        return _FittedAMDEPipeline(
            genome=genome,
            estimator=estimator,
            imputer=imputer,
            scaler=scaler,
            feature_selector=selector,
            dummy_columns=dummy_columns,
            convergence_info=conv_info,
            classes=expected_classes,
            label_map=label_map,
        )
    except Exception as exc:
        logger.warning("Pipeline build/fit failed for %s: %s: %s", fam, type(exc).__name__, exc)
        if errors_out is not None:
            errors_out.append({
                "candidate_hash": getattr(cand, "canonical_hash", None),
                "family": fam,
                "stage": "build_and_fit_pipeline",
                "exception_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc()[-1000:],
                "elapsed_s": round(time.monotonic() - t_start, 4),
            })
        return None


def _build_and_fit_single_pipeline(
    cand: Candidate,
    fit_X: np.ndarray,
    fit_y: np.ndarray,
    seed: int,
    pipe_builder: StandardEvaluationPipeline,
    dummy_columns: Optional[list[str]] = None,
    timeout_seconds: Optional[float] = None,
    n_jobs_override: Optional[int] = None,
    errors_out: Optional[list[dict[str, Any]]] = None,
    expected_classes: Optional[np.ndarray] = None,
    allow_subprocess_timeout: bool = True,
) -> Optional[_FittedAMDEPipeline]:
    """Fits preprocessor and model for a candidate pipeline with hard OS deadline preemption on heavy workloads."""
    t_start = time.monotonic()
    fam = cand.genome.get("model", {}).get("family", "unknown")
    ens_t = cand.genome.get("model", {}).get("ensemble_type", "")
    n_features = int(fit_X.shape[1]) if fit_X.ndim == 2 else 1
    n_cells = int(fit_X.shape[0]) * n_features if fit_X.ndim == 2 else 0
    ultra_wide = n_features >= 500
    blocking_family = (
        fam in ("kernel_svc", "kernel_ridge", "mlp")
        or (fam == "tree_ensemble" and ens_t == "gradient_boosting")
    )
    blocking_workload = blocking_family and (n_cells >= 50_000 or len(fit_X) >= 2000)
    n_classes_hint = len(expected_classes) if expected_classes is not None else 1
    heavy_multiclass_gbdt = n_classes_hint >= 10 and fam in ("xgboost", "catboost") and n_cells >= 100_000
    use_subprocess = bool(
        allow_subprocess_timeout
        and timeout_seconds is not None
        and fam not in ("lgbm", "linear")
        and (
            (ultra_wide and float(timeout_seconds) >= 1.5)
            or (
                float(timeout_seconds) > 2.5
                and (n_cells >= 1_000_000 or blocking_workload or heavy_multiclass_gbdt)
            )
        )
    )
    if not use_subprocess:
        return _build_and_fit_single_pipeline_inprocess(
            cand=cand,
            fit_X=fit_X,
            fit_y=fit_y,
            seed=seed,
            pipe_builder=pipe_builder,
            dummy_columns=dummy_columns,
            timeout_seconds=timeout_seconds,
            n_jobs_override=n_jobs_override,
            errors_out=errors_out,
            expected_classes=expected_classes,
        )

    import threading

    ctx = multiprocessing.get_context("spawn")
    data_recv, data_send = ctx.Pipe(duplex=False)
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_isolated_pipeline_fit_worker,
        args=(
            data_recv,
            child_conn,
            cand,
            seed,
            pipe_builder,
            dummy_columns,
            timeout_seconds,
            n_jobs_override,
            expected_classes,
        ),
        name=f"amde-pipe-{getattr(cand, 'canonical_hash', 'x')[:8]}",
    )
    proc.start()
    data_recv.close()
    child_conn.close()

    def _send_pipe_data() -> None:
        try:
            data_send.send((fit_X, fit_y))
        except Exception:
            pass
        finally:
            try:
                data_send.close()
            except Exception:
                pass

    sender_thread = threading.Thread(target=_send_pipe_data, daemon=True)
    sender_thread.start()
    try:
        rem_wait = max(0.1, float(timeout_seconds) - (time.monotonic() - t_start))
        if parent_conn.poll(rem_wait):
            payload = parent_conn.recv()
            sender_thread.join(timeout=0.5)
            proc.join(timeout=1.0)
            if isinstance(payload, dict):
                if errors_out is not None and payload.get("errors"):
                    errors_out.extend(payload["errors"])
                return payload.get("pipeline")
            return None
        # Hard OS preemption on timeout
        if proc.is_alive():
            proc.kill()
        sender_thread.join(timeout=0.2)
        proc.join(timeout=1.0)
        logger.warning("Isolated pipeline fit timed out after %.2fs for %s", timeout_seconds, fam)
        if errors_out is not None:
            errors_out.append({
                "candidate_hash": getattr(cand, "canonical_hash", None),
                "family": fam,
                "stage": "build_and_fit_pipeline",
                "exception_type": "TimeoutError",
                "error_message": f"Hard OS deadline preemption after {float(timeout_seconds):.2f}s",
                "elapsed_s": round(time.monotonic() - t_start, 4),
            })
        return None
    except Exception as exc:
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=1.0)
        logger.warning("Isolated pipeline fit failed for %s: %s: %s", fam, type(exc).__name__, exc)
        if errors_out is not None:
            errors_out.append({
                "candidate_hash": getattr(cand, "canonical_hash", None),
                "family": fam,
                "stage": "build_and_fit_pipeline",
                "exception_type": type(exc).__name__,
                "error_message": str(exc),
                "elapsed_s": round(time.monotonic() - t_start, 4),
            })
        return None
    finally:
        try:
            parent_conn.close()
        except Exception:
            pass


class AMDEClassifier(ClassifierMixin, BaseEstimator):
    """Production-grade Scikit-Learn compatible AutoML Classifier powered by AMDE 5.0.

    Parameters
    ----------
    time_budget : int, default=60
        Maximum wall-clock search budget in seconds.
    max_evaluations : int, optional
        Maximum number of candidate pipeline configurations to evaluate.
        If None, search continues until time_budget is exhausted (or up to 100 trials).
    seed : int, default=42
        Deterministic random seed for partitioning and search reproducibility.
    val_size : float, default=0.20
        Fraction of training data reserved for internal validation guidance.
    holdout_size : float, default=0.0
        Fraction of data reserved for in-process single-use token-gated holdout guard.
        Default is 0.0 (all non-validation data used for training).
    use_multi_fidelity : bool, default=False
        Whether to enable adaptive multi-fidelity dataset subsampling.
    enable_controller : bool, default=True
        Whether to enable the EGADA multi-armed bandit meta-controller.
    refit_full : bool, default=True
        Whether to refit discovered models on all training data.
    use_stacking : bool, default=True
        Whether to construct a Dynamic Stacking Ensemble (Super Learner) from Top-K
        diverse Pareto candidates.
    stacking_k : int, default=5
        Maximum number of diverse base models to include in the stacking ensemble.
    ledger_path : str or Path, optional
        Path to SQLite WAL ledger for SHA-256 tamper-evident provenance.
    verbose : int, default=0
        Verbosity level (0 = silent, 1 = progress summary).

    Examples
    --------
    >>> from amde import AMDEClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = AMDEClassifier(time_budget=15, seed=42)
    >>> clf.fit(X, y)
    AMDEClassifier(time_budget=15, seed=42)
    >>> preds = clf.predict(X[:5])
    >>> clf.score(X, y) > 0.90
    True
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        time_budget_s: Optional[int] = None,
        time_budget: Optional[int] = None,
        max_evaluations: Optional[int] = None,
        random_state: Optional[int] = None,
        seed: Optional[int] = None,
        val_size: float = 0.20,
        holdout_size: float = 0.0,
        use_multi_fidelity: bool = False,
        enable_controller: bool = True,
        refit_full: bool = True,
        use_stacking: bool = True,
        stacking_k: int = 5,
        ledger_path: Optional[Union[str, Path]] = None,
        verbose: int = 0,
        metric: str = "balanced_accuracy",
        external_deadline_s: Optional[float] = None,
        n_jobs: int = 1,
        device: str = "cpu",
    ):
        self.time_budget_s = time_budget_s
        self.time_budget = time_budget if time_budget is not None else time_budget_s
        self.max_evaluations = max_evaluations
        self.random_state = random_state
        self.seed = seed if seed is not None else random_state
        self.val_size = val_size
        self.holdout_size = holdout_size
        self.use_multi_fidelity = use_multi_fidelity
        self.enable_controller = enable_controller
        self.refit_full = refit_full
        self.use_stacking = use_stacking
        self.stacking_k = stacking_k
        self.ledger_path = ledger_path
        self.verbose = verbose
        self.metric = metric
        self.external_deadline_s = external_deadline_s
        self.n_jobs = n_jobs
        self.device = device

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        tags.input_tags.sparse = False
        tags.requires_fit = True
        tags.target_tags.required = True
        return tags

    def _more_tags(self) -> dict[str, Any]:
        return {
            "allow_nan": True,
            "requires_y": True,
            "_xfail_checks": {},
        }

    def _effective_time_budget(self) -> float:
        return float(
            _resolve_alias_pair(
                "time_budget", self.time_budget, "time_budget_s", self.time_budget_s, 60.0
            )
        )

    def _effective_seed(self) -> int:
        return int(
            _resolve_alias_pair(
                "seed", self.seed, "random_state", self.random_state, 42
            )
        )

    def set_params(self, **params: Any) -> "AMDEClassifier":
        """Sets parameters while keeping legacy/canonical alias pairs synchronized."""
        return super().set_params(**_synchronize_alias_params(dict(params)))

    @property
    def ledger_hash_(self) -> Optional[str]:
        """Tamper-evident SHA-256 cryptographic ledger hash alias for v5.0 API."""
        return getattr(self, "ledger_sha256_", None)

    @ledger_hash_.setter
    def ledger_hash_(self, val: Optional[str]) -> None:
        self.ledger_sha256_ = val

    @property
    def holdout_data_(self) -> Optional[tuple[Any, Any]]:
        """Deprecated property: returns the isolated sealed holdout test split (X_test, y_test).
        Prefer evaluate_holdout() for audited, single-use evaluation.
        """
        import warnings
        warnings.warn(
            "holdout_data_ will be deprecated. Use evaluate_holdout() for secure sealed evaluation.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(self, "_holdout_data_", None)

    def _prepare_data(self, X: Any, y: Any = None, is_train: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Prepares and transforms input features via the TabularPreprocessor."""
        if is_train:
            self.preprocessor_ = TabularPreprocessor()
            X_arr = self.preprocessor_.fit_transform(X)
            if self.preprocessor_.feature_names_in_ is not None:
                self.feature_names_in_ = self.preprocessor_.feature_names_in_
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            self.categorical_columns_ = self.preprocessor_.categorical_columns_
            self.numeric_columns_ = self.preprocessor_.numeric_columns_
            self.encoder_ = self.preprocessor_.encoder_
        else:
            if hasattr(self, "preprocessor_") and self.preprocessor_ is not None:
                X_arr = self.preprocessor_.transform(X)
            elif isinstance(X, pd.DataFrame):
                X_arr = X.to_numpy(dtype=np.float32)
            else:
                X_arr = np.asarray(X, dtype=np.float32)

        y_arr = np.asarray(y) if y is not None else None
        return np.ascontiguousarray(X_arr, dtype=np.float32), y_arr

    def fit(self, X: Any, y: Any = None) -> "AMDEClassifier":
        """Fits the AMDE AutoML engine on X, y and constructs the Super Learner ensemble."""
        return _fit_with_state_guard(self, self._fit_impl, X, y)

    def _fit_impl(self, X: Any, y: Any = None) -> "AMDEClassifier":
        fit_start_t = time.monotonic()
        start_timestamp_iso = utc_now_iso()

        # Finding 06: Reject immediately if external deadline is already expired upon fit entry
        if self.external_deadline_s is not None and fit_start_t >= self.external_deadline_s:
            if not getattr(self, "is_fitted_", False):
                self.budget_ledger_ = {
                    "total_budget_s": 0.0,
                    "effective_search_budget_s": 0.0,
                    "start_timestamp_iso": start_timestamp_iso,
                    "end_timestamp_iso": utc_now_iso(),
                    "total_wallclock_duration_s": 0.0,
                    "phases": {
                        "initialization": 0.0,
                        "data_preparation": 0.0,
                        "preprocessing": 0.0,
                        "hyperparameter_search": 0.0,
                        "ensemble_stacking": 0.0,
                        "model_fitting": 0.0,
                        "finalization": 0.0,
                    },
                    "evaluations_completed": 0,
                    "evaluations_timed_out": 0,
                    "evaluations_failed": 0,
                    "budget_exceeded": True,
                    "abort_reason": "external_deadline_already_expired",
                }
                self.budget_respected_ = False
                self.is_fitted_ = False
            raise TimeoutError(
                f"Allocated external deadline has already expired before AMDE fit initialization "
                f"(deadline: {self.external_deadline_s:.4f}, current: {fit_start_t:.4f})."
            )

        # Phase 1: Initialization & Input Contract Validation (staged locally until Phases 1-3 succeed)
        phase_t0 = fit_start_t
        X, y_raw_arr = _validate_fit_inputs(self, X, y, is_classification=True)

        has_feature_names = hasattr(X, "columns")
        feature_names_in_val = np.array(X.columns, dtype=object) if has_feature_names else None

        from sklearn.preprocessing import LabelEncoder
        label_encoder = LabelEncoder()
        y_arr = label_encoder.fit_transform(y_raw_arr).astype(np.int64)
        classes_val = label_encoder.classes_
        n_classes_val = len(classes_val)

        effective_budget = self._effective_time_budget()
        effective_seed = self._effective_seed()
        device_norm = _validate_device(self.device)
        if effective_budget <= 0:
            raise ValueError(f"time_budget must be positive, got {effective_budget}.")
        if device_norm == "gpu":
            require_cuda_gpu_backends()
        split_tel_before = get_split_native_telemetry()

        # Finding 05: Establish hard deadline universally for all executions
        if self.external_deadline_s is not None:
            hard_deadline = self.external_deadline_s
            total_budget_s = max(0.1, hard_deadline - fit_start_t)
            search_timeout = max(0.5, total_budget_s * 0.70)
            search_deadline = fit_start_t + search_timeout
        else:
            total_budget_s = effective_budget
            hard_deadline = fit_start_t + total_budget_s
            search_timeout = max(0.5, effective_budget * 0.70)
            search_deadline = fit_start_t + search_timeout
        phase_t1 = time.monotonic()
        init_duration = phase_t1 - phase_t0

        # Constant-target fast path (n_classes_ == 1)
        if n_classes_val == 1:
            phase_t0 = phase_t1
            if 0.0 < self.holdout_size < 0.5 and len(y_arr) >= 2:
                X_dev_raw, X_test_raw, y_dev, y_test_enc = _duplicate_aware_holdout_split(
                    X, y_arr, test_size=self.holdout_size, random_state=effective_seed, stratify=True
                )
                holdout_data_val: Optional[tuple[Any, Any]] = (X_test_raw, classes_val[y_test_enc])
            else:
                X_dev_raw, y_dev = X, y_arr
                holdout_data_val = None
            data_prep_duration = time.monotonic() - phase_t0

            phase_t0 = time.monotonic()
            preprocessor_val = TabularPreprocessor(add_missing_indicators=True)
            X_dev = preprocessor_val.fit_transform(X_dev_raw, y=y_dev)
            preprocessing_duration = time.monotonic() - phase_t0

            if has_feature_names:
                self.feature_names_in_ = feature_names_in_val
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            self._label_encoder_ = label_encoder
            self.classes_ = classes_val
            self.n_classes_ = n_classes_val
            self._holdout_data_ = holdout_data_val
            self._holdout_opened_ = False
            self.preprocessor_ = preprocessor_val
            self.categorical_columns_ = preprocessor_val.categorical_columns_
            self.numeric_columns_ = preprocessor_val.numeric_columns_
            self.encoder_ = preprocessor_val.encoder_
            self.n_features_in_ = int(preprocessor_val.n_features_in_)
            self.n_encoded_features_ = int(X_dev.shape[1])

            encoded_classes = np.array([0], dtype=np.int64)
            self.n_samples_fit_ = len(X_dev)
            self.pareto_frontier_ = []
            self.search_history_ = []
            self.incumbent_candidate_ = None
            self.best_val_score_ = 1.0
            self.ledger_sha256_ = None
            self.is_stacking_active_ = False
            self.stacking_models_count_ = 1
            self.best_estimator_ = _FittedAMDEPipeline(
                genome={"model": {"family": "constant"}, "preprocessing": {}},
                estimator=_ConstantClassEstimator(0),
                convergence_info={"family": "constant", "converged": True, "warnings": [], "n_iter": 0, "max_iter": 0},
                classes=encoded_classes,
            )
            self.is_fitted_ = True
            self.finalization_completed_ = True
            self.convergence_diagnostics_, self.best_model_converged_ = _finalize_convergence_diagnostics(
                self.search_history_, self.best_estimator_
            )
            self.failure_summary_ = {
                "total_candidates_generated": 0,
                "candidates_completed": 0,
                "candidates_failed": 0,
                "failure_counts_by_family": {},
                "failure_reasons": {},
                "constant_target_shortcut": True,
            }
            _populate_polyglot_telemetry(
                self,
                split_tel_before=split_tel_before,
                preprocessor=self.preprocessor_,
                engine=None,
                search_res=None,
                device_norm=device_norm,
                n_jobs=self.n_jobs,
            )
            fit_end_t = time.monotonic()
            self.total_fit_duration_ = fit_end_t - fit_start_t
            self.budget_respected_ = True
            self.budget_ledger_ = {
                "total_budget_s": round(total_budget_s, 4),
                "effective_search_budget_s": 0.0,
                "start_timestamp_iso": start_timestamp_iso,
                "end_timestamp_iso": utc_now_iso(),
                "total_wallclock_duration_s": round(self.total_fit_duration_, 4),
                "phases": {
                    "initialization": round(init_duration, 4),
                    "data_preparation": round(data_prep_duration, 4),
                    "preprocessing": round(preprocessing_duration, 4),
                    "hyperparameter_search": 0.0,
                    "ensemble_stacking": 0.0,
                    "model_fitting": 0.0,
                    "finalization": 0.0,
                },
                "evaluations_completed": 0,
                "evaluations_timed_out": 0,
                "evaluations_failed": 0,
                "budget_exceeded": False,
                "constant_target_shortcut": True,
            }
            return self

        # Phase 2: Data Preparation (Duplicate-Aware Zero-Crossover Partitioning)
        phase_t0 = phase_t1
        if 0.0 < self.holdout_size < 0.5:
            X_dev_raw, X_test_raw, y_dev, y_test_enc = _duplicate_aware_holdout_split(
                X, y_arr, test_size=self.holdout_size, random_state=effective_seed, stratify=True
            )
            holdout_data_val = (X_test_raw, classes_val[y_test_enc])
        else:
            X_dev_raw, y_dev = X, y_arr
            holdout_data_val = None

        val_ratio = min(0.40, max(0.10, self.val_size))
        try:
            train_idx, val_idx, split_info = duplicate_aware_train_val_split(
                X_dev_raw, y_dev, val_size=val_ratio, random_state=effective_seed
            )
        except ValueError as split_exc:
            if "Unable to allocate training split containing all target classes" in str(split_exc):
                train_idx, val_idx, split_info = duplicate_aware_train_val_split(
                    X_dev_raw, y_dev, val_size=val_ratio, random_state=effective_seed, stratify=False
                )
                split_info["stratification_degraded"] = True
            else:
                raise

        if isinstance(X_dev_raw, pd.DataFrame):
            X_train_raw = X_dev_raw.iloc[train_idx].reset_index(drop=True)
            X_val_raw = X_dev_raw.iloc[val_idx].reset_index(drop=True)
        else:
            X_train_raw = np.asarray(X_dev_raw)[train_idx]
            X_val_raw = np.asarray(X_dev_raw)[val_idx]
        y_train = y_dev[train_idx]
        y_val = y_dev[val_idx]
        phase_t1 = time.monotonic()
        data_prep_duration = phase_t1 - phase_t0

        # Phase 3: Preprocessing (Fitted STRICTLY on X_train_raw with y_train for OOF target encoding)
        phase_t0 = phase_t1
        preprocessor_val = TabularPreprocessor(add_missing_indicators=True)
        X_train = preprocessor_val.fit_transform(X_train_raw, y=y_train)
        X_val = preprocessor_val.transform(X_val_raw)
        X_dev = np.empty((len(y_dev), X_train.shape[1]), dtype=np.float32)
        X_dev[train_idx] = X_train
        X_dev[val_idx] = X_val
        phase_t1 = time.monotonic()
        preprocessing_duration = phase_t1 - phase_t0

        # Commit Phases 1-3 state only after validation, splitting, and preprocessing succeed
        if has_feature_names:
            self.feature_names_in_ = feature_names_in_val
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        self._label_encoder_ = label_encoder
        self.classes_ = classes_val
        self.n_classes_ = n_classes_val
        self._holdout_data_ = holdout_data_val
        self._holdout_opened_ = False
        self.validation_split_info_ = split_info
        self.preprocessor_ = preprocessor_val
        self.categorical_columns_ = preprocessor_val.categorical_columns_
        self.numeric_columns_ = preprocessor_val.numeric_columns_
        self.encoder_ = preprocessor_val.encoder_
        self.n_features_in_ = int(preprocessor_val.n_features_in_)
        self.n_encoded_features_ = int(X_train.shape[1])

        # Phase 4: Hyperparameter Search (Progressive Stratified Multi-Stage on Large N)
        phase_t0 = phase_t1
        ledger_p = Path(self.ledger_path) if self.ledger_path else None
        eff_enable_controller = self.enable_controller and not (
            self.max_evaluations is None and effective_budget <= 3.0 and len(X_train) <= 500
        )
        self.engine_ = AMDE4Engine(
            **_build_engine_kwargs(
                n_features=self.n_encoded_features_,
                is_classification=True,
                seed=effective_seed,
                ledger_path=ledger_p,
                use_multi_fidelity=self.use_multi_fidelity,
                enable_controller=eff_enable_controller,
                stacking_k=self.stacking_k,
                metric=self.metric,
                n_jobs=self.n_jobs,
                device=device_norm,
            )
        )

        if self.max_evaluations is not None:
            budget = self.max_evaluations
        elif effective_budget <= 3.0 and len(X_train) <= 500:
            budget = max(8, int(round(effective_budget * 5)))
        else:
            budget = max(100, int(effective_budget * 5))
        rem_for_search_and_final = max(0.2, hard_deadline - time.monotonic())
        if len(X_train) > 200000 and self.n_classes_ > 4:
            search_reserve_ratio = 0.50
        elif len(X_train) > 25000:
            search_reserve_ratio = 0.60
        elif self.use_stacking and 10.0 <= total_budget_s <= 20.0:
            search_reserve_ratio = 0.50 if self.n_classes_ >= 10 else 0.58
        elif self.use_stacking and total_budget_s < 10.0:
            search_reserve_ratio = 0.48
        elif self.use_stacking:
            search_reserve_ratio = 0.58
        else:
            search_reserve_ratio = 0.68
        effective_search_budget = min(search_timeout, max(0.25, rem_for_search_and_final * search_reserve_ratio))
        search_deadline = min(hard_deadline - (1.0 if total_budget_s >= 5.0 else 0.25), time.monotonic() + effective_search_budget)
        search_deadline = max(time.monotonic() + 0.15, search_deadline)

        if self.verbose > 0:
            print(f"[AMDEClassifier] Starting AutoML search (time_budget={effective_budget}s, search_budget={effective_search_budget:.1f}s, max_evals={budget}, metric={self.metric})...")

        do_two_stage = len(X_train) > 35000 and effective_search_budget >= 20.0
        stage1_budget = effective_search_budget * 0.65 if do_two_stage else effective_search_budget
        stage1_deadline = time.monotonic() + stage1_budget

        # Progressive Stratified Subsampling for candidate search on large datasets (> 25,000 samples)
        if len(X_train) > 25000:
            if len(X_train) > 20000:
                sub_ratio = 20000.0 / len(X_train)
                X_tr_search, _, y_tr_search, _ = _safe_train_test_split(X_train, y_train, test_size=1.0 - sub_ratio, random_state=effective_seed)
            else:
                X_tr_search, y_tr_search = X_train, y_train
            if len(X_val) > 7500:
                val_sub_ratio = 7500.0 / len(X_val)
                X_va_search, _, y_va_search, _ = _safe_train_test_split(X_val, y_val, test_size=1.0 - val_sub_ratio, random_state=effective_seed)
            else:
                X_va_search, y_va_search = X_val, y_val
        else:
            X_tr_search, y_tr_search = X_train, y_train
            X_va_search, y_va_search = X_val, y_val

        t0 = time.perf_counter()
        search_res = self.engine_.search(
            X_train=np.ascontiguousarray(X_tr_search),
            y_train=np.ascontiguousarray(y_tr_search),
            X_val=np.ascontiguousarray(X_va_search),
            y_val=np.ascontiguousarray(y_va_search),
            dataset_name="amde_fit_dataset",
            budget=budget,
            timeout_seconds=stage1_budget,
            deadline_timestamp=min(search_deadline, stage1_deadline),
        )

        # Stage 2 Promotion Refinement on larger sample for very large datasets (N > 35k)
        stage2_rem = search_deadline - time.monotonic()
        if do_two_stage and stage2_rem >= 6.0 and self.engine_.trial_history:
            ref_tr_n = min(len(X_train), 70000)
            ref_va_n = min(len(X_val), 18000)
            if ref_tr_n < len(X_train):
                X_tr_s2, _, y_tr_s2, _ = _safe_train_test_split(X_train, y_train, test_size=1.0 - (ref_tr_n / len(X_train)), random_state=effective_seed + 1)
            else:
                X_tr_s2, y_tr_s2 = X_train, y_train
            if ref_va_n < len(X_val):
                X_va_s2, _, y_va_s2, _ = _safe_train_test_split(X_val, y_val, test_size=1.0 - (ref_va_n / len(X_val)), random_state=effective_seed + 1)
            else:
                X_va_s2, y_va_s2 = X_val, y_val

            X_tr_s2 = np.ascontiguousarray(X_tr_s2)
            y_tr_s2 = np.ascontiguousarray(y_tr_s2)
            X_va_s2 = np.ascontiguousarray(X_va_s2)
            y_va_s2 = np.ascontiguousarray(y_va_s2)
            s2_split_hash = compute_data_split_hash(X_tr_s2, y_tr_s2, X_va_s2, y_va_s2)

            top_promo = select_top_diverse_candidates(
                self.engine_.pareto_archive.frontier,
                self.engine_.trial_history,
                incumbent=self.engine_.incumbent_candidate,
                k=3,
            )
            # Also add a higher-capacity LGBM/XGBoost probe tailored for large N
            prep_base = copy.deepcopy(top_promo[0].genome.get("preprocessing", {})) if top_promo else {
                "imputer": "median", "scaler": "none", "feature_selection": "none", "k_features": max(1, X_tr_s2.shape[1])
            }
            avail_s2 = set(getattr(getattr(self.engine_, "search_space", None), "available_families", ()))
            hi_cap_specs = [
                hc for hc in (
                    {"family": "xgboost", "n_estimators": 140, "max_depth": 11, "learning_rate": 0.12, "subsample": 0.85, "colsample_bytree": 0.85},
                    {"family": "lgbm", "n_estimators": 180, "max_depth": 10, "learning_rate": 0.08, "num_leaves": 63, "subsample": 0.85},
                )
                if not avail_s2 or hc["family"] in avail_s2
            ]
            # Evaluate high-capacity large-N candidates first while remaining time is ample, then top diverse Stage-1 models
            stage2_queue = [
                Candidate(genome={"preprocessing": {"imputer": "median", "scaler": "none", "feature_selection": "none", "k_features": max(1, X_tr_s2.shape[1])}, "model": hc_spec}, canonical_hash=compute_candidate_hash({"preprocessing": {"imputer": "median", "scaler": "none", "feature_selection": "none", "k_features": max(1, X_tr_s2.shape[1])}, "model": hc_spec}), generation=99, strategy_used="stage2_capacity_probe", parent_hashes=())
                for hc_spec in hi_cap_specs
            ] + top_promo[:2]
            top_promo = stage2_queue

            s2_best_score = -float("inf")
            s2_best_cand = None
            s2_scores: dict[str, float] = {}
            for idx_p, cand_p in enumerate(top_promo):
                rem_p = search_deadline - time.monotonic()
                if rem_p <= 1.5:
                    break
                req_s2 = EvaluationRequest(
                    request_id=f"stage2_promo_{idx_p}_{cand_p.canonical_hash[:8]}",
                    candidate=cand_p,
                    dataset_id="amde_fit_stage2",
                    split_hash=s2_split_hash,
                    seed=effective_seed,
                    fidelity=FidelityLevel.full_fidelity(),
                    resource_budget=ResourceBudget(max_evaluations=1, max_wallclock_seconds=max(1.0, rem_p * 0.85)),
                    primary_metric_name=self.metric,
                )
                exec_kwargs: dict[str, Any] = {}
                try:
                    ex_params = inspect.signature(self.engine_.eval_pipeline.execute).parameters
                    if "device" in ex_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_params.values()):
                        exec_kwargs["device"] = device_norm
                except (TypeError, ValueError):
                    pass
                res_s2 = self.engine_.eval_pipeline.execute(req_s2, X_tr_s2, y_tr_s2, X_va_s2, y_va_s2, **exec_kwargs)
                if res_s2.status == "completed" and np.isfinite(res_s2.primary_metric):
                    s2_scores[cand_p.canonical_hash] = res_s2.primary_metric
                    self.engine_.pareto_archive.update(cand_p, loss=-res_s2.primary_metric, latency=res_s2.inference_latency_ms, memory=res_s2.peak_memory_mb)
                    self.engine_.trial_history.append({
                        "trial_id": len(self.engine_.trial_history) + 1,
                        "elapsed_seconds": round(time.perf_counter() - t0, 3),
                        "candidate": cand_p,
                        "candidate_hash": cand_p.canonical_hash,
                        "model_family": cand_p.genome.get("model", {}).get("family", "unknown"),
                        "strategy": "stage2_refinement",
                        "val_score": res_s2.primary_metric,
                        "incumbent_score": max(float(s2_best_score), float(res_s2.primary_metric)),
                        "train_duration": res_s2.train_duration_seconds,
                        "inf_latency_ms": res_s2.inference_latency_ms,
                        "memory_mb": res_s2.peak_memory_mb,
                        "rung_id": res_s2.fidelity.rung_id,
                        "status": res_s2.status,
                    })
                    if res_s2.primary_metric > s2_best_score:
                        s2_best_score = res_s2.primary_metric
                        s2_best_cand = cand_p
            if s2_best_cand is not None:
                self.engine_.incumbent_candidate = s2_best_cand
                self.engine_.incumbent_score = s2_best_score

        self.search_duration_ = time.perf_counter() - t0

        self.pareto_frontier_ = self.engine_.pareto_archive.frontier
        self.search_history_ = self.engine_.trial_history
        self.incumbent_candidate_ = self.engine_.incumbent_candidate
        self.best_val_score_ = self.engine_.incumbent_score if np.isfinite(self.engine_.incumbent_score) else 0.0
        self.ledger_sha256_ = search_res.get("ledger_sha256")

        if self.incumbent_candidate_ is None:
            self.incumbent_candidate_ = _select_fallback_incumbent(
                engine=self.engine_,
                pareto_frontier=self.pareto_frontier_,
                X_sample=X_tr_search,
                budget=budget,
                n_classes=max(2, len(self.classes_)),
                timeout_seconds=stage1_budget,
            )

        # Build production pipeline: Dynamic Stacking Ensemble or Incumbent Pipeline
        pipe_builder = StandardEvaluationPipeline(metric=self.metric, device=device_norm)

        if self.refit_full:
            fit_X = X_dev
            fit_y = y_dev
        else:
            fit_X = X_train
            fit_y = y_train
        self.n_samples_fit_ = len(fit_X)
        dummy_cols = getattr(self, "_dummy_columns_", None)

        self.is_stacking_active_ = False
        self.stacking_models_count_ = 1
        stacking_fallback_reason: Optional[str] = None

        # Phase 5: Ensemble Stacking (OOF for N <= 30k, fast full-dev blend for large N)
        phase_t1 = time.monotonic()
        search_duration = phase_t1 - phase_t0
        phase_t0 = phase_t1
        finalization_margin = 2.0 if total_budget_s >= 10.0 else 0.35
        stacking_deadline = hard_deadline - finalization_margin
        remaining_for_stacking = stacking_deadline - time.monotonic()
        fit_build_errors: list[dict[str, Any]] = []
        encoded_classes = np.arange(self.n_classes_, dtype=np.int64)
        should_attempt_stacking = (
            self.use_stacking
            and self.stacking_k > 1
            and self.n_classes_ >= 2
            and remaining_for_stacking >= 2.2
            and not (len(fit_X) > 200000 and self.n_classes_ > 4 and remaining_for_stacking < 65.0)
        )
        if should_attempt_stacking:
            diverse_cands = select_top_diverse_candidates(
                self.pareto_frontier_,
                self.search_history_,
                incumbent=self.incumbent_candidate_,
                k=self.stacking_k,
            )

            if len(diverse_cands) >= 2 and len(fit_X) > 30000 and remaining_for_stacking >= 8.0:
                # Large-N fast diverse full-fit probability blend (avoids slow 5-fold CV over 460k+ rows)
                try:
                    n_models_target = min(len(diverse_cands), 3 if remaining_for_stacking > 25.0 else 2)
                    final_pipes: list[_FittedAMDEPipeline] = []
                    for idx_c, cand in enumerate(diverse_cands[:n_models_target]):
                        rem_c = stacking_deadline - time.monotonic()
                        if rem_c <= 2.0 and final_pipes:
                            break
                        if rem_c <= 0.5:
                            break
                        cand_fam = cand.genome.get("model", {}).get("family", "")
                        if len(fit_X) > 100000 and cand_fam == "catboost" and rem_c < 22.0:
                            continue
                        per_fit_timeout = max(1.5, rem_c / max(1, n_models_target - idx_c))
                        p_full = _build_and_fit_single_pipeline(
                            cand,
                            fit_X,
                            fit_y,
                            effective_seed,
                            pipe_builder,
                            dummy_cols,
                            timeout_seconds=per_fit_timeout,
                            errors_out=fit_build_errors,
                            expected_classes=encoded_classes,
                        )
                        if p_full is not None:
                            final_pipes.append(p_full)

                    if len(final_pipes) >= 2:
                        self.best_estimator_ = DynamicStackingEnsemble(
                            base_pipelines=final_pipes,
                            meta_learner=_UniformProbabilityMetaLearner(
                                encoded_classes,
                                n_features_in=len(final_pipes) * len(encoded_classes),
                            ),
                            classes=encoded_classes,
                            dummy_columns=dummy_cols,
                        )
                        self.is_stacking_active_ = True
                        self.stacking_models_count_ = len(final_pipes)
                    elif len(final_pipes) == 1:
                        self._prefitted_incumbent_pipe = final_pipes[0]
                        stacking_fallback_reason = "large_n_only_one_base_model_completed"
                except Exception as blend_exc:
                    stacking_fallback_reason = f"large_n_blend_exception: {blend_exc}"
                    logger.warning("Large-scale blend failed, falling back to incumbent: %s", blend_exc)

            elif len(diverse_cands) >= 2 and len(fit_X) <= 30000:
                try:
                    from sklearn.model_selection import StratifiedKFold
                    min_class_count = min(
                        (int(np.sum(fit_y == c)) for c in range(self.n_classes_) if np.any(fit_y == c)),
                        default=0,
                    )
                    max_cv_splits = 2 if remaining_for_stacking < 8.0 else (3 if remaining_for_stacking < 18.0 else 5)
                    if min_class_count >= 2:
                        n_splits = min(max_cv_splits, min_class_count)
                        cv: Any = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
                    else:
                        from sklearn.model_selection import KFold
                        n_splits = min(max_cv_splits, max(2, len(fit_X)))
                        cv = KFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
                    ordered_cands = list(diverse_cands)
                    if remaining_for_stacking < 18.0:
                        _fast_rank = {"linear": 0, "lgbm": 1, "xgboost": 2, "catboost": 3, "tree_ensemble": 4, "mlp": 5, "kernel_svc": 6}
                        ordered_cands = sorted(ordered_cands, key=lambda c: _fast_rank.get(c.genome.get("model", {}).get("family", ""), 5))

                    oof_reserve = min(2.2, max(0.75, remaining_for_stacking * 0.25))
                    oof_deadline = stacking_deadline - oof_reserve
                    oof_blocks: list[np.ndarray] = []
                    oof_scores: list[float] = []
                    oof_unique_counts: list[int] = []
                    valid_cands: list[Candidate] = []

                    for cand in ordered_cands:
                        rem_before_cand = oof_deadline - time.monotonic()
                        if rem_before_cand < 0.45 or (len(valid_cands) >= 2 and rem_before_cand < 0.9):
                            break
                        cand_fam_s = cand.genome.get("model", {}).get("family", "")
                        if len(valid_cands) >= 2 and cand_fam_s in ("mlp", "kernel_svc") and rem_before_cand < 2.5:
                            break
                        if cand_fam_s == "catboost" and len(ordered_cands) > len(valid_cands) + 1 and rem_before_cand < 1.0:
                            continue
                        cand_oof = np.zeros((len(fit_X), self.n_classes_), dtype=np.float32)
                        cand_success = True
                        for train_idx_f, val_idx_f in cv.split(fit_X, fit_y):
                            rem_fold = oof_deadline - time.monotonic() - 0.15
                            if rem_fold < 0.30:
                                cand_success = False
                                break
                            X_f_tr, y_f_tr = fit_X[train_idx_f], fit_y[train_idx_f]
                            X_f_va = fit_X[val_idx_f]
                            p_fold = _build_and_fit_single_pipeline(
                                cand,
                                X_f_tr,
                                y_f_tr,
                                effective_seed,
                                pipe_builder,
                                dummy_cols,
                                timeout_seconds=max(0.35, rem_fold * 0.7),
                                n_jobs_override=1 if len(X_f_tr) < 3000 else None,
                                errors_out=fit_build_errors,
                                expected_classes=encoded_classes,
                            )
                            if p_fold is None:
                                cand_success = False
                                break
                            p_va = p_fold.predict_proba(X_f_va)
                            p_fold_classes = getattr(p_fold, "classes_", None)
                            p_va = _align_proba_columns(p_va, p_fold_classes, encoded_classes)
                            cand_oof[val_idx_f] = p_va

                        if cand_success:
                            oof_preds = np.argmax(cand_oof, axis=1)
                            oof_sc = _score_cls_predictions(fit_y, oof_preds, self.metric)
                            oof_blocks.append(cand_oof)
                            oof_scores.append(oof_sc)
                            oof_unique_counts.append(len(np.unique(oof_preds)))
                            valid_cands.append(cand)

                    if valid_cands:
                        best_base_idx = int(np.argmax(oof_scores))
                        best_base_oof_score = float(oof_scores[best_base_idx])
                        best_base_unique = int(oof_unique_counts[best_base_idx])
                        n_fit_unique = len(np.unique(fit_y))

                        # Filter out collapsed or catastrophically weak candidates
                        filtered_indices = [
                            idx for idx in range(len(valid_cands))
                            if oof_scores[idx] >= best_base_oof_score - 0.25
                            and not (n_fit_unique > 1 and best_base_unique > 1 and oof_unique_counts[idx] <= 1)
                        ]
                        if not filtered_indices:
                            filtered_indices = [best_base_idx]

                        if len(filtered_indices) >= 2 and stacking_deadline - time.monotonic() > 0.35:
                            final_pipes = []
                            refitted_oof_blocks: list[np.ndarray] = []
                            refitted_scores: list[float] = []
                            refitted_cands: list[Candidate] = []
                            for cand_idx in filtered_indices:
                                cand = valid_cands[cand_idx]
                                rem_refit = stacking_deadline - time.monotonic() - 0.2
                                if rem_refit < 0.4:
                                    break
                                p_full = _build_and_fit_single_pipeline(
                                    cand,
                                    fit_X,
                                    fit_y,
                                    effective_seed,
                                    pipe_builder,
                                    dummy_cols,
                                    timeout_seconds=max(0.4, rem_refit * 0.8),
                                    n_jobs_override=1 if len(fit_X) < 3000 else None,
                                    errors_out=fit_build_errors,
                                    expected_classes=encoded_classes,
                                )
                                if p_full is not None:
                                    final_pipes.append(p_full)
                                    refitted_oof_blocks.append(oof_blocks[cand_idx])
                                    refitted_scores.append(oof_scores[cand_idx])
                                    refitted_cands.append(cand)

                            if final_pipes:
                                best_refit_pos = int(np.argmax(refitted_scores))
                                best_refit_score = float(refitted_scores[best_refit_pos])
                                self._prefitted_incumbent_pipe = final_pipes[best_refit_pos]

                            if len(final_pipes) >= 2:
                                meta_X_sub = np.hstack(refitted_oof_blocks).astype(np.float64)
                                meta_learner: Any = build_logistic_regression(
                                    c_val=1.0,
                                    max_iter=500,
                                    random_state=effective_seed,
                                    solver="lbfgs",
                                )
                                meta_learner.fit(meta_X_sub, fit_y)

                                # Validate meta_learner OOF score & non-collapse
                                raw_meta_p = meta_learner.predict_proba(meta_X_sub)
                                meta_probs = _align_proba_columns(
                                    raw_meta_p, getattr(meta_learner, "classes_", None), encoded_classes
                                )
                                meta_preds = np.argmax(meta_probs, axis=1)
                                meta_score = _score_cls_predictions(fit_y, meta_preds, self.metric)
                                meta_collapsed = (n_fit_unique > 1 and best_base_unique > 1 and len(np.unique(meta_preds)) <= 1)

                                chosen_meta: Any = None
                                candidates_meta: list[tuple[float, Any, str]] = []
                                if not meta_collapsed and meta_score >= best_refit_score - 0.005:
                                    candidates_meta.append((meta_score, meta_learner, "logistic_meta"))

                                # OOF-score-weighted probability blend across validated base models
                                min_r_sc = min(refitted_scores)
                                raw_w = np.array([max(0.05, (s - min_r_sc) + 0.05) ** 2 for s in refitted_scores], dtype=np.float32)
                                w_meta = _UniformProbabilityMetaLearner(
                                    encoded_classes,
                                    weights=raw_w,
                                    n_features_in=meta_X_sub.shape[1],
                                )
                                w_probs = w_meta.predict_proba(meta_X_sub)
                                w_preds = np.argmax(w_probs, axis=1)
                                w_score = _score_cls_predictions(fit_y, w_preds, self.metric)
                                if len(np.unique(w_preds)) > 1 and w_score >= best_refit_score - 0.005:
                                    candidates_meta.append((w_score, w_meta, "oof_weighted_blend"))

                                # Uniform probability blend across validated base models
                                uni_meta = _UniformProbabilityMetaLearner(
                                    encoded_classes,
                                    n_features_in=meta_X_sub.shape[1],
                                )
                                uni_probs = uni_meta.predict_proba(meta_X_sub)
                                uni_preds = np.argmax(uni_probs, axis=1)
                                uni_score = _score_cls_predictions(fit_y, uni_preds, self.metric)
                                if len(np.unique(uni_preds)) > 1 and uni_score >= best_refit_score - 0.005:
                                    candidates_meta.append((uni_score, uni_meta, "uniform_blend"))

                                if candidates_meta:
                                    candidates_meta.sort(key=lambda item: item[0], reverse=True)
                                    best_meta_sc, chosen_meta, meta_kind = candidates_meta[0]
                                    if meta_kind != "logistic_meta":
                                        stacking_fallback_reason = (
                                            f"meta_learner_replaced_with_{meta_kind} "
                                            f"(meta={meta_score:.4f}, {meta_kind}={best_meta_sc:.4f}, best_base={best_refit_score:.4f})"
                                        )
                                else:
                                    stacking_fallback_reason = (
                                        f"meta_learner_rejected_fallback_to_best_base "
                                        f"(meta={meta_score:.4f}, w={w_score:.4f}, uni={uni_score:.4f}, best_base={best_refit_score:.4f})"
                                    )

                                if chosen_meta is not None:
                                    self.best_estimator_ = DynamicStackingEnsemble(
                                        base_pipelines=final_pipes,
                                        meta_learner=chosen_meta,
                                        classes=encoded_classes,
                                        dummy_columns=dummy_cols,
                                    )
                                    self.is_stacking_active_ = True
                                    self.stacking_models_count_ = len(final_pipes)
                                    if self.verbose > 0:
                                        fams = [p.genome.get("model", {}).get("family") for p in final_pipes]
                                        print(f"[AMDEClassifier] Dynamic Stacking Ensemble active with {len(final_pipes)} models: {fams}")
                except Exception as stack_exc:
                    stacking_fallback_reason = f"stacking_exception: {stack_exc}"
                    logger.warning("Stacking fitting failed (%s), falling back to incumbent.", stack_exc)
        phase_t1 = time.monotonic()
        stacking_duration = phase_t1 - phase_t0

        # Phase 6: Model Fitting (Incumbent fallback if stacking was not active)
        phase_t0 = phase_t1
        if not self.is_stacking_active_:
            incumbent_pipe = getattr(self, "_prefitted_incumbent_pipe", None)
            if hasattr(self, "_prefitted_incumbent_pipe"):
                delattr(self, "_prefitted_incumbent_pipe")
            rem_fit = max(0.35, hard_deadline - time.monotonic() - 0.20)
            if incumbent_pipe is None or rem_fit >= 1.2:
                fresh_pipe = _build_and_fit_single_pipeline(
                    self.incumbent_candidate_,
                    fit_X,
                    fit_y,
                    effective_seed,
                    pipe_builder,
                    dummy_cols,
                    timeout_seconds=rem_fit,
                    errors_out=fit_build_errors,
                    expected_classes=encoded_classes,
                )
                if fresh_pipe is not None:
                    incumbent_pipe = fresh_pipe
            if incumbent_pipe is None:
                if device_norm == "gpu":
                    try:
                        self.engine_.close()
                    except Exception:
                        pass
                    last_err = fit_build_errors[-1]["error_message"] if fit_build_errors else "unknown GPU pipeline failure"
                    raise GPUUnavailableError(
                        f"GPU execution requested (device='gpu'), but GPU model fitting failed without CPU fallback: {last_err}"
                    )
                backup_cands = select_top_diverse_candidates(
                    self.pareto_frontier_,
                    self.search_history_,
                    incumbent=None,
                    k=4,
                )
                for b_cand in backup_cands:
                    if b_cand.canonical_hash == getattr(self.incumbent_candidate_, "canonical_hash", None):
                        continue
                    rem_fb = hard_deadline - time.monotonic() - 0.15
                    if rem_fb < 0.35:
                        break
                    b_pipe = _build_and_fit_single_pipeline(
                        b_cand,
                        fit_X,
                        fit_y,
                        effective_seed,
                        pipe_builder,
                        dummy_cols,
                        timeout_seconds=rem_fb,
                        errors_out=fit_build_errors,
                        expected_classes=encoded_classes,
                    )
                    if b_pipe is not None:
                        incumbent_pipe = b_pipe
                        break
            if incumbent_pipe is None:
                from sklearn.impute import SimpleImputer
                imp_fb = SimpleImputer(strategy="mean")
                X_imp = imp_fb.fit_transform(fit_X)
                if len(np.unique(fit_y)) < 2:
                    fb_est: Any = _ConstantClassEstimator(int(fit_y[0]))
                else:
                    try:
                        lr_fb = build_logistic_regression(
                            c_val=1.0, max_iter=200, random_state=effective_seed
                        )
                        lr_fb.fit(X_imp, fit_y)
                        fb_est = lr_fb
                    except Exception as fb_exc:
                        vals, cnts = np.unique(fit_y, return_counts=True)
                        maj_cls = int(vals[int(np.argmax(cnts))])
                        fb_est = _ConstantClassEstimator(maj_cls)
                        fit_build_errors.append({
                            "family": "linear_fallback",
                            "stage": "phase6_fallback",
                            "exception_type": type(fb_exc).__name__,
                            "error_message": str(fb_exc),
                        })
                incumbent_pipe = _FittedAMDEPipeline(
                    genome={"model": {"family": "linear"}, "preprocessing": {}},
                    estimator=fb_est,
                    imputer=imp_fb,
                    dummy_columns=dummy_cols,
                    classes=encoded_classes,
                )
            self.best_estimator_ = incumbent_pipe
            if self.verbose > 0:
                print(f"[AMDEClassifier] Discovered best model: {self.incumbent_candidate_.genome.get('model', {}).get('family')} (Val Score: {self.best_val_score_:.4f})")
        elif hasattr(self, "_prefitted_incumbent_pipe"):
            delattr(self, "_prefitted_incumbent_pipe")
        phase_t1 = time.monotonic()
        model_fitting_duration = phase_t1 - phase_t0

        # Phase 7: Finalization (sample fit_end_t AFTER engine_.close() so total matches sum of all phases)
        phase_t0 = phase_t1
        self.is_fitted_ = True
        self.finalization_completed_ = True
        self.convergence_diagnostics_, self.best_model_converged_ = _finalize_convergence_diagnostics(
            self.search_history_, self.best_estimator_
        )
        self.failure_summary_ = self.engine_.get_failure_summary()
        if fit_build_errors:
            self.failure_summary_["pipeline_build_failures"] = fit_build_errors
        if stacking_fallback_reason:
            self.failure_summary_["stacking_fallback_reason"] = stacking_fallback_reason
        _populate_polyglot_telemetry(
            self,
            split_tel_before=split_tel_before,
            preprocessor=self.preprocessor_,
            engine=self.engine_,
            search_res=search_res,
            device_norm=device_norm,
            n_jobs=self.n_jobs,
        )
        self.engine_.close()
        fit_end_t = time.monotonic()
        finalization_duration = fit_end_t - phase_t0
        self.total_fit_duration_ = fit_end_t - fit_start_t
        self.budget_respected_ = bool(
            self.total_fit_duration_ <= max(total_budget_s * 1.15, total_budget_s + 2.0)
            and (self.external_deadline_s is None or fit_end_t <= self.external_deadline_s + 0.5)
        )

        timed_out_count = sum(1 for f in self.engine_.failure_history if f.get("status") == "timeout")
        failed_count = len(self.engine_.failure_history) + len(fit_build_errors)
        self.budget_ledger_ = {
            "total_budget_s": round(total_budget_s, 4),
            "effective_search_budget_s": round(effective_search_budget, 4),
            "start_timestamp_iso": start_timestamp_iso,
            "end_timestamp_iso": utc_now_iso(),
            "total_wallclock_duration_s": round(self.total_fit_duration_, 4),
            "phases": {
                "initialization": round(init_duration, 4),
                "data_preparation": round(data_prep_duration, 4),
                "preprocessing": round(preprocessing_duration, 4),
                "hyperparameter_search": round(search_duration, 4),
                "ensemble_stacking": round(stacking_duration, 4),
                "model_fitting": round(model_fitting_duration, 4),
                "finalization": round(finalization_duration, 4),
            },
            "evaluations_completed": search_res.get("evaluations_completed", 0),
            "evaluations_timed_out": timed_out_count,
            "evaluations_failed": failed_count,
            "budget_exceeded": bool(self.total_fit_duration_ > max(total_budget_s * 1.10, total_budget_s + 1.5)),
        }
        return self

    def get_failure_summary(self) -> dict[str, Any]:
        """Returns structured failure summary from the underlying AutoML discovery engine."""
        return getattr(self, "failure_summary_", {})

    def __getstate__(self) -> dict[str, Any]:
        """Drops unpicklable live engine/ledger locks while keeping full inference & audit state."""
        state = self.__dict__.copy()
        state["engine_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def evaluate_holdout(self, token: Optional[str] = None) -> float:
        """Controlled, auditable single-use evaluation of the sealed holdout test set."""
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        if self._holdout_data_ is None:
            raise ValueError("No holdout test split was configured for this estimator.")
        if getattr(self, "_holdout_opened_", False):
            raise RuntimeError(
                "Sealed holdout set has already been evaluated. Repeated evaluations are forbidden to prevent adaptive feedback leakage."
            )
        self._holdout_opened_ = True
        self._holdout_eval_count_ = getattr(self, "_holdout_eval_count_", 0) + 1
        X_h, y_h = self._holdout_data_
        score = float(self.score_metric(X_h, y_h))
        self.holdout_score_ = score
        return score

    def _check_array_safe(self, X_arr: np.ndarray) -> np.ndarray:
        try:
            return check_array(X_arr, accept_sparse=False, ensure_all_finite=False)
        except TypeError:
            return check_array(X_arr, accept_sparse=False, force_all_finite=False)

    def predict(self, X: Any) -> np.ndarray:
        """Predicts class labels strictly consistent with predict_proba()."""
        proba = self.predict_proba(X)
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predicts class probabilities for samples in X."""
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        X_val = _validate_predict_X(self, X)
        X_arr, _ = self._prepare_data(X_val, is_train=False)
        X_arr = self._check_array_safe(X_arr)
        proba = np.asarray(self.best_estimator_.predict_proba(X_arr), dtype=np.float32)
        if getattr(self, "n_classes_", 0) == 1:
            return np.ones((len(X_arr), 1), dtype=np.float32)
        encoded_classes = np.arange(self.n_classes_, dtype=np.int64)
        src_classes = getattr(self.best_estimator_, "classes_", None)
        return _align_proba_columns(proba, src_classes, encoded_classes)

    def score(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> float:
        """Returns the mean accuracy on the given test data and labels.

        Adheres strictly to the Scikit-Learn ClassifierMixin API contract.
        To evaluate according to the configured AMDE optimization metric
        (e.g., balanced_accuracy, macro_f1), use score_metric().

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels for X.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        score : float
            Mean accuracy of self.predict(X) wrt. y.
        """
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        from sklearn.metrics import accuracy_score
        y_pred = self.predict(X)
        return float(accuracy_score(y, y_pred, sample_weight=sample_weight))

    def score_metric(
        self,
        X: Any,
        y: Any,
        metric: Optional[str] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> float:
        """Evaluates model performance according to a specified or configured evaluation metric.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels for X.
        metric : str, optional
            Evaluation metric name. If None, defaults to self.metric.
            Supported metrics: 'accuracy', 'balanced_accuracy', 'macro_f1', 'f1_macro', 'f1'.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        score : float
            Computed evaluation metric score.

        Raises
        ------
        ValueError
            If the requested metric is not recognized.
        """
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        target_metric = metric if metric is not None else self.metric
        y_pred = self.predict(X)

        if target_metric == "balanced_accuracy":
            from sklearn.metrics import balanced_accuracy_score
            return float(balanced_accuracy_score(y, y_pred, sample_weight=sample_weight))
        elif target_metric == "accuracy":
            from sklearn.metrics import accuracy_score
            return float(accuracy_score(y, y_pred, sample_weight=sample_weight))
        elif target_metric in ("macro_f1", "f1_macro", "f1"):
            from sklearn.metrics import f1_score
            return float(f1_score(y, y_pred, average="macro", sample_weight=sample_weight))
        else:
            supported = ["accuracy", "balanced_accuracy", "macro_f1", "f1_macro", "f1"]
            raise ValueError(
                f"Unsupported metric: '{target_metric}'. Supported metrics are: {supported}."
            )


class DynamicStackingRegressor:
    """Dynamic Stacking Ensemble (Super Learner) combining diverse Pareto regression pipelines."""

    def __init__(
        self,
        base_pipelines: list[_FittedAMDEPipeline],
        meta_learner: Any,
        dummy_columns: Optional[list[str]] = None,
        safe_abs_limit: Optional[float] = None,
        fallback_value: Optional[float] = None,
    ):
        self.base_pipelines = base_pipelines
        self.meta_learner = meta_learner
        self.dummy_columns = dummy_columns
        self.safe_abs_limit = safe_abs_limit
        self.fallback_value = fallback_value

    def _get_base_meta_features(self, X: np.ndarray) -> np.ndarray:
        cols = [np.asarray(pipe.predict(X), dtype=np.float64).reshape(-1, 1) for pipe in self.base_pipelines]
        return np.hstack(cols).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_feats = self._get_base_meta_features(X)
        limit = self.safe_abs_limit
        try:
            preds = np.asarray(self.meta_learner.predict(meta_feats), dtype=np.float64).ravel()
            if np.all(np.isfinite(preds)) and (limit is None or float(np.max(np.abs(preds))) <= limit):
                return preds
        except Exception as exc:
            logger.warning("Regression meta-learner predict failed, falling back to safe base mean: %s", exc)
        # Filter base columns that are finite and within safe bounds
        valid_cols = []
        for j in range(meta_feats.shape[1]):
            col = meta_feats[:, j]
            if np.all(np.isfinite(col)) and (limit is None or float(np.max(np.abs(col))) <= limit):
                valid_cols.append(col)
        if valid_cols:
            return np.mean(np.column_stack(valid_cols), axis=1).astype(np.float64)
        fb = float(self.fallback_value) if self.fallback_value is not None else 0.0
        return np.full(len(X), fb, dtype=np.float64)


class AMDERegressor(RegressorMixin, BaseEstimator):
    """Production-style Scikit-Learn compatible AutoML Regressor powered by AMDE.

    Supports dense numpy arrays and pandas DataFrames (including missing values,
    datetimes, booleans, and categorical columns), duplicate-aware group splitting,
    training-only preprocessing, multi-objective Pareto tracking, Dynamic Stacking
    Ensemble (`RidgeCV` over out-of-fold predictions), and SHA-256 `EventLedger`
    provenance.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        time_budget_s: Optional[int] = None,
        time_budget: Optional[int] = None,
        max_evaluations: Optional[int] = None,
        random_state: Optional[int] = None,
        seed: Optional[int] = None,
        val_size: float = 0.20,
        holdout_size: float = 0.0,
        use_multi_fidelity: bool = False,
        enable_controller: bool = True,
        refit_full: bool = True,
        use_stacking: bool = True,
        stacking_k: int = 5,
        ledger_path: Optional[Union[str, Path]] = None,
        verbose: int = 0,
        metric: str = "r2",
        external_deadline_s: Optional[float] = None,
        n_jobs: int = 1,
        device: str = "cpu",
    ):
        self.time_budget_s = time_budget_s
        self.time_budget = time_budget if time_budget is not None else time_budget_s
        self.max_evaluations = max_evaluations
        self.random_state = random_state
        self.seed = seed if seed is not None else random_state
        self.val_size = val_size
        self.holdout_size = holdout_size
        self.use_multi_fidelity = use_multi_fidelity
        self.enable_controller = enable_controller
        self.refit_full = refit_full
        self.use_stacking = use_stacking
        self.stacking_k = stacking_k
        self.ledger_path = ledger_path
        self.verbose = verbose
        self.metric = metric
        self.external_deadline_s = external_deadline_s
        self.n_jobs = n_jobs
        self.device = device

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        tags.input_tags.sparse = False
        tags.requires_fit = True
        tags.target_tags.required = True
        return tags

    def _more_tags(self) -> dict[str, Any]:
        return {
            "allow_nan": True,
            "requires_y": True,
            "_xfail_checks": {},
        }

    def _effective_time_budget(self) -> float:
        return float(
            _resolve_alias_pair(
                "time_budget", self.time_budget, "time_budget_s", self.time_budget_s, 60.0
            )
        )

    def _effective_seed(self) -> int:
        return int(
            _resolve_alias_pair(
                "seed", self.seed, "random_state", self.random_state, 42
            )
        )

    def set_params(self, **params: Any) -> "AMDERegressor":
        """Sets parameters while keeping legacy/canonical alias pairs synchronized."""
        return super().set_params(**_synchronize_alias_params(dict(params)))

    @property
    def ledger_hash_(self) -> Optional[str]:
        return getattr(self, "ledger_sha256_", None)

    @ledger_hash_.setter
    def ledger_hash_(self, val: Optional[str]) -> None:
        self.ledger_sha256_ = val

    def _prepare_data(self, X: Any, y: Any = None, is_train: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if is_train:
            self.preprocessor_ = TabularPreprocessor()
            X_arr = self.preprocessor_.fit_transform(X, y=y)
            if self.preprocessor_.feature_names_in_ is not None:
                self.feature_names_in_ = self.preprocessor_.feature_names_in_
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            self.categorical_columns_ = self.preprocessor_.categorical_columns_
            self.numeric_columns_ = self.preprocessor_.numeric_columns_
            self.encoder_ = self.preprocessor_.encoder_
        else:
            if hasattr(self, "preprocessor_") and self.preprocessor_ is not None:
                X_arr = self.preprocessor_.transform(X)
            elif isinstance(X, pd.DataFrame):
                X_arr = X.to_numpy(dtype=np.float32)
            else:
                X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float64) if y is not None else None
        return np.ascontiguousarray(X_arr, dtype=np.float32), y_arr

    def fit(self, X: Any, y: Any = None) -> "AMDERegressor":
        """Fits the AMDE AutoML regression engine on X, y and builds the ensemble."""
        return _fit_with_state_guard(self, self._fit_impl, X, y)

    def _fit_impl(self, X: Any, y: Any = None) -> "AMDERegressor":
        fit_start_t = time.monotonic()
        start_timestamp_iso = utc_now_iso()

        if self.external_deadline_s is not None and fit_start_t >= self.external_deadline_s:
            if not getattr(self, "is_fitted_", False):
                self.budget_ledger_ = {
                    "total_budget_s": 0.0,
                    "effective_search_budget_s": 0.0,
                    "start_timestamp_iso": start_timestamp_iso,
                    "end_timestamp_iso": utc_now_iso(),
                    "total_wallclock_duration_s": 0.0,
                    "phases": {
                        "initialization": 0.0,
                        "data_preparation": 0.0,
                        "preprocessing": 0.0,
                        "hyperparameter_search": 0.0,
                        "ensemble_stacking": 0.0,
                        "model_fitting": 0.0,
                        "finalization": 0.0,
                    },
                    "evaluations_completed": 0,
                    "evaluations_timed_out": 0,
                    "evaluations_failed": 0,
                    "budget_exceeded": True,
                    "abort_reason": "external_deadline_already_expired",
                }
                self.budget_respected_ = False
                self.is_fitted_ = False
            raise TimeoutError(
                f"Allocated external deadline has already expired before AMDERegressor fit initialization "
                f"(deadline: {self.external_deadline_s:.4f}, current: {fit_start_t:.4f})."
            )

        phase_t0 = fit_start_t
        X, y_arr = _validate_fit_inputs(self, X, y, is_classification=False)

        has_feature_names = hasattr(X, "columns")
        feature_names_in_val = np.array(X.columns, dtype=object) if has_feature_names else None

        effective_budget = self._effective_time_budget()
        effective_seed = self._effective_seed()
        device_norm = _validate_device(self.device)
        if effective_budget <= 0:
            raise ValueError(f"time_budget must be positive, got {effective_budget}.")
        if self.metric not in ("r2", "neg_rmse", "neg_mae"):
            raise ValueError(f"Unsupported AMDERegressor metric {self.metric!r}; expected 'r2', 'neg_rmse', or 'neg_mae'.")
        if device_norm == "gpu":
            require_cuda_gpu_backends()
        split_tel_before = get_split_native_telemetry()

        if self.external_deadline_s is not None:
            hard_deadline = self.external_deadline_s
            total_budget_s = max(0.1, hard_deadline - fit_start_t)
        else:
            total_budget_s = effective_budget
            hard_deadline = fit_start_t + total_budget_s
        search_timeout = max(0.5, total_budget_s * 0.68)
        phase_t1 = time.monotonic()
        init_duration = phase_t1 - phase_t0

        # Compute robust target bounds (staged locally until Phases 1-3 succeed)
        y_min = float(np.min(y_arr))
        y_max = float(np.max(y_arr))
        y_median = float(np.median(y_arr))
        y_mean = float(np.mean(y_arr))
        q25, q75 = np.percentile(y_arr, [25.0, 75.0])
        y_iqr = float(q75 - q25)
        y_std = float(np.std(y_arr))
        y_span = max(abs(y_max - y_min), y_std, y_iqr, 1.0)
        safe_abs_limit = max(1e12, 1e6 * max(abs(y_min), abs(y_max), y_span))

        # Constant-target fast path (np.ptp(y) == 0)
        if float(np.ptp(y_arr)) == 0.0:
            phase_t0 = phase_t1
            if 0.0 < self.holdout_size < 0.5 and len(y_arr) >= 2:
                X_dev_raw, X_test_raw, y_dev, y_test = _duplicate_aware_holdout_split(
                    X, y_arr, test_size=self.holdout_size, random_state=effective_seed
                )
                holdout_data_val: Optional[tuple[Any, Any]] = (X_test_raw, y_test)
            else:
                X_dev_raw, y_dev = X, y_arr
                holdout_data_val = None
            data_prep_duration = time.monotonic() - phase_t0

            phase_t0 = time.monotonic()
            preprocessor_val = TabularPreprocessor(add_missing_indicators=True)
            X_dev = preprocessor_val.fit_transform(X_dev_raw, y=y_dev)
            preprocessing_duration = time.monotonic() - phase_t0

            if has_feature_names:
                self.feature_names_in_ = feature_names_in_val
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            self._reg_fallback_value_ = y_median
            self._reg_safe_abs_limit_ = safe_abs_limit
            self._holdout_data_ = holdout_data_val
            self._holdout_opened_ = False
            self.preprocessor_ = preprocessor_val
            self.categorical_columns_ = preprocessor_val.categorical_columns_
            self.numeric_columns_ = preprocessor_val.numeric_columns_
            self.encoder_ = preprocessor_val.encoder_
            self.n_features_in_ = int(preprocessor_val.n_features_in_)
            self.n_encoded_features_ = int(X_dev.shape[1])

            self.n_samples_fit_ = len(X_dev)
            self.pareto_frontier_ = []
            self.search_history_ = []
            self.incumbent_candidate_ = None
            self.best_val_score_ = 1.0 if self.metric == "r2" else 0.0
            self.ledger_sha256_ = None
            self.is_stacking_active_ = False
            self.stacking_models_count_ = 1
            self.best_estimator_ = _FittedAMDEPipeline(
                genome={"model": {"family": "constant"}, "preprocessing": {}},
                estimator=_ConstantRegressorEstimator(float(y_arr[0])),
                convergence_info={"family": "constant", "converged": True, "warnings": [], "n_iter": 0, "max_iter": 0},
            )
            self.is_fitted_ = True
            self.finalization_completed_ = True
            self.convergence_diagnostics_, self.best_model_converged_ = _finalize_convergence_diagnostics(
                self.search_history_, self.best_estimator_
            )
            self.failure_summary_ = {
                "total_candidates_generated": 0,
                "candidates_completed": 0,
                "candidates_failed": 0,
                "failure_counts_by_family": {},
                "failure_reasons": {},
                "constant_target_shortcut": True,
            }
            _populate_polyglot_telemetry(
                self,
                split_tel_before=split_tel_before,
                preprocessor=self.preprocessor_,
                engine=None,
                search_res=None,
                device_norm=device_norm,
                n_jobs=self.n_jobs,
            )
            fit_end_t = time.monotonic()
            self.total_fit_duration_ = fit_end_t - fit_start_t
            self.budget_respected_ = True
            self.budget_ledger_ = {
                "total_budget_s": round(total_budget_s, 4),
                "effective_search_budget_s": 0.0,
                "start_timestamp_iso": start_timestamp_iso,
                "end_timestamp_iso": utc_now_iso(),
                "total_wallclock_duration_s": round(self.total_fit_duration_, 4),
                "phases": {
                    "initialization": round(init_duration, 4),
                    "data_preparation": round(data_prep_duration, 4),
                    "preprocessing": round(preprocessing_duration, 4),
                    "hyperparameter_search": 0.0,
                    "ensemble_stacking": 0.0,
                    "model_fitting": 0.0,
                    "finalization": 0.0,
                },
                "evaluations_completed": 0,
                "evaluations_timed_out": 0,
                "evaluations_failed": 0,
                "budget_exceeded": False,
                "constant_target_shortcut": True,
            }
            return self

        # Phase 2: Data Prep (Duplicate-aware non-stratified split)
        phase_t0 = phase_t1
        if 0.0 < self.holdout_size < 0.5:
            X_dev_raw, X_test_raw, y_dev, y_test = _duplicate_aware_holdout_split(
                X, y_arr, test_size=self.holdout_size, random_state=effective_seed
            )
            holdout_data_val = (X_test_raw, y_test)
        else:
            X_dev_raw, y_dev = X, y_arr
            holdout_data_val = None

        val_ratio = min(0.40, max(0.10, self.val_size))
        train_idx, val_idx, split_info = duplicate_aware_train_val_split(
            X_dev_raw, y_dev, val_size=val_ratio, random_state=effective_seed, stratify=False
        )

        if isinstance(X_dev_raw, pd.DataFrame):
            X_train_raw = X_dev_raw.iloc[train_idx].reset_index(drop=True)
            X_val_raw = X_dev_raw.iloc[val_idx].reset_index(drop=True)
        else:
            X_train_raw = np.asarray(X_dev_raw)[train_idx]
            X_val_raw = np.asarray(X_dev_raw)[val_idx]
        y_train = y_dev[train_idx]
        y_val = y_dev[val_idx]
        phase_t1 = time.monotonic()
        data_prep_duration = phase_t1 - phase_t0

        # Phase 3: Preprocessing
        phase_t0 = phase_t1
        preprocessor_val = TabularPreprocessor(add_missing_indicators=True)
        X_train = preprocessor_val.fit_transform(X_train_raw, y=y_train)
        X_val = preprocessor_val.transform(X_val_raw)
        X_dev = np.empty((len(y_dev), X_train.shape[1]), dtype=np.float32)
        X_dev[train_idx] = X_train
        X_dev[val_idx] = X_val
        phase_t1 = time.monotonic()
        preprocessing_duration = phase_t1 - phase_t0

        # Commit Phases 1-3 state only after validation, splitting, and preprocessing succeed
        if has_feature_names:
            self.feature_names_in_ = feature_names_in_val
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        self._reg_fallback_value_ = y_median
        self._reg_safe_abs_limit_ = safe_abs_limit
        self._holdout_data_ = holdout_data_val
        self._holdout_opened_ = False
        self.validation_split_info_ = split_info
        self.preprocessor_ = preprocessor_val
        self.categorical_columns_ = preprocessor_val.categorical_columns_
        self.numeric_columns_ = preprocessor_val.numeric_columns_
        self.encoder_ = preprocessor_val.encoder_
        self.n_features_in_ = int(preprocessor_val.n_features_in_)
        self.n_encoded_features_ = int(X_train.shape[1])

        # Phase 4: Search
        phase_t0 = phase_t1
        ledger_p = Path(self.ledger_path) if self.ledger_path else None
        eff_enable_controller = self.enable_controller and not (
            self.max_evaluations is None and effective_budget <= 3.0 and len(X_train) <= 500
        )
        self.engine_ = AMDE4Engine(
            **_build_engine_kwargs(
                n_features=self.n_encoded_features_,
                is_classification=False,
                seed=effective_seed,
                ledger_path=ledger_p,
                use_multi_fidelity=self.use_multi_fidelity,
                enable_controller=eff_enable_controller,
                stacking_k=self.stacking_k,
                metric=self.metric,
                n_jobs=self.n_jobs,
                device=device_norm,
            )
        )
        if self.max_evaluations is not None:
            budget = self.max_evaluations
        elif effective_budget <= 3.0 and len(X_train) <= 500:
            budget = max(8, int(round(effective_budget * 5)))
        else:
            budget = max(80, int(effective_budget * 5))
        rem_for_search_and_final = max(0.2, hard_deadline - time.monotonic())
        if self.use_stacking and 10.0 <= total_budget_s <= 20.0:
            reg_search_ratio = 0.60
        elif self.use_stacking:
            reg_search_ratio = 0.52
        else:
            reg_search_ratio = 0.72
        effective_search_budget = min(search_timeout, max(0.25, rem_for_search_and_final * reg_search_ratio))
        search_deadline = min(hard_deadline - (0.8 if total_budget_s >= 5.0 else 0.25), time.monotonic() + effective_search_budget)
        search_deadline = max(time.monotonic() + 0.15, search_deadline)

        t0 = time.perf_counter()
        search_res = self.engine_.search(
            X_train=np.ascontiguousarray(X_train),
            y_train=np.ascontiguousarray(y_train),
            X_val=np.ascontiguousarray(X_val),
            y_val=np.ascontiguousarray(y_val),
            dataset_name="amde_reg_dataset",
            budget=budget,
            timeout_seconds=effective_search_budget,
            deadline_timestamp=search_deadline,
        )
        self.search_duration_ = time.perf_counter() - t0
        self.pareto_frontier_ = self.engine_.pareto_archive.frontier
        self.search_history_ = self.engine_.trial_history
        self.incumbent_candidate_ = self.engine_.incumbent_candidate
        self.best_val_score_ = (
            float(self.engine_.incumbent_score) if np.isfinite(self.engine_.incumbent_score) else -float("inf")
        )
        self.ledger_sha256_ = search_res.get("ledger_sha256")
        if self.incumbent_candidate_ is None:
            self.incumbent_candidate_ = _select_fallback_incumbent(
                engine=self.engine_,
                pareto_frontier=self.pareto_frontier_,
                X_sample=X_train,
                budget=budget,
                n_classes=1,
                timeout_seconds=effective_search_budget,
            )

        pipe_builder = StandardEvaluationPipeline(metric=self.metric, task_type="regression", device=device_norm)
        fit_X, fit_y = (X_dev, y_dev) if self.refit_full else (X_train, y_train)
        self.n_samples_fit_ = len(fit_X)
        dummy_cols = getattr(self, "_dummy_columns_", None)
        self.is_stacking_active_ = False
        self.stacking_models_count_ = 1
        stacking_fallback_reason: Optional[str] = None
        phase_t1 = time.monotonic()
        search_duration = phase_t1 - phase_t0

        # Recompute tight fit_y bounds for stacking/refit guards
        fit_y_min = float(np.min(fit_y))
        fit_y_max = float(np.max(fit_y))
        fit_y_median = float(np.median(fit_y))
        fit_y_std = float(np.std(fit_y))
        fit_q25, fit_q75 = np.percentile(fit_y, [25.0, 75.0])
        fit_y_iqr = float(fit_q75 - fit_q25)
        fit_y_span = max(abs(fit_y_max - fit_y_min), fit_y_std, fit_y_iqr, 1.0)
        fit_safe_limit = max(1e12, 1e6 * max(abs(fit_y_min), abs(fit_y_max), fit_y_span))
        self._reg_fallback_value_ = fit_y_median
        self._reg_safe_abs_limit_ = fit_safe_limit

        def _is_valid_reg_pred(pred_arr: np.ndarray) -> bool:
            p = np.asarray(pred_arr, dtype=np.float64).ravel()
            if not np.all(np.isfinite(p)):
                return False
            if len(p) > 0 and float(np.max(np.abs(p))) > fit_safe_limit:
                return False
            return True

        # Phase 5: Dynamic Stacking Regressor (OOF KFold + RidgeCV with stability filtering)
        phase_t0 = phase_t1
        finalization_margin = 1.6 if total_budget_s >= 10.0 else 0.30
        stacking_deadline = hard_deadline - finalization_margin
        remaining_for_stacking = stacking_deadline - time.monotonic()
        fit_build_errors: list[dict[str, Any]] = []
        if self.use_stacking and self.stacking_k > 1 and remaining_for_stacking >= 1.8 and len(fit_X) >= 15 and float(np.ptp(fit_y)) > 0.0:
            diverse_cands = select_top_diverse_candidates(
                self.pareto_frontier_,
                self.search_history_,
                incumbent=self.incumbent_candidate_,
                k=self.stacking_k,
                allow_negative_scores=True,
            )
            if len(diverse_cands) >= 2:
                try:
                    from sklearn.linear_model import RidgeCV
                    from sklearn.metrics import r2_score
                    from sklearn.model_selection import KFold

                    robust_ref = max(fit_y_iqr, 1.0)
                    inlier_mask = np.abs(fit_y - fit_y_median) <= 100.0 * robust_ref
                    use_inlier_eval = bool(
                        float(np.max(np.abs(fit_y - fit_y_median))) > 100.0 * robust_ref
                        and int(np.sum(inlier_mask)) >= max(15, int(0.8 * len(fit_y)))
                        and float(np.ptp(fit_y[inlier_mask])) > 0.0
                    )
                    eval_y = fit_y[inlier_mask] if use_inlier_eval else fit_y

                    max_cv_splits = 2 if remaining_for_stacking < 4.5 else (3 if remaining_for_stacking < 15.0 else 5)
                    n_folds = min(max_cv_splits, max(2, len(fit_X) // 10))
                    kf = KFold(n_splits=n_folds, shuffle=True, random_state=effective_seed)
                    oof_reserve = min(1.5, max(0.45, remaining_for_stacking * 0.25))
                    oof_deadline = stacking_deadline - oof_reserve
                    oof_cols: list[np.ndarray] = []
                    oof_r2s: list[float] = []
                    valid_cands: list[Candidate] = []
                    for cand in diverse_cands:
                        rem_s = oof_deadline - time.monotonic()
                        if rem_s <= 0.35 or (len(valid_cands) >= 2 and rem_s < 0.7):
                            break
                        oof_pred = np.zeros(len(fit_X), dtype=np.float64)
                        fold_ok = True
                        for tr_i, va_i in kf.split(fit_X):
                            rem_fold = oof_deadline - time.monotonic()
                            if rem_fold <= 0.15:
                                fold_ok = False
                                break
                            p_fold = _build_and_fit_single_pipeline(
                                cand,
                                fit_X[tr_i],
                                fit_y[tr_i],
                                effective_seed,
                                pipe_builder,
                                dummy_cols,
                                timeout_seconds=max(0.25, rem_fold * 0.8),
                                n_jobs_override=1 if len(fit_X) < 3000 else None,
                                errors_out=fit_build_errors,
                            )
                            if p_fold is None:
                                fold_ok = False
                                break
                            va_pred = np.asarray(p_fold.predict(fit_X[va_i]), dtype=np.float64).ravel()
                            if not _is_valid_reg_pred(va_pred):
                                fold_ok = False
                                fit_build_errors.append({
                                    "candidate_hash": getattr(cand, "canonical_hash", None),
                                    "family": cand.genome.get("model", {}).get("family", "unknown"),
                                    "stage": "oof_prediction_guard",
                                    "exception_type": "FloatingPointError",
                                    "error_message": "Non-finite or explosive OOF fold prediction rejected",
                                })
                                break
                            oof_pred[va_i] = va_pred
                        if fold_ok and _is_valid_reg_pred(oof_pred):
                            c_r2 = float(r2_score(eval_y, oof_pred[inlier_mask] if use_inlier_eval else oof_pred))
                            if math.isfinite(c_r2):
                                oof_cols.append(oof_pred.reshape(-1, 1))
                                oof_r2s.append(c_r2)
                                valid_cands.append(cand)

                    if valid_cands:
                        best_oof_idx = int(np.argmax(oof_r2s))
                        best_oof_r2 = float(oof_r2s[best_oof_idx])
                        # Exclude unstable / diverging base candidates before RidgeCV
                        filtered_indices = [
                            idx for idx in range(len(valid_cands))
                            if oof_r2s[idx] >= -1.0 and oof_r2s[idx] >= best_oof_r2 - 0.5
                        ]
                        if not filtered_indices and best_oof_r2 >= -1.0:
                            filtered_indices = [best_oof_idx]

                        if filtered_indices:
                            final_pipes: list[_FittedAMDEPipeline] = []
                            kept_cols: list[np.ndarray] = []
                            kept_r2s: list[float] = []
                            for idx in filtered_indices:
                                cand = valid_cands[idx]
                                rem_r = stacking_deadline - time.monotonic() - 0.2
                                if rem_r <= 0.3:
                                    break
                                p_full = _build_and_fit_single_pipeline(
                                    cand,
                                    fit_X,
                                    fit_y,
                                    effective_seed,
                                    pipe_builder,
                                    dummy_cols,
                                    timeout_seconds=max(0.3, rem_r * 0.8),
                                    errors_out=fit_build_errors,
                                )
                                if p_full is not None:
                                    probe_pred = np.asarray(p_full.predict(fit_X), dtype=np.float64).ravel()
                                    if _is_valid_reg_pred(probe_pred):
                                        probe_r2 = float(r2_score(fit_y, probe_pred))
                                        if math.isfinite(probe_r2) and (probe_r2 >= -10.0 or best_oof_r2 < -1.0):
                                            final_pipes.append(p_full)
                                            kept_cols.append(oof_cols[idx])
                                            kept_r2s.append(oof_r2s[idx])
                                            continue
                                    fit_build_errors.append({
                                        "candidate_hash": getattr(cand, "canonical_hash", None),
                                        "family": cand.genome.get("model", {}).get("family", "unknown"),
                                        "stage": "refit_prediction_guard",
                                        "exception_type": "FloatingPointError",
                                        "error_message": "Refitted regressor produced explosive/non-finite predictions",
                                    })

                            if final_pipes:
                                best_refit_pos = int(np.argmax(kept_r2s))
                                best_refit_r2 = float(kept_r2s[best_refit_pos])
                                self._prefitted_incumbent_pipe = final_pipes[best_refit_pos]

                            if len(final_pipes) >= 2:
                                from sklearn.linear_model import Ridge
                                meta_X = np.hstack(kept_cols).astype(np.float64)
                                best_col_p99 = float(np.percentile(np.abs(kept_cols[best_refit_pos]), 99.0))
                                robust_scale_ref = max(best_col_p99, fit_y_iqr, 1.0)
                                well_behaved_pos = [
                                    p for p, col in enumerate(kept_cols)
                                    if float(np.percentile(np.abs(col), 99.0)) <= 20.0 * robust_scale_ref
                                ]
                                if len(well_behaved_pos) >= 2 and len(well_behaved_pos) < len(final_pipes):
                                    final_pipes = [final_pipes[p] for p in well_behaved_pos]
                                    kept_cols = [kept_cols[p] for p in well_behaved_pos]
                                    kept_r2s = [kept_r2s[p] for p in well_behaved_pos]
                                    best_refit_pos = int(np.argmax(kept_r2s))
                                    best_refit_r2 = float(kept_r2s[best_refit_pos])
                                    self._prefitted_incumbent_pipe = final_pipes[best_refit_pos]
                                    meta_X = np.hstack(kept_cols).astype(np.float64)

                                meta_fit_X = meta_X[inlier_mask] if use_inlier_eval else meta_X
                                meta_learner: Any = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
                                meta_learner.fit(meta_fit_X, eval_y)
                                coef_arr = np.asarray(getattr(meta_learner, "coef_", np.zeros(len(final_pipes))), dtype=np.float64).ravel()
                                intercept_val = float(getattr(meta_learner, "intercept_", 0.0))
                                max_abs_coef = float(np.max(np.abs(coef_arr))) if coef_arr.size else 0.0
                                max_intercept_ok = max(100.0, 10.0 * fit_y_iqr, 2.0 * abs(fit_y_median))
                                stack_pred = np.asarray(meta_learner.predict(meta_X), dtype=np.float64).ravel()
                                stack_ok = _is_valid_reg_pred(stack_pred)
                                stack_r2 = (
                                    float(r2_score(eval_y, stack_pred[inlier_mask] if use_inlier_eval else stack_pred))
                                    if stack_ok
                                    else -float("inf")
                                )
                                coef_ok = (max_abs_coef <= 2.5) and (abs(intercept_val) <= max_intercept_ok)

                                if not (stack_ok and coef_ok and math.isfinite(stack_r2) and stack_r2 > best_refit_r2):
                                    # Try bounded non-negative Ridge without extreme extrapolation weights
                                    pos_meta = Ridge(alpha=10.0, positive=True, fit_intercept=False)
                                    pos_meta.fit(meta_fit_X, eval_y)
                                    pos_coef = np.asarray(pos_meta.coef_, dtype=np.float64).ravel()
                                    pos_coef_sum = float(np.sum(pos_coef))
                                    if pos_coef_sum > 1e-6:
                                        pos_meta.coef_ = pos_coef / max(1.0, pos_coef_sum)
                                        pos_pred = np.asarray(pos_meta.predict(meta_X), dtype=np.float64).ravel()
                                        pos_ok = _is_valid_reg_pred(pos_pred)
                                        pos_r2 = (
                                            float(r2_score(eval_y, pos_pred[inlier_mask] if use_inlier_eval else pos_pred))
                                            if pos_ok
                                            else -float("inf")
                                        )
                                        if pos_ok and math.isfinite(pos_r2) and pos_r2 > best_refit_r2:
                                            meta_learner = pos_meta
                                            stack_pred = pos_pred
                                            stack_ok = True
                                            stack_r2 = pos_r2
                                            coef_ok = True

                                if stack_ok and coef_ok and math.isfinite(stack_r2) and stack_r2 > best_refit_r2:
                                    self.best_estimator_ = DynamicStackingRegressor(
                                        base_pipelines=final_pipes,
                                        meta_learner=meta_learner,
                                        dummy_columns=dummy_cols,
                                        safe_abs_limit=fit_safe_limit,
                                        fallback_value=fit_y_median,
                                    )
                                    self.is_stacking_active_ = True
                                    self.stacking_models_count_ = len(final_pipes)
                                else:
                                    stacking_fallback_reason = (
                                        f"ridgecv_stack_rejected (stack_r2={stack_r2:.4f}, best_base_r2={best_refit_r2:.4f}, max_coef={max_abs_coef:.2f})"
                                    )
                        else:
                            stacking_fallback_reason = f"all_oof_candidates_unstable (best_oof_r2={best_oof_r2:.4f})"
                except Exception as stack_exc:
                    stacking_fallback_reason = f"regression_stacking_exception: {stack_exc}"
                    logger.warning("Regression stacking failed (%s), falling back to incumbent.", stack_exc)
        phase_t1 = time.monotonic()
        stacking_duration = phase_t1 - phase_t0

        # Phase 6: Incumbent refit fallback
        phase_t0 = phase_t1
        if not self.is_stacking_active_:
            from sklearn.metrics import r2_score
            incumbent_pipe = getattr(self, "_prefitted_incumbent_pipe", None)
            if hasattr(self, "_prefitted_incumbent_pipe"):
                delattr(self, "_prefitted_incumbent_pipe")
            rem_fit = max(0.35, hard_deadline - time.monotonic() - 0.2)
            if incumbent_pipe is None or rem_fit >= 1.2:
                cand_pipe = _build_and_fit_single_pipeline(
                    self.incumbent_candidate_,
                    fit_X,
                    fit_y,
                    effective_seed,
                    pipe_builder,
                    dummy_cols,
                    timeout_seconds=rem_fit,
                    errors_out=fit_build_errors,
                )
                if cand_pipe is not None:
                    est_inner = getattr(cand_pipe, "estimator", None)
                    if est_inner is None or not hasattr(est_inner, "predict"):
                        incumbent_pipe = cand_pipe
                    else:
                        probe_p = np.asarray(cand_pipe.predict(fit_X), dtype=np.float64).ravel()
                        if _is_valid_reg_pred(probe_p):
                            probe_r2 = float(r2_score(fit_y, probe_p))
                            if math.isfinite(probe_r2) and probe_r2 >= -5.0:
                                incumbent_pipe = cand_pipe
                            else:
                                fit_build_errors.append({
                                    "candidate_hash": getattr(self.incumbent_candidate_, "canonical_hash", None),
                                    "family": self.incumbent_candidate_.genome.get("model", {}).get("family", "unknown"),
                                    "stage": "incumbent_refit_guard",
                                    "exception_type": "FloatingPointError",
                                    "error_message": f"Incumbent refit R2={probe_r2:.4f} rejected",
                                })
                        else:
                            fit_build_errors.append({
                                "candidate_hash": getattr(self.incumbent_candidate_, "canonical_hash", None),
                                "family": self.incumbent_candidate_.genome.get("model", {}).get("family", "unknown"),
                                "stage": "incumbent_refit_guard",
                                "exception_type": "FloatingPointError",
                                "error_message": "Incumbent refit produced non-finite or explosive predictions",
                            })
            if incumbent_pipe is None:
                if device_norm == "gpu":
                    try:
                        self.engine_.close()
                    except Exception:
                        pass
                    last_err = fit_build_errors[-1]["error_message"] if fit_build_errors else "unknown GPU pipeline failure"
                    raise GPUUnavailableError(
                        f"GPU execution requested (device='gpu'), but GPU model fitting failed without CPU fallback: {last_err}"
                    )
                backup_cands = select_top_diverse_candidates(
                    self.pareto_frontier_,
                    self.search_history_,
                    incumbent=None,
                    k=4,
                    allow_negative_scores=True,
                )
                for b_cand in backup_cands:
                    if b_cand.canonical_hash == getattr(self.incumbent_candidate_, "canonical_hash", None):
                        continue
                    rem_fb = hard_deadline - time.monotonic() - 0.15
                    if rem_fb < 0.35:
                        break
                    b_pipe = _build_and_fit_single_pipeline(
                        b_cand,
                        fit_X,
                        fit_y,
                        effective_seed,
                        pipe_builder,
                        dummy_cols,
                        timeout_seconds=rem_fb,
                        errors_out=fit_build_errors,
                    )
                    if b_pipe is not None:
                        probe_b = np.asarray(b_pipe.predict(fit_X), dtype=np.float64).ravel()
                        if _is_valid_reg_pred(probe_b):
                            probe_b_r2 = float(r2_score(fit_y, probe_b))
                            if math.isfinite(probe_b_r2) and probe_b_r2 >= -5.0:
                                incumbent_pipe = b_pipe
                                break
            if incumbent_pipe is None:
                from sklearn.impute import SimpleImputer
                from sklearn.linear_model import Ridge
                from sklearn.preprocessing import RobustScaler

                try:
                    imp_fb = SimpleImputer(strategy="median")
                    r_fb = Ridge(alpha=1.0, random_state=effective_seed)
                    X_imp = imp_fb.fit_transform(fit_X).astype(np.float64)
                    X_imp = np.clip(X_imp, -1e12, 1e12)
                    scaler_fb = None
                    if X_imp.size > 0 and float(np.max(np.abs(X_imp))) > 1e5:
                        scaler_fb = RobustScaler()
                        X_imp = scaler_fb.fit_transform(X_imp)
                    r_fb.fit(X_imp, fit_y)
                    fb_pred = np.asarray(r_fb.predict(X_imp), dtype=np.float64).ravel()
                    fb_r2 = float(r2_score(fit_y, fb_pred)) if _is_valid_reg_pred(fb_pred) else -float("inf")
                    if _is_valid_reg_pred(fb_pred) and math.isfinite(fb_r2) and fb_r2 >= -1.0:
                        incumbent_pipe = _FittedAMDEPipeline(
                            genome={"model": {"family": "linear"}, "preprocessing": {}},
                            estimator=r_fb,
                            imputer=imp_fb,
                            scaler=scaler_fb,
                            dummy_columns=dummy_cols,
                        )
                    else:
                        fit_build_errors.append({
                            "family": "linear_ridge_fallback",
                            "stage": "phase6_ridge_guard",
                            "exception_type": "FloatingPointError",
                            "error_message": f"Ridge(alpha=1.0) fallback rejected (r2={fb_r2}); using constant predictor",
                        })
                except Exception as fb_exc:
                    fit_build_errors.append({
                        "family": "linear_ridge_fallback",
                        "stage": "phase6_ridge_guard",
                        "exception_type": type(fb_exc).__name__,
                        "error_message": str(fb_exc),
                    })
                if incumbent_pipe is None:
                    incumbent_pipe = _FittedAMDEPipeline(
                        genome={"model": {"family": "constant"}, "preprocessing": {}},
                        estimator=_ConstantRegressorEstimator(fit_y_median),
                        dummy_columns=dummy_cols,
                    )
            self.best_estimator_ = incumbent_pipe
        elif hasattr(self, "_prefitted_incumbent_pipe"):
            delattr(self, "_prefitted_incumbent_pipe")
        phase_t1 = time.monotonic()
        model_fitting_duration = phase_t1 - phase_t0

        # Phase 7: Finalization
        phase_t0 = phase_t1
        self.is_fitted_ = True
        self.finalization_completed_ = True
        self.convergence_diagnostics_, self.best_model_converged_ = _finalize_convergence_diagnostics(
            self.search_history_, self.best_estimator_
        )
        self.failure_summary_ = self.engine_.get_failure_summary()
        if fit_build_errors:
            self.failure_summary_["pipeline_build_failures"] = fit_build_errors
        if stacking_fallback_reason:
            self.failure_summary_["stacking_fallback_reason"] = stacking_fallback_reason
        _populate_polyglot_telemetry(
            self,
            split_tel_before=split_tel_before,
            preprocessor=self.preprocessor_,
            engine=self.engine_,
            search_res=search_res,
            device_norm=device_norm,
            n_jobs=self.n_jobs,
        )
        self.engine_.close()
        fit_end_t = time.monotonic()
        finalization_duration = fit_end_t - phase_t0
        self.total_fit_duration_ = fit_end_t - fit_start_t
        self.budget_respected_ = bool(
            self.total_fit_duration_ <= max(total_budget_s * 1.15, total_budget_s + 2.0)
            and (self.external_deadline_s is None or fit_end_t <= self.external_deadline_s + 0.5)
        )
        timed_out_count = sum(1 for f in self.engine_.failure_history if f.get("status") == "timeout")
        failed_count = len(self.engine_.failure_history) + len(fit_build_errors)
        self.budget_ledger_ = {
            "total_budget_s": round(total_budget_s, 4),
            "effective_search_budget_s": round(effective_search_budget, 4),
            "start_timestamp_iso": start_timestamp_iso,
            "end_timestamp_iso": utc_now_iso(),
            "total_wallclock_duration_s": round(self.total_fit_duration_, 4),
            "phases": {
                "initialization": round(init_duration, 4),
                "data_preparation": round(data_prep_duration, 4),
                "preprocessing": round(preprocessing_duration, 4),
                "hyperparameter_search": round(search_duration, 4),
                "ensemble_stacking": round(stacking_duration, 4),
                "model_fitting": round(model_fitting_duration, 4),
                "finalization": round(finalization_duration, 4),
            },
            "evaluations_completed": search_res.get("evaluations_completed", 0),
            "evaluations_timed_out": timed_out_count,
            "evaluations_failed": failed_count,
            "budget_exceeded": bool(self.total_fit_duration_ > max(total_budget_s * 1.10, total_budget_s + 1.5)),
        }
        return self

    def get_failure_summary(self) -> dict[str, Any]:
        return getattr(self, "failure_summary_", {})

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["engine_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def evaluate_holdout(self, token: Optional[str] = None) -> float:
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        if self._holdout_data_ is None:
            raise ValueError("No holdout test split was configured for this estimator.")
        if getattr(self, "_holdout_opened_", False):
            raise RuntimeError("In-process single-use holdout guard has already been evaluated.")
        self._holdout_opened_ = True
        X_h, y_h = self._holdout_data_
        score = float(self.score_metric(X_h, y_h))
        self.holdout_score_ = score
        return score

    def _check_array_safe(self, X_arr: np.ndarray) -> np.ndarray:
        try:
            return check_array(X_arr, accept_sparse=False, ensure_all_finite=False)
        except TypeError:
            return check_array(X_arr, accept_sparse=False, force_all_finite=False)

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        X_val = _validate_predict_X(self, X)
        X_arr, _ = self._prepare_data(X_val, is_train=False)
        X_arr = self._check_array_safe(X_arr)
        preds = np.asarray(self.best_estimator_.predict(X_arr), dtype=np.float64).ravel()
        limit = getattr(self, "_reg_safe_abs_limit_", None)
        fallback = float(getattr(self, "_reg_fallback_value_", 0.0))
        if not np.all(np.isfinite(preds)) or (limit is not None and len(preds) > 0 and float(np.max(np.abs(preds))) > limit):
            bad_mask = ~np.isfinite(preds)
            if limit is not None:
                bad_mask = bad_mask | (np.abs(preds) > limit)
            preds = np.where(bad_mask, fallback, preds)
        return preds

    def score(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> float:
        """Returns the coefficient of determination R^2 of the prediction."""
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        from sklearn.metrics import r2_score

        y_pred = self.predict(X)
        return float(r2_score(y, y_pred, sample_weight=sample_weight))

    def score_metric(
        self,
        X: Any,
        y: Any,
        metric: Optional[str] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> float:
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        target_metric = metric if metric is not None else self.metric
        y_pred = self.predict(X)
        if target_metric == "r2":
            from sklearn.metrics import r2_score
            return float(r2_score(y, y_pred, sample_weight=sample_weight))
        if target_metric in ("rmse", "neg_rmse"):
            from sklearn.metrics import mean_squared_error
            val = float(math.sqrt(mean_squared_error(y, y_pred, sample_weight=sample_weight)))
            return -val if target_metric == "neg_rmse" else val
        if target_metric in ("mae", "neg_mae"):
            from sklearn.metrics import mean_absolute_error
            val = float(mean_absolute_error(y, y_pred, sample_weight=sample_weight))
            return -val if target_metric == "neg_mae" else val
        raise ValueError(
            f"Unsupported regression metric: {target_metric!r}. Supported: ['r2', 'neg_rmse', 'rmse', 'neg_mae', 'mae']."
        )
