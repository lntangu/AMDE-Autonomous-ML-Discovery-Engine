"""Scikit-Learn Compatible API Wrapper for AMDE AutoML.

Provides:
- AMDEClassifier: Production-grade, 3-line AutoML classifier adhering strictly
  to the Scikit-Learn BaseEstimator & ClassifierMixin contract.
- DynamicStackingEnsemble: SOTA Super Learner combining diverse Pareto-optimal
  base models into a unified meta-learning ensemble.
"""

from __future__ import annotations

import copy
import logging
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
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from amde.core.contracts import Candidate, EvaluationRequest, FidelityLevel, ResourceBudget, utc_now_iso
from amde.core.identity import compute_candidate_hash, compute_data_split_hash
from amde.engine import AMDE4Engine
from amde.evaluation.pipeline import StandardEvaluationPipeline, build_logistic_regression
from amde.preprocessing.tabular import TabularPreprocessor
from amde.validation.split import compute_duplicate_groups, duplicate_aware_train_val_split

logger = logging.getLogger(__name__)


class _UniformProbabilityMetaLearner:
    """Pickle-safe uniform/weighted probability combiner for large-dataset ensembles."""

    def __init__(self, classes: np.ndarray, weights: Optional[np.ndarray] = None):
        self.classes_ = np.asarray(classes)
        self.weights = weights

    def predict_proba(self, meta_feats: np.ndarray) -> np.ndarray:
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
    ):
        self.genome = genome
        self.estimator = estimator
        self.imputer = imputer
        self.scaler = scaler
        self.feature_selector = feature_selector
        self.dummy_columns = dummy_columns
        self.convergence_info = convergence_info or {"converged": None, "warnings": []}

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
        Xt = self.transform_X(X)
        return self.estimator.predict(Xt)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xt = self.transform_X(X)
        if hasattr(self.estimator, "predict_proba"):
            try:
                proba = self.estimator.predict_proba(Xt)
                if proba.ndim == 2:
                    return proba
            except Exception as exc:
                logger.debug("Estimator predict_proba failed, falling back: %s", exc)
        if hasattr(self.estimator, "decision_function"):
            try:
                df = self.estimator.decision_function(Xt)
                if df.ndim == 1:
                    # Binary classification sigmoid calibration
                    p1 = 1.0 / (1.0 + np.exp(-np.clip(df, -25.0, 25.0)))
                    return np.column_stack([1.0 - p1, p1])
                else:
                    # Multi-class softmax calibration
                    exp_df = np.exp(df - np.max(df, axis=1, keepdims=True))
                    return exp_df / np.sum(exp_df, axis=1, keepdims=True)
            except Exception as exc:
                logger.debug("Estimator decision_function fallback failed: %s", exc)
        # Fallback hard one-hot aligned with estimator.classes_ when available
        preds = self.estimator.predict(Xt)
        classes = np.asarray(getattr(self.estimator, "classes_", np.unique(preds)))
        proba = np.zeros((len(X), max(len(classes), 2)), dtype=np.float32)
        for i, c in enumerate(classes):
            proba[preds == c, i] = 1.0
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
        self.classes_ = classes
        self.dummy_columns = dummy_columns

    def _get_base_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Extracts and concatenates probability predictions from all base estimators."""
        all_probas = []
        n_classes = len(self.classes_)
        for pipe in self.base_pipelines:
            proba = pipe.predict_proba(X)
            if proba.shape[1] < n_classes:
                padded = np.zeros((len(X), n_classes), dtype=np.float32)
                padded[:, : proba.shape[1]] = proba
                proba = padded
            elif proba.shape[1] > n_classes:
                proba = proba[:, :n_classes]
            all_probas.append(proba)
        return np.concatenate(all_probas, axis=1).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels using the meta-learner on stacked base features."""
        meta_feats = self._get_base_meta_features(X)
        try:
            return self.meta_learner.predict(meta_feats)
        except Exception:
            avg_proba = np.mean([p.predict_proba(X) for p in self.base_pipelines], axis=0)
            return self.classes_[np.argmax(avg_proba, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predicts calibrated class probabilities using the meta-learner."""
        meta_feats = self._get_base_meta_features(X)
        proba = None
        if hasattr(self.meta_learner, "predict_proba"):
            try:
                proba = self.meta_learner.predict_proba(meta_feats)
            except Exception as exc:
                logger.debug("Meta-learner predict_proba fallback to mean: %s", exc)
        if proba is None:
            proba = np.mean([p.predict_proba(X) for p in self.base_pipelines], axis=0)

        # Calibrate, normalize, and align with global classes_
        n_classes = len(self.classes_)
        if proba.shape[1] < n_classes:
            padded = np.zeros((len(X), n_classes), dtype=np.float32)
            padded[:, : proba.shape[1]] = proba
            proba = padded
        elif proba.shape[1] > n_classes:
            proba = proba[:, :n_classes]

        proba = np.nan_to_num(proba, nan=1.0 / n_classes, posinf=1.0, neginf=0.0)
        proba = np.clip(proba, 0.0, 1.0)
        sums = proba.sum(axis=1, keepdims=True)
        sums[sums == 0.0] = 1.0
        return (proba / sums).astype(np.float32)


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


def _resolve_alias_pair(
    primary_name: str,
    primary_val: Any,
    alias_name: str,
    alias_val: Any,
    default: Any,
) -> Any:
    if primary_val is not None and alias_val is not None and primary_val != alias_val:
        raise ValueError(
            f"Conflicting alias parameters: {primary_name}={primary_val!r} != {alias_name}={alias_val!r}"
        )
    if primary_val is not None:
        return primary_val
    if alias_val is not None:
        return alias_val
    return default


def _synchronize_alias_params(params: dict[str, Any]) -> dict[str, Any]:
    for a, b in (("time_budget", "time_budget_s"), ("seed", "random_state")):
        if a in params and b in params and params[a] is not None and params[b] is not None:
            if params[a] != params[b]:
                raise ValueError(f"Conflicting alias parameters in set_params: {a}={params[a]!r} != {b}={params[b]!r}")
    for key in list(params):
        alias = _ALIAS_PARAM_PAIRS.get(key)
        if alias is not None and alias not in params:
            params[alias] = params[key]
    return params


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
) -> Optional[_FittedAMDEPipeline]:
    """Fits preprocessor and model for a candidate pipeline with deadline & error telemetry."""
    t_start = time.monotonic()
    fam = cand.genome.get("model", {}).get("family", "unknown")
    try:
        genome = cand.genome
        prep_spec = genome.get("preprocessing", {})
        model_spec = genome.get("model", {})

        imputer = None
        imp_strat = prep_spec.get("imputer", "mean")
        has_nans = bool(np.isnan(fit_X).any())
        if imp_strat != "none" or has_nans:
            from sklearn.impute import SimpleImputer
            actual_strat = imp_strat if imp_strat != "none" else "mean"
            imputer = SimpleImputer(strategy=actual_strat)
            X_step = imputer.fit_transform(fit_X)
        else:
            X_step = fit_X

        scaler = None
        scaler_name = prep_spec.get("scaler", "standard")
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
        k_feat = prep_spec.get("k_features", X_step.shape[1])
        if feat_sel == "select_k_best" and k_feat < X_step.shape[1] and k_feat > 0:
            is_clf = getattr(pipe_builder, "task_type", "classification") == "classification"
            if is_clf:
                from sklearn.feature_selection import f_classif
                score_fn = f_classif
            else:
                from sklearn.feature_selection import f_regression
                score_fn = f_regression
            selector = _SafeSelectKBest(score_func=score_fn, k=k_feat)
            X_step = selector.fit_transform(X_step, fit_y)

        rem_s = None
        if timeout_seconds is not None:
            rem_s = max(0.35, float(timeout_seconds) - (time.monotonic() - t_start))

        eff_n_jobs = n_jobs_override if n_jobs_override is not None else min(6, max(1, os.cpu_count() or 1))
        estimator = pipe_builder._build_model(
            model_spec,
            FidelityLevel.full_fidelity(),
            seed,
            timeout_seconds=rem_s,
            n_samples=len(X_step),
            n_jobs_override=eff_n_jobs,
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
                    estimator.fit(X_step, fit_y, callbacks=[_lgbm_refit_cb])
                except Exception as exc:
                    if "EarlyStopException" not in type(exc).__name__ or not hasattr(estimator, "booster_"):
                        raise
            else:
                estimator.fit(X_step, fit_y)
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

    def fit(self, X: Any, y: Any) -> "AMDEClassifier":
        """Fits the AMDE AutoML engine on X, y and constructs the Super Learner ensemble."""
        fit_start_t = time.monotonic()
        start_timestamp_iso = utc_now_iso()

        # Finding 06: Reject immediately if external deadline is already expired upon fit entry
        if self.external_deadline_s is not None and fit_start_t >= self.external_deadline_s:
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

        # Phase 1: Initialization
        phase_t0 = fit_start_t
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        from sklearn.preprocessing import LabelEncoder
        y_raw_arr = np.asarray(y)
        target_type = type_of_target(y_raw_arr)
        if target_type not in ("binary", "multiclass"):
            raise ValueError(
                f"AMDEClassifier requires a discrete classification target, but type_of_target(y)="
                f"{target_type!r}. Use AMDERegressor for continuous targets."
            )
        self._label_encoder_ = LabelEncoder()
        y_arr = self._label_encoder_.fit_transform(y_raw_arr).astype(np.int64)
        self.classes_ = self._label_encoder_.classes_
        self.n_classes_ = len(self.classes_)

        effective_budget = self._effective_time_budget()
        effective_seed = self._effective_seed()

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

        # Phase 2: Data Preparation (Duplicate-Aware Zero-Crossover Partitioning)
        phase_t0 = phase_t1
        if 0.0 < self.holdout_size < 0.5:
            X_dev_raw, X_test_raw, y_dev, y_test_enc = _duplicate_aware_holdout_split(
                X, y_arr, test_size=self.holdout_size, random_state=effective_seed, stratify=True
            )
            self._holdout_data_ = (X_test_raw, self.classes_[y_test_enc])
        else:
            X_dev_raw, y_dev = X, y_arr
            self._holdout_data_ = None
        self._holdout_opened_ = False

        val_ratio = min(0.40, max(0.10, self.val_size))
        train_idx, val_idx, split_info = duplicate_aware_train_val_split(
            X_dev_raw, y_dev, val_size=val_ratio, random_state=effective_seed
        )
        self.validation_split_info_ = split_info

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
        self.preprocessor_ = TabularPreprocessor()
        X_train = self.preprocessor_.fit_transform(X_train_raw, y=y_train)
        self.categorical_columns_ = self.preprocessor_.categorical_columns_
        self.numeric_columns_ = self.preprocessor_.numeric_columns_
        self.encoder_ = self.preprocessor_.encoder_

        X_val = self.preprocessor_.transform(X_val_raw)
        if not self.preprocessor_.high_cardinality_columns_:
            X_dev = np.empty((len(y_dev), X_train.shape[1]), dtype=np.float32)
            X_dev[train_idx] = X_train
            X_dev[val_idx] = X_val
        else:
            X_dev = self.preprocessor_.transform(X_dev_raw)
        self.n_features_in_ = int(self.preprocessor_.n_features_in_)
        self.n_encoded_features_ = int(X_train.shape[1])
        phase_t1 = time.monotonic()
        preprocessing_duration = phase_t1 - phase_t0

        # Phase 4: Hyperparameter Search (Progressive Stratified Multi-Stage on Large N)
        phase_t0 = phase_t1
        ledger_p = Path(self.ledger_path) if self.ledger_path else None
        self.engine_ = AMDE4Engine(
            n_features=self.n_encoded_features_,
            is_classification=True,
            seed=effective_seed,
            ledger_path=ledger_p,
            use_multi_fidelity=self.use_multi_fidelity,
            enable_controller=self.enable_controller,
            stacking_k=self.stacking_k,
            metric=self.metric,
        )

        budget = self.max_evaluations if self.max_evaluations is not None else max(100, int(effective_budget * 5))
        rem_for_search_and_final = max(0.2, hard_deadline - time.monotonic())
        if len(X_train) > 200000 and self.n_classes_ > 4:
            search_reserve_ratio = 0.50
        elif len(X_train) > 25000:
            search_reserve_ratio = 0.60
        elif self.use_stacking and total_budget_s <= 20.0:
            search_reserve_ratio = 0.48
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
            hi_cap_specs = [
                {"family": "xgboost", "n_estimators": 140, "max_depth": 11, "learning_rate": 0.12, "subsample": 0.85, "colsample_bytree": 0.85},
                {"family": "lgbm", "n_estimators": 180, "max_depth": 10, "learning_rate": 0.08, "num_leaves": 63, "subsample": 0.85},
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
                res_s2 = self.engine_.eval_pipeline.execute(req_s2, X_tr_s2, y_tr_s2, X_va_s2, y_va_s2)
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
            if self.pareto_frontier_:
                self.incumbent_candidate_ = self.pareto_frontier_[0]
            else:
                self.incumbent_candidate_ = self.engine_.search_space.sample_random(self.engine_.rng)

        # Build production pipeline: Dynamic Stacking Ensemble or Incumbent Pipeline
        pipe_builder = StandardEvaluationPipeline(metric=self.metric)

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

        # Phase 5: Ensemble Stacking (OOF for N <= 30k, fast full-dev blend for large N)
        phase_t1 = time.monotonic()
        search_duration = phase_t1 - phase_t0
        phase_t0 = phase_t1
        finalization_margin = 1.0 if total_budget_s >= 10.0 else 0.35
        remaining_for_stacking = hard_deadline - time.monotonic()
        fit_build_errors: list[dict[str, Any]] = []
        should_attempt_stacking = (
            self.use_stacking
            and self.stacking_k > 1
            and remaining_for_stacking >= 1.5
            and not (len(fit_X) > 200000 and self.n_classes_ > 4 and remaining_for_stacking < 65.0)
        )
        if should_attempt_stacking:
            diverse_cands = select_top_diverse_candidates(
                self.pareto_frontier_,
                self.search_history_,
                incumbent=self.incumbent_candidate_,
                k=self.stacking_k,
            )

            encoded_classes = np.arange(self.n_classes_, dtype=np.int64)
            if len(diverse_cands) >= 2 and len(fit_X) > 30000 and remaining_for_stacking >= 8.0:
                # Large-N fast diverse full-fit probability blend (avoids slow 5-fold CV over 460k+ rows)
                try:
                    n_models_target = min(len(diverse_cands), 3 if remaining_for_stacking > 25.0 else 2)
                    final_pipes: list[_FittedAMDEPipeline] = []
                    for idx_c, cand in enumerate(diverse_cands[:n_models_target]):
                        rem_c = hard_deadline - time.monotonic() - finalization_margin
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
                        )
                        if p_full is not None:
                            final_pipes.append(p_full)

                    if len(final_pipes) >= 2:
                        self.best_estimator_ = DynamicStackingEnsemble(
                            base_pipelines=final_pipes,
                            meta_learner=_UniformProbabilityMetaLearner(encoded_classes),
                            classes=encoded_classes,
                            dummy_columns=dummy_cols,
                        )
                        self.is_stacking_active_ = True
                        self.stacking_models_count_ = len(final_pipes)
                    elif len(final_pipes) == 1:
                        self.best_estimator_ = final_pipes[0]
                        self._prefitted_incumbent_pipe = final_pipes[0]
                except Exception as blend_exc:
                    logger.warning("Large-scale blend failed, falling back to incumbent: %s", blend_exc)

            elif len(diverse_cands) >= 2 and len(fit_X) <= 30000:
                try:
                    from sklearn.model_selection import StratifiedKFold
                    min_class_count = min(
                        (int(np.sum(fit_y == c)) for c in range(self.n_classes_) if np.any(fit_y == c)),
                        default=0,
                    )
                    max_cv_splits = 3 if remaining_for_stacking < 8.0 else 5
                    if min_class_count >= 2:
                        n_splits = min(max_cv_splits, min_class_count)
                        cv: Any = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
                    else:
                        from sklearn.model_selection import KFold
                        n_splits = min(max_cv_splits, max(2, len(fit_X)))
                        cv = KFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
                    ordered_cands = list(diverse_cands)
                    if remaining_for_stacking < 8.0:
                        _fast_rank = {"linear": 0, "lgbm": 1, "xgboost": 2, "tree_ensemble": 3, "mlp": 4, "kernel_svc": 5, "catboost": 6}
                        ordered_cands = sorted(ordered_cands, key=lambda c: _fast_rank.get(c.genome.get("model", {}).get("family", ""), 5))

                    oof_matrix = np.zeros((len(fit_X), len(ordered_cands) * self.n_classes_), dtype=np.float32)
                    valid_cands: list[Candidate] = []

                    for cand in ordered_cands:
                        rem_before_cand = hard_deadline - time.monotonic()
                        if rem_before_cand < 0.8:
                            break
                        cand_fam_s = cand.genome.get("model", {}).get("family", "")
                        if len(valid_cands) >= 2 and cand_fam_s in ("catboost", "mlp", "kernel_svc") and rem_before_cand < 4.5:
                            break
                        if cand_fam_s == "catboost" and len(ordered_cands) > len(valid_cands) + 1 and rem_before_cand < 4.0:
                            continue
                        cand_oof = np.zeros((len(fit_X), self.n_classes_), dtype=np.float32)
                        cand_success = True
                        for train_idx_f, val_idx_f in cv.split(fit_X, fit_y):
                            rem_fold = hard_deadline - time.monotonic() - 0.4
                            if rem_fold < 0.35:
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
                            )
                            if p_fold is None:
                                cand_success = False
                                break
                            p_va = p_fold.predict_proba(X_f_va)
                            if p_va.shape[1] < self.n_classes_:
                                padded = np.zeros((len(X_f_va), self.n_classes_), dtype=np.float32)
                                padded[:, : p_va.shape[1]] = p_va
                                p_va = padded
                            elif p_va.shape[1] > self.n_classes_:
                                p_va = p_va[:, : self.n_classes_]
                            cand_oof[val_idx_f] = p_va

                        if cand_success:
                            idx = len(valid_cands)
                            valid_cands.append(cand)
                            oof_matrix[:, idx * self.n_classes_ : (idx + 1) * self.n_classes_] = cand_oof

                    if len(valid_cands) >= 2 and hard_deadline - time.monotonic() > 0.25:
                        meta_X = oof_matrix[:, : len(valid_cands) * self.n_classes_]
                        meta_learner = build_logistic_regression(
                            c_val=1.0,
                            max_iter=300,
                            random_state=effective_seed,
                            solver="lbfgs",
                        )
                        meta_learner.fit(meta_X, fit_y)

                        final_pipes = []
                        refitted_indices: list[int] = []
                        for cand_idx, cand in enumerate(valid_cands):
                            rem_refit = hard_deadline - time.monotonic() - 0.3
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
                                errors_out=fit_build_errors,
                            )
                            if p_full is not None:
                                final_pipes.append(p_full)
                                refitted_indices.append(cand_idx)

                        if len(final_pipes) >= 2:
                            if len(refitted_indices) < len(valid_cands):
                                meta_X_sub = np.hstack([
                                    oof_matrix[:, idx * self.n_classes_ : (idx + 1) * self.n_classes_]
                                    for idx in refitted_indices
                                ])
                                meta_learner = build_logistic_regression(
                                    c_val=1.0,
                                    max_iter=300,
                                    random_state=effective_seed,
                                    solver="lbfgs",
                                )
                                meta_learner.fit(meta_X_sub, fit_y)
                            self.best_estimator_ = DynamicStackingEnsemble(
                                base_pipelines=final_pipes,
                                meta_learner=meta_learner,
                                classes=encoded_classes,
                                dummy_columns=dummy_cols,
                            )
                            self.is_stacking_active_ = True
                            self.stacking_models_count_ = len(final_pipes)
                            if self.verbose > 0:
                                fams = [p.genome.get("model", {}).get("family") for p in final_pipes]
                                print(f"[AMDEClassifier] Dynamic Stacking Ensemble active with {len(final_pipes)} models: {fams}")
                except Exception as stack_exc:
                    logger.warning("Stacking fitting failed (%s), falling back to incumbent.", stack_exc)
        phase_t1 = time.monotonic()
        stacking_duration = phase_t1 - phase_t0

        # Phase 6: Model Fitting (Incumbent fallback if stacking was not active)
        phase_t0 = phase_t1
        if not self.is_stacking_active_:
            incumbent_pipe = getattr(self, "_prefitted_incumbent_pipe", None)
            if hasattr(self, "_prefitted_incumbent_pipe"):
                delattr(self, "_prefitted_incumbent_pipe")
            if incumbent_pipe is None:
                rem_fit = max(0.5, hard_deadline - time.monotonic() - 0.25)
                incumbent_pipe = _build_and_fit_single_pipeline(
                    self.incumbent_candidate_,
                    fit_X,
                    fit_y,
                    effective_seed,
                    pipe_builder,
                    dummy_cols,
                    timeout_seconds=rem_fit,
                    errors_out=fit_build_errors,
                )
            if incumbent_pipe is None:
                from sklearn.impute import SimpleImputer
                lr_fb = build_logistic_regression(
                    c_val=1.0, max_iter=200, random_state=effective_seed
                )
                imp_fb = SimpleImputer(strategy="mean")
                X_imp = imp_fb.fit_transform(fit_X)
                lr_fb.fit(X_imp, fit_y)
                incumbent_pipe = _FittedAMDEPipeline(
                    genome={"model": {"family": "linear"}, "preprocessing": {}},
                    estimator=lr_fb,
                    imputer=imp_fb,
                    dummy_columns=dummy_cols,
                )
            self.best_estimator_ = incumbent_pipe
            if self.verbose > 0:
                print(f"[AMDEClassifier] Discovered best model: {self.incumbent_candidate_.genome.get('model', {}).get('family')} (Val Score: {self.best_val_score_:.4f})")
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
        """Predicts class labels for samples in X."""
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        X_arr, _ = self._prepare_data(X, is_train=False)
        X_arr = self._check_array_safe(X_arr)
        preds = np.asarray(self.best_estimator_.predict(X_arr))
        if hasattr(self, "_label_encoder_") and self._label_encoder_ is not None:
            return self.classes_[preds.astype(np.int64)]
        return preds

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predicts class probabilities for samples in X."""
        check_is_fitted(self, attributes=["is_fitted_", "best_estimator_"])
        X_arr, _ = self._prepare_data(X, is_train=False)
        X_arr = self._check_array_safe(X_arr)
        return self.best_estimator_.predict_proba(X_arr)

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
    ):
        self.base_pipelines = base_pipelines
        self.meta_learner = meta_learner
        self.dummy_columns = dummy_columns

    def _get_base_meta_features(self, X: np.ndarray) -> np.ndarray:
        cols = [np.asarray(pipe.predict(X), dtype=np.float64).reshape(-1, 1) for pipe in self.base_pipelines]
        return np.hstack(cols).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_feats = self._get_base_meta_features(X)
        try:
            preds = np.asarray(self.meta_learner.predict(meta_feats), dtype=np.float64)
            if np.all(np.isfinite(preds)):
                return preds
        except Exception as exc:
            logger.debug("Regression meta-learner predict failed, falling back to mean: %s", exc)
        return np.mean(meta_feats, axis=1)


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

    def fit(self, X: Any, y: Any) -> "AMDERegressor":
        fit_start_t = time.monotonic()
        start_timestamp_iso = utc_now_iso()

        if self.external_deadline_s is not None and fit_start_t >= self.external_deadline_s:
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
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if len(y_arr) != len(X):
            raise ValueError(f"X length ({len(X)}) does not match y length ({len(y_arr)}).")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Regression target y contains NaN or infinite values.")

        effective_budget = self._effective_time_budget()
        effective_seed = self._effective_seed()
        if self.metric not in ("r2", "neg_rmse", "neg_mae"):
            raise ValueError(f"Unsupported AMDERegressor metric {self.metric!r}; expected 'r2', 'neg_rmse', or 'neg_mae'.")

        if self.external_deadline_s is not None:
            hard_deadline = self.external_deadline_s
            total_budget_s = max(0.1, hard_deadline - fit_start_t)
        else:
            total_budget_s = effective_budget
            hard_deadline = fit_start_t + total_budget_s
        search_timeout = max(0.5, total_budget_s * 0.68)
        phase_t1 = time.monotonic()
        init_duration = phase_t1 - phase_t0

        # Phase 2: Data Prep (Duplicate-aware non-stratified split)
        phase_t0 = phase_t1
        if 0.0 < self.holdout_size < 0.5:
            X_dev_raw, X_test_raw, y_dev, y_test = _duplicate_aware_holdout_split(
                X, y_arr, test_size=self.holdout_size, random_state=effective_seed
            )
            self._holdout_data_ = (X_test_raw, y_test)
        else:
            X_dev_raw, y_dev = X, y_arr
            self._holdout_data_ = None
        self._holdout_opened_ = False

        val_ratio = min(0.40, max(0.10, self.val_size))
        train_idx, val_idx, split_info = duplicate_aware_train_val_split(
            X_dev_raw, y_dev, val_size=val_ratio, random_state=effective_seed, stratify=False
        )
        self.validation_split_info_ = split_info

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
        self.preprocessor_ = TabularPreprocessor()
        X_train = self.preprocessor_.fit_transform(X_train_raw, y=y_train)
        self.categorical_columns_ = self.preprocessor_.categorical_columns_
        self.numeric_columns_ = self.preprocessor_.numeric_columns_
        self.encoder_ = self.preprocessor_.encoder_
        X_val = self.preprocessor_.transform(X_val_raw)
        if not self.preprocessor_.high_cardinality_columns_:
            X_dev = np.empty((len(y_dev), X_train.shape[1]), dtype=np.float32)
            X_dev[train_idx] = X_train
            X_dev[val_idx] = X_val
        else:
            X_dev = self.preprocessor_.transform(X_dev_raw)
        self.n_features_in_ = int(self.preprocessor_.n_features_in_)
        self.n_encoded_features_ = int(X_train.shape[1])
        phase_t1 = time.monotonic()
        preprocessing_duration = phase_t1 - phase_t0

        # Phase 4: Search
        phase_t0 = phase_t1
        ledger_p = Path(self.ledger_path) if self.ledger_path else None
        self.engine_ = AMDE4Engine(
            n_features=self.n_encoded_features_,
            is_classification=False,
            seed=effective_seed,
            ledger_path=ledger_p,
            use_multi_fidelity=self.use_multi_fidelity,
            enable_controller=self.enable_controller,
            stacking_k=self.stacking_k,
            metric=self.metric,
        )
        budget = self.max_evaluations if self.max_evaluations is not None else max(80, int(effective_budget * 5))
        rem_for_search_and_final = max(0.2, hard_deadline - time.monotonic())
        effective_search_budget = min(search_timeout, max(0.25, rem_for_search_and_final * (0.52 if self.use_stacking else 0.72)))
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
            if self.pareto_frontier_:
                item = self.pareto_frontier_[0]
                self.incumbent_candidate_ = item.get("candidate") if isinstance(item, dict) else item
            else:
                self.incumbent_candidate_ = self.engine_.search_space.sample_random(self.engine_.rng)

        pipe_builder = StandardEvaluationPipeline(metric=self.metric, task_type="regression")
        fit_X, fit_y = (X_dev, y_dev) if self.refit_full else (X_train, y_train)
        self.n_samples_fit_ = len(fit_X)
        dummy_cols = getattr(self, "_dummy_columns_", None)
        self.is_stacking_active_ = False
        self.stacking_models_count_ = 1
        phase_t1 = time.monotonic()
        search_duration = phase_t1 - phase_t0

        # Phase 5: Dynamic Stacking Regressor (OOF KFold + RidgeCV)
        phase_t0 = phase_t1
        remaining_for_stacking = hard_deadline - time.monotonic()
        fit_build_errors: list[dict[str, Any]] = []
        if self.use_stacking and self.stacking_k > 1 and remaining_for_stacking >= 1.0 and len(fit_X) >= 15:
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
                    from sklearn.model_selection import KFold

                    n_folds = min(5, max(2, len(fit_X) // 10))
                    kf = KFold(n_splits=n_folds, shuffle=True, random_state=effective_seed)
                    oof_cols: list[np.ndarray] = []
                    valid_cands: list[Candidate] = []
                    for cand in diverse_cands:
                        rem_s = hard_deadline - time.monotonic() - 0.5
                        if rem_s <= 0.4:
                            break
                        oof_pred = np.zeros(len(fit_X), dtype=np.float64)
                        fold_ok = True
                        for tr_i, va_i in kf.split(fit_X):
                            p_fold = _build_and_fit_single_pipeline(
                                cand,
                                fit_X[tr_i],
                                fit_y[tr_i],
                                effective_seed,
                                pipe_builder,
                                dummy_cols,
                                timeout_seconds=max(0.3, rem_s / max(1, n_folds)),
                                errors_out=fit_build_errors,
                            )
                            if p_fold is None:
                                fold_ok = False
                                break
                            oof_pred[va_i] = np.asarray(p_fold.predict(fit_X[va_i]), dtype=np.float64)
                        if fold_ok and np.all(np.isfinite(oof_pred)):
                            oof_cols.append(oof_pred.reshape(-1, 1))
                            valid_cands.append(cand)

                    if len(valid_cands) >= 2:
                        final_pipes: list[_FittedAMDEPipeline] = []
                        kept_cols: list[np.ndarray] = []
                        for col, cand in zip(oof_cols, valid_cands):
                            rem_r = hard_deadline - time.monotonic() - 0.3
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
                                final_pipes.append(p_full)
                                kept_cols.append(col)
                        if len(final_pipes) >= 2:
                            meta_X = np.hstack(kept_cols)
                            meta_learner = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
                            meta_learner.fit(meta_X, fit_y)
                            self.best_estimator_ = DynamicStackingRegressor(
                                base_pipelines=final_pipes,
                                meta_learner=meta_learner,
                                dummy_columns=dummy_cols,
                            )
                            self.is_stacking_active_ = True
                            self.stacking_models_count_ = len(final_pipes)
                except Exception as stack_exc:
                    logger.warning("Regression stacking failed (%s), falling back to incumbent.", stack_exc)
        phase_t1 = time.monotonic()
        stacking_duration = phase_t1 - phase_t0

        # Phase 6: Incumbent refit fallback
        phase_t0 = phase_t1
        if not self.is_stacking_active_:
            rem_fit = max(0.4, hard_deadline - time.monotonic() - 0.2)
            incumbent_pipe = _build_and_fit_single_pipeline(
                self.incumbent_candidate_,
                fit_X,
                fit_y,
                effective_seed,
                pipe_builder,
                dummy_cols,
                timeout_seconds=rem_fit,
                errors_out=fit_build_errors,
            )
            if incumbent_pipe is None:
                from sklearn.impute import SimpleImputer
                from sklearn.linear_model import Ridge

                imp_fb = SimpleImputer(strategy="mean")
                r_fb = Ridge(alpha=1.0, random_state=effective_seed)
                X_imp = imp_fb.fit_transform(fit_X)
                r_fb.fit(X_imp, fit_y)
                incumbent_pipe = _FittedAMDEPipeline(
                    genome={"model": {"family": "linear"}, "preprocessing": {}},
                    estimator=r_fb,
                    imputer=imp_fb,
                    dummy_columns=dummy_cols,
                )
            self.best_estimator_ = incumbent_pipe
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
        X_arr, _ = self._prepare_data(X, is_train=False)
        X_arr = self._check_array_safe(X_arr)
        return np.asarray(self.best_estimator_.predict(X_arr), dtype=np.float64)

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
