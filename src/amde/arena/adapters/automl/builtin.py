"""Runnable AutoML System, Model-Only, and Foundation-Model adapters."""

from __future__ import annotations

import importlib.util
import time
import warnings
from typing import Any, Callable, Optional

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ...runners.resource_monitor import current_peak_rss_mb
from ...scoring.metrics import evaluate_predictions
from .base import AutoMLFitResult


def _predict_with_proba(est: Any, X: np.ndarray, task_type: str) -> tuple[np.ndarray, Optional[np.ndarray]]:
    preds = np.asarray(est.predict(X))
    proba: Optional[np.ndarray] = None
    if task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"):
        try:
            p = np.asarray(est.predict_proba(X), dtype=np.float64)
            if p.ndim == 2:
                proba = p
        except Exception:
            proba = None
    return preds, proba


def _bounded_model_search(
    *,
    entrant_id: str,
    build_candidates: Callable[[int, str, int], list[tuple[str, Any]]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    task_type: str,
    seed: int,
    time_budget_s: float,
    max_evals: int,
    max_workers: int,
) -> AutoMLFitResult:
    """Tune strictly on (X_train -> X_val) with fixed budget; evaluate winning model on X_test."""
    t0 = time.perf_counter()
    cands = build_candidates(int(seed), task_type, int(max_workers))[: max(1, int(max_evals))]

    best_score = float("-inf")
    best_model: Any = None
    best_val_pred: Optional[np.ndarray] = None
    best_val_proba: Optional[np.ndarray] = None
    best_cfg_name = "none"
    trials_run = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cfg_name, est in cands:
            if trials_run >= max(1, int(max_evals)):
                break
            if trials_run > 0 and (time.perf_counter() - t0) >= float(time_budget_s):
                break
            est.fit(X_train, y_train)
            trials_run += 1
            vp, vpr = _predict_with_proba(est, X_val, task_type)
            val_metrics = evaluate_predictions(task_type=task_type, y_true=y_val, y_pred=vp, y_proba=vpr)
            sc = float(val_metrics["primary_score"])
            if best_model is None or sc > best_score:
                best_score = sc
                best_model = est
                best_val_pred = vp
                best_val_proba = vpr
                best_cfg_name = cfg_name

    train_time_s = round(time.perf_counter() - t0, 4)
    if best_model is None:
        return AutoMLFitResult(
            entrant_id=entrant_id,
            status="timeout",
            train_time_s=train_time_s,
            inference_time_s=0.0,
            peak_rss_mb=current_peak_rss_mb(),
            eval_trials=trials_run,
            error="No candidate fit completed before budget exhaustion.",
        )

    t_inf0 = time.perf_counter()
    test_pred, test_proba = _predict_with_proba(best_model, X_test, task_type)
    inf_time_s = round(time.perf_counter() - t_inf0, 5)
    return AutoMLFitResult(
        entrant_id=entrant_id,
        status="ok",
        train_time_s=train_time_s,
        inference_time_s=inf_time_s,
        peak_rss_mb=current_peak_rss_mb(),
        y_val_pred=best_val_pred,
        y_val_proba=best_val_proba,
        y_test_pred=test_pred,
        y_test_proba=test_proba,
        eval_trials=trials_run,
        metadata={"selected_config": best_cfg_name},
    )


class AMDEv5ClassifierAdapter:
    """Adapter for production AMDE v5 AMDEClassifier (classification only)."""

    entrant_id = "amde_v5_classifier"

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
    ) -> AutoMLFitResult:
        if task_type == "regression":
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="unsupported_task",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=current_peak_rss_mb(),
                eval_trials=0,
                error="AMDEClassifier supports classification tasks only; regression is not supported.",
            )

        from amde.wrapper import AMDEClassifier

        t0 = time.perf_counter()
        clf = AMDEClassifier(
            time_budget_s=max(2, int(round(time_budget_s))),
            max_evaluations=max(2, int(max_evals)),
            seed=int(seed),
            val_size=0.20,
            holdout_size=0.0,
            refit_full=True,
            use_stacking=True,
            verbose=0,
        )
        try:
            X_tr_all = np.vstack([X_train, X_val])
            y_tr_all = np.concatenate([y_train, y_val])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_tr_all, y_tr_all)
            train_time_s = round(time.perf_counter() - t0, 4)

            val_pred, val_proba = _predict_with_proba(clf, X_val, task_type)
            t_inf0 = time.perf_counter()
            test_pred, test_proba = _predict_with_proba(clf, X_test, task_type)
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=current_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=max(1, int(max_evals)),
            )
        except Exception as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="failed",
                train_time_s=round(time.perf_counter() - t0, 4),
                inference_time_s=0.0,
                peak_rss_mb=current_peak_rss_mb(),
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            try:
                clf.close()
            except Exception:
                pass


class FLAMLAutoMLAdapter:
    """Adapter for installed Microsoft FLAML AutoML."""

    entrant_id = "flaml_automl"

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
    ) -> AutoMLFitResult:
        try:
            from flaml import AutoML  # type: ignore
        except ImportError as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                error=str(exc),
            )

        t0 = time.perf_counter()
        automl = AutoML()
        try:
            task_str = "regression" if task_type == "regression" else "classification"
            metric = "rmse" if task_type == "regression" else ("roc_auc" if task_type == "binary" else "accuracy")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                automl.fit(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    task=task_str,
                    metric=metric,
                    time_budget=max(2.0, float(time_budget_s)),
                    max_iter=max(2, int(max_evals)),
                    n_jobs=max(1, int(max_workers)),
                    seed=int(seed),
                    verbose=0,
                    estimator_list=["lgbm", "rf", "extra_tree", "xgboost"],
                )
            train_time_s = round(time.perf_counter() - t0, 4)
            val_pred, val_proba = _predict_with_proba(automl, X_val, task_type)
            t_inf0 = time.perf_counter()
            test_pred, test_proba = _predict_with_proba(automl, X_test, task_type)
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=current_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=int(max_evals),
                metadata={"best_estimator": getattr(automl, "best_estimator", None)},
            )
        except Exception as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="failed",
                train_time_s=round(time.perf_counter() - t0, 4),
                inference_time_s=0.0,
                peak_rss_mb=current_peak_rss_mb(),
                error=f"{type(exc).__name__}: {exc}",
            )


class ModelOnlyAdapter:
    """Adapter for single model families under equal bounded val tuning."""

    def __init__(self, entrant_id: str, family: str, pkg_name: Optional[str] = None) -> None:
        self.entrant_id = entrant_id
        self.family = family
        self.pkg_name = pkg_name

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
    ) -> AutoMLFitResult:
        if self.pkg_name and importlib.util.find_spec(self.pkg_name) is None:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                error=f"Package `{self.pkg_name}` not installed.",
            )

        def _cands(s: int, ttype: str, workers: int) -> list[tuple[str, Any]]:
            is_reg = ttype == "regression"
            if self.family == "lightgbm":
                from lightgbm import LGBMClassifier, LGBMRegressor  # type: ignore

                cls = LGBMRegressor if is_reg else LGBMClassifier
                return [
                    ("lgbm_default", cls(n_estimators=80, random_state=s, n_jobs=workers, verbosity=-1)),
                    ("lgbm_tuned_lr05", cls(n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=s, n_jobs=workers, verbosity=-1)),
                    ("lgbm_shallow", cls(n_estimators=100, learning_rate=0.08, num_leaves=15, random_state=s, n_jobs=workers, verbosity=-1)),
                ]
            if self.family == "xgboost":
                from xgboost import XGBClassifier, XGBRegressor  # type: ignore

                cls = XGBRegressor if is_reg else XGBClassifier
                return [
                    ("xgb_default", cls(n_estimators=80, tree_method="hist", random_state=s, n_jobs=workers, verbosity=0)),
                    ("xgb_lr05_d4", cls(n_estimators=120, learning_rate=0.05, max_depth=4, tree_method="hist", random_state=s, n_jobs=workers, verbosity=0)),
                    ("xgb_lr1_d6", cls(n_estimators=90, learning_rate=0.1, max_depth=6, tree_method="hist", random_state=s, n_jobs=workers, verbosity=0)),
                ]
            if self.family == "catboost":
                from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore

                cls = CatBoostRegressor if is_reg else CatBoostClassifier
                return [
                    ("cat_default", cls(iterations=90, depth=6, learning_rate=0.08, random_seed=s, thread_count=workers, verbose=0)),
                    ("cat_reg5", cls(iterations=110, depth=5, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=s, thread_count=workers, verbose=0)),
                ]
            if self.family == "random_forest":
                cls = RandomForestRegressor if is_reg else RandomForestClassifier
                return [
                    ("rf_100", cls(n_estimators=100, random_state=s, n_jobs=workers)),
                    ("rf_150_sqrt", cls(n_estimators=150, max_features="sqrt", random_state=s, n_jobs=workers)),
                ]
            if self.family == "extra_trees":
                cls = ExtraTreesRegressor if is_reg else ExtraTreesClassifier
                return [
                    ("et_100", cls(n_estimators=100, random_state=s, n_jobs=workers)),
                    ("et_150", cls(n_estimators=150, min_samples_leaf=2, random_state=s, n_jobs=workers)),
                ]
            if self.family == "hist_gbdt":
                cls = HistGradientBoostingRegressor if is_reg else HistGradientBoostingClassifier
                return [
                    ("hgb_default", cls(max_iter=80, random_state=s)),
                    ("hgb_lr05", cls(max_iter=120, learning_rate=0.05, random_state=s)),
                ]
            if self.family == "mlp":
                cls = MLPRegressor if is_reg else MLPClassifier
                return [
                    ("mlp_64_32", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler()), ("mlp", cls(hidden_layer_sizes=(64, 32), max_iter=180, random_state=s))])),
                    ("mlp_128", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler()), ("mlp", cls(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=180, random_state=s))])),
                ]
            raise ValueError(f"Unsupported model family: {self.family!r}")

        try:
            return _bounded_model_search(
                entrant_id=self.entrant_id,
                build_candidates=_cands,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                task_type=task_type,
                seed=seed,
                time_budget_s=time_budget_s,
                max_evals=max_evals,
                max_workers=max_workers,
            )
        except Exception as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="failed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=current_peak_rss_mb(),
                error=f"{type(exc).__name__}: {exc}",
            )


class OptionalExternalAutoMLAdapter:
    """Honest adapter for heavy external AutoML/Foundation libraries (never fakes results)."""

    def __init__(self, entrant_id: str, module_name: str) -> None:
        self.entrant_id = entrant_id
        self.module_name = module_name

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
    ) -> AutoMLFitResult:
        if importlib.util.find_spec(self.module_name) is None:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                error=f"Optional dependency `{self.module_name}` is not installed in this environment.",
            )
        return AutoMLFitResult(
            entrant_id=self.entrant_id,
            status="failed",
            train_time_s=0.0,
            inference_time_s=0.0,
            peak_rss_mb=0.0,
            error=f"Installed `{self.module_name}` execution requires dedicated optional runner configuration.",
        )


def build_automl_adapter(entrant_id: str) -> Any:
    """Instantiate an AutoML or Model-Only adapter by entrant_id."""
    if entrant_id == "amde_v5_classifier":
        return AMDEv5ClassifierAdapter()
    if entrant_id == "flaml_automl":
        return FLAMLAutoMLAdapter()
    model_map = {
        "lightgbm_model": ("lightgbm", "lightgbm"),
        "xgboost_model": ("xgboost", "xgboost"),
        "catboost_model": ("catboost", "catboost"),
        "random_forest_model": ("random_forest", None),
        "extra_trees_model": ("extra_trees", None),
        "hist_gbdt_model": ("hist_gbdt", None),
        "mlp_sklearn_model": ("mlp", None),
    }
    if entrant_id in model_map:
        fam, pkg = model_map[entrant_id]
        return ModelOnlyAdapter(entrant_id, fam, pkg)
    opt_map = {
        "autogluon_tabular": "autogluon",
        "auto_sklearn": "autosklearn",
        "h2o_automl": "h2o",
        "tpot_automl": "tpot",
        "tabpfn_fm": "tabpfn",
        "tabicl_fm": "tabicl",
        "tabm_model": "tabm",
        "realmlp_pytabkit": "pytabkit",
    }
    if entrant_id in opt_map:
        return OptionalExternalAutoMLAdapter(entrant_id, opt_map[entrant_id])
    raise KeyError(f"Unknown AutoML entrant_id: {entrant_id!r}")
