"""Runnable AutoML System, Model-Only, and Foundation-Model adapters."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import time
import warnings
from pathlib import Path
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
    cpu0 = time.process_time()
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
    cpu_time_s = round(time.process_time() - cpu0, 4)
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
        metadata={"selected_config": best_cfg_name, "cpu_time_s": cpu_time_s},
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
        budget_protocol: str = "evaluation_budget",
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
        cpu0 = time.process_time()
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
            # Strict fairness & zero Beyond-IID leakage: fit ONLY on X_train, never on X_val.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_train, y_train)
            train_time_s = round(time.perf_counter() - t0, 4)

            val_pred, val_proba = _predict_with_proba(clf, X_val, task_type)
            t_inf0 = time.perf_counter()
            test_pred, test_proba = _predict_with_proba(clf, X_test, task_type)
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = round(time.process_time() - cpu0, 4)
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
                metadata={"cpu_time_s": cpu_time_s},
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
        budget_protocol: str = "evaluation_budget",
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
        cpu0 = time.process_time()
        automl = AutoML()
        try:
            task_str = "regression" if task_type == "regression" else "classification"
            metric = "rmse" if task_type == "regression" else ("roc_auc" if task_type == "binary" else "accuracy")
            flaml_max_iter = None if budget_protocol == "compute_budget" else max(2, int(max_evals))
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
                    max_iter=flaml_max_iter,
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
            cpu_time_s = round(time.process_time() - cpu0, 4)
            track_iter = getattr(automl, "_track_iter", None)
            n_flaml_iters = (
                (int(track_iter) + 1)
                if track_iter is not None
                else max(1, len(getattr(automl, "_config_history", {}) or {}))
            )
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
                eval_trials=n_flaml_iters,
                metadata={
                    "best_estimator": getattr(automl, "best_estimator", None),
                    "cpu_time_s": cpu_time_s,
                    "budget_protocol": budget_protocol,
                },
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
        budget_protocol: str = "evaluation_budget",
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
                    ("cat_default", cls(iterations=90, depth=6, learning_rate=0.08, random_seed=s, thread_count=workers, allow_writing_files=False, verbose=0)),
                    ("cat_reg5", cls(iterations=110, depth=5, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=s, thread_count=workers, allow_writing_files=False, verbose=0)),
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


class AutoGluonTabularAdapter:
    """Real adapter for installed AutoGluon TabularPredictor."""

    entrant_id = "autogluon_tabular"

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
        budget_protocol: str = "evaluation_budget",
    ) -> AutoMLFitResult:
        try:
            import pandas as pd
            from autogluon.tabular import TabularPredictor  # type: ignore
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
        cpu0 = time.process_time()
        cols = [f"f{i}" for i in range(X_train.shape[1])]
        df_tr = pd.DataFrame(X_train, columns=cols)
        df_tr["__target__"] = y_train
        df_va = pd.DataFrame(X_val, columns=cols)
        df_va["__target__"] = y_val
        df_te = pd.DataFrame(X_test, columns=cols)

        problem_type = "regression" if task_type == "regression" else ("binary" if task_type == "binary" else "multiclass")
        eval_metric = "root_mean_squared_error" if task_type == "regression" else ("roc_auc" if task_type == "binary" else "accuracy")

        try:
            excluded_types = None if importlib.util.find_spec("torch") is not None else ["NN_TORCH", "FASTAI"]
            with tempfile.TemporaryDirectory(prefix="amde_ag_") as tmpdir:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    predictor = TabularPredictor(
                        label="__target__",
                        problem_type=problem_type,
                        eval_metric=eval_metric,
                        path=str(Path(tmpdir) / "ag_models"),
                        verbosity=0,
                    ).fit(
                        train_data=df_tr,
                        tuning_data=df_va,
                        num_bag_folds=0,
                        num_stack_levels=0,
                        time_limit=max(4.0, float(time_budget_s)),
                        presets="medium_quality",
                        excluded_model_types=excluded_types,
                        num_cpus=max(1, int(max_workers)),
                        num_gpus=0,
                        verbosity=0,
                    )
                train_time_s = round(time.perf_counter() - t0, 4)

                val_pred = np.asarray(predictor.predict(df_va.drop(columns=["__target__"]), as_pandas=False))
                sorted_classes = list(np.unique(y_train))
                val_proba: Optional[np.ndarray] = None
                if task_type in ("binary", "multiclass"):
                    vp_df = predictor.predict_proba(df_va.drop(columns=["__target__"]), as_multiclass=True)
                    if all(c in vp_df.columns for c in sorted_classes):
                        vp_df = vp_df[sorted_classes]
                    val_proba = np.asarray(vp_df, dtype=np.float64)

                t_inf0 = time.perf_counter()
                test_pred = np.asarray(predictor.predict(df_te, as_pandas=False))
                test_proba: Optional[np.ndarray] = None
                if task_type in ("binary", "multiclass"):
                    tp_df = predictor.predict_proba(df_te, as_multiclass=True)
                    if all(c in tp_df.columns for c in sorted_classes):
                        tp_df = tp_df[sorted_classes]
                    test_proba = np.asarray(tp_df, dtype=np.float64)
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = round(time.process_time() - cpu0, 4)
                model_names = list(predictor.model_names())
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
                    eval_trials=max(1, len(model_names)),
                    metadata={"models": model_names, "cpu_time_s": cpu_time_s},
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


class TabPFNAdapter:
    """Real adapter for installed TabPFN foundation model."""

    entrant_id = "tabpfn_fm"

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
        budget_protocol: str = "evaluation_budget",
    ) -> AutoMLFitResult:
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor  # type: ignore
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
        cpu0 = time.process_time()
        try:
            est = (
                TabPFNRegressor(device="cpu", random_state=int(seed))
                if task_type == "regression"
                else TabPFNClassifier(device="cpu", random_state=int(seed))
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X_train, y_train)
            train_time_s = round(time.perf_counter() - t0, 4)
            val_pred, val_proba = _predict_with_proba(est, X_val, task_type)
            t_inf0 = time.perf_counter()
            test_pred, test_proba = _predict_with_proba(est, X_test, task_type)
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = round(time.process_time() - cpu0, 4)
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
                eval_trials=1,
                metadata={"cpu_time_s": cpu_time_s},
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            low = msg.lower()
            status = (
                "unavailable_external_access"
                if any(tok in low for tok in ("huggingface", "token", "offline", "connection", "download", "network"))
                else "failed"
            )
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status=status,
                train_time_s=round(time.perf_counter() - t0, 4),
                inference_time_s=0.0,
                peak_rss_mb=current_peak_rss_mb(),
                error=msg,
            )


class TPOTAutoMLAdapter:
    """Real adapter for installed TPOT evolutionary AutoML."""

    entrant_id = "tpot_automl"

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
        budget_protocol: str = "evaluation_budget",
    ) -> AutoMLFitResult:
        try:
            from tpot import TPOTClassifier, TPOTRegressor  # type: ignore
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
        cpu0 = time.process_time()
        try:
            cls = TPOTRegressor if task_type == "regression" else TPOTClassifier
            kwargs: dict[str, Any] = {
                "max_time_mins": max(0.05, float(time_budget_s) / 60.0),
                "generations": max(1, min(3, max_evals // 2)),
                "population_size": max(4, min(8, max_evals)),
                "random_state": int(seed),
                "n_jobs": max(1, int(max_workers)),
                "verbosity": 0,
            }
            try:
                est = cls(**kwargs)
            except TypeError:
                est = cls(max_time_secs=max(2, int(round(time_budget_s))), random_state=int(seed), n_jobs=max(1, int(max_workers)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X_train, y_train)
            train_time_s = round(time.perf_counter() - t0, 4)
            val_pred, val_proba = _predict_with_proba(est, X_val, task_type)
            t_inf0 = time.perf_counter()
            test_pred, test_proba = _predict_with_proba(est, X_test, task_type)
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = round(time.process_time() - cpu0, 4)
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
                metadata={"cpu_time_s": cpu_time_s},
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


class H2OAutoMLAdapter:
    """Real adapter for installed H2O AutoML (requires JVM)."""

    entrant_id = "h2o_automl"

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
        budget_protocol: str = "evaluation_budget",
    ) -> AutoMLFitResult:
        try:
            import h2o  # type: ignore
            from h2o.automl import H2OAutoML  # type: ignore
            import pandas as pd
        except ImportError as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                error=str(exc),
            )

        if shutil.which("java") is None:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="incompatible",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                error="Java runtime (`java`) not available for H2O AutoML.",
            )

        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            h2o.init(nthreads=max(1, int(max_workers)), max_mem_size="1G", verbose=False)
            cols = [f"f{i}" for i in range(X_train.shape[1])]
            df_tr = pd.DataFrame(X_train, columns=cols)
            df_tr["__target__"] = y_train
            df_va = pd.DataFrame(X_val, columns=cols)
            df_va["__target__"] = y_val
            df_te = pd.DataFrame(X_test, columns=cols)

            hf_tr = h2o.H2OFrame(df_tr)
            hf_va = h2o.H2OFrame(df_va)
            hf_te = h2o.H2OFrame(df_te)
            if task_type in ("binary", "multiclass"):
                hf_tr["__target__"] = hf_tr["__target__"].asfactor()
                hf_va["__target__"] = hf_va["__target__"].asfactor()

            aml = H2OAutoML(
                max_runtime_secs=max(2, int(round(time_budget_s))),
                max_models=max(2, int(max_evals)),
                seed=int(seed),
            )
            aml.train(x=cols, y="__target__", training_frame=hf_tr, validation_frame=hf_va)
            train_time_s = round(time.perf_counter() - t0, 4)

            val_pdf = aml.leader.predict(hf_va).as_data_frame()
            t_inf0 = time.perf_counter()
            test_pdf = aml.leader.predict(hf_te).as_data_frame()
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = round(time.process_time() - cpu0, 4)

            val_pred = np.asarray(val_pdf.iloc[:, 0])
            test_pred = np.asarray(test_pdf.iloc[:, 0])
            val_proba = np.asarray(val_pdf.iloc[:, 1:], dtype=np.float64) if (task_type in ("binary", "multiclass") and val_pdf.shape[1] > 1) else None
            test_proba = np.asarray(test_pdf.iloc[:, 1:], dtype=np.float64) if (task_type in ("binary", "multiclass") and test_pdf.shape[1] > 1) else None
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
                metadata={"cpu_time_s": cpu_time_s},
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
                h2o.cluster().shutdown(prompt=False)
            except Exception:
                pass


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
        budget_protocol: str = "evaluation_budget",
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
    if entrant_id == "autogluon_tabular":
        return AutoGluonTabularAdapter()
    if entrant_id == "tabpfn_fm":
        return TabPFNAdapter()
    if entrant_id == "tpot_automl":
        return TPOTAutoMLAdapter()
    if entrant_id == "h2o_automl":
        return H2OAutoMLAdapter()
    opt_map = {
        "auto_sklearn": "autosklearn",
        "tabicl_fm": "tabicl",
        "tabm_model": "tabm",
        "realmlp_pytabkit": "pytabkit",
    }
    if entrant_id in opt_map:
        return OptionalExternalAutoMLAdapter(entrant_id, opt_map[entrant_id])
    raise KeyError(f"Unknown AutoML entrant_id: {entrant_id!r}")
