"""AMDE 4.0 Standardized Candidate Evaluation Engine.

Implements a 10-phase isolated evaluation pipeline:
1. Contract validation
2. Data subsampling (governed by FidelityLevel)
3. Preprocessor fitting (strictly on training split)
4. Preprocessor transformation (train and validation splits)
5. Model construction (from typed candidate genome)
6. Model training (with iteration limits)
7. Validation inference and latency measurement
8. Peak memory and resource telemetry
9. Metric aggregation (Accuracy, Macro F1, Balanced Accuracy)
10. Failure classification and result formulation
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Tuple
import warnings

from amde._native_runtime import preload_lightgbm_runtime

# This module is also a public entry point; keep its direct import safe on Windows.
_LIGHTGBM_RUNTIME_PRELOAD_ERROR = preload_lightgbm_runtime()

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

logger = logging.getLogger(__name__)

from amde.core.contracts import EvaluationRequest, EvaluationResult, FidelityLevel
from amde.core.errors import EvaluationError, EvaluationTimeoutError, SearchSpaceError


def build_logistic_regression(
    *,
    c_val: float = 1.0,
    penalty: Optional[str] = "l2",
    max_iter: int = 200,
    random_state: int = 42,
    solver: str = "lbfgs",
    **extra: Any,
) -> LogisticRegression:
    """Build LogisticRegression with sklearn <1.10 (`C`) vs >=1.10 (`alpha`) compatibility."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    eff_c = max(1e-12, float(c_val))
    is_unreg = penalty in ("none", None)
    if "alpha" in params:
        alpha_val = 0.0 if is_unreg else 1.0 / eff_c
        return LogisticRegression(
            alpha=alpha_val,
            max_iter=max_iter,
            random_state=random_state,
            solver=solver,
            **extra,
        )
    c_arg = 1e6 if is_unreg else eff_c
    return LogisticRegression(
        C=c_arg,
        max_iter=max_iter,
        random_state=random_state,
        solver=solver,
        **extra,
    )


def _isolated_worker_entry(pipe, pipeline_inst, req, X_tr, y_tr, X_v, y_v):
    """Entry point for out-of-process candidate evaluation."""
    try:
        res = pipeline_inst._execute_internal(req, X_tr, y_tr, X_v, y_v)
        pipe.send(res.to_dict())
    except Exception as exc:
        pipe.send({"error": str(exc), "status": "failed"})
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _get_lgbm_classifier() -> Any:
    """Imports LGBMClassifier with automated runtime discovery of bundled OpenMP."""
    preload_error = preload_lightgbm_runtime()
    if preload_error:
        raise EvaluationError(preload_error)
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier
    except OSError:
        # Fallback: attempt to link bundled libgomp from torch or common site-packages
        try:
            import ctypes
            import torch
            gomp_path = Path(torch.__file__).parent / "lib" / "libgomp.so.1"
            if gomp_path.exists():
                ctypes.CDLL(str(gomp_path), mode=ctypes.RTLD_GLOBAL)
                import lightgbm as lgb
                return lgb.LGBMClassifier
        except Exception:
            pass
        raise
    except ImportError:
        raise EvaluationError("lightgbm is required for model family 'lgbm'. Please install lightgbm.")


def _get_xgb_classifier() -> Any:
    """Imports XGBClassifier with informative error message."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except ImportError:
        raise EvaluationError("xgboost is required for model family 'xgboost'. Please install xgboost.")


def _get_catboost_classifier() -> Any:
    """Imports CatBoostClassifier with informative error message."""
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier
    except ImportError:
        raise EvaluationError("catboost is required for model family 'catboost'. Please install catboost.")


def _get_lgbm_regressor() -> Any:
    """Imports LGBMRegressor with automated runtime discovery of bundled OpenMP."""
    preload_error = preload_lightgbm_runtime()
    if preload_error:
        raise EvaluationError(preload_error)
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor
    except OSError:
        try:
            import ctypes
            import torch
            gomp_path = Path(torch.__file__).parent / "lib" / "libgomp.so.1"
            if gomp_path.exists():
                ctypes.CDLL(str(gomp_path), mode=ctypes.RTLD_GLOBAL)
                import lightgbm as lgb
                return lgb.LGBMRegressor
        except Exception:
            pass
        raise
    except ImportError:
        raise EvaluationError("lightgbm is required for model family 'lgbm'. Please install lightgbm.")


def _get_xgb_regressor() -> Any:
    """Imports XGBRegressor with informative error message."""
    try:
        from xgboost import XGBRegressor
        return XGBRegressor
    except ImportError:
        raise EvaluationError("xgboost is required for model family 'xgboost'. Please install xgboost.")


def _get_catboost_regressor() -> Any:
    """Imports CatBoostRegressor with informative error message."""
    try:
        from catboost import CatBoostRegressor
        return CatBoostRegressor
    except ImportError:
        raise EvaluationError("catboost is required for model family 'catboost'. Please install catboost.")


class StandardEvaluationPipeline:
    """Production evaluation pipeline guaranteeing strict data isolation and resource tracking."""

    # Evaluator protocol specification version (hardened in 4.0.1 for out-of-process isolation).
    # Note: amde.__version__ tracks the top-level Python distribution package (4.0.2).
    VERSION: str = "4.0.1"

    def __init__(self, metric: str = "balanced_accuracy", task_type: str = "classification"):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"Unsupported task_type: {task_type!r}")
        self.task_type = task_type
        if task_type == "regression" and metric == "balanced_accuracy":
            self.metric = "r2"
        else:
            self.metric = metric

    def _failure_primary_metric(self) -> float:
        return -float("inf") if self.task_type == "regression" else 0.0

    def _empty_failure_metrics(self) -> dict[str, float]:
        if self.task_type == "regression":
            return {"r2": -float("inf"), "rmse": float("inf"), "mae": float("inf"), "neg_rmse": -float("inf"), "neg_mae": -float("inf")}
        return {"accuracy": 0.0, "macro_f1": 0.0, "balanced_accuracy": 0.0}

    @staticmethod
    def _measure_rss_mb() -> float:
        """Measures actual process resident set size (RSS) in megabytes."""
        try:
            import psutil
            return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
        except Exception:
            try:
                import resource
                return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
            except Exception:
                return 0.0

    @staticmethod
    def _measure_gpu_mb() -> Optional[float]:
        """Queries allocated GPU memory if PyTorch and CUDA are active."""
        try:
            import torch
            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        except Exception:
            pass
        return None

    def execute(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        isolated: bool = False,
    ) -> EvaluationResult:
        """Executes candidate evaluation across the 10 standardized phases.

        When isolated=True, or when a blocking model family runs under a tight deadline on
        non-trivial sample sizes, dispatches to an out-of-process worker for hard OS kill enforcement.
        """
        fam = request.candidate.genome.get("model", {}).get("family", "")
        ens_t = request.candidate.genome.get("model", {}).get("ensemble_type", "")
        blocking_family = fam in ("kernel_svc", "kernel_ridge", "mlp") or (
            fam == "tree_ensemble" and ens_t == "gradient_boosting"
        )
        should_isolate = bool(
            isolated
            or (
                blocking_family
                and len(X_train) >= 1000
                and float(request.timeout_seconds) <= 15.0
            )
        )
        if should_isolate:
            return self.execute_isolated(request, X_train, y_train, X_val, y_val)
        return self._execute_internal(request, X_train, y_train, X_val, y_val)

    def execute_isolated(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> EvaluationResult:
        """Executes candidate evaluation in an isolated worker process with hard OS deadline enforcement."""
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)

        proc = ctx.Process(
            target=_isolated_worker_entry,
            args=(child_conn, self, request, X_train, y_train, X_val, y_val),
            name=f"amde-eval-{request.candidate.canonical_hash[:8]}",
        )

        start_time = time.perf_counter()
        proc.start()
        child_conn.close()

        deadline = start_time + max(0.1, request.timeout_seconds)
        result_dict = None

        while time.perf_counter() < deadline:
            if parent_conn.poll(0.05):
                try:
                    result_dict = parent_conn.recv()
                except (EOFError, BrokenPipeError):
                    pass
                break
            if not proc.is_alive():
                # Process exited; check if output is buffered in pipe
                if parent_conn.poll(0.1):
                    try:
                        result_dict = parent_conn.recv()
                    except (EOFError, BrokenPipeError):
                        pass
                break

        elapsed = time.perf_counter() - start_time

        # Check if result is missing (deadline exceeded or crash)
        if result_dict is None:
            if proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=0.5)
                except Exception:
                    pass
                if proc.is_alive():
                    try:
                        proc.kill()
                        proc.join(timeout=0.5)
                    except Exception:
                        pass
            parent_conn.close()
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="timeout",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(elapsed, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                evaluator_version=self.VERSION,
                error_message=f"Hard process timeout ({request.timeout_seconds}s) exceeded; worker terminated.",
            )

        parent_conn.close()
        proc.join(timeout=1.0)

        if result_dict and result_dict.get("status") == "completed":
            return EvaluationResult(
                request_id=result_dict["request_id"],
                candidate_hash=result_dict["candidate_hash"],
                status="completed",
                primary_metric=result_dict["primary_metric"],
                metrics=result_dict["metrics"],
                fidelity=request.fidelity,
                train_duration_seconds=result_dict["train_duration_seconds"],
                inference_latency_ms=result_dict["inference_latency_ms"],
                peak_memory_mb=result_dict["peak_memory_mb"],
                gpu_memory_mb=result_dict.get("gpu_memory_mb"),
                evaluator_version=result_dict.get("evaluator_version", self.VERSION),
            )
        elif result_dict and "error" in result_dict:
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(elapsed, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                evaluator_version=self.VERSION,
                error_message=result_dict.get("error", "Unknown worker error"),
            )
        else:
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(elapsed, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                evaluator_version=self.VERSION,
                error_message="Worker process exited unexpectedly without result payload",
            )

    def _execute_internal(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> EvaluationResult:
        """Internal execution of candidate evaluation across the 10 standardized phases."""
        start_time = time.perf_counter()
        c_hash = request.candidate.canonical_hash
        genome = request.candidate.genome

        try:
            # 1. Contract Validation
            if len(X_train) == 0 or len(X_val) == 0:
                raise EvaluationError("Empty training or validation partition provided")

            # 2. Fidelity Subsampling
            subsample_ratio = request.fidelity.subsample_ratio
            if subsample_ratio < 1.0:
                n_sub = max(10, int(len(X_train) * subsample_ratio))
                rng = np.random.RandomState(request.seed)
                sub_indices = rng.choice(len(X_train), size=n_sub, replace=False)
                X_tr = X_train[sub_indices]
                y_tr = y_train[sub_indices]
            else:
                X_tr = X_train
                y_tr = y_train

            # 3 & 4. Preprocessing fitted STRICTLY on X_tr (Isolated Preprocess)
            X_tr_proc, X_val_proc = self._preprocess(genome.get("preprocessing", {}), X_tr, y_tr, X_val)

            # 5. Model Construction with budget-aware caps & multi-core parallelism
            model_spec = genome.get("model", {})
            eff_n_jobs = min(6, max(1, os.cpu_count() or 1))
            model = self._build_model(
                model_spec,
                request.fidelity,
                request.seed,
                timeout_seconds=float(request.timeout_seconds),
                n_samples=len(X_tr_proc),
                n_jobs_override=eff_n_jobs,
            )

            # 6. Training with actual process memory monitoring and deadline watchdog
            rss_before = self._measure_rss_mb()
            train_t0 = time.perf_counter()
            fit_deadline = time.monotonic() + max(0.25, float(request.timeout_seconds))
            fam = model_spec.get("family", "")

            conv_msgs: list[str] = []
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                if fam == "lgbm":
                    def _lgbm_deadline_cb(env: Any) -> None:
                        if time.monotonic() >= fit_deadline:
                            import lightgbm as lgb
                            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
                    try:
                        model.fit(
                            X_tr_proc,
                            y_tr,
                            callbacks=[_lgbm_deadline_cb],
                        )
                    except Exception as exc:
                        if "EarlyStopException" not in type(exc).__name__:
                            raise
                        if not hasattr(model, "booster_"):
                            raise EvaluationTimeoutError(f"LGBM terminated before completing 1st tree (timeout={request.timeout_seconds:.2f}s)")
                else:
                    model.fit(X_tr_proc, y_tr)
            for w in caught_warnings:
                if issubclass(w.category, ConvergenceWarning):
                    conv_msgs.append(str(w.message))
                else:
                    warnings.warn(w.message, w.category, stacklevel=2)

            fit_diagnostics: dict[str, Any] = {}
            if conv_msgs or hasattr(model, "n_iter_"):
                raw_n_iter = getattr(model, "n_iter_", 0)
                try:
                    n_iter_val = int(np.max(raw_n_iter))
                except Exception:
                    n_iter_val = int(raw_n_iter) if raw_n_iter is not None else 0
                raw_max_iter = getattr(model, "max_iter", None)
                fit_diagnostics = {
                    "model_family": fam,
                    "converged": len(conv_msgs) == 0,
                    "convergence_warnings": conv_msgs,
                    "n_iter": n_iter_val,
                    "max_iter": int(raw_max_iter) if raw_max_iter is not None else None,
                }

            train_duration = time.perf_counter() - train_t0
            rss_after = self._measure_rss_mb()

            if train_duration > max(float(request.timeout_seconds) + 0.15, float(request.timeout_seconds) * 1.05):
                raise EvaluationTimeoutError(f"Training duration ({train_duration:.2f}s) exceeded timeout ({request.timeout_seconds}s)")

            # 7. Validation Inference & Latency Measurement
            inf_t0 = time.perf_counter()
            y_pred = model.predict(X_val_proc)
            inf_duration = time.perf_counter() - inf_t0
            inf_latency_ms = (inf_duration / max(1, len(X_val))) * 1000.0 * 100.0  # ms per 100 samples

            # 8. Memory Telemetry: measure actual peak resident set size (RSS)
            peak_memory_mb = max(rss_before, rss_after)
            gpu_memory_mb = self._measure_gpu_mb()

            # 9. Metric Aggregation
            primary_metric_name = getattr(request, "primary_metric_name", self.metric)
            if self.task_type == "regression":
                r2 = float(r2_score(y_val, y_pred))
                rmse = float(math.sqrt(mean_squared_error(y_val, y_pred)))
                mae = float(mean_absolute_error(y_val, y_pred))
                metrics = {
                    "r2": round(r2, 5),
                    "rmse": round(rmse, 5),
                    "mae": round(mae, 5),
                    "neg_rmse": round(-rmse, 5),
                    "neg_mae": round(-mae, 5),
                    "inference_latency_ms": round(inf_latency_ms, 3),
                    "memory_mb": peak_memory_mb,
                }
                if gpu_memory_mb is not None:
                    metrics["gpu_memory_mb"] = gpu_memory_mb
                if primary_metric_name == "neg_rmse":
                    primary_val = round(-rmse, 5)
                elif primary_metric_name == "neg_mae":
                    primary_val = round(-mae, 5)
                else:
                    primary_val = round(r2, 5)
            else:
                acc = float(accuracy_score(y_val, y_pred))
                f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
                bal_acc = float(balanced_accuracy_score(y_val, y_pred))

                metrics = {
                    "accuracy": round(acc, 5),
                    "macro_f1": round(f1, 5),
                    "balanced_accuracy": round(bal_acc, 5),
                    "inference_latency_ms": round(inf_latency_ms, 3),
                    "memory_mb": peak_memory_mb,
                }
                if gpu_memory_mb is not None:
                    metrics["gpu_memory_mb"] = gpu_memory_mb

                if primary_metric_name == "balanced_accuracy":
                    primary_val = round(bal_acc, 5)
                elif primary_metric_name == "accuracy":
                    primary_val = round(acc, 5)
                elif primary_metric_name in ("macro_f1", "f1_macro", "f1"):
                    primary_val = round(f1, 5)
                else:
                    primary_val = round(bal_acc, 5)

            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=c_hash,
                status="completed",
                primary_metric=primary_val,
                metrics=metrics,
                fidelity=request.fidelity,
                train_duration_seconds=round(train_duration, 4),
                inference_latency_ms=round(inf_latency_ms, 3),
                peak_memory_mb=peak_memory_mb,
                gpu_memory_mb=gpu_memory_mb,
                evaluator_version=self.VERSION,
                diagnostics=fit_diagnostics,
            )

        except EvaluationTimeoutError as exc:
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=c_hash,
                status="timeout",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(time.perf_counter() - start_time, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                evaluator_version=self.VERSION,
                error_message=str(exc),
            )
        except Exception as exc:
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=c_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(time.perf_counter() - start_time, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                evaluator_version=self.VERSION,
                error_message=f"{type(exc).__name__}: {str(exc)}",
            )

    def _preprocess(
        self, prep_spec: Mapping[str, Any], X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fits preprocessing strictly on training data and transforms both splits."""
        X_t = np.array(X_tr, dtype=np.float32, copy=True)
        X_v = np.array(X_val, dtype=np.float32, copy=True)

        # 1. Imputer
        imputer_type = prep_spec.get("imputer", "none")
        if imputer_type in ("mean", "median"):
            imp = SimpleImputer(strategy=imputer_type)
            X_t = imp.fit_transform(X_t)
            X_v = imp.transform(X_v)

        # 2. Scaler
        scaler_type = prep_spec.get("scaler", "none")
        if scaler_type == "standard":
            scaler = StandardScaler()
            X_t = scaler.fit_transform(X_t)
            X_v = scaler.transform(X_v)
        elif scaler_type == "robust":
            scaler = RobustScaler()
            X_t = scaler.fit_transform(X_t)
            X_v = scaler.transform(X_v)
        elif scaler_type == "minmax":
            scaler = MinMaxScaler()
            X_t = scaler.fit_transform(X_t)
            X_v = scaler.transform(X_v)

        # 3. Feature Selection (skip zero-variance constant columns before univariate scoring)
        if prep_spec.get("feature_selection") == "select_k_best":
            k = min(X_t.shape[1], max(1, int(prep_spec.get("k_features", X_t.shape[1]))))
            variances = np.var(X_t, axis=0)
            non_const = np.isfinite(variances) & (variances > 1e-12)
            n_non_const = int(np.sum(non_const))
            if n_non_const == 0:
                X_t = X_t[:, :k]
                X_v = X_v[:, :k]
            elif n_non_const <= k:
                X_t = X_t[:, non_const]
                X_v = X_v[:, non_const]
            else:
                score_fn = f_regression if self.task_type == "regression" else f_classif
                selector = SelectKBest(score_func=score_fn, k=k)
                # Exact fits can produce an infinite F score; contain that
                # expected division by zero without hiding other warnings.
                with np.errstate(divide="ignore"):
                    X_t = selector.fit_transform(X_t[:, non_const], y_tr)
                X_v = selector.transform(X_v[:, non_const])

        return X_t, X_v

    def _build_model(
        self,
        model_spec: Mapping[str, Any],
        fidelity: FidelityLevel,
        seed: int,
        *,
        timeout_seconds: Optional[float] = None,
        n_samples: Optional[int] = None,
        n_jobs_override: Optional[int] = None,
    ) -> BaseEstimator:
        """Constructs a budget- and scale-aware estimator conforming to the candidate genome."""
        family = model_spec.get("family", "linear")
        max_iter = fidelity.max_iterations
        if n_samples is not None and n_samples < 3000:
            eff_n_jobs = 1
        else:
            eff_n_jobs = int(n_jobs_override) if n_jobs_override is not None else min(4, max(1, os.cpu_count() or 1))
        tight_budget = timeout_seconds is not None and timeout_seconds < 10.0
        large_data = n_samples is not None and n_samples > 10000
        very_large_budget_tight = (
            timeout_seconds is not None
            and n_samples is not None
            and n_samples > 200000
            and timeout_seconds < 60.0
        )

        if family == "mlp":
            hidden_widths = tuple(model_spec.get("hidden_widths", (32,)))
            activation = model_spec.get("activation", "relu")
            if activation not in ("relu", "tanh", "logistic", "identity"):
                raise EvaluationError(f"Unsupported activation: {activation}")

            optimizer = model_spec.get("optimizer", "adam")
            extra_mlp_kwargs: dict[str, Any] = {}
            if optimizer in ("adam", "adamw"):
                solver = "adam"
            elif optimizer == "sgd_momentum":
                solver = "sgd"
                extra_mlp_kwargs["momentum"] = 0.9
                extra_mlp_kwargs["nesterovs_momentum"] = True
            elif optimizer == "lbfgs":
                solver = "lbfgs"
            else:
                solver = "adam"

            mlp_iters = min(max_iter, 15) if (tight_budget or large_data) else max_iter
            if tight_budget:
                hidden_widths = tuple(min(64, int(w)) for w in hidden_widths[:2])
                if solver == "lbfgs":
                    solver = "adam"
            lr = float(model_spec.get("learning_rate", 0.01))
            wd = float(model_spec.get("weight_decay", 1e-4))
            if self.task_type == "regression":
                return MLPRegressor(
                    hidden_layer_sizes=hidden_widths,
                    activation=activation,
                    solver=solver,
                    learning_rate_init=lr,
                    alpha=wd,
                    max_iter=mlp_iters,
                    random_state=seed,
                    early_stopping=False,
                    **extra_mlp_kwargs,
                )
            return MLPClassifier(
                hidden_layer_sizes=hidden_widths,
                activation=activation,
                solver=solver,
                learning_rate_init=lr,
                alpha=wd,
                max_iter=mlp_iters,
                random_state=seed,
                early_stopping=False,
                **extra_mlp_kwargs,
            )

        elif family == "tree_ensemble":
            ensemble_type = model_spec.get("ensemble_type", "random_forest")
            n_est = int(model_spec.get("n_estimators", 50))
            if fidelity.rung_id == 0:
                n_est = max(10, n_est // 3)
            elif tight_budget and large_data:
                n_est = min(n_est, max(15, int((timeout_seconds or 5.0) * 10)))
            max_d = int(model_spec.get("max_depth", 5))
            min_split = int(model_spec.get("min_samples_split", 2))

            if ensemble_type == "hist_gradient_boosting" or (ensemble_type == "gradient_boosting" and (large_data or (n_samples or 0) > 3000 or tight_budget)):
                if self.task_type == "regression":
                    return HistGradientBoostingRegressor(max_iter=n_est, max_depth=max_d, random_state=seed)
                return HistGradientBoostingClassifier(
                    max_iter=n_est,
                    max_depth=max_d,
                    random_state=seed,
                )
            elif ensemble_type == "gradient_boosting":
                if self.task_type == "regression":
                    return GradientBoostingRegressor(
                        n_estimators=min(n_est, 100),
                        max_depth=max_d,
                        min_samples_split=min_split,
                        random_state=seed,
                    )
                return GradientBoostingClassifier(
                    n_estimators=min(n_est, 100),
                    max_depth=max_d,
                    min_samples_split=min_split,
                    random_state=seed,
                )
            else:
                if self.task_type == "regression":
                    return RandomForestRegressor(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_split=min_split,
                        random_state=seed,
                        n_jobs=eff_n_jobs,
                    )
                return RandomForestClassifier(
                    n_estimators=n_est,
                    max_depth=max_d,
                    min_samples_split=min_split,
                    random_state=seed,
                    n_jobs=eff_n_jobs,
                )

        elif family == "linear":
            c_val = float(model_spec.get("C", 1.0))
            penalty = model_spec.get("penalty", "l2")
            if self.task_type == "regression":
                alpha_val = 1e-6 if penalty == "none" else 1.0 / max(1e-4, c_val)
                return Ridge(alpha=alpha_val, random_state=seed)
            return build_logistic_regression(
                c_val=c_val,
                penalty=penalty,
                max_iter=min(max_iter, 100) if (tight_budget and large_data) else max_iter,
                random_state=seed,
                solver="lbfgs",
            )

        elif family == "lgbm":
            n_est = int(model_spec.get("n_estimators", 50))
            if fidelity.rung_id == 0:
                n_est = max(10, n_est // 3)
            elif tight_budget and large_data:
                n_est = min(n_est, max(20, int((timeout_seconds or 5.0) * 15)))
            max_d = int(model_spec.get("max_depth", 5))
            lr = float(model_spec.get("learning_rate", 0.1))
            num_leaves = int(model_spec.get("num_leaves", 31))
            subsample = float(model_spec.get("subsample", 1.0))
            subsample_freq = 1 if subsample < 1.0 else 0
            LGBMCls = _get_lgbm_regressor() if self.task_type == "regression" else _get_lgbm_classifier()
            return LGBMCls(
                n_estimators=n_est,
                max_depth=max_d,
                learning_rate=lr,
                num_leaves=num_leaves,
                subsample=subsample,
                subsample_freq=subsample_freq,
                random_state=seed,
                n_jobs=eff_n_jobs,
                verbose=-1,
            )

        elif family == "xgboost":
            n_est = int(model_spec.get("n_estimators", 50))
            if fidelity.rung_id == 0:
                n_est = max(10, n_est // 3)
            elif very_large_budget_tight:
                n_est = min(n_est, max(60, int((timeout_seconds or 30.0) * 2.1)))
            elif tight_budget and large_data:
                n_est = min(n_est, max(20, int((timeout_seconds or 5.0) * 15)))
            max_d = int(model_spec.get("max_depth", 5))
            lr = float(model_spec.get("learning_rate", 0.1))
            subsample = float(model_spec.get("subsample", 1.0))
            colsample_bytree = float(model_spec.get("colsample_bytree", 1.0))
            if self.task_type == "regression":
                XGBReg = _get_xgb_regressor()
                return XGBReg(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=lr,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=eff_n_jobs,
                    objective="reg:squarederror",
                    verbosity=0,
                )
            XGBClassifier = _get_xgb_classifier()
            return XGBClassifier(
                n_estimators=n_est,
                max_depth=max_d,
                learning_rate=lr,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                tree_method="hist",
                random_state=seed,
                n_jobs=eff_n_jobs,
                eval_metric="logloss",
                verbosity=0,
            )

        elif family == "catboost":
            iters = int(model_spec.get("iterations", model_spec.get("n_estimators", 50)))
            if fidelity.rung_id == 0:
                iters = max(10, iters // 3)
            elif tight_budget and large_data:
                iters = min(iters, max(20, int((timeout_seconds or 5.0) * 15)))
            depth = int(model_spec.get("depth", model_spec.get("max_depth", 5)))
            lr = float(model_spec.get("learning_rate", 0.1))
            l2_reg = float(model_spec.get("l2_leaf_reg", 3.0))
            if self.task_type == "regression":
                CatBoostRegressor = _get_catboost_regressor()
                return CatBoostRegressor(
                    iterations=iters,
                    depth=depth,
                    learning_rate=lr,
                    l2_leaf_reg=l2_reg,
                    random_seed=seed,
                    thread_count=eff_n_jobs,
                    allow_writing_files=False,
                    verbose=False,
                )
            CatBoostClassifier = _get_catboost_classifier()
            return CatBoostClassifier(
                iterations=iters,
                depth=depth,
                learning_rate=lr,
                l2_leaf_reg=l2_reg,
                random_seed=seed,
                thread_count=eff_n_jobs,
                allow_writing_files=False,
                verbose=False,
            )

        elif family in ("kernel_svc", "kernel_ridge"):
            if family == "kernel_ridge":
                warnings.warn(
                    "Model family 'kernel_ridge' is a deprecated misleading alias for 'kernel_svc' "
                    "(maps to sklearn.svm.SVC with C=1/alpha, not KernelRidge regression).",
                    DeprecationWarning,
                    stacklevel=2,
                )
            c_val = 1.0 / max(1e-4, float(model_spec.get("alpha", 1.0)))
            kernel = model_spec.get("kernel", "rbf")
            gamma = float(model_spec.get("gamma", 1.0))
            svc_max_iter = min(max_iter * 20, 400 if (tight_budget or large_data) else 1000)
            if self.task_type == "regression":
                return SVR(C=c_val, kernel=kernel, gamma=gamma, max_iter=svc_max_iter)
            return SVC(
                C=c_val,
                kernel=kernel,
                gamma=gamma,
                max_iter=svc_max_iter,
                random_state=seed,
            )

        else:
            raise SearchSpaceError(f"Unsupported model family: {family}")

    def _estimate_param_count(self, model: Any) -> int:
        """Estimates parameter count of the fitted model for memory telemetry."""
        if hasattr(model, "coef_"):
            return int(model.coef_.size)
        elif hasattr(model, "estimators_"):
            return sum(tree.tree_.node_count for tree in model.estimators_)
        elif hasattr(model, "coefs_"):
            return sum(w.size for w in model.coefs_)
        elif hasattr(model, "booster_"):
            try:
                num_trees = model.booster_.num_trees()
                leaves_per_tree = getattr(model, "num_leaves", 31)
                return int(num_trees * leaves_per_tree)
            except Exception:
                return 1000
        elif hasattr(model, "get_booster"):
            try:
                booster = model.get_booster()
                return int(getattr(model, "n_estimators", 50) * 31)
            except Exception:
                return 1000
        elif hasattr(model, "tree_count_"):
            try:
                return int(model.tree_count_ * 32)
            except Exception:
                return 1000
        return 100
