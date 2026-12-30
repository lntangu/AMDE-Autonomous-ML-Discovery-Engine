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
import threading
import time
from typing import Any, Mapping, Optional, Tuple
import warnings

from amde._native_runtime import preload_lightgbm_runtime

# This module is also a public entry point; keep its direct import safe on Windows/Linux.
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
from sklearn.compose import TransformedTargetRegressor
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
from amde.models.capabilities import (
    cpu_only_capability_scope,
    get_backend_capabilities,
    query_nvidia_smi_telemetry,
    resolve_backend_capability,
)

_VALID_DEVICES = ("cpu", "auto", "gpu", "hybrid")


def _validate_device(device: str) -> str:
    norm = str(device).strip().lower()
    if norm not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device mode {device!r}; expected one of {_VALID_DEVICES}.")
    return norm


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


def _isolated_worker_entry(data_pipe, res_pipe, pipeline_inst, req, device: str = "cpu"):
    """Entry point for out-of-process candidate evaluation."""
    try:
        X_tr, y_tr, X_v, y_v = data_pipe.recv()
        res = pipeline_inst._execute_internal(req, X_tr, y_tr, X_v, y_v, device=device)
        res_pipe.send(res.to_dict())
    except Exception as exc:
        try:
            res_pipe.send({"error": str(exc), "status": "failed"})
        except Exception:
            pass
    finally:
        for conn in (data_pipe, res_pipe):
            try:
                conn.close()
            except Exception:
                pass


def _get_lgbm_classifier() -> Any:
    """Imports LGBMClassifier after ensuring OpenMP runtime preload safety."""
    preload_error = preload_lightgbm_runtime()
    if preload_error:
        raise EvaluationError(preload_error)
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier
    except OSError as exc:
        raise EvaluationError(f"LightGBM failed to load native library: {exc}") from exc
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
    """Imports LGBMRegressor after ensuring OpenMP runtime preload safety."""
    preload_error = preload_lightgbm_runtime()
    if preload_error:
        raise EvaluationError(preload_error)
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor
    except OSError as exc:
        raise EvaluationError(f"LightGBM failed to load native library: {exc}") from exc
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

    def __init__(
        self,
        metric: str = "balanced_accuracy",
        task_type: str = "classification",
        n_jobs: Optional[int] = None,
        allow_isolation: bool = True,
        device: str = "cpu",
    ):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"Unsupported task_type: {task_type!r}")
        self.task_type = task_type
        self.n_jobs = int(n_jobs) if n_jobs is not None else None
        self.allow_isolation = bool(allow_isolation)
        self.device = _validate_device(device)
        if task_type == "regression" and metric == "balanced_accuracy":
            self.metric = "r2"
        else:
            self.metric = metric

    def _resolve_inner_n_jobs(self, n_samples: Optional[int] = None) -> int:
        if self.n_jobs is not None:
            base = max(1, int(self.n_jobs))
        else:
            env_threads = os.environ.get("AMDE_INNER_THREADS") or os.environ.get("OMP_NUM_THREADS")
            if env_threads and env_threads.isdigit() and int(env_threads) > 0:
                base = min(6, max(1, int(env_threads)))
            else:
                base = min(6, max(1, os.cpu_count() or 1))
        if n_samples is not None and n_samples < 3000:
            return 1
        return base

    def _check_backend_capability(
        self,
        fam: str,
        ens_t: str,
        *,
        skip_gpu_probe: bool = False,
    ) -> Optional[str]:
        if skip_gpu_probe:
            with cpu_only_capability_scope():
                caps = get_backend_capabilities()
        else:
            caps = get_backend_capabilities()
        cap = resolve_backend_capability(fam, ens_t, caps)
        if cap is not None:
            if not cap.available:
                return cap.availability_error or f"Model backend '{cap.family}' is unavailable."
            if not cap.supports_task(self.task_type):
                return f"Model backend '{cap.family}' does not support task '{self.task_type}'."
        return None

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
    def _measure_gpu_mb(*, allow_smi: bool = False) -> Optional[float]:
        """Queries allocated GPU memory via PyTorch CUDA or nvidia-smi when GPU execution is active."""
        try:
            import torch
            if torch.cuda.is_available():
                alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
                if alloc > 0.0 or not allow_smi:
                    return alloc
        except Exception:
            pass
        if allow_smi:
            smi = query_nvidia_smi_telemetry()
            if smi is not None:
                return round(float(smi["memory_used_mb"]), 2)
        return None

    def execute(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        isolated: bool = False,
        device: str = "cpu",
    ) -> EvaluationResult:
        """Executes candidate evaluation across the 10 standardized phases.

        When isolated=True, or when a blocking/large/ultra-wide workload runs under a
        wall-clock deadline, dispatches to an out-of-process worker for hard OS kill enforcement.
        """
        eff_device = _validate_device(device)
        model_spec = request.candidate.genome.get("model", {})
        fam = model_spec.get("family", "")
        ens_t = model_spec.get("ensemble_type", "")

        cap_error = self._check_backend_capability(fam, ens_t, skip_gpu_probe=(eff_device == "cpu"))
        if cap_error is not None:
            now_ts = time.time()
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=0.0,
                inference_latency_ms=0.0,
                peak_memory_mb=0.0,
                gpu_memory_mb=None,
                evaluator_version=self.VERSION,
                error_message=cap_error,
                diagnostics={
                    "model_family": fam,
                    "worker_pid": os.getpid(),
                    "thread_id": threading.get_ident(),
                    "submit_ts": now_ts,
                    "start_ts": now_ts,
                    "end_ts": now_ts,
                    "preprocess_s": 0.0,
                    "train_s": 0.0,
                    "predict_s": 0.0,
                    "eval_s": 0.0,
                    "effective_n_jobs": self._resolve_inner_n_jobs(len(X_train)),
                    "memory_mb": 0.0,
                    "execution_device": "cpu",
                    "gpu_backend_used": False,
                    "gpu_memory_mb": None,
                },
            )

        if eff_device == "gpu":
            caps = get_backend_capabilities()
            cap = resolve_backend_capability(fam, ens_t, caps)
            if fam not in ("xgboost", "catboost") or cap is None or not cap.supports_gpu:
                now_ts = time.time()
                return EvaluationResult(
                    request_id=request.request_id,
                    candidate_hash=request.candidate.canonical_hash,
                    status="failed",
                    primary_metric=self._failure_primary_metric(),
                    metrics=self._empty_failure_metrics(),
                    fidelity=request.fidelity,
                    train_duration_seconds=0.0,
                    inference_latency_ms=0.0,
                    peak_memory_mb=0.0,
                    gpu_memory_mb=None,
                    evaluator_version=self.VERSION,
                    error_message=(
                        f"GPU execution requested (device='gpu'), but backend '{fam}' does not have "
                        "verified CUDA GPU support on this host."
                    ),
                    diagnostics={
                        "model_family": fam,
                        "worker_pid": os.getpid(),
                        "thread_id": threading.get_ident(),
                        "submit_ts": now_ts,
                        "start_ts": now_ts,
                        "end_ts": now_ts,
                        "preprocess_s": 0.0,
                        "train_s": 0.0,
                        "predict_s": 0.0,
                        "eval_s": 0.0,
                        "effective_n_jobs": self._resolve_inner_n_jobs(len(X_train)),
                        "memory_mb": 0.0,
                        "execution_device": "cpu",
                        "gpu_backend_used": False,
                        "gpu_memory_mb": None,
                    },
                )

        n_features = X_train.shape[1] if getattr(X_train, "ndim", 1) > 1 else 1
        workload_cells = len(X_train) * n_features
        ultra_wide = n_features >= 500
        blocking_family = fam in ("kernel_svc", "kernel_ridge", "mlp") or (
            fam == "tree_ensemble" and ens_t == "gradient_boosting"
        )
        timeout_s = float(request.timeout_seconds)
        should_isolate = bool(
            isolated
            or (
                self.allow_isolation
                and (
                    ultra_wide
                    or (
                        timeout_s > 2.5
                        and workload_cells >= 2_500
                        and (workload_cells >= 50_000 or blocking_family)
                    )
                )
            )
        )
        if should_isolate:
            return self.execute_isolated(request, X_train, y_train, X_val, y_val, device=eff_device)
        return self._execute_internal(request, X_train, y_train, X_val, y_val, device=eff_device)

    def execute_isolated(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        device: str = "cpu",
    ) -> EvaluationResult:
        """Executes candidate evaluation in an isolated worker process with hard OS deadline and RAM enforcement."""
        eff_device = _validate_device(device)
        ctx = multiprocessing.get_context("spawn")
        data_recv, data_send = ctx.Pipe(duplex=False)
        parent_conn, child_conn = ctx.Pipe(duplex=False)

        proc = ctx.Process(
            target=_isolated_worker_entry,
            args=(data_recv, child_conn, self, request, eff_device),
            name=f"amde-eval-{request.candidate.canonical_hash[:8]}",
        )

        submit_ts = time.time()
        start_time = time.perf_counter()
        proc.start()
        data_recv.close()
        child_conn.close()

        def _send_payload() -> None:
            try:
                data_send.send((X_train, y_train, X_val, y_val))
            except Exception:
                pass
            finally:
                try:
                    data_send.close()
                except Exception:
                    pass

        sender_thread = threading.Thread(target=_send_payload, daemon=True)
        sender_thread.start()

        deadline = start_time + max(0.1, float(request.timeout_seconds))
        max_mem_mb = float(request.resource_budget.max_memory_mb)
        result_dict = None
        memory_exceeded_msg: Optional[str] = None
        peak_observed_mb = 0.0

        psutil_proc = None
        if max_mem_mb > 0:
            try:
                import psutil
                psutil_proc = psutil.Process(proc.pid)
            except Exception:
                psutil_proc = None

        while time.perf_counter() < deadline:
            if parent_conn.poll(0.05):
                try:
                    result_dict = parent_conn.recv()
                except (EOFError, BrokenPipeError):
                    pass
                break
            if psutil_proc is not None and proc.is_alive():
                try:
                    rss_mb = psutil_proc.memory_info().rss / (1024.0 * 1024.0)
                    peak_observed_mb = max(peak_observed_mb, rss_mb)
                    if rss_mb > max_mem_mb:
                        memory_exceeded_msg = (
                            f"Worker memory budget exceeded ({rss_mb:.1f} MB > {max_mem_mb:.1f} MB); terminated."
                        )
                        break
                except Exception:
                    pass
            if not proc.is_alive():
                # Process exited; check if output is buffered in pipe
                if parent_conn.poll(0.1):
                    try:
                        result_dict = parent_conn.recv()
                    except (EOFError, BrokenPipeError):
                        pass
                break

        elapsed = time.perf_counter() - start_time
        end_ts = time.time()

        if memory_exceeded_msg is not None:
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
            try:
                data_send.close()
            except Exception:
                pass
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(elapsed, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=round(peak_observed_mb, 2),
                evaluator_version=self.VERSION,
                error_message=memory_exceeded_msg,
                diagnostics={
                    "worker_pid": proc.pid,
                    "thread_id": threading.get_ident(),
                    "submit_ts": submit_ts,
                    "start_ts": submit_ts,
                    "end_ts": end_ts,
                    "preprocess_s": 0.0,
                    "train_s": round(elapsed, 6),
                    "predict_s": 0.0,
                    "eval_s": 0.0,
                    "effective_n_jobs": self._resolve_inner_n_jobs(len(X_train)),
                    "memory_mb": round(peak_observed_mb, 2),
                    "isolated": True,
                },
            )

        # Check if result is missing (deadline exceeded or crash)
        if result_dict is None:
            worker_pid = proc.pid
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
            try:
                data_send.close()
            except Exception:
                pass
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status="timeout",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(elapsed, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=round(peak_observed_mb, 2),
                evaluator_version=self.VERSION,
                error_message=f"Hard process timeout ({request.timeout_seconds}s) exceeded; worker terminated.",
                diagnostics={
                    "worker_pid": worker_pid,
                    "thread_id": threading.get_ident(),
                    "submit_ts": submit_ts,
                    "start_ts": submit_ts,
                    "end_ts": end_ts,
                    "preprocess_s": 0.0,
                    "train_s": round(elapsed, 6),
                    "predict_s": 0.0,
                    "eval_s": 0.0,
                    "effective_n_jobs": self._resolve_inner_n_jobs(len(X_train)),
                    "memory_mb": round(peak_observed_mb, 2),
                    "isolated": True,
                },
            )

        worker_pid = proc.pid
        parent_conn.close()
        try:
            data_send.close()
        except Exception:
            pass
        sender_thread.join(timeout=0.2)
        proc.join(timeout=1.0)

        if result_dict and result_dict.get("status") == "completed":
            diag = dict(result_dict.get("diagnostics") or {})
            diag["submit_ts"] = submit_ts
            diag["isolated"] = True
            diag.setdefault("worker_pid", worker_pid)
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
                diagnostics=diag,
            )
        elif result_dict and ("error" in result_dict or result_dict.get("status") in ("failed", "timeout")):
            diag = dict(result_dict.get("diagnostics") or {})
            diag["submit_ts"] = submit_ts
            diag["isolated"] = True
            diag.setdefault("worker_pid", worker_pid)
            diag.setdefault("start_ts", submit_ts)
            diag.setdefault("end_ts", end_ts)
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=request.candidate.canonical_hash,
                status=result_dict.get("status", "failed"),
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=result_dict.get("train_duration_seconds", round(elapsed, 4)),
                inference_latency_ms=0.0,
                peak_memory_mb=result_dict.get("peak_memory_mb", round(peak_observed_mb, 2)),
                evaluator_version=self.VERSION,
                error_message=result_dict.get("error_message") or result_dict.get("error", "Unknown worker error"),
                diagnostics=diag,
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
                peak_memory_mb=round(peak_observed_mb, 2),
                evaluator_version=self.VERSION,
                error_message="Worker process exited unexpectedly without result payload",
                diagnostics={
                    "worker_pid": worker_pid,
                    "thread_id": threading.get_ident(),
                    "submit_ts": submit_ts,
                    "start_ts": submit_ts,
                    "end_ts": end_ts,
                    "preprocess_s": 0.0,
                    "train_s": round(elapsed, 6),
                    "predict_s": 0.0,
                    "eval_s": 0.0,
                    "effective_n_jobs": self._resolve_inner_n_jobs(len(X_train)),
                    "memory_mb": round(peak_observed_mb, 2),
                    "isolated": True,
                },
            )

    def _execute_internal(
        self,
        request: EvaluationRequest,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        device: str = "cpu",
    ) -> EvaluationResult:
        """Internal execution of candidate evaluation across the 10 standardized phases."""
        eff_device = _validate_device(device)
        start_ts = time.time()
        start_time = time.perf_counter()
        c_hash = request.candidate.canonical_hash
        genome = request.candidate.genome
        model_spec = genome.get("model", {})
        fam = model_spec.get("family", "")
        ens_t = model_spec.get("ensemble_type", "")
        eff_n_jobs = self._resolve_inner_n_jobs(len(X_train))
        preprocess_s = 0.0
        train_duration = 0.0
        inf_duration = 0.0
        eval_s = 0.0
        use_gpu = False
        fallback_reason: Optional[str] = None

        try:
            # 1. Contract & Capability Validation
            if len(X_train) == 0 or len(X_val) == 0:
                raise EvaluationError("Empty training or validation partition provided")
            cap_error = self._check_backend_capability(fam, ens_t, skip_gpu_probe=(eff_device == "cpu"))
            if cap_error is not None:
                raise EvaluationError(cap_error)

            gpu_eligible = fam in ("xgboost", "catboost")
            if eff_device != "cpu":
                caps = get_backend_capabilities()
                cap = resolve_backend_capability(fam, ens_t, caps)
                gpu_supported = bool(cap is not None and cap.supports_gpu)
            else:
                gpu_supported = False
            if eff_device == "gpu":
                if not gpu_eligible or not gpu_supported:
                    raise EvaluationError(
                        f"GPU execution requested (device='gpu'), but backend '{fam}' does not have "
                        "verified CUDA GPU support on this host."
                    )
                use_gpu = True
            elif eff_device in ("auto", "hybrid"):
                if gpu_eligible and gpu_supported:
                    use_gpu = True
                elif gpu_eligible and not gpu_supported:
                    fallback_reason = f"CUDA GPU unavailable for '{fam}'; using CPU"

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
            prep_t0 = time.perf_counter()
            X_tr_proc, X_val_proc = self._preprocess(
                genome.get("preprocessing", {}),
                X_tr,
                y_tr,
                X_val,
                model_family=fam,
            )
            preprocess_s = time.perf_counter() - prep_t0

            # 5. Model Construction with budget-aware caps & bounded nested parallelism
            eff_n_jobs = self._resolve_inner_n_jobs(len(X_tr_proc))
            n_feat_proc = X_tr_proc.shape[1] if X_tr_proc.ndim > 1 else 1
            model = self._build_model(
                model_spec,
                request.fidelity,
                request.seed,
                timeout_seconds=float(request.timeout_seconds),
                n_samples=len(X_tr_proc),
                n_features=n_feat_proc,
                n_jobs_override=eff_n_jobs,
                use_gpu=use_gpu,
            )

            # 6. Training with actual process memory monitoring and deadline watchdog
            rss_before = self._measure_rss_mb()
            train_t0 = time.perf_counter()
            fit_deadline = time.monotonic() + max(0.25, float(request.timeout_seconds))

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
                    try:
                        model.fit(X_tr_proc, y_tr)
                    except Exception as gpu_exc:
                        if use_gpu and eff_device in ("auto", "hybrid"):
                            fallback_reason = f"GPU fit failed ({type(gpu_exc).__name__}: {gpu_exc}); fell back to CPU"
                            use_gpu = False
                            model = self._build_model(
                                model_spec,
                                request.fidelity,
                                request.seed,
                                timeout_seconds=float(request.timeout_seconds),
                                n_samples=len(X_tr_proc),
                                n_features=n_feat_proc,
                                n_jobs_override=eff_n_jobs,
                                use_gpu=False,
                            )
                            model.fit(X_tr_proc, y_tr)
                        else:
                            raise
            for w in caught_warnings:
                if issubclass(w.category, ConvergenceWarning):
                    conv_msgs.append(str(w.message))
                else:
                    warnings.warn(w.message, w.category, stacklevel=2)

            fit_diagnostics: dict[str, Any] = {}
            diag_est = getattr(model, "regressor_", model)
            if conv_msgs or hasattr(diag_est, "n_iter_"):
                raw_n_iter = getattr(diag_est, "n_iter_", 0)
                try:
                    n_iter_val = int(np.max(raw_n_iter))
                except Exception:
                    n_iter_val = int(raw_n_iter) if raw_n_iter is not None else 0
                raw_max_iter = getattr(diag_est, "max_iter", None)
                fit_diagnostics = {
                    "converged": len(conv_msgs) == 0,
                    "convergence_warnings": conv_msgs,
                    "n_iter": n_iter_val,
                    "max_iter": int(raw_max_iter) if raw_max_iter is not None else None,
                }

            train_duration = time.perf_counter() - train_t0
            rss_after = self._measure_rss_mb()
            peak_memory_mb = max(rss_before, rss_after)

            max_mem_mb = float(request.resource_budget.max_memory_mb)
            if max_mem_mb > 0 and peak_memory_mb > max_mem_mb:
                raise EvaluationError(
                    f"Memory budget exceeded ({peak_memory_mb:.1f} MB > {max_mem_mb:.1f} MB)"
                )

            if train_duration > max(float(request.timeout_seconds) + 0.15, float(request.timeout_seconds) * 1.05):
                raise EvaluationTimeoutError(f"Training duration ({train_duration:.2f}s) exceeded timeout ({request.timeout_seconds}s)")

            # 7. Validation Inference & Latency Measurement
            inf_t0 = time.perf_counter()
            y_pred = np.asarray(model.predict(X_val_proc)).ravel()
            inf_duration = time.perf_counter() - inf_t0
            inf_latency_ms = (inf_duration / max(1, len(X_val))) * 1000.0 * 100.0  # ms per 100 samples

            if len(y_pred) != len(y_val):
                raise EvaluationError(
                    f"Prediction length mismatch for '{fam}': expected {len(y_val)}, got {len(y_pred)}"
                )
            if self.task_type == "regression":
                y_pred = y_pred.astype(np.float64, copy=False)
                if not np.all(np.isfinite(y_pred)):
                    raise EvaluationError(f"Model '{fam}' produced non-finite regression predictions")

            # 8. Memory Telemetry: measure actual peak resident set size (RSS) and GPU memory
            gpu_memory_mb = self._measure_gpu_mb(allow_smi=use_gpu) if (use_gpu or eff_device != "cpu") else None

            # 9. Metric Aggregation
            eval_t0 = time.perf_counter()
            primary_metric_name = getattr(request, "primary_metric_name", self.metric)
            if self.task_type == "regression":
                y_val_arr = np.asarray(y_val, dtype=np.float64).ravel()
                r2 = float(r2_score(y_val_arr, y_pred))
                y_scale = max(1.0, float(np.std(y_val_arr)), float(np.ptp(y_val_arr)))
                max_abs_pred = float(np.max(np.abs(y_pred)))
                if (not math.isfinite(r2)) or r2 < -1e6 or max_abs_pred > max(1e15, 1e9 * y_scale):
                    raise EvaluationError(
                        f"Numerical divergence detected in '{fam}': r2={r2:.3e}, max_abs_pred={max_abs_pred:.3e}"
                    )
                rmse = float(math.sqrt(mean_squared_error(y_val_arr, y_pred)))
                mae = float(mean_absolute_error(y_val_arr, y_pred))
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
            eval_s = time.perf_counter() - eval_t0
            end_ts = time.time()

            execution_device = "cuda:0" if use_gpu else "cpu"
            diagnostics: dict[str, Any] = {
                "model_family": fam,
                "worker_pid": os.getpid(),
                "thread_id": threading.get_ident(),
                "submit_ts": start_ts,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "preprocess_s": round(preprocess_s, 6),
                "train_s": round(train_duration, 6),
                "predict_s": round(inf_duration, 6),
                "eval_s": round(eval_s, 6),
                "effective_n_jobs": eff_n_jobs,
                "memory_mb": peak_memory_mb,
                "execution_device": execution_device,
                "gpu_backend_used": bool(use_gpu),
                "gpu_memory_mb": gpu_memory_mb,
            }
            if fallback_reason is not None:
                diagnostics["fallback_reason"] = fallback_reason
            diagnostics.update(fit_diagnostics)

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
                diagnostics=diagnostics,
            )

        except EvaluationTimeoutError as exc:
            end_ts = time.time()
            mem_now = self._measure_rss_mb()
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=c_hash,
                status="timeout",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(time.perf_counter() - start_time, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=mem_now,
                evaluator_version=self.VERSION,
                error_message=str(exc),
                diagnostics={
                    "model_family": fam,
                    "worker_pid": os.getpid(),
                    "thread_id": threading.get_ident(),
                    "submit_ts": start_ts,
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                    "preprocess_s": round(preprocess_s, 6),
                    "train_s": round(train_duration, 6),
                    "predict_s": round(inf_duration, 6),
                    "eval_s": round(eval_s, 6),
                    "effective_n_jobs": eff_n_jobs,
                    "memory_mb": mem_now,
                },
            )
        except Exception as exc:
            end_ts = time.time()
            mem_now = self._measure_rss_mb()
            return EvaluationResult(
                request_id=request.request_id,
                candidate_hash=c_hash,
                status="failed",
                primary_metric=self._failure_primary_metric(),
                metrics=self._empty_failure_metrics(),
                fidelity=request.fidelity,
                train_duration_seconds=round(time.perf_counter() - start_time, 4),
                inference_latency_ms=0.0,
                peak_memory_mb=mem_now,
                evaluator_version=self.VERSION,
                error_message=f"{type(exc).__name__}: {str(exc)}",
                diagnostics={
                    "model_family": fam,
                    "worker_pid": os.getpid(),
                    "thread_id": threading.get_ident(),
                    "submit_ts": start_ts,
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                    "preprocess_s": round(preprocess_s, 6),
                    "train_s": round(train_duration, 6),
                    "predict_s": round(inf_duration, 6),
                    "eval_s": round(eval_s, 6),
                    "effective_n_jobs": eff_n_jobs,
                    "memory_mb": mem_now,
                },
            )

    def _preprocess(
        self,
        prep_spec: Mapping[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        *,
        model_family: str = "",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fits preprocessing strictly on training data and transforms both splits."""
        sensitive_linear = model_family in ("linear", "mlp", "kernel_svc", "kernel_ridge")
        work_dtype = np.float64 if sensitive_linear else np.float32

        X_t = np.array(X_tr, dtype=np.float64, copy=True)
        X_v = np.array(X_val, dtype=np.float64, copy=True)

        # Sanitize +/-inf to NaN and clamp extreme magnitudes on sensitive linear/MLP/SVM families
        if not np.all(np.isfinite(X_t)):
            X_t = np.where(np.isinf(X_t), np.nan, X_t)
        if not np.all(np.isfinite(X_v)):
            X_v = np.where(np.isinf(X_v), np.nan, X_v)

        if sensitive_linear:
            X_t = np.clip(X_t, -1e12, 1e12)
            X_v = np.clip(X_v, -1e12, 1e12)

        # 1. Imputer (skip redundant pass when neither split contains NaN)
        imputer_type = prep_spec.get("imputer", "none")
        has_nan = bool(np.isnan(X_t).any() or np.isnan(X_v).any())
        if has_nan:
            if imputer_type in ("mean", "median"):
                imp = SimpleImputer(strategy=imputer_type)
                X_t = imp.fit_transform(X_t)
                X_v = imp.transform(X_v)
            elif sensitive_linear:
                imp = SimpleImputer(strategy="median")
                X_t = imp.fit_transform(X_t)
                X_v = imp.transform(X_v)

        # 2. Scaler (force robust scaling if linear/mlp/kernel_svc sees extreme magnitudes)
        scaler_type = prep_spec.get("scaler", "none")
        if sensitive_linear and X_t.size > 0:
            finite_vals = X_t[np.isfinite(X_t)]
            if finite_vals.size > 0 and float(np.max(np.abs(finite_vals))) > 1e5:
                scaler_type = "robust"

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

        if sensitive_linear:
            X_t = np.nan_to_num(X_t, nan=0.0, posinf=1e6, neginf=-1e6)
            X_v = np.nan_to_num(X_v, nan=0.0, posinf=1e6, neginf=-1e6)
            X_t = np.clip(X_t, -1e6, 1e6)
            X_v = np.clip(X_v, -1e6, 1e6)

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

        return X_t.astype(work_dtype, copy=False), X_v.astype(work_dtype, copy=False)

    def _build_model(
        self,
        model_spec: Mapping[str, Any],
        fidelity: FidelityLevel,
        seed: int,
        *,
        timeout_seconds: Optional[float] = None,
        n_samples: Optional[int] = None,
        n_features: Optional[int] = None,
        n_jobs_override: Optional[int] = None,
        use_gpu: bool = False,
    ) -> BaseEstimator:
        """Constructs a budget- and scale-aware estimator conforming to the candidate genome."""
        family = model_spec.get("family", "linear")
        max_iter = fidelity.max_iterations
        if n_jobs_override is not None:
            eff_n_jobs = 1 if (n_samples is not None and n_samples < 3000) else max(1, int(n_jobs_override))
        else:
            eff_n_jobs = self._resolve_inner_n_jobs(n_samples)
        tight_budget = timeout_seconds is not None and timeout_seconds < 10.0
        large_data = n_samples is not None and n_samples > 10000
        ultra_wide = n_features is not None and n_features >= 500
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

            mlp_iters = min(max_iter, 15) if (tight_budget or large_data or ultra_wide) else max_iter
            if tight_budget or ultra_wide:
                hidden_widths = tuple(min(64, int(w)) for w in hidden_widths[:2])
                if solver == "lbfgs":
                    solver = "adam"
            lr = float(model_spec.get("learning_rate", 0.01))
            wd = float(model_spec.get("weight_decay", 1e-4))
            if self.task_type == "regression":
                mlp_reg = MLPRegressor(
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
                return TransformedTargetRegressor(
                    regressor=mlp_reg,
                    transformer=StandardScaler(),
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
            elif ultra_wide:
                n_est = min(n_est, max(40, int((timeout_seconds or 10.0) * 15)))
            elif tight_budget and large_data:
                n_est = min(n_est, max(30, int((timeout_seconds or 5.0) * 20)))
            max_d = int(model_spec.get("max_depth", 5))
            if ultra_wide:
                max_d = min(max_d, 6)
            min_split = int(model_spec.get("min_samples_split", 2))

            if ensemble_type == "hist_gradient_boosting" or (ensemble_type == "gradient_boosting" and (large_data or ultra_wide or (n_samples or 0) > 3000 or tight_budget)):
                hgb_kwargs: dict[str, Any] = {"max_iter": n_est, "max_depth": max_d, "random_state": seed}
                if ultra_wide:
                    hgb_kwargs["max_features"] = 0.5 if (n_features or 0) >= 1000 else 0.7
                if self.task_type == "regression":
                    return HistGradientBoostingRegressor(**hgb_kwargs)
                return HistGradientBoostingClassifier(**hgb_kwargs)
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
                rf_max_features: Any = "sqrt" if ultra_wide else 1.0
                if self.task_type == "regression":
                    return RandomForestRegressor(
                        n_estimators=min(n_est, 80) if ultra_wide else n_est,
                        max_depth=max_d,
                        min_samples_split=min_split,
                        max_features=rf_max_features,
                        random_state=seed,
                        n_jobs=eff_n_jobs,
                    )
                return RandomForestClassifier(
                    n_estimators=min(n_est, 80) if ultra_wide else n_est,
                    max_depth=max_d,
                    min_samples_split=min_split,
                    max_features=rf_max_features,
                    random_state=seed,
                    n_jobs=eff_n_jobs,
                )

        elif family == "linear":
            c_val = float(model_spec.get("C", 1.0))
            penalty = model_spec.get("penalty", "l2")
            if self.task_type == "regression":
                alpha_val = 1e-3 if penalty == "none" else 1.0 / max(1e-4, c_val)
                return Ridge(alpha=alpha_val, random_state=seed)
            if ultra_wide and tight_budget:
                lr_max_iter = min(max_iter, 25)
            elif (tight_budget and large_data) or ultra_wide:
                lr_max_iter = min(max_iter, 100)
            else:
                lr_max_iter = max_iter
            return build_logistic_regression(
                c_val=c_val,
                penalty=penalty,
                max_iter=lr_max_iter,
                random_state=seed,
                solver="lbfgs",
            )

        elif family == "lgbm":
            n_est = int(model_spec.get("n_estimators", 50))
            if fidelity.rung_id == 0:
                n_est = max(10, n_est // 3)
            elif ultra_wide:
                n_est = min(n_est, max(50, int((timeout_seconds or 10.0) * 20)))
            elif tight_budget and large_data:
                n_est = min(n_est, max(40, int((timeout_seconds or 5.0) * 30)))
            max_d = int(model_spec.get("max_depth", 5))
            if ultra_wide:
                max_d = min(max_d, 6)
            lr = float(model_spec.get("learning_rate", 0.1))
            num_leaves = int(model_spec.get("num_leaves", 31))
            subsample = float(model_spec.get("subsample", 1.0))
            subsample_freq = 1 if subsample < 1.0 else 0
            colsample = (0.5 if (n_features or 0) >= 1000 else 0.7) if ultra_wide else 1.0
            LGBMCls = _get_lgbm_regressor() if self.task_type == "regression" else _get_lgbm_classifier()
            return LGBMCls(
                n_estimators=n_est,
                max_depth=max_d,
                learning_rate=lr,
                num_leaves=num_leaves,
                subsample=subsample,
                subsample_freq=subsample_freq,
                colsample_bytree=colsample,
                random_state=seed,
                n_jobs=eff_n_jobs,
                verbose=-1,
            )

        elif family == "xgboost":
            n_est = int(model_spec.get("n_estimators", 50))
            if fidelity.rung_id == 0:
                n_est = max(10, n_est // 3)
            elif ultra_wide:
                n_est = min(n_est, max(40, int((timeout_seconds or 10.0) * 15)))
            elif very_large_budget_tight:
                n_est = min(n_est, max(60, int((timeout_seconds or 30.0) * 2.1)))
            elif tight_budget and large_data:
                n_est = min(n_est, max(40, int((timeout_seconds or 5.0) * 30)))
            max_d = int(model_spec.get("max_depth", 5))
            if ultra_wide:
                max_d = min(max_d, 6)
            lr = float(model_spec.get("learning_rate", 0.1))
            subsample = float(model_spec.get("subsample", 1.0))
            colsample_bytree = float(model_spec.get("colsample_bytree", 1.0))
            if ultra_wide:
                colsample_bytree = min(colsample_bytree, 0.5 if (n_features or 0) >= 1000 else 0.7)
            xgb_device_kwargs: dict[str, Any] = {"tree_method": "hist"}
            if use_gpu:
                xgb_device_kwargs["device"] = "cuda"
            else:
                xgb_device_kwargs["n_jobs"] = eff_n_jobs
            if self.task_type == "regression":
                XGBReg = _get_xgb_regressor()
                return XGBReg(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=lr,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    random_state=seed,
                    objective="reg:squarederror",
                    verbosity=0,
                    **xgb_device_kwargs,
                )
            XGBClassifier = _get_xgb_classifier()
            return XGBClassifier(
                n_estimators=n_est,
                max_depth=max_d,
                learning_rate=lr,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=seed,
                eval_metric="logloss",
                verbosity=0,
                **xgb_device_kwargs,
            )

        elif family == "catboost":
            iters = int(model_spec.get("iterations", model_spec.get("n_estimators", 50)))
            if fidelity.rung_id == 0:
                iters = max(10, iters // 3)
            elif ultra_wide:
                iters = min(iters, max(20, int((timeout_seconds or 10.0) * 3)))
            elif tight_budget and large_data:
                iters = min(iters, max(20, int((timeout_seconds or 5.0) * 15)))
            depth = int(model_spec.get("depth", model_spec.get("max_depth", 5)))
            if ultra_wide:
                depth = min(depth, 6)
            lr = float(model_spec.get("learning_rate", 0.1))
            l2_reg = float(model_spec.get("l2_leaf_reg", 3.0))
            cb_device_kwargs: dict[str, Any] = (
                {"task_type": "GPU"} if use_gpu else {"thread_count": eff_n_jobs}
            )
            if self.task_type == "regression":
                CatBoostRegressor = _get_catboost_regressor()
                return CatBoostRegressor(
                    iterations=iters,
                    depth=depth,
                    learning_rate=lr,
                    l2_leaf_reg=l2_reg,
                    random_seed=seed,
                    allow_writing_files=False,
                    verbose=False,
                    **cb_device_kwargs,
                )
            CatBoostClassifier = _get_catboost_classifier()
            return CatBoostClassifier(
                iterations=iters,
                depth=depth,
                learning_rate=lr,
                l2_leaf_reg=l2_reg,
                random_seed=seed,
                allow_writing_files=False,
                verbose=False,
                **cb_device_kwargs,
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
            if ultra_wide:
                svc_max_iter = 200
            elif not large_data and (n_samples or 0) <= 3000:
                svc_max_iter = min(max_iter * 40, 2000)
            else:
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
        model = getattr(model, "regressor_", model)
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
