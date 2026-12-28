"""AMDE 4.0 Unified Autonomous Machine Learning Discovery Engine.

Master coordinator orchestrating:
1. Type-safe search space and candidate operators.
2. Strategy portfolio and dynamic EGADA controller.
3. Candidate deduplication and evaluation caching.
4. Standardized evaluation pipeline with strict data isolation.
5. Elite, Incumbent, and Multi-Objective Pareto archives.
6. Append-only verifiable evidence ledger.
7. Token-gated sealed holdout test verification.
"""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import multiprocessing
import os
import random
import tempfile
import threading
import time
import warnings
import weakref
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

from amde.archive.cache import EvaluationCache
from amde.archive.dedup import CandidateDeduplicator
from amde.archive.elite import EliteArchive
from amde.archive.pareto import ParetoArchive
from amde.controller.base import MetaController
from amde.controller.egada import EGADAController
from amde.core.contracts import (
    Candidate,
    ControllerDecision,
    EvaluationRequest,
    EvaluationResult,
    ExperimentEvent,
    ExperimentSpec,
    FidelityLevel,
    ResourceBudget,
    RunManifest,
    utc_now_iso,
)
from amde.core.errors import EvaluationError
from amde.core.identity import (
    compute_candidate_hash,
    compute_data_split_hash,
    make_evaluation_cache_key,
)
from amde.evaluation.pipeline import StandardEvaluationPipeline, _validate_device
from amde.evaluation.sealed import SealedHoldoutTest
from amde.fidelity.policy import DelayedPruningPolicy, FidelityPolicy, FullFidelityPolicy
from amde.hardware.profile import HardwareProfile
from amde.ledger.event_ledger import EventLedger
from amde.models.capabilities import (
    GPUUnavailableError,
    cpu_only_capability_scope,
    list_available_search_families,
    probe_cuda_gpu_backends,
    query_nvidia_smi_telemetry,
    require_cuda_gpu_backends,
    set_cached_cuda_probe,
)
from amde.space.search_space import SearchSpace
from amde.strategy.portfolio import StrategyPortfolio
from amde.v7.runtime import MAX_SAFE_LOCAL_CORES, ThreadBudgetPolicy, configure_nested_parallelism

_PARALLEL_WORKER_STATE: dict[str, Any] = {}


def _probe_acr_runtime_telemetry() -> dict[str, Any]:
    """Safely query Rust/SIMD/ACR runtime metadata without making native builds mandatory."""
    try:
        from amde.v7.runtime import AMDEComputeRuntime
        rt = AMDEComputeRuntime()
        if hasattr(rt, "get_polyglot_runtime_summary"):
            return dict(rt.get_polyglot_runtime_summary())
        info = rt.info()
        return {
            "rust_available": bool(info.get("native_rust", False)),
            "simd_isa": str(info.get("active_simd_isa", "scalar")),
            "acr_backend": "rust" if info.get("native_rust") else "python",
            "gpu_compiled": bool(info.get("gpu_feature_compiled", False)),
            "wgpu_devices": list(info.get("wgpu_devices", [])),
            "cuda_used": False,
        }
    except Exception as exc:
        return {
            "rust_available": False,
            "simd_isa": "scalar",
            "acr_backend": "python",
            "gpu_compiled": False,
            "wgpu_devices": [],
            "cuda_used": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(s), float(e)) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _compute_cpu_gpu_overlap_ms(
    cpu_intervals: list[tuple[float, float]],
    gpu_intervals: list[tuple[float, float]],
) -> float:
    m_cpu = _merge_intervals(cpu_intervals)
    m_gpu = _merge_intervals(gpu_intervals)
    overlap_s = 0.0
    i = j = 0
    while i < len(m_cpu) and j < len(m_gpu):
        cs, ce = m_cpu[i]
        gs, ge = m_gpu[j]
        lo = max(cs, gs)
        hi = min(ce, ge)
        if hi > lo:
            overlap_s += hi - lo
        if ce < ge:
            i += 1
        else:
            j += 1
    return round(overlap_s * 1000.0, 3)


def _init_parallel_worker(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    metric: str,
    task_type: str,
    outer_workers: int,
    inner_threads: int,
    env_map: dict[str, str],
    cuda_probe: Optional[dict[str, Any]] = None,
) -> None:
    """Initializer for spawned candidate-evaluation worker processes."""
    for key, value in env_map.items():
        os.environ[key] = str(value)
    os.environ["AMDE_INNER_THREADS"] = str(inner_threads)
    if cuda_probe is not None:
        set_cached_cuda_probe(cuda_probe)
    _PARALLEL_WORKER_STATE.clear()
    _PARALLEL_WORKER_STATE["X_train"] = X_train
    _PARALLEL_WORKER_STATE["y_train"] = y_train
    _PARALLEL_WORKER_STATE["X_val"] = X_val
    _PARALLEL_WORKER_STATE["y_val"] = y_val
    _PARALLEL_WORKER_STATE["outer_workers"] = int(outer_workers)
    _PARALLEL_WORKER_STATE["inner_threads"] = int(inner_threads)
    _PARALLEL_WORKER_STATE["pipeline"] = StandardEvaluationPipeline(
        metric=metric,
        task_type=task_type,
        n_jobs=inner_threads,
        allow_isolation=False,
    )


def _execute_parallel_candidate(
    request: EvaluationRequest,
    submit_ts: float,
    exec_device: str = "cpu",
) -> EvaluationResult:
    """Runs one candidate evaluation inside a persistent spawned worker process."""
    pipeline: StandardEvaluationPipeline = _PARALLEL_WORKER_STATE["pipeline"]
    res = pipeline.execute(
        request,
        _PARALLEL_WORKER_STATE["X_train"],
        _PARALLEL_WORKER_STATE["y_train"],
        _PARALLEL_WORKER_STATE["X_val"],
        _PARALLEL_WORKER_STATE["y_val"],
        device=exec_device,
    )
    diag = dict(res.diagnostics) if res.diagnostics else {}
    diag["submit_ts"] = submit_ts
    diag.setdefault("worker_pid", os.getpid())
    diag.setdefault("thread_id", threading.get_ident())
    diag["outer_workers"] = _PARALLEL_WORKER_STATE["outer_workers"]
    diag["inner_threads"] = _PARALLEL_WORKER_STATE["inner_threads"]
    diag["effective_n_jobs"] = diag.get("effective_n_jobs", _PARALLEL_WORKER_STATE["inner_threads"])
    return EvaluationResult(
        request_id=res.request_id,
        candidate_hash=res.candidate_hash,
        status=res.status,
        primary_metric=res.primary_metric,
        metrics=res.metrics,
        fidelity=res.fidelity,
        train_duration_seconds=res.train_duration_seconds,
        inference_latency_ms=res.inference_latency_ms,
        peak_memory_mb=res.peak_memory_mb,
        gpu_memory_mb=res.gpu_memory_mb,
        evaluator_version=res.evaluator_version,
        error_message=res.error_message,
        timestamp=res.timestamp,
        diagnostics=diag,
    )


def _parallel_worker_loop(
    req_conn: Any,
    res_conn: Any,
    metric: str,
    task_type: str,
    outer_workers: int,
    inner_threads: int,
    env_map: dict[str, str],
    cuda_probe: Optional[dict[str, Any]] = None,
) -> None:
    """Persistent spawned worker loop reading data payload then EvaluationRequests from a dedicated pipe."""
    try:
        for key, value in env_map.items():
            os.environ[key] = str(value)
        os.environ["AMDE_INNER_THREADS"] = str(inner_threads)
        if cuda_probe is not None:
            set_cached_cuda_probe(cuda_probe)
        try:
            res_conn.send("READY")
        except (BrokenPipeError, EOFError, OSError):
            return
        try:
            init_payload = req_conn.recv()
        except (EOFError, BrokenPipeError, OSError):
            return
        if init_payload is None:
            return
        X_train, y_train, X_val, y_val = init_payload
        _init_parallel_worker(
            X_train,
            y_train,
            X_val,
            y_val,
            metric,
            task_type,
            outer_workers,
            inner_threads,
            env_map,
            cuda_probe=cuda_probe,
        )
        while True:
            try:
                item = req_conn.recv()
            except EOFError:
                break
            if item is None:
                break
            if len(item) == 3:
                req, submit_ts, exec_device = item
            else:
                req, submit_ts = item
                exec_device = "cpu"
            try:
                res = _execute_parallel_candidate(req, submit_ts, exec_device=exec_device)
                res_conn.send(res)
            except (BrokenPipeError, EOFError, OSError):
                break
            except Exception as exc:
                now_ts = time.time()
                try:
                    res_conn.send(
                        EvaluationResult(
                            request_id=req.request_id,
                            candidate_hash=req.candidate.canonical_hash,
                            status="failed",
                            primary_metric=-float("inf") if task_type == "regression" else 0.0,
                            metrics={},
                            fidelity=req.fidelity,
                            train_duration_seconds=0.0,
                            inference_latency_ms=0.0,
                            peak_memory_mb=0.0,
                            error_message=f"{type(exc).__name__}: {exc}",
                            diagnostics={
                                "worker_pid": os.getpid(),
                                "thread_id": threading.get_ident(),
                                "submit_ts": submit_ts,
                                "start_ts": now_ts,
                                "end_ts": now_ts,
                                "preprocess_s": 0.0,
                                "train_s": 0.0,
                                "predict_s": 0.0,
                                "eval_s": 0.0,
                                "effective_n_jobs": inner_threads,
                                "outer_workers": outer_workers,
                                "inner_threads": inner_threads,
                                "memory_mb": 0.0,
                            },
                        )
                    )
                except (BrokenPipeError, EOFError, OSError):
                    break
    finally:
        for conn in (req_conn, res_conn):
            try:
                conn.close()
            except Exception:
                pass


def _resolve_requested_workers(n_jobs: int | str) -> int:
    if isinstance(n_jobs, str):
        if n_jobs.strip().lower() == "auto":
            return max(1, min(MAX_SAFE_LOCAL_CORES, os.cpu_count() or 1))
        try:
            n_jobs_int = int(n_jobs)
        except ValueError as exc:
            raise ValueError(f"Unsupported n_jobs value: {n_jobs!r}") from exc
    else:
        n_jobs_int = int(n_jobs)
    if n_jobs_int == -1:
        return max(1, min(MAX_SAFE_LOCAL_CORES, os.cpu_count() or 1))
    if n_jobs_int < -1 or n_jobs_int == 0:
        raise ValueError(f"Unsupported n_jobs value: {n_jobs!r}")
    return n_jobs_int


def _cleanup_engine_resources(
    ledger: Optional[EventLedger],
    temp_dir: Optional[tempfile.TemporaryDirectory],
    raise_on_failure: bool = True,
) -> None:
    """Flushes and stops EventLedger before deleting any engine-owned temporary directory."""
    close_error: Optional[Exception] = None
    if ledger is not None:
        try:
            ledger.close()
        except Exception as exc:
            close_error = exc

    worker_alive = bool(ledger is not None and getattr(ledger, "is_worker_alive", False))
    if close_error is not None or worker_alive:
        msg = (
            f"Refusing to remove temporary ledger directory while EventLedger cleanup failed or worker is active "
            f"(worker_alive={worker_alive}, error={close_error!r})."
        )
        logger.error(msg)
        # Disarm stdlib TemporaryDirectory's internal finalizer so it does not delete an open SQLite dir later.
        temp_finalizer = getattr(temp_dir, "_finalizer", None)
        if temp_finalizer is not None:
            try:
                temp_finalizer.detach()
            except Exception:
                pass
        if raise_on_failure:
            if close_error is not None:
                raise RuntimeError(msg) from close_error
            raise RuntimeError(msg)
        warnings.warn(msg, ResourceWarning, stacklevel=2)
        return

    if temp_dir is not None:
        try:
            temp_dir.cleanup()
        except OSError as exc:
            logger.error("Failed to remove temporary ledger directory %s: %s", getattr(temp_dir, "name", "?"), exc)
            if raise_on_failure:
                raise
            warnings.warn(
                f"Failed to clean temporary ledger directory {getattr(temp_dir, 'name', '?')}: {exc}",
                ResourceWarning,
                stacklevel=2,
            )


class AMDE4Engine:
    """The unified, evidence-first AMDE 4.0 Discovery Engine."""

    # Architectural contract specification version of the discovery engine.
    # Note: amde.__version__ tracks the top-level Python distribution package (4.0.2).
    VERSION: str = "4.0.0"

    def __init__(
        self,
        n_features: int = 10,
        is_classification: bool = True,
        seed: int = 42,
        ledger_path: Optional[Path] = None,
        use_multi_fidelity: bool = False,
        enable_controller: bool = True,
        stacking_k: int = 5,
        metric: str = "balanced_accuracy",
        n_jobs: int | str = 1,
        max_memory_mb: float = 2048.0,
        device: str = "cpu",
    ):
        self.seed = seed
        self.stacking_k = stacking_k
        self.is_classification = is_classification
        self.n_jobs = _resolve_requested_workers(n_jobs)
        self.max_memory_mb = float(max_memory_mb)
        self.device = _validate_device(device)
        self.thread_policy: ThreadBudgetPolicy = configure_nested_parallelism(
            outer_workers=self.n_jobs,
            apply_env=False,
        )
        if (not is_classification) and metric == "balanced_accuracy":
            self.metric = "r2"
        else:
            self.metric = metric
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

        self.hardware = HardwareProfile.detect()
        self.runtime_telemetry_: dict[str, Any] = _probe_acr_runtime_telemetry()
        task_type = "classification" if is_classification else "regression"
        if self.device == "gpu":
            self._cuda_probe = require_cuda_gpu_backends()
            avail_families = list_available_search_families(task_type=task_type)
            avail_families = tuple(
                fam for fam in avail_families
                if (fam == "xgboost" and self._cuda_probe.get("xgboost_gpu"))
                or (fam == "catboost" and self._cuda_probe.get("catboost_gpu"))
            )
            if not avail_families:
                raise GPUUnavailableError(
                    "GPU execution requested (device='gpu'), but no verified GPU-capable model family "
                    f"is available for task '{task_type}'."
                )
        elif self.device == "cpu":
            self._cuda_probe = {
                "cuda_available": False,
                "gpu_name": None,
                "gpu_memory_total_mb": None,
                "xgboost_gpu": False,
                "catboost_gpu": False,
            }
            with cpu_only_capability_scope():
                avail_families = list_available_search_families(task_type=task_type)
        else:
            self._cuda_probe = probe_cuda_gpu_backends()
            avail_families = list_available_search_families(task_type=task_type)
        self.search_space = SearchSpace(
            n_features=n_features,
            is_classification=is_classification,
            available_families=avail_families,
        )
        self.portfolio = StrategyPortfolio.standard_portfolio(self.search_space)

        if enable_controller:
            self.controller: MetaController = EGADAController(self.portfolio.strategy_names)
        else:
            from amde.controller.baselines import UniformController
            self.controller = UniformController(self.portfolio.strategy_names)

        self.deduplicator = CandidateDeduplicator()
        self.eval_cache = EvaluationCache()
        self.elite_archive = EliteArchive(capacity=16)
        self.pareto_archive = ParetoArchive(capacity=64)
        self.eval_pipeline = StandardEvaluationPipeline(
            metric=self.metric,
            task_type=task_type,
            n_jobs=self.thread_policy.inner_threads,
            device=self.device,
        )

        if use_multi_fidelity:
            self.fidelity_policy: FidelityPolicy = DelayedPruningPolicy()
        else:
            self.fidelity_policy = FullFidelityPolicy()

        if ledger_path is not None:
            self._temp_ledger_dir: Optional[tempfile.TemporaryDirectory] = None
            db_path = Path(ledger_path)
            self.ledger = EventLedger(db_path)
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix="amde4_ledger_")
            self._temp_ledger_dir = temp_dir
            db_path = Path(temp_dir.name) / f"amde4_ledger_{seed}_{os.getpid()}_{time.time_ns()}.db"
            try:
                self.ledger = EventLedger(db_path)
            except Exception:
                temp_dir.cleanup()
                self._temp_ledger_dir = None
                raise

        self._finalizer: Optional[weakref.finalize] = weakref.finalize(
            self, _cleanup_engine_resources, self.ledger, self._temp_ledger_dir, False
        )

        self.incumbent_candidate: Optional[Candidate] = None
        self.incumbent_score: float = -float("inf")
        self.trial_history: list[dict[str, Any]] = []
        self.failure_history: list[dict[str, Any]] = []
        self.evaluation_history: list[EvaluationResult] = []
        self.polyglot_telemetry_: dict[str, Any] = {
            "device_mode": self.device,
            "execution_level": "L0",
            "gpu_candidates_executed": 0,
            "cpu_candidates_executed": 0,
            "cpu_gpu_overlap_ms": 0.0,
            "cuda_probe": dict(self._cuda_probe),
            "acr_runtime": dict(self.runtime_telemetry_),
            "candidates": [],
        }

    def __enter__(self) -> AMDE4Engine:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Flushes and closes owned EventLedger resources before cleaning any temp directory."""
        ledger = getattr(self, "ledger", None)
        temp_dir = getattr(self, "_temp_ledger_dir", None)
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
            self._finalizer = None

        _cleanup_engine_resources(ledger, temp_dir, raise_on_failure=True)
        self._temp_ledger_dir = None

    def _is_valid_regression_score(self, val_score: float, res: EvaluationResult) -> bool:
        """Reject catastrophic regression divergence from archive admission."""
        if not np.isfinite(val_score) or abs(float(val_score)) >= 1e12:
            return False
        r2_val = res.metrics.get("r2", val_score if self.metric == "r2" else 0.0)
        if not np.isfinite(r2_val) or float(r2_val) <= -10.0:
            return False
        return True

    def _is_hybrid_gpu_active(self) -> bool:
        return bool(
            self.device in ("hybrid", "auto")
            and self.thread_policy.outer_workers >= 2
            and self._cuda_probe.get("cuda_available", False)
        )

    def _gpu_eligible_families(self) -> tuple[str, ...]:
        avail = set(self.search_space.available_families)
        return tuple(
            fam for fam in ("xgboost", "catboost")
            if fam in avail and self._cuda_probe.get(f"{fam}_gpu", False)
        )

    def _sample_gpu_candidate(self, generation: int, chosen_strat_name: str) -> Optional[Candidate]:
        gpu_fams = self._gpu_eligible_families()
        if not gpu_fams:
            return None
        prep = {
            "imputer": "median",
            "scaler": "none",
            "feature_selection": "none",
            "k_features": max(1, self.search_space.n_features),
        }
        for _ in range(12):
            fam = self.rng.choice(gpu_fams)
            if fam == "xgboost":
                mspec: dict[str, Any] = {
                    "family": "xgboost",
                    "n_estimators": self.search_space.xgboost_params["n_estimators"].sample(self.rng),
                    "max_depth": self.search_space.xgboost_params["max_depth"].sample(self.rng),
                    "learning_rate": self.search_space.xgboost_params["learning_rate"].sample(self.rng),
                    "subsample": self.search_space.xgboost_params["subsample"].sample(self.rng),
                    "colsample_bytree": self.search_space.xgboost_params["colsample_bytree"].sample(self.rng),
                }
            else:
                mspec = {
                    "family": "catboost",
                    "iterations": self.search_space.catboost_params["iterations"].sample(self.rng),
                    "depth": self.search_space.catboost_params["depth"].sample(self.rng),
                    "learning_rate": self.search_space.catboost_params["learning_rate"].sample(self.rng),
                    "l2_leaf_reg": self.search_space.catboost_params["l2_leaf_reg"].sample(self.rng),
                }
            genome = {"preprocessing": dict(prep), "model": mspec}
            c_hash = compute_candidate_hash(genome)
            if not self.deduplicator.has_seen(c_hash):
                return Candidate(
                    genome=genome,
                    canonical_hash=c_hash,
                    generation=generation,
                    strategy_used=chosen_strat_name,
                    parent_hashes=(),
                )
        return None

    def _build_warmup_candidates(
        self, X_train: np.ndarray, budget: int, n_classes: int = 2, timeout_seconds: float = 300.0
    ) -> list[Candidate]:
        """Builds capability-filtered GBDT/HGB/hybrid starter candidates respecting dataset scale."""
        avail = set(self.search_space.available_families)
        n_rows = len(X_train)
        n_cols = X_train.shape[1] if X_train.ndim > 1 else 1
        default_prep = {
            "imputer": "median",
            "scaler": "none",
            "feature_selection": "none",
            "k_features": max(1, n_cols),
        }
        starter_specs: list[dict[str, Any]] = []
        if self._is_hybrid_gpu_active() and budget >= 2 and n_cols < 500:
            gpu_pool: list[dict[str, Any]] = []
            if self._cuda_probe.get("xgboost_gpu") and "xgboost" in avail:
                gpu_pool.append({"family": "xgboost", "n_estimators": 140, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85})
            if self._cuda_probe.get("catboost_gpu") and "catboost" in avail:
                cb_iters = 60 if float(timeout_seconds) <= 10.0 else 140
                gpu_pool.append({"family": "catboost", "iterations": cb_iters, "depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0})
            cpu_pool: list[dict[str, Any]] = [
                m for m in (
                    {"family": "lgbm", "n_estimators": 140, "max_depth": 8, "learning_rate": 0.08, "num_leaves": 31, "subsample": 0.85},
                    {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 140, "max_depth": 8, "min_samples_split": 2},
                    {"family": "tree_ensemble", "ensemble_type": "random_forest", "n_estimators": 100, "max_depth": 10, "min_samples_split": 2},
                )
                if m["family"] in avail
            ]
            # Interleave GPU + CPU starters so concurrent batches overlap CPU & GPU
            gi = ci = 0
            max_starters = min(len(gpu_pool) + len(cpu_pool), budget)
            while len(starter_specs) < max_starters and (gi < len(gpu_pool) or ci < len(cpu_pool)):
                if gi < len(gpu_pool):
                    starter_specs.append(gpu_pool[gi])
                    gi += 1
                for _ in range(max(1, self.thread_policy.outer_workers - 1)):
                    if len(starter_specs) < max_starters and ci < len(cpu_pool):
                        starter_specs.append(cpu_pool[ci])
                        ci += 1
        elif budget < 3:
            return []
        elif n_cols >= 500:
            candidate_pool = [
                {"family": "lgbm", "n_estimators": 140, "max_depth": 6, "learning_rate": 0.08, "num_leaves": 31, "subsample": 0.85},
                {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 120, "max_depth": 6, "min_samples_split": 2},
                {"family": "xgboost", "n_estimators": 120, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.5},
                {"family": "linear", "C": 1.0, "penalty": "l2"},
                {"family": "catboost", "iterations": 100, "depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
            ]
            max_starters = min(len(candidate_pool), max(3, budget // 2))
            if float(timeout_seconds) <= 2.5:
                candidate_pool = [m for m in candidate_pool if m.get("family") != "catboost"]
                max_starters = min(len(candidate_pool), 2)
            starter_specs = [m for m in candidate_pool if m["family"] in avail][:max_starters]
        elif n_rows > 5000:
            candidate_pool = [
                {"family": "lgbm", "n_estimators": 180, "max_depth": 8, "learning_rate": 0.08, "num_leaves": 48, "subsample": 0.85},
                {"family": "catboost", "iterations": 200, "depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
                {"family": "xgboost", "n_estimators": 150, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
                {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 160, "max_depth": 8, "min_samples_split": 2},
                {"family": "lgbm", "n_estimators": 220, "max_depth": 6, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.9},
                {"family": "catboost", "iterations": 250, "depth": 7, "learning_rate": 0.08, "l2_leaf_reg": 3.0},
            ]
            max_starters = min(len(candidate_pool), max(3, budget // 2))
            if float(timeout_seconds) <= 2.5:
                candidate_pool = [m for m in candidate_pool if m.get("family") != "catboost"]
                max_starters = min(len(candidate_pool), 2)
            starter_specs = [m for m in candidate_pool if m["family"] in avail][:max_starters]
        elif budget >= 4:
            if self.is_classification and n_classes >= 8:
                if float(timeout_seconds) <= 6.0:
                    candidate_pool = [
                        {"family": "lgbm", "n_estimators": 60, "max_depth": 8, "learning_rate": 0.1, "num_leaves": 31, "subsample": 0.85},
                        {"family": "xgboost", "n_estimators": 60, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.85, "colsample_bytree": 0.85},
                        {"family": "linear", "C": 1.0, "penalty": "l2"},
                        {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 50, "max_depth": 6, "min_samples_split": 2},
                        {"family": "catboost", "iterations": 60, "depth": 5, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
                    ]
                else:
                    candidate_pool = [
                        {"family": "lgbm", "n_estimators": 120, "max_depth": 8, "learning_rate": 0.08, "num_leaves": 31, "subsample": 0.85},
                        {"family": "xgboost", "n_estimators": 120, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
                        {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 120, "max_depth": 8, "min_samples_split": 2},
                        {"family": "catboost", "iterations": 100, "depth": 5, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
                    ]
            else:
                candidate_pool = [
                    {"family": "lgbm", "n_estimators": 140, "max_depth": 8, "learning_rate": 0.08, "num_leaves": 31, "subsample": 0.85},
                    {"family": "catboost", "iterations": 180, "depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
                    {"family": "xgboost", "n_estimators": 140, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
                    {"family": "tree_ensemble", "ensemble_type": "hist_gradient_boosting", "n_estimators": 140, "max_depth": 8, "min_samples_split": 2},
                ]
                if not self.is_classification and n_rows <= 3000 and n_cols < 500:
                    candidate_pool.append(
                        {"family": "kernel_svc", "alpha": 0.02, "kernel": "rbf", "gamma": 0.02}
                    )
            max_starters = min(len(candidate_pool), max(3, budget // 2))
            if float(timeout_seconds) <= 2.5:
                candidate_pool = [m for m in candidate_pool if m.get("family") != "catboost"]
                max_starters = min(len(candidate_pool), 2)
            starter_specs = [m for m in candidate_pool if m["family"] in avail][:max_starters]

        warmup_candidates: list[Candidate] = []
        for mspec in starter_specs:
            prep_d = dict(default_prep)
            if mspec.get("family") in ("kernel_svc", "linear", "mlp"):
                prep_d["scaler"] = "robust"
            g = {"preprocessing": prep_d, "model": dict(mspec)}
            warmup_candidates.append(
                Candidate(
                    genome=g,
                    canonical_hash=compute_candidate_hash(g),
                    generation=0,
                    strategy_used="warmup_gbdt",
                    parent_hashes=(),
                )
            )
        return warmup_candidates

    def _remaining_seconds(self, start_t: float, timeout_seconds: float, deadline_timestamp: Optional[float]) -> float:
        remaining_s = float(timeout_seconds) - (time.monotonic() - start_t)
        if deadline_timestamp is not None:
            remaining_s = min(remaining_s, float(deadline_timestamp) - time.monotonic())
        return remaining_s

    def _candidate_fits_remaining_time(self, cand: Candidate, remaining_s: float) -> bool:
        model_spec = cand.genome.get("model", {})
        cand_fam = model_spec.get("family", "")
        ens_t = model_spec.get("ensemble_type", "")
        if remaining_s <= 0.25:
            return False
        is_slow_unpreemptible = (
            cand_fam in ("mlp", "kernel_svc", "kernel_ridge")
            or (cand_fam == "tree_ensemble" and ens_t == "gradient_boosting")
        )
        if self.search_space.n_features >= 500:
            if (is_slow_unpreemptible or cand_fam == "catboost") and remaining_s < 2.5:
                return False
            if cand_fam in ("lgbm", "xgboost", "tree_ensemble") and remaining_s < 1.2:
                return False
            if remaining_s < 0.7:
                return False
        if is_slow_unpreemptible:
            if remaining_s < 2.0:
                return False
            if (self.search_space.n_samples_hint or 0) >= 1000 and remaining_s < 2.5:
                return False
        if cand_fam == "catboost" and remaining_s < 2.2:
            return False
        return True

    def _record_outcome(
        self,
        *,
        cand: Candidate,
        res: EvaluationResult,
        chosen_strat_name: str,
        strategy: Any,
        evaluations_completed: int,
        start_t: float,
        trajectory: list[float],
    ) -> None:
        self.evaluation_history.append(res)
        c_hash = cand.canonical_hash
        val_score = res.primary_metric
        train_duration = res.train_duration_seconds
        inf_latency = res.inference_latency_ms
        mem_mb = res.peak_memory_mb

        improved = False
        is_valid_eval = (
            res.status == "completed"
            and np.isfinite(val_score)
            and ((val_score > 0.0) if self.is_classification else self._is_valid_regression_score(val_score, res))
            and np.isfinite(inf_latency)
            and inf_latency > 0.0
            and np.isfinite(mem_mb)
            and mem_mb >= 0.0
        )
        if is_valid_eval:
            if val_score > self.incumbent_score:
                self.incumbent_score = val_score
                self.incumbent_candidate = cand
                improved = True

            self.elite_archive.add(cand, val_score)
            self.pareto_archive.update(cand, loss=-val_score, latency=inf_latency, memory=mem_mb)
        else:
            self.failure_history.append({
                "trial_id": evaluations_completed,
                "candidate": cand,
                "candidate_hash": c_hash,
                "family": cand.genome.get("model", {}).get("family", "unknown"),
                "status": res.status,
                "error_message": getattr(res, "error_message", None),
                "error_trace": getattr(res, "error_trace", None),
                "val_score": val_score,
                "inf_latency": inf_latency,
                "mem_mb": mem_mb,
            })

        self.controller.update_feedback(
            chosen_strat_name,
            val_score=val_score,
            train_duration=train_duration,
            is_novel=True,
            is_duplicate=False,
            is_failure=(res.status != "completed"),
        )
        if strategy is not None:
            strategy.record_feedback(c_hash, val_score, improved=improved)
        for strat_obj in self.portfolio.strategies.values():
            if hasattr(strat_obj, "record_observation"):
                try:
                    strat_obj.record_observation(cand, val_score)
                except Exception:
                    pass
        safe_incumbent = float(self.incumbent_score) if np.isfinite(self.incumbent_score) else 0.0
        trajectory.append(round(safe_incumbent, 5))

        self.trial_history.append({
            "trial_id": evaluations_completed,
            "elapsed_seconds": round(time.monotonic() - start_t, 3),
            "candidate": cand,
            "candidate_hash": c_hash,
            "model_family": cand.genome.get("model", {}).get("family", "unknown"),
            "strategy": chosen_strat_name,
            "val_score": val_score,
            "incumbent_score": safe_incumbent,
            "train_duration": train_duration,
            "inf_latency_ms": inf_latency,
            "memory_mb": mem_mb,
            "rung_id": res.fidelity.rung_id,
            "status": res.status,
            "diagnostics": dict(res.diagnostics) if res.diagnostics else {},
        })

    def _finalize_polyglot_telemetry(self) -> dict[str, Any]:
        """Summarize executed CPU/GPU candidate workloads, overlap, and ACR runtime metadata."""
        gpu_intervals: list[tuple[float, float]] = []
        cpu_intervals: list[tuple[float, float]] = []
        candidate_trace: list[dict[str, Any]] = []
        gpu_count = 0
        cpu_count = 0

        for res in self.evaluation_history:
            diag = dict(res.diagnostics) if res.diagnostics else {}
            used_gpu = bool(diag.get("gpu_backend_used", False))
            s_ts = diag.get("start_ts")
            e_ts = diag.get("end_ts")
            if used_gpu:
                gpu_count += 1
                if s_ts is not None and e_ts is not None:
                    gpu_intervals.append((float(s_ts), float(e_ts)))
            else:
                cpu_count += 1
                if s_ts is not None and e_ts is not None:
                    cpu_intervals.append((float(s_ts), float(e_ts)))

            candidate_trace.append({
                "request_id": res.request_id,
                "status": res.status,
                "model_family": diag.get("model_family"),
                "execution_device": diag.get("execution_device", "cuda:0" if used_gpu else "cpu"),
                "gpu_backend_used": used_gpu,
                "gpu_memory_mb": diag.get("gpu_memory_mb", res.gpu_memory_mb),
                "worker_pid": diag.get("worker_pid"),
                "start_ts": s_ts,
                "end_ts": e_ts,
                "train_s": diag.get("train_s"),
                "fallback_reason": diag.get("fallback_reason"),
            })

        overlap_ms = _compute_cpu_gpu_overlap_ms(cpu_intervals, gpu_intervals)
        if gpu_count > 0 and cpu_count > 0 and overlap_ms > 0.0:
            exec_level = "L4"
        elif gpu_count > 0:
            exec_level = "L2"
        else:
            exec_level = "L0"

        smi_snap = query_nvidia_smi_telemetry() if (self.device != "cpu" and gpu_count > 0) else None
        self.polyglot_telemetry_ = {
            "device_mode": self.device,
            "execution_level": exec_level,
            "gpu_candidates_executed": gpu_count,
            "cpu_candidates_executed": cpu_count,
            "cpu_gpu_overlap_ms": overlap_ms,
            "cuda_probe": dict(self._cuda_probe),
            "acr_runtime": dict(self.runtime_telemetry_),
            "nvidia_smi": smi_snap,
            "candidates": candidate_trace,
        }
        return self.polyglot_telemetry_

    def search(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        dataset_name: str = "custom_dataset",
        budget: int = 50,
        timeout_seconds: float = 300.0,
        deadline_timestamp: Optional[float] = None,
    ) -> dict[str, Any]:
        """Executes an evidence-guided discovery campaign up to evaluation budget."""
        start_t = time.monotonic()
        self.search_space.n_samples_hint = len(X_train)
        split_hash = compute_data_split_hash(X_train, y_train, X_val, y_val)

        n_classes_hint = int(len(np.unique(y_train))) if self.is_classification else 1
        warmup_candidates = self._build_warmup_candidates(
            X_train, budget, n_classes=n_classes_hint, timeout_seconds=timeout_seconds
        )

        spec = ExperimentSpec(
            experiment_id=f"exp_{dataset_name}_{self.seed}_{int(time.time())}",
            dataset_name=dataset_name,
            search_budget=ResourceBudget(
                max_evaluations=budget,
                max_wallclock_seconds=timeout_seconds,
                max_memory_mb=self.max_memory_mb,
            ),
            random_seed=self.seed,
            use_multi_fidelity=isinstance(self.fidelity_policy, DelayedPruningPolicy),
        )

        self.ledger.append_event(
            event_id=f"start_{spec.experiment_id}",
            experiment_id=spec.experiment_id,
            event_type="experiment_started",
            payload={"dataset": dataset_name, "budget": budget, "seed": self.seed, "n_jobs": self.n_jobs},
        )

        evaluations_completed = 0
        generation = 0
        trajectory: list[float] = []

        n_cols = X_train.shape[1] if X_train.ndim > 1 else 1
        workload_cells = len(X_train) * n_cols
        heavy_isolation_workload = n_cols >= 500 or workload_cells >= 50_000
        hybrid_active = self._is_hybrid_gpu_active()
        gpu_fams = set(self._gpu_eligible_families())
        rem_entry_s = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
        allow_pool_by_time = float(timeout_seconds) > 2.5 and rem_entry_s > 2.5
        use_parallel_pool = (
            type(self.eval_pipeline) is StandardEvaluationPipeline
            and allow_pool_by_time
            and (
                (self.thread_policy.outer_workers > 1 and budget > 1)
                or (heavy_isolation_workload and budget >= 1)
            )
        )
        if self.device == "gpu" and use_parallel_pool:
            # Serialize GPU-only searches onto a single GPU worker to prevent 4GB VRAM thrashing
            outer_workers = 1
        else:
            outer_workers = self.thread_policy.outer_workers if use_parallel_pool else 1
        task_type = "classification" if self.is_classification else "regression"

        saved_env: dict[str, Optional[str]] = {}
        workers: list[dict[str, Any]] = []
        try:
            if use_parallel_pool:
                for key, val in self.thread_policy.env_applied.items():
                    saved_env[key] = os.environ.get(key)
                    os.environ[key] = val
                saved_env["AMDE_INNER_THREADS"] = os.environ.get("AMDE_INNER_THREADS")
                os.environ["AMDE_INNER_THREADS"] = str(self.thread_policy.inner_threads)

                ctx = multiprocessing.get_context("spawn")
                for w_idx in range(outer_workers):
                    req_parent, req_child = ctx.Pipe(duplex=False)
                    res_parent, res_child = ctx.Pipe(duplex=False)
                    proc = ctx.Process(
                        target=_parallel_worker_loop,
                        args=(
                            req_parent,
                            res_child,
                            self.metric,
                            task_type,
                            outer_workers,
                            self.thread_policy.inner_threads,
                            dict(self.thread_policy.env_applied),
                            dict(self._cuda_probe),
                        ),
                        name=f"amde-worker-{w_idx}",
                    )
                    proc.start()
                    req_parent.close()
                    res_child.close()
                    workers.append({
                        "proc": proc,
                        "req": req_child,
                        "res": res_parent,
                        "alive": True,
                        "ready": False,
                        "busy": False,
                    })

                unready = list(range(len(workers)))
                while unready:
                    rem_boot = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp) - 0.25
                    if rem_boot <= 0.0:
                        for w_idx in unready:
                            workers[w_idx]["alive"] = False
                        break
                    wait_conns = [workers[w_idx]["res"] for w_idx in unready]
                    ready_conns = set(multiprocessing.connection.wait(wait_conns, timeout=min(0.05, rem_boot)))
                    still_unready: list[int] = []
                    for w_idx in unready:
                        w = workers[w_idx]
                        if w["res"] in ready_conns:
                            try:
                                msg = w["res"].recv()
                            except (EOFError, BrokenPipeError, OSError):
                                w["alive"] = False
                                continue
                            if msg != "READY":
                                w["alive"] = False
                                continue
                            rem_send = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp) - 0.25
                            if rem_send <= 0.0:
                                w["alive"] = False
                                continue
                            try:
                                w["req"].send((X_train, y_train, X_val, y_val))
                                w["ready"] = True
                            except Exception:
                                w["alive"] = False
                        elif not w["proc"].is_alive():
                            w["alive"] = False
                        else:
                            still_unready.append(w_idx)
                    unready = still_unready

            while evaluations_completed < budget:
                remaining_s = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
                if remaining_s <= 0.20:
                    break

                batch_target = min(outer_workers, budget - evaluations_completed)
                prepared_batch: list[dict[str, Any]] = []
                batch_has_gpu = False
                attempts = 0
                max_attempts = max(16, batch_target * 12)

                while len(prepared_batch) < batch_target and attempts < max_attempts:
                    attempts += 1
                    remaining_s = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
                    if remaining_s <= 0.20:
                        break

                    generation += 1
                    budget_fraction = (evaluations_completed + len(prepared_batch)) / max(1, budget)
                    chosen_strat_name = self.controller.select_strategy(self.rng, budget_fraction=budget_fraction)
                    strategy = self.portfolio.get(chosen_strat_name)
                    if strategy is None:
                        continue

                    if warmup_candidates:
                        proposals = [warmup_candidates.pop(0)]
                        if chosen_strat_name not in self.portfolio.strategy_names:
                            chosen_strat_name = self.portfolio.strategy_names[0]
                    elif (
                        hybrid_active
                        and use_parallel_pool
                        and (not batch_has_gpu)
                        and len(prepared_batch) == batch_target - 1
                        and gpu_fams
                    ):
                        gpu_cand = self._sample_gpu_candidate(generation, chosen_strat_name)
                        if gpu_cand is not None:
                            proposals = [gpu_cand]
                        else:
                            proposals = strategy.propose(
                                n=1,
                                rng=self.rng,
                                archives={"elite_archive": self.elite_archive, "deduplicator": self.deduplicator},
                                budget_fraction=budget_fraction,
                                generation=generation,
                            )
                    else:
                        proposals = strategy.propose(
                            n=1,
                            rng=self.rng,
                            archives={"elite_archive": self.elite_archive, "deduplicator": self.deduplicator},
                            budget_fraction=budget_fraction,
                            generation=generation,
                        )

                    stop_due_to_time = False
                    for cand in proposals:
                        if len(prepared_batch) >= batch_target:
                            break
                        rem_now = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
                        if rem_now <= 0.25:
                            stop_due_to_time = True
                            break
                        if not self._candidate_fits_remaining_time(cand, rem_now):
                            continue

                        retry = 0
                        while self.deduplicator.has_seen(cand.canonical_hash) and retry < 25:
                            retry += 1
                            if retry <= 12:
                                cand = self.search_space.mutate_candidate(
                                    cand, self.rng, generation=generation, scale=0.20 + 0.05 * retry
                                )
                            else:
                                cand = self.search_space.sample_random(self.rng)
                            cand = Candidate(
                                genome=cand.genome,
                                canonical_hash=cand.canonical_hash,
                                generation=generation,
                                strategy_used=chosen_strat_name,
                                parent_hashes=cand.parent_hashes,
                            )

                        c_hash = cand.canonical_hash
                        if self.deduplicator.is_duplicate(c_hash):
                            self.controller.update_feedback(
                                chosen_strat_name,
                                val_score=0.0,
                                train_duration=0.001,
                                is_novel=False,
                                is_duplicate=True,
                                is_failure=False,
                            )
                            continue

                        self.deduplicator.register(c_hash)
                        eval_idx = evaluations_completed + len(prepared_batch)
                        initial_fidelity = self.fidelity_policy.get_initial_fidelity(eval_idx)
                        cache_key = make_evaluation_cache_key(
                            candidate_hash=c_hash,
                            dataset_id=dataset_name,
                            split_hash=split_hash,
                            seed=self.seed,
                            fidelity_rung=initial_fidelity.rung_id,
                            metric_id=self.metric,
                        )
                        cached_res = self.eval_cache.get(cache_key)
                        cand_budget_s = max(0.25, min(float(timeout_seconds), rem_now * 0.80, rem_now - 0.15))
                        cand_budget = ResourceBudget(
                            max_evaluations=budget,
                            max_wallclock_seconds=cand_budget_s,
                            max_memory_mb=self.max_memory_mb,
                        )
                        req = EvaluationRequest(
                            request_id=f"eval_{eval_idx}_{c_hash[:8]}",
                            candidate=cand,
                            dataset_id=dataset_name,
                            split_hash=split_hash,
                            seed=self.seed,
                            fidelity=initial_fidelity,
                            resource_budget=cand_budget,
                            timeout_seconds=cand_budget_s,
                            primary_metric_name=self.metric,
                        )
                        cand_fam = cand.genome.get("model", {}).get("family", "")
                        if hybrid_active and cand_fam in gpu_fams and not batch_has_gpu:
                            exec_device = "hybrid"
                            slot = "gpu"
                            batch_has_gpu = True
                        elif hybrid_active:
                            exec_device = "cpu"
                            slot = "cpu"
                        else:
                            exec_device = self.device
                            slot = "gpu" if (self.device == "gpu") else "cpu"
                        prepared_batch.append({
                            "cand": cand,
                            "chosen_strat_name": chosen_strat_name,
                            "strategy": strategy,
                            "initial_fidelity": initial_fidelity,
                            "cache_key": cache_key,
                            "cached_res": cached_res,
                            "req": req,
                            "exec_device": exec_device,
                            "slot": slot,
                        })
                    if stop_due_to_time:
                        break

                if not prepared_batch:
                    break

                batch_results: list[Optional[EvaluationResult]] = [None] * len(prepared_batch)
                if not use_parallel_pool:
                    for idx, item in enumerate(prepared_batch):
                        res = item["cached_res"]
                        if res is None:
                            res = self.eval_pipeline.execute(
                                item["req"], X_train, y_train, X_val, y_val, device=item["exec_device"]
                            )
                            self.eval_cache.put(item["cache_key"], res)
                        batch_results[idx] = res
                else:
                    in_flight: list[tuple[int, int, float]] = []
                    assigned_workers: set[int] = set()
                    for idx, item in enumerate(prepared_batch):
                        if item["cached_res"] is not None:
                            batch_results[idx] = item["cached_res"]
                            continue
                        if hybrid_active and len(workers) >= 2:
                            if item["slot"] == "gpu" and 0 not in assigned_workers:
                                w_idx = 0
                            else:
                                cpu_candidates = [w for w in range(1, len(workers)) if w not in assigned_workers]
                                if cpu_candidates:
                                    w_idx = cpu_candidates[0]
                                else:
                                    avail_w = [w for w in range(len(workers)) if w not in assigned_workers]
                                    w_idx = avail_w[0] if avail_w else (len(in_flight) % len(workers))
                        else:
                            w_idx = len(in_flight) % len(workers)
                        assigned_workers.add(w_idx)
                        worker = workers[w_idx]
                        if not worker["alive"] or not worker["proc"].is_alive():
                            res = self.eval_pipeline.execute(
                                item["req"], X_train, y_train, X_val, y_val, device=item["exec_device"]
                            )
                            self.eval_cache.put(item["cache_key"], res)
                            batch_results[idx] = res
                            continue
                        submit_ts = time.time()
                        worker["busy"] = True
                        worker["req"].send((item["req"], submit_ts, item["exec_device"]))
                        in_flight.append((idx, w_idx, submit_ts))

                    pending = list(in_flight)
                    while pending:
                        rem_wait = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
                        if rem_wait <= 0.05:
                            break
                        wait_conns = [workers[w_idx]["res"] for _, w_idx, _ in pending]
                        ready_conns = set(multiprocessing.connection.wait(wait_conns, timeout=min(0.05, rem_wait)))
                        still_pending: list[tuple[int, int, float]] = []
                        for idx, w_idx, submit_ts in pending:
                            worker = workers[w_idx]
                            if worker["res"] in ready_conns:
                                worker["busy"] = False
                                try:
                                    res = worker["res"].recv()
                                except (EOFError, BrokenPipeError, OSError):
                                    worker["alive"] = False
                                    item = prepared_batch[idx]
                                    now_ts = time.time()
                                    res = EvaluationResult(
                                        request_id=item["req"].request_id,
                                        candidate_hash=item["cand"].canonical_hash,
                                        status="failed",
                                        primary_metric=self.eval_pipeline._failure_primary_metric(),
                                        metrics=self.eval_pipeline._empty_failure_metrics(),
                                        fidelity=item["initial_fidelity"],
                                        train_duration_seconds=round(max(0.0, now_ts - submit_ts), 4),
                                        inference_latency_ms=0.0,
                                        peak_memory_mb=0.0,
                                        evaluator_version=self.eval_pipeline.VERSION,
                                        error_message="Worker process exited unexpectedly during candidate evaluation",
                                        diagnostics={
                                            "worker_pid": worker["proc"].pid,
                                            "submit_ts": submit_ts,
                                            "start_ts": submit_ts,
                                            "end_ts": now_ts,
                                            "preprocess_s": 0.0,
                                            "train_s": 0.0,
                                            "predict_s": 0.0,
                                            "eval_s": 0.0,
                                            "effective_n_jobs": self.thread_policy.inner_threads,
                                            "memory_mb": 0.0,
                                        },
                                    )
                                batch_results[idx] = res
                                self.eval_cache.put(prepared_batch[idx]["cache_key"], res)
                            elif not worker["proc"].is_alive():
                                worker["busy"] = False
                                recv_failed = False
                                res = None
                                if worker["res"].poll(0.05):
                                    try:
                                        res = worker["res"].recv()
                                    except (EOFError, BrokenPipeError, OSError):
                                        recv_failed = True
                                if res is None or recv_failed:
                                    worker["alive"] = False
                                    item = prepared_batch[idx]
                                    now_ts = time.time()
                                    res = EvaluationResult(
                                        request_id=item["req"].request_id,
                                        candidate_hash=item["cand"].canonical_hash,
                                        status="failed",
                                        primary_metric=self.eval_pipeline._failure_primary_metric(),
                                        metrics=self.eval_pipeline._empty_failure_metrics(),
                                        fidelity=item["initial_fidelity"],
                                        train_duration_seconds=round(max(0.0, now_ts - submit_ts), 4),
                                        inference_latency_ms=0.0,
                                        peak_memory_mb=0.0,
                                        evaluator_version=self.eval_pipeline.VERSION,
                                        error_message="Worker process terminated unexpectedly",
                                        diagnostics={
                                            "worker_pid": worker["proc"].pid,
                                            "submit_ts": submit_ts,
                                            "start_ts": submit_ts,
                                            "end_ts": now_ts,
                                            "preprocess_s": 0.0,
                                            "train_s": 0.0,
                                            "predict_s": 0.0,
                                            "eval_s": 0.0,
                                            "effective_n_jobs": self.thread_policy.inner_threads,
                                            "memory_mb": 0.0,
                                        },
                                    )
                                batch_results[idx] = res
                                self.eval_cache.put(prepared_batch[idx]["cache_key"], res)
                            else:
                                still_pending.append((idx, w_idx, submit_ts))
                        pending = still_pending

                    if pending:
                        # Hard deadline expired while workers were running: terminate/kill cleanly under shared deadlines
                        for _, w_idx, _ in pending:
                            proc = workers[w_idx]["proc"]
                            if proc.is_alive():
                                try:
                                    proc.terminate()
                                except Exception:
                                    pass
                        term_deadline = time.monotonic() + 0.25
                        for _, w_idx, _ in pending:
                            proc = workers[w_idx]["proc"]
                            if proc.is_alive():
                                try:
                                    proc.join(timeout=max(0.0, term_deadline - time.monotonic()))
                                except Exception:
                                    pass
                        for _, w_idx, _ in pending:
                            proc = workers[w_idx]["proc"]
                            if proc.is_alive():
                                try:
                                    proc.kill()
                                except Exception:
                                    pass
                        for _, w_idx, _ in pending:
                            proc = workers[w_idx]["proc"]
                            if proc.is_alive():
                                try:
                                    proc.join(timeout=0.1)
                                except Exception:
                                    pass
                        for idx, w_idx, submit_ts in pending:
                            worker = workers[w_idx]
                            proc = worker["proc"]
                            worker["alive"] = False
                            item = prepared_batch[idx]
                            now_ts = time.time()
                            batch_results[idx] = EvaluationResult(
                                request_id=item["req"].request_id,
                                candidate_hash=item["cand"].canonical_hash,
                                status="timeout",
                                primary_metric=self.eval_pipeline._failure_primary_metric(),
                                metrics=self.eval_pipeline._empty_failure_metrics(),
                                fidelity=item["initial_fidelity"],
                                train_duration_seconds=round(max(0.0, now_ts - submit_ts), 4),
                                inference_latency_ms=0.0,
                                peak_memory_mb=0.0,
                                evaluator_version=self.eval_pipeline.VERSION,
                                error_message="Wall-clock budget expired during concurrent candidate evaluation",
                                diagnostics={
                                    "worker_pid": proc.pid,
                                    "submit_ts": submit_ts,
                                    "start_ts": submit_ts,
                                    "end_ts": now_ts,
                                    "preprocess_s": 0.0,
                                    "train_s": round(max(0.0, now_ts - submit_ts), 6),
                                    "predict_s": 0.0,
                                    "eval_s": 0.0,
                                    "effective_n_jobs": self.thread_policy.inner_threads,
                                    "memory_mb": 0.0,
                                },
                            )

                for idx, item in enumerate(prepared_batch):
                    if evaluations_completed >= budget:
                        break
                    res = batch_results[idx]
                    if res is None:
                        continue
                    cand = item["cand"]
                    initial_fidelity = item["initial_fidelity"]
                    c_hash = cand.canonical_hash

                    # Multi-fidelity promotion logic
                    promo_rem_s = self._remaining_seconds(start_t, timeout_seconds, deadline_timestamp)
                    fam = cand.genome.get("model", {}).get("family", "")
                    min_promo_req = 1.6 if fam == "catboost" else 0.65
                    if initial_fidelity.rung_id == 0 and promo_rem_s > min_promo_req and res.status == "completed":
                        elite_scores = [e["score"] for e in self.elite_archive.entries]
                        if self.fidelity_policy.should_promote(res.primary_metric, evaluations_completed, elite_scores):
                            full_fidelity = FidelityLevel.full_fidelity()
                            full_cache_key = make_evaluation_cache_key(
                                candidate_hash=c_hash,
                                dataset_id=dataset_name,
                                split_hash=split_hash,
                                seed=self.seed,
                                fidelity_rung=full_fidelity.rung_id,
                                metric_id=self.metric,
                            )
                            cached_full = self.eval_cache.get(full_cache_key)
                            if cached_full is not None:
                                full_res = cached_full
                            else:
                                promo_budget_s = max(0.35, min(float(timeout_seconds), promo_rem_s * 0.85))
                                req_full = EvaluationRequest(
                                    request_id=f"eval_{evaluations_completed}_{c_hash[:8]}_full",
                                    candidate=cand,
                                    dataset_id=dataset_name,
                                    split_hash=split_hash,
                                    seed=self.seed,
                                    fidelity=full_fidelity,
                                    resource_budget=ResourceBudget(
                                        max_evaluations=budget,
                                        max_wallclock_seconds=promo_budget_s,
                                        max_memory_mb=self.max_memory_mb,
                                    ),
                                    timeout_seconds=promo_budget_s,
                                    primary_metric_name=self.metric,
                                )
                                full_res = self.eval_pipeline.execute(
                                    req_full, X_train, y_train, X_val, y_val, device=item.get("exec_device", self.device)
                                )
                                self.eval_cache.put(full_cache_key, full_res)

                            self.fidelity_policy.record_dual_evaluation(res.primary_metric, full_res.primary_metric)
                            res = full_res

                    evaluations_completed += 1
                    self._record_outcome(
                        cand=cand,
                        res=res,
                        chosen_strat_name=item["chosen_strat_name"],
                        strategy=item["strategy"],
                        evaluations_completed=evaluations_completed,
                        start_t=start_t,
                        trajectory=trajectory,
                    )
        finally:
            for worker in workers:
                proc = worker["proc"]
                if worker["alive"] and proc.is_alive() and worker.get("ready") and not worker.get("busy"):
                    try:
                        worker["req"].send(None)
                    except Exception:
                        pass
                try:
                    worker["req"].close()
                except Exception:
                    pass
                try:
                    worker["res"].close()
                except Exception:
                    pass
            join_deadline = time.monotonic() + 0.4
            for worker in workers:
                proc = worker["proc"]
                if proc.is_alive():
                    rem_join = max(0.0, join_deadline - time.monotonic())
                    try:
                        proc.join(timeout=rem_join)
                    except Exception:
                        pass
            for worker in workers:
                proc = worker["proc"]
                if proc.is_alive():
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            term_deadline = time.monotonic() + 0.25
            for worker in workers:
                proc = worker["proc"]
                if proc.is_alive():
                    rem_term = max(0.0, term_deadline - time.monotonic())
                    try:
                        proc.join(timeout=rem_term)
                    except Exception:
                        pass
            for worker in workers:
                proc = worker["proc"]
                if proc.is_alive():
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for worker in workers:
                proc = worker["proc"]
                if proc.is_alive():
                    try:
                        proc.join(timeout=0.1)
                    except Exception:
                        pass
            for key, old_val in saved_env.items():
                if old_val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_val

        polyglot_telemetry = self._finalize_polyglot_telemetry()
        best_score_val = round(float(self.incumbent_score), 5) if np.isfinite(self.incumbent_score) else 0.0
        self.ledger.append_event(
            event_id=f"end_{spec.experiment_id}",
            experiment_id=spec.experiment_id,
            event_type="experiment_completed",
            payload={
                "evaluations": evaluations_completed,
                "best_score": best_score_val,
                "best_hash": self.incumbent_candidate.canonical_hash if self.incumbent_candidate else None,
                "execution_level": polyglot_telemetry["execution_level"],
                "cpu_gpu_overlap_ms": polyglot_telemetry["cpu_gpu_overlap_ms"],
            },
        )

        return {
            "experiment_id": spec.experiment_id,
            "incumbent_score": self.incumbent_score,
            "incumbent_candidate": self.incumbent_candidate.to_dict() if self.incumbent_candidate else None,
            "evaluations_completed": evaluations_completed,
            "trajectory": trajectory,
            "duplicate_rate": self.deduplicator.duplicate_rate,
            "total_unique": self.deduplicator.total_unique,
            "strategy_shares": self.controller.get_allocation_shares(),
            "pareto_size": len(self.pareto_archive.frontier),
            "hypervolume_2d": self.pareto_archive.calculate_2d_hypervolume(),
            "hypervolume_3d": self.pareto_archive.calculate_3d_hypervolume(),
            "ledger_sha256": self.ledger.compute_ledger_sha256(),
            "total_duration_seconds": round(time.monotonic() - start_t, 2),
            "primary_metric_name": self.metric,
            "thread_budget_policy": self.thread_policy.to_dict(),
            "polyglot_telemetry": polyglot_telemetry,
        }

    def evaluate_sealed_holdout(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        holdout: SealedHoldoutTest,
        token: str,
    ) -> float:
        """Evaluates winning candidate strictly on sealed holdout using token authorization (BOT-05)."""
        if self.incumbent_candidate is None:
            return 0.0
        if not token:
            raise EvaluationError("Explicit authorization token required to evaluate sealed holdout")
        return holdout.evaluate(
            candidate=self.incumbent_candidate,
            X_train=X_train,
            y_train=y_train,
            token=token,
            seed=self.seed,
        )

    def get_failure_summary(self) -> dict[str, Any]:
        """Produces a structured diagnostic summary of candidate evaluation outcomes."""
        total_evals = len(self.trial_history) + len(self.failure_history)
        failed_evals = len(self.failure_history)
        completed_evals = len(self.trial_history)
        reasons: dict[str, int] = {}
        by_family: dict[str, int] = {}
        for f in self.failure_history:
            msg = f.get("error_message") or f.get("status") or "unknown"
            reasons[msg] = reasons.get(msg, 0) + 1
            fam = f.get("family", "unknown")
            by_family[fam] = by_family.get(fam, 0) + 1
        return {
            "total_candidates_generated": total_evals,
            "candidates_completed": completed_evals,
            "candidates_failed": failed_evals,
            "failure_counts_by_family": by_family,
            "failure_reasons": reasons,
        }
