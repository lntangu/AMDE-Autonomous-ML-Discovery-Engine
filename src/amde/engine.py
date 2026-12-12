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

import copy
import logging
import os
import random
import tempfile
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
from amde.core.identity import (
    compute_candidate_hash,
    compute_data_split_hash,
    make_evaluation_cache_key,
)
from amde.evaluation.pipeline import StandardEvaluationPipeline
from amde.evaluation.sealed import SealedHoldoutTest
from amde.fidelity.policy import DelayedPruningPolicy, FidelityPolicy, FullFidelityPolicy
from amde.hardware.profile import HardwareProfile
from amde.ledger.event_ledger import EventLedger
from amde.space.search_space import SearchSpace
from amde.strategy.portfolio import StrategyPortfolio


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
    ):
        self.seed = seed
        self.stacking_k = stacking_k
        self.is_classification = is_classification
        if (not is_classification) and metric == "balanced_accuracy":
            self.metric = "r2"
        else:
            self.metric = metric
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

        self.hardware = HardwareProfile.detect()
        self.search_space = SearchSpace(n_features=n_features, is_classification=is_classification)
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
            task_type="classification" if is_classification else "regression",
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
        start_time_iso = utc_now_iso()
        start_t = time.monotonic()
        self.search_space.n_samples_hint = len(X_train)
        split_hash = compute_data_split_hash(X_train, y_train, X_val, y_val)

        # Warmup priority queue for larger datasets so high-throughput GBDTs always evaluate early
        warmup_candidates: list[Candidate] = []
        if len(X_train) > 5000 and budget >= 3:
            default_prep = {
                "imputer": "median",
                "scaler": "none",
                "feature_selection": "none",
                "k_features": max(1, X_train.shape[1]),
            }
            starter_specs = [
                {"family": "lgbm", "n_estimators": 200, "max_depth": 10, "learning_rate": 0.08, "num_leaves": 63, "subsample": 0.85},
                {"family": "xgboost", "n_estimators": 200, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
                {"family": "catboost", "iterations": 200, "depth": 7, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
            ]
            from amde.core.identity import compute_candidate_hash
            for mspec in starter_specs:
                g = {"preprocessing": dict(default_prep), "model": dict(mspec)}
                warmup_candidates.append(
                    Candidate(
                        genome=g,
                        canonical_hash=compute_candidate_hash(g),
                        generation=0,
                        strategy_used="warmup_gbdt",
                        parent_hashes=(),
                    )
                )

        spec = ExperimentSpec(
            experiment_id=f"exp_{dataset_name}_{self.seed}_{int(time.time())}",
            dataset_name=dataset_name,
            search_budget=ResourceBudget(max_evaluations=budget, max_wallclock_seconds=timeout_seconds),
            random_seed=self.seed,
            use_multi_fidelity=isinstance(self.fidelity_policy, DelayedPruningPolicy),
        )

        self.ledger.append_event(
            event_id=f"start_{spec.experiment_id}",
            experiment_id=spec.experiment_id,
            event_type="experiment_started",
            payload={"dataset": dataset_name, "budget": budget, "seed": self.seed},
        )

        evaluations_completed = 0
        generation = 0
        trajectory = []

        while evaluations_completed < budget:
            if time.monotonic() - start_t >= timeout_seconds:
                break
            if deadline_timestamp is not None and time.monotonic() >= deadline_timestamp:
                break

            generation += 1
            budget_fraction = evaluations_completed / max(1, budget)

            # 1. Controller selects strategy
            chosen_strat_name = self.controller.select_strategy(self.rng, budget_fraction=budget_fraction)
            strategy = self.portfolio.get(chosen_strat_name)
            if strategy is None:
                continue

            # 2. Strategy proposes candidate (dequeue scaled warmup starters first if any)
            if warmup_candidates:
                proposals = [warmup_candidates.pop(0)]
                if chosen_strat_name not in self.portfolio.strategy_names:
                    chosen_strat_name = self.portfolio.strategy_names[0]
            else:
                proposals = strategy.propose(
                    n=1,
                    rng=self.rng,
                    archives={"elite_archive": self.elite_archive, "deduplicator": self.deduplicator},
                    budget_fraction=budget_fraction,
                    generation=generation,
                )

            for cand in proposals:
                if evaluations_completed >= budget:
                    break
                # Remaining time check before starting candidate
                remaining_s = timeout_seconds - (time.monotonic() - start_t)
                if deadline_timestamp is not None:
                    remaining_s = min(remaining_s, deadline_timestamp - time.monotonic())
                cand_fam = cand.genome.get("model", {}).get("family", "")
                if remaining_s <= 0.20:
                    break
                if cand_fam in ("mlp", "kernel_svc", "kernel_ridge") and remaining_s < 1.2:
                    break
                if cand_fam == "catboost" and remaining_s < 2.2:
                    break

                # Novelty Enforcement: adaptively mutate or resample if already seen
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

                # 3. Deduplication Check (BOT-02)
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

                # 4. Determine evaluation fidelity
                initial_fidelity = self.fidelity_policy.get_initial_fidelity(evaluations_completed)

                # 5. Check evaluation cache
                cache_key = make_evaluation_cache_key(
                    candidate_hash=c_hash,
                    dataset_id=dataset_name,
                    split_hash=split_hash,
                    seed=self.seed,
                    fidelity_rung=initial_fidelity.rung_id,
                    metric_id=self.metric,
                )
                cached_res = self.eval_cache.get(cache_key)

                cand_budget_s = max(0.35, min(float(timeout_seconds), remaining_s * 0.85))
                cand_budget = ResourceBudget(max_evaluations=budget, max_wallclock_seconds=cand_budget_s)

                if cached_res is not None:
                    res = cached_res
                else:
                    req = EvaluationRequest(
                        request_id=f"eval_{evaluations_completed}_{c_hash[:8]}",
                        candidate=cand,
                        dataset_id=dataset_name,
                        split_hash=split_hash,
                        seed=self.seed,
                        fidelity=initial_fidelity,
                        resource_budget=cand_budget,
                        primary_metric_name=self.metric,
                    )
                    res = self.eval_pipeline.execute(req, X_train, y_train, X_val, y_val)
                    self.eval_cache.put(cache_key, res)

                # 6. Multi-fidelity promotion logic
                promo_rem_s = timeout_seconds - (time.monotonic() - start_t)
                if deadline_timestamp is not None:
                    promo_rem_s = min(promo_rem_s, deadline_timestamp - time.monotonic())
                fam = cand.genome.get("model", {}).get("family", "")
                min_promo_req = 1.6 if fam == "catboost" else 0.65
                if initial_fidelity.rung_id == 0 and promo_rem_s > min_promo_req:
                    elite_scores = [e["score"] for e in self.elite_archive.entries]
                    if self.fidelity_policy.should_promote(res.primary_metric, evaluations_completed, elite_scores):
                        # Promote to Full Fidelity (Rung 2)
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
                                resource_budget=ResourceBudget(max_evaluations=budget, max_wallclock_seconds=promo_budget_s),
                                primary_metric_name=self.metric,
                            )
                            full_res = self.eval_pipeline.execute(req_full, X_train, y_train, X_val, y_val)
                            self.eval_cache.put(full_cache_key, full_res)

                        self.fidelity_policy.record_dual_evaluation(res.primary_metric, full_res.primary_metric)
                        res = full_res
                    else:
                        # Pruned early at Rung 0
                        pass

                evaluations_completed += 1
                val_score = res.primary_metric
                train_duration = res.train_duration_seconds
                inf_latency = res.inference_latency_ms
                mem_mb = res.peak_memory_mb

                # 7. Update Archives (Strictly exclude failures and non-finite scores)
                improved = False
                is_valid_eval = (
                    res.status == "completed"
                    and np.isfinite(val_score)
                    and ((val_score > 0.0) if self.is_classification else True)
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

                # 8. Controller Feedback
                self.controller.update_feedback(
                    chosen_strat_name,
                    val_score=val_score,
                    train_duration=train_duration,
                    is_novel=True,
                    is_duplicate=False,
                    is_failure=(res.status != "completed"),
                )
                strategy.record_feedback(c_hash, val_score, improved=improved)
                safe_incumbent = float(self.incumbent_score) if np.isfinite(self.incumbent_score) else 0.0
                trajectory.append(round(safe_incumbent, 5))

                self.trial_history.append({
                    "trial_id": evaluations_completed,
                    "elapsed_seconds": round(time.perf_counter() - start_t, 3),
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

        end_time_iso = utc_now_iso()
        best_score_val = round(float(self.incumbent_score), 5) if np.isfinite(self.incumbent_score) else 0.0
        self.ledger.append_event(
            event_id=f"end_{spec.experiment_id}",
            experiment_id=spec.experiment_id,
            event_type="experiment_completed",
            payload={
                "evaluations": evaluations_completed,
                "best_score": best_score_val,
                "best_hash": self.incumbent_candidate.canonical_hash if self.incumbent_candidate else None,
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
            "total_duration_seconds": round(time.perf_counter() - start_t, 2),
            "primary_metric_name": self.metric,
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
