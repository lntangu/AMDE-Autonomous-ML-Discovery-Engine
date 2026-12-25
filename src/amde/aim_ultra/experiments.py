"""Preregistered experiment engine, all-outcome anti-survival-bias ledger, and cluster-aware statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

from amde.research.statistics import bootstrap_mean_ci, holm_bonferroni, paired_sign_flip

from .contracts import (
    CanonicalRecord,
    DataFingerprintSummary,
    EvidencePointer,
    ExperimentProtocolError,
    QualificationStatus,
    ResourceBudget,
    ResourceSnapshot,
    SCHEMA_VERSION,
    SplitRole,
    TestOutcome,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
)
from .data import check_family_separation


@dataclass(frozen=True)
class PreregisteredExperimentPlan(CanonicalRecord):
    """Frozen experiment protocol hashed before any run executes."""

    plan_id: str
    hypothesis_id: str
    hypothesis_statement: str
    primary_metric: str
    higher_is_better: bool
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    dataset_fingerprints: tuple[DataFingerprintSummary, ...]
    train_families: tuple[str, ...]
    holdout_families: tuple[str, ...]
    evaluator_policy_hash: str
    required_backend_id: str
    compute_budget: ResourceBudget
    alpha: float = 0.05
    min_effect_size: float = 0.0
    max_regression_tolerance: float = 0.0
    min_independent_clusters_for_qualification: int = 10
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.plan_id, "plan_id")
        require_non_empty_str(self.hypothesis_id, "hypothesis_id")
        require_non_empty_str(self.hypothesis_statement, "hypothesis_statement")
        require_non_empty_str(self.primary_metric, "primary_metric")
        require_sha256(self.evaluator_policy_hash, "evaluator_policy_hash")
        require_non_empty_str(self.required_backend_id, "required_backend_id")
        if len(self.arms) < 2 or len(set(self.arms)) != len(self.arms):
            raise ExperimentProtocolError("arms must contain at least 2 unique arm names")
        if not self.seeds:
            raise ExperimentProtocolError("seeds must be non-empty")
        for s in self.seeds:
            require_int_not_bool(s, "seed", min_value=0)
        require_finite_float(self.alpha, "alpha", min_value=1e-6, max_value=0.25)
        require_finite_float(self.min_effect_size, "min_effect_size", min_value=0.0)
        require_finite_float(self.max_regression_tolerance, "max_regression_tolerance", min_value=0.0)
        require_int_not_bool(
            self.min_independent_clusters_for_qualification,
            "min_independent_clusters_for_qualification",
            min_value=2,
        )
        check_family_separation(self.train_families, self.holdout_families, raise_on_leakage=True)

    def plan_hash(self) -> str:
        return self.content_hash()


@dataclass(frozen=True)
class RunOutcomeRecord(CanonicalRecord):
    """Single experiment run outcome — retains PASSED, FAILED, TIMEOUT, BLOCKED, SKIPPED, INCOMPLETE."""

    plan_hash: str
    run_id: str
    arm: str
    seed: int
    cluster_id: str
    generator_family: str
    split_role: SplitRole
    backend_id: str
    outcome: TestOutcome
    metric_value: float | None = None
    resource_snapshot: ResourceSnapshot | None = None
    evidence_pointer: EvidencePointer | None = None
    error_reason: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_sha256(self.plan_hash, "plan_hash")
        require_non_empty_str(self.run_id, "run_id")
        require_non_empty_str(self.arm, "arm")
        require_int_not_bool(self.seed, "seed", min_value=0)
        require_non_empty_str(self.cluster_id, "cluster_id")
        require_non_empty_str(self.generator_family, "generator_family")
        require_non_empty_str(self.backend_id, "backend_id")
        if not isinstance(self.outcome, TestOutcome):
            object.__setattr__(self, "outcome", TestOutcome(self.outcome))
        if not isinstance(self.split_role, SplitRole):
            object.__setattr__(self, "split_role", SplitRole(self.split_role))
        if self.metric_value is not None:
            require_finite_float(self.metric_value, "metric_value")


class AllOutcomeLedger:
    """Append-only experiment outcome collector enforcing matched backends and anti-survival-bias accounting."""

    def __init__(self, plan: PreregisteredExperimentPlan, *, require_matched_backend: bool = True) -> None:
        self.plan = plan
        self.plan_hash = plan.plan_hash()
        self.require_matched_backend = require_matched_backend
        self._records: list[RunOutcomeRecord] = []
        self._seen_run_ids: set[str] = set()
        self._seen_arm_seed_cluster: set[tuple[str, int, str]] = set()
        self._cluster_to_family: dict[str, str] = {}

    @property
    def records(self) -> tuple[RunOutcomeRecord, ...]:
        return tuple(self._records)

    def record(self, rec: RunOutcomeRecord) -> None:
        if rec.plan_hash != self.plan_hash:
            raise ExperimentProtocolError(f"Run {rec.run_id} plan_hash mismatch against preregistered plan")
        if rec.arm not in self.plan.arms:
            raise ExperimentProtocolError(f"Unregistered arm {rec.arm!r}; allowed={self.plan.arms}")
        if rec.seed not in self.plan.seeds:
            raise ExperimentProtocolError(f"Unregistered seed {rec.seed}; allowed={self.plan.seeds}")
        if self.require_matched_backend and rec.backend_id != self.plan.required_backend_id:
            raise ExperimentProtocolError(
                f"Backend confound rejected for {rec.run_id}: {rec.backend_id!r} != {self.plan.required_backend_id!r}"
            )
        if rec.split_role in (SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.SEALED_HOLDOUT):
            if rec.generator_family not in self.plan.holdout_families:
                raise ExperimentProtocolError(
                    f"Run {rec.run_id} claims holdout split but family {rec.generator_family!r} is not in plan.holdout_families"
                )
        elif rec.split_role in (SplitRole.TRAIN, SplitRole.VALIDATION, SplitRole.DEVELOPMENT):
            if rec.generator_family in self.plan.holdout_families:
                raise ExperimentProtocolError(
                    f"Run {rec.run_id} places holdout family {rec.generator_family!r} in split {rec.split_role.value}"
                )
            if self.plan.train_families and rec.generator_family not in self.plan.train_families:
                raise ExperimentProtocolError(
                    f"Run {rec.run_id} family {rec.generator_family!r} is not registered in plan.train_families"
                )
        prev_fam = self._cluster_to_family.get(rec.cluster_id)
        if prev_fam is not None and prev_fam != rec.generator_family:
            raise ExperimentProtocolError(
                f"Cluster {rec.cluster_id!r} mapped to conflicting families: {prev_fam!r} vs {rec.generator_family!r}"
            )
        triple = (rec.arm, rec.seed, rec.cluster_id)
        if triple in self._seen_arm_seed_cluster:
            raise ExperimentProtocolError(
                f"Duplicate (arm, seed, cluster_id)={triple} under run_id {rec.run_id!r} (denominator dilution blocked)"
            )
        if rec.run_id in self._seen_run_ids:
            raise ExperimentProtocolError(f"Duplicate run_id {rec.run_id!r} (no overwriting historical runs)")
        self._cluster_to_family[rec.cluster_id] = rec.generator_family
        self._seen_arm_seed_cluster.add(triple)
        self._seen_run_ids.add(rec.run_id)
        self._records.append(rec)

    def summary_report(self) -> dict[str, Any]:
        """Denominator-honest summary retaining every non-passed outcome."""
        overall: dict[str, int] = {o.value: 0 for o in TestOutcome}
        by_arm: dict[str, dict[str, Any]] = {}
        for arm in self.plan.arms:
            arm_recs = [r for r in self._records if r.arm == arm]
            counts = {o.value: 0 for o in TestOutcome}
            vals: list[float] = []
            for r in arm_recs:
                counts[r.outcome.value] += 1
                overall[r.outcome.value] += 1
                if r.outcome == TestOutcome.PASSED and r.metric_value is not None:
                    vals.append(r.metric_value)
            total = len(arm_recs)
            by_arm[arm] = {
                "total_recorded": total,
                "passed": counts[TestOutcome.PASSED.value],
                "failed": counts[TestOutcome.FAILED.value],
                "skipped": counts[TestOutcome.SKIPPED.value],
                "blocked_platform": counts[TestOutcome.BLOCKED_PLATFORM.value],
                "blocked_resource": counts[TestOutcome.BLOCKED_RESOURCE.value],
                "timeout": counts[TestOutcome.TIMEOUT.value],
                "incomplete": counts[TestOutcome.INCOMPLETE.value],
                "not_run": counts[TestOutcome.NOT_RUN.value],
                "completion_rate_over_all": (counts[TestOutcome.PASSED.value] / total) if total > 0 else 0.0,
                "passed_metric_mean": (float(np.mean(vals)) if vals else None),
            }
        return {
            "plan_id": self.plan.plan_id,
            "plan_hash": self.plan_hash,
            "total_recorded": len(self._records),
            "outcome_counts": overall,
            "by_arm": by_arm,
            "survival_bias_guard": "all failed/timeout/blocked/skipped/incomplete rows retained in denominator",
        }


def apply_holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Multiple-comparison adjustment reusing amde.research.statistics.holm_bonferroni."""
    if not p_values:
        return []
    keyed = {str(i): float(p) for i, p in enumerate(p_values)}
    adjusted = holm_bonferroni(keyed)
    return [
        {
            "index": i,
            "raw_p": float(adjusted[str(i)]["p_value"]),
            "adjusted_p": float(adjusted[str(i)]["p_adjusted"]),
            "reject_null": float(adjusted[str(i)]["p_adjusted"]) <= alpha,
        }
        for i in range(len(p_values))
    ]


def bonett_wright_spearman_ci(xs: Sequence[float], ys: Sequence[float], alpha: float = 0.05) -> dict[str, float | None]:
    """Rank-correlation with Bonett-Wright Fisher-z confidence interval (rejects NaN/Inf)."""
    require_finite_float(alpha, "alpha", min_value=1e-6, max_value=0.5)
    if len(xs) != len(ys) or len(xs) < 4:
        return {"rho": None, "ci_low": None, "ci_high": None, "n": float(len(xs))}
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ExperimentProtocolError("bonett_wright_spearman_ci received non-finite values")

    def _ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        i = 0
        n = arr.size
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    ra = _ranks(a)
    rb = _ranks(b)
    da = ra - np.mean(ra)
    db = rb - np.mean(rb)
    denom = math.sqrt(float(np.sum(da * da) * np.sum(db * db)))
    if denom == 0.0:
        return {"rho": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": float(len(xs))}
    rho = max(-0.999999, min(0.999999, float(np.sum(da * db) / denom)))
    z_crit = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    se = math.sqrt((1.0 + 0.5 * rho * rho) / float(len(xs) - 3))
    atanh = math.atanh(rho)
    return {
        "rho": round(rho, 6),
        "ci_low": round(math.tanh(atanh - z_crit * se), 6),
        "ci_high": round(math.tanh(atanh + z_crit * se), 6),
        "n": float(len(xs)),
    }


def rao_scott_wilson_upper(
    k_events: int,
    n_trials: int,
    cluster_sizes: Sequence[int],
    *,
    icc: float = 0.05,
    alpha: float = 0.05,
) -> float:
    """Design-effect-adjusted one-sided Wilson upper confidence bound for clustered binary rates."""
    require_int_not_bool(k_events, "k_events", min_value=0)
    require_int_not_bool(n_trials, "n_trials", min_value=0)
    require_finite_float(icc, "icc", min_value=0.0, max_value=1.0)
    require_finite_float(alpha, "alpha", min_value=1e-6, max_value=0.5)
    if n_trials <= 0 or not cluster_sizes:
        return 1.0
    if k_events > n_trials:
        raise ExperimentProtocolError(f"k_events={k_events} > n_trials={n_trials}")
    if any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in cluster_sizes):
        raise ExperimentProtocolError("cluster_sizes must contain positive ints")
    if sum(cluster_sizes) != n_trials:
        raise ExperimentProtocolError(f"sum(cluster_sizes)={sum(cluster_sizes)} != n_trials={n_trials}")
    m_bar = float(np.mean(np.asarray(cluster_sizes, dtype=np.float64)))
    deff = max(1.0, 1.0 + icc * (m_bar - 1.0))
    n_eff = max(1.0, float(n_trials) / deff)
    p_hat = float(k_events) / float(n_trials)
    z = NormalDist().inv_cdf(1.0 - alpha)
    denom = 1.0 + (z * z) / n_eff
    center = p_hat + (z * z) / (2.0 * n_eff)
    half = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n_eff)) / n_eff)
    return float(min(1.0, max(0.0, (center + half) / denom)))


def cluster_paired_comparison(
    ledger: AllOutcomeLedger,
    arm_baseline: str,
    arm_candidate: str,
    *,
    split_role: SplitRole | None = None,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compare two arms by independent cluster_id within a single split_role (anti-pseudoreplication & anti-survival-bias)."""
    roles_present = sorted({r.split_role.value for r in ledger.records if r.arm in (arm_baseline, arm_candidate)})
    if split_role is None:
        if len(roles_present) > 1:
            raise ExperimentProtocolError(
                f"Cannot mix multiple split_roles {roles_present} in cluster_paired_comparison; pass split_role explicitly"
            )
        scoped = [r for r in ledger.records if r.arm in (arm_baseline, arm_candidate)]
    else:
        scoped = [r for r in ledger.records if r.arm in (arm_baseline, arm_candidate) and r.split_role == split_role]

    base_by_cluster: dict[str, list[float]] = {}
    cand_by_cluster: dict[str, list[float]] = {}
    dropped_non_passed: dict[str, int] = {arm_baseline: 0, arm_candidate: 0}
    for r in scoped:
        if r.outcome != TestOutcome.PASSED or r.metric_value is None:
            dropped_non_passed[r.arm] += 1
            continue
        if r.arm == arm_baseline:
            base_by_cluster.setdefault(r.cluster_id, []).append(r.metric_value)
        elif r.arm == arm_candidate:
            cand_by_cluster.setdefault(r.cluster_id, []).append(r.metric_value)

    common = sorted(set(base_by_cluster.keys()) & set(cand_by_cluster.keys()))
    n_clusters = len(common)
    if n_clusters == 0:
        return {
            "status": QualificationStatus.PILOT_INCONCLUSIVE.value,
            "n_clusters": 0,
            "dropped_non_passed": dropped_non_passed,
            "reason": "no paired clusters with PASSED outcomes",
        }

    base_means = [float(np.mean(base_by_cluster[c])) for c in common]
    cand_means = [float(np.mean(cand_by_cluster[c])) for c in common]
    if ledger.plan.higher_is_better:
        deltas = [c - b for b, c in zip(base_means, cand_means)]
    else:
        deltas = [b - c for b, c in zip(base_means, cand_means)]

    reps = max(1000, int(n_boot))
    mean_delta = float(sum(deltas) / len(deltas))
    ci_lo, ci_hi = bootstrap_mean_ci(
        deltas,
        repetitions=reps,
        seed=seed,
        confidence=1.0 - ledger.plan.alpha,
    )
    sf_res = paired_sign_flip(deltas, alternative="two-sided", repetitions=reps, seed=seed)
    p_val = float(sf_res["p_value"])
    n_unique_families = len({ledger._cluster_to_family[c] for c in common if c in ledger._cluster_to_family})
    underpowered = (
        n_clusters < ledger.plan.min_independent_clusters_for_qualification
        or n_unique_families < ledger.plan.min_independent_clusters_for_qualification
    )
    has_unpaired_loss = dropped_non_passed[arm_candidate] > dropped_non_passed[arm_baseline]
    if underpowered or has_unpaired_loss:
        status = QualificationStatus.PILOT_INCONCLUSIVE.value
    elif ci_lo > ledger.plan.min_effect_size and p_val <= ledger.plan.alpha:
        status = QualificationStatus.PROVISIONAL.value
    else:
        status = QualificationStatus.EXPERIMENTAL.value
    return {
        "status": status,
        "underpowered_pilot": underpowered,
        "n_unique_families": n_unique_families,
        "dropped_non_passed": dropped_non_passed,
        "candidate_has_more_non_passed": has_unpaired_loss,
        "split_role": None if split_role is None else split_role.value,
        "n_clusters": n_clusters,
        "baseline_arm": arm_baseline,
        "candidate_arm": arm_candidate,
        "higher_is_better": ledger.plan.higher_is_better,
        "mean_improvement": round(float(mean_delta), 8),
        "ci_low": round(float(ci_lo), 8),
        "ci_high": round(float(ci_hi), 8),
        "sign_flip_p_value": round(p_val, 8),
        "cluster_ids": common,
    }


def evaluate_heldout_families(ledger: AllOutcomeLedger) -> dict[str, Any]:
    """Separate held-out generator-family results from train/dev to prevent generalization conflation."""
    check_family_separation(ledger.plan.train_families, ledger.plan.holdout_families, raise_on_leakage=True)
    holdout_set = set(ledger.plan.holdout_families)
    ho_recs = [r for r in ledger.records if r.generator_family in holdout_set]
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in ledger.plan.arms:
        sub = [r for r in ho_recs if r.arm == arm]
        passed_vals = [r.metric_value for r in sub if r.outcome == TestOutcome.PASSED and r.metric_value is not None]
        by_arm[arm] = {
            "total_holdout_runs": len(sub),
            "passed": sum(1 for r in sub if r.outcome == TestOutcome.PASSED),
            "non_passed": sum(1 for r in sub if r.outcome != TestOutcome.PASSED),
            "passed_mean": None if not passed_vals else float(np.mean(passed_vals)),
        }
    return {
        "holdout_families": list(ledger.plan.holdout_families),
        "total_holdout_runs": len(ho_recs),
        "by_arm": by_arm,
    }


def check_regression_and_rollback(
    baseline_mean: float,
    candidate_mean: float,
    *,
    higher_is_better: bool,
    max_regression_tolerance: float = 0.0,
) -> dict[str, Any]:
    require_finite_float(baseline_mean, "baseline_mean")
    require_finite_float(candidate_mean, "candidate_mean")
    require_finite_float(max_regression_tolerance, "max_regression_tolerance", min_value=0.0)
    improvement = (candidate_mean - baseline_mean) if higher_is_better else (baseline_mean - candidate_mean)
    if improvement < -max_regression_tolerance:
        return {"action": "ROLLBACK", "improvement": round(improvement, 8), "regressed": True}
    if improvement > 0.0:
        return {"action": "ACCEPT_CANDIDATE", "improvement": round(improvement, 8), "regressed": False}
    return {"action": "HOLD_BASELINE", "improvement": round(improvement, 8), "regressed": False}
