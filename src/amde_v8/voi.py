"""V8 Slice 4.2 — Value of Information (VOI) Engine with Explicit Calibration & Policy Benchmarks.

Strictly distinguishes:
- `information_gain_bits`: Shannon entropy reduction proxy (never conflated with utility or probability).
- `expected_improvement`: expected score gain over current incumbent.
- `expected_utility`: `expected_improvement - cost_weight * normalized_cost` (transparent formula).
- `decision_regret`: `best_possible_value - chosen_value` (measured in replay evaluation).
- `experiment_cost_ms`: resource runtime cost.

Never fabricates precise probabilities when historical samples < 10 (`calibration_status='UNCALIBRATED'`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Sequence

from amde_v75.core import ValidationError

MIN_CALIBRATION_SAMPLES = 10


def _binary_entropy(p: float) -> float:
    p_c = max(1e-12, min(1.0 - 1e-12, float(p)))
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


def _validate_probs_outcomes(probs: Sequence[float], outcomes: Sequence[int]) -> tuple[list[float], list[int]]:
    if not probs or len(probs) != len(outcomes):
        raise ValidationError("probs and outcomes must be non-empty and equal length")
    fp: list[float] = []
    iy: list[int] = []
    for p, y in zip(probs, outcomes, strict=True):
        if isinstance(p, bool) or isinstance(y, bool):
            raise ValidationError("Boolean values rejected in calibration probs/outcomes")
        pv = float(p)
        if not math.isfinite(pv) or not (0.0 <= pv <= 1.0):
            raise ValidationError(f"Calibration probability must be finite and in [0, 1], got {pv!r}")
        if y not in (0, 1):
            raise ValidationError(f"Calibration outcome must be 0 or 1, got {y!r}")
        fp.append(pv)
        iy.append(int(y))
    return fp, iy


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    fp, iy = _validate_probs_outcomes(probs, outcomes)
    return sum((p - float(y)) ** 2 for p, y in zip(fp, iy, strict=True)) / len(fp)


def compute_ece(probs: Sequence[float], outcomes: Sequence[int], *, n_bins: int = 5) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValidationError("n_bins must be an integer >= 1")
    fp, iy = _validate_probs_outcomes(probs, outcomes)
    n = len(fp)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(p, y) for p, y in zip(fp, iy, strict=True) if (lo <= p < hi or (b == n_bins - 1 and p == 1.0))]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return ece


def assess_calibration(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    baseline_brier: float | None = None,
    drift_threshold: float = 0.05,
) -> dict[str, Any]:
    if isinstance(baseline_brier, bool) or (baseline_brier is not None and not math.isfinite(float(baseline_brier))):
        raise ValidationError("baseline_brier must be finite")
    if isinstance(drift_threshold, bool) or not math.isfinite(float(drift_threshold)) or float(drift_threshold) < 0.0:
        raise ValidationError("drift_threshold must be finite and >= 0")
    if len(probs) != len(outcomes):
        raise ValidationError(f"probs and outcomes length mismatch: {len(probs)} != {len(outcomes)}")
    # Validate inputs strictly even when sample_count < MIN_CALIBRATION_SAMPLES.
    if probs:
        _validate_probs_outcomes(probs, outcomes)
    if len(probs) < MIN_CALIBRATION_SAMPLES:
        return {
            "calibration_status": "UNCALIBRATED",
            "sample_count": len(probs),
            "brier_score": None,
            "ece": None,
            "drift_detected": False,
            "power_note": (
                "Exploratory gate requires >=10 outcomes only to compute Brier/ECE; "
                "confirmatory calibration claims require >=42..104 independent families "
                "(evidence/phase_ac_acceptance_matrix.json, sigma=0.18, MDE=0.08/0.05; "
                "worst-case 95% binomial CI half-width <=0.05 needs n>=385)."
            ),
            "reason": f"requires_at_least_{MIN_CALIBRATION_SAMPLES}_historical_outcomes",
        }
    brier = compute_brier_score(probs, outcomes)
    ece = compute_ece(probs, outcomes, n_bins=5)
    drift = baseline_brier is not None and (brier - baseline_brier) > drift_threshold
    return {
        "calibration_status": "DRIFT_DETECTED" if drift else "CALIBRATED",
        "sample_count": len(probs),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "drift_detected": drift,
        "reason": "brier_exceeded_drift_threshold" if drift else "within_threshold",
    }


@dataclass(frozen=True)
class ExperimentCandidateVOI:
    experiment_id: str
    hypothesis_id: str
    provenance_id: str
    prior_p_success: float  # heuristic or calibrated probability in [0, 1]
    is_calibrated: bool
    expected_gain_if_true: float
    decision_impact_weight: float
    estimated_cost_ms: float
    required_threads: int = 1
    uncertainty_reduction_fraction: float = 0.5

    def validate(self) -> None:
        if not self.experiment_id or not self.provenance_id:
            raise ValidationError("experiment_id and provenance_id are required")
        if isinstance(self.prior_p_success, bool) or not math.isfinite(self.prior_p_success) or not (0.0 <= self.prior_p_success <= 1.0):
            raise ValidationError("prior_p_success must be finite and in [0, 1]")
        if isinstance(self.expected_gain_if_true, bool) or not math.isfinite(self.expected_gain_if_true):
            raise ValidationError("expected_gain_if_true must be finite")
        if isinstance(self.decision_impact_weight, bool) or not math.isfinite(self.decision_impact_weight) or self.decision_impact_weight < 0.0:
            raise ValidationError("decision_impact_weight must be finite and >= 0")
        if isinstance(self.estimated_cost_ms, bool) or not math.isfinite(self.estimated_cost_ms) or self.estimated_cost_ms <= 0.0:
            raise ValidationError("estimated_cost_ms must be finite and > 0")
        if isinstance(self.required_threads, bool) or not isinstance(self.required_threads, int) or self.required_threads < 1:
            raise ValidationError("required_threads must be an integer >= 1")
        if isinstance(self.uncertainty_reduction_fraction, bool) or not math.isfinite(self.uncertainty_reduction_fraction) or not (0.0 <= self.uncertainty_reduction_fraction <= 1.0):
            raise ValidationError("uncertainty_reduction_fraction must be finite and in [0, 1]")


@dataclass(frozen=True)
class VOIScore:
    experiment_id: str
    calibration_status: str
    information_gain_bits: float
    expected_improvement: float
    expected_utility: float
    experiment_cost_ms: float
    utility_per_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ValueOfInformationEngine:
    """Transparent, reproducible VOI scorer & budget-aware experiment selector with stopping rules."""

    def __init__(
        self,
        *,
        cost_penalty_per_ms: float = 0.001,
        max_threads: int = 2,
        ig_weight: float = 0.1,
    ) -> None:
        if isinstance(cost_penalty_per_ms, bool) or not math.isfinite(float(cost_penalty_per_ms)) or float(cost_penalty_per_ms) < 0.0:
            raise ValidationError("Invalid VOI cost_penalty_per_ms (must be finite and >= 0)")
        if isinstance(max_threads, bool) or not isinstance(max_threads, int) or max_threads < 1:
            raise ValidationError("Invalid VOI max_threads (must be integer >= 1)")
        if isinstance(ig_weight, bool) or not math.isfinite(float(ig_weight)) or float(ig_weight) < 0.0:
            raise ValidationError("Invalid VOI ig_weight (must be finite and >= 0)")
        self.cost_penalty_per_ms = float(cost_penalty_per_ms)
        self.max_threads = max_threads
        # Heuristic exploration weight converting Shannon bits to utility units (default 0.1 preserves legacy formula; set 0.0 for pure EV-cost).
        self.ig_weight = float(ig_weight)

    def score_candidate(self, cand: ExperimentCandidateVOI) -> VOIScore:
        cand.validate()
        h_before = _binary_entropy(cand.prior_p_success)
        ig_bits = h_before * cand.uncertainty_reduction_fraction
        exp_imp = cand.prior_p_success * cand.expected_gain_if_true * cand.decision_impact_weight
        # Keep information gain (bits), expected improvement, heuristic utility, and cost explicitly separate.
        exp_util = exp_imp + self.ig_weight * ig_bits - self.cost_penalty_per_ms * cand.estimated_cost_ms
        return VOIScore(
            experiment_id=cand.experiment_id,
            calibration_status="CALIBRATED" if cand.is_calibrated else "UNCALIBRATED",
            information_gain_bits=round(ig_bits, 6),
            expected_improvement=round(exp_imp, 6),
            expected_utility=round(exp_util, 6),
            experiment_cost_ms=cand.estimated_cost_ms,
            utility_per_ms=round(exp_util / cand.estimated_cost_ms, 8),
        )

    def select_next(
        self,
        candidates: Sequence[ExperimentCandidateVOI],
        *,
        remaining_budget_ms: float,
        min_expected_utility: float = 0.0,
    ) -> dict[str, Any]:
        if isinstance(remaining_budget_ms, bool) or not math.isfinite(float(remaining_budget_ms)) or float(remaining_budget_ms) < 0.0:
            raise ValidationError("remaining_budget_ms must be finite and >= 0")
        if isinstance(min_expected_utility, bool) or not math.isfinite(float(min_expected_utility)):
            raise ValidationError("min_expected_utility must be finite")
        for c in candidates:
            c.validate()
        feasible = [c for c in candidates if c.estimated_cost_ms <= remaining_budget_ms and c.required_threads <= self.max_threads]
        if not feasible:
            return {"selected": None, "stopping_reason": "budget_or_thread_exhausted", "scores": []}
        scored = [(self.score_candidate(c), c) for c in feasible]
        scored.sort(key=lambda pair: (-pair[0].utility_per_ms, -pair[0].expected_utility, pair[0].experiment_id))
        best_score, _ = scored[0]
        if best_score.expected_utility < min_expected_utility:
            return {
                "selected": None,
                "stopping_reason": "expected_utility_below_stopping_threshold",
                "scores": [s.to_dict() for s, _ in scored],
            }
        return {
            "selected": best_score.experiment_id,
            "stopping_reason": None,
            "best_score": best_score.to_dict(),
            "scores": [s.to_dict() for s, _ in scored],
        }


def evaluate_voi_policies(
    candidates: Sequence[ExperimentCandidateVOI],
    realized_value_by_id: dict[str, float],
    *,
    budget_ms: float,
    max_threads: int = 2,
    min_expected_utility: float = float("-inf"),
    seed: int = 42,
) -> dict[str, Any]:
    """Replay evaluation comparing VOI against random, lowest-cost, highest-uncertainty, and no-experiment."""
    if isinstance(budget_ms, bool) or not math.isfinite(float(budget_ms)) or float(budget_ms) < 0.0:
        raise ValidationError("budget_ms must be finite and >= 0")
    if isinstance(max_threads, bool) or not isinstance(max_threads, int) or max_threads < 1:
        raise ValidationError("max_threads must be an integer >= 1")
    seen_ids: set[str] = set()
    for c in candidates:
        c.validate()
        if c.experiment_id in seen_ids:
            raise ValidationError(f"Duplicate experiment_id in evaluate_voi_policies: {c.experiment_id!r}")
        seen_ids.add(c.experiment_id)
    engine = ValueOfInformationEngine(cost_penalty_per_ms=0.001, max_threads=max_threads)
    feasible = [c for c in candidates if c.estimated_cost_ms <= budget_ms and c.required_threads <= max_threads]
    best_possible = max((realized_value_by_id.get(c.experiment_id, 0.0) for c in feasible), default=0.0)

    def _run_greedy(order: list[ExperimentCandidateVOI], *, respect_min_util: bool = False) -> dict[str, Any]:
        rem = float(budget_ms)
        chosen: list[str] = []
        total_val = 0.0
        total_cost = 0.0
        total_ig = 0.0
        for c in order:
            if c.required_threads > max_threads or c.estimated_cost_ms > rem:
                continue
            sc = engine.score_candidate(c)
            if respect_min_util and sc.expected_utility < min_expected_utility:
                continue
            rem -= c.estimated_cost_ms
            chosen.append(c.experiment_id)
            total_cost += c.estimated_cost_ms
            total_val += realized_value_by_id.get(c.experiment_id, 0.0)
            total_ig += sc.information_gain_bits
        best_chosen = max((realized_value_by_id.get(cid, 0.0) for cid in chosen), default=0.0)
        return {
            "chosen": chosen,
            "total_cost_ms": round(total_cost, 3),
            "total_ig_bits": round(total_ig, 4),
            "total_realized_value": round(total_val, 4),
            "best_single_regret": round(best_possible - best_chosen, 4),
        }

    voi_order = sorted(candidates, key=lambda c: (-engine.score_candidate(c).utility_per_ms, c.experiment_id))
    cost_order = sorted(candidates, key=lambda c: (c.estimated_cost_ms, c.experiment_id))
    unc_order = sorted(candidates, key=lambda c: (-_binary_entropy(c.prior_p_success), c.experiment_id))
    rng = random.Random(seed)
    rand_order = list(candidates)
    rng.shuffle(rand_order)

    return {
        "best_possible_single_value": round(best_possible, 4),
        "policies": {
            "voi_utility_per_cost": _run_greedy(voi_order, respect_min_util=True),
            "lowest_cost_first": _run_greedy(cost_order),
            "highest_uncertainty_first": _run_greedy(unc_order),
            "random": _run_greedy(rand_order),
            "no_additional_experiment": _run_greedy([]),
        },
    }
