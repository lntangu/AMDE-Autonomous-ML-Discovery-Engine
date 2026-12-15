"""Conditional betting-based sequential BAI components for AMDE GC2 One-Day."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .one_day_protocol import (
    ONE_DAY_ALPHA_ELIM_RELIABILITY,
    ONE_DAY_ALPHA_ELIM_SKILL,
    ONE_DAY_MIN_COMPLETION_RATE,
    ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM,
    ONE_DAY_MIN_PAIRED_COVERAGE,
)
from .protocol import ALLOWED_CONTINGENCY_FAILURE_CLASSES, FailureClass, RecordOutcomeKind


_INFRA_FAILURE_NAMES: frozenset[str] = frozenset(fc.value for fc in ALLOWED_CONTINGENCY_FAILURE_CLASSES)
_ONS_ETA: float = 2.0 / (2.0 - math.log(3.0))
_ONS_A0: float = 0.25
_BET_CLAMP_FACTOR: float = 0.75
_MAX_COMPLETION_DEFICIT_FOR_ELIM: float = -0.05


def _classify_outcome(rec: Mapping[str, Any]) -> tuple[RecordOutcomeKind, str]:
    """Classify an execution record without importing scipy/sklearn."""
    explicit_kind = rec.get("outcome_kind")
    if explicit_kind is not None:
        try:
            kind = RecordOutcomeKind(str(explicit_kind).strip().upper())
            err_cls = str(rec.get("failure_class") or rec.get("error_class") or FailureClass.NONE.value).strip().upper()
            if kind == RecordOutcomeKind.INFRA_INVALID or err_cls in _INFRA_FAILURE_NAMES:
                return RecordOutcomeKind.INFRA_INVALID, err_cls or FailureClass.HARDWARE_INTERRUPT.value
            if kind == RecordOutcomeKind.VALID:
                raw = rec.get("skill_score", rec.get("score"))
                if raw is not None and not isinstance(raw, bool) and math.isfinite(float(raw)):
                    return RecordOutcomeKind.VALID, FailureClass.NONE.value
                return RecordOutcomeKind.ENTRANT_FAILURE, FailureClass.INVALID_ARTIFACT.value
            return RecordOutcomeKind.ENTRANT_FAILURE, err_cls or FailureClass.MODEL_FAILURE.value
        except ValueError:
            pass

    err_cls = str(rec.get("failure_class") or rec.get("error_class") or "").strip().upper()
    if err_cls in _INFRA_FAILURE_NAMES:
        return RecordOutcomeKind.INFRA_INVALID, err_cls

    status = str(rec.get("status", "")).strip().lower()
    if status == "ok":
        raw = rec.get("skill_score")
        if raw is None:
            raw = rec.get("score")
        if raw is not None and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return RecordOutcomeKind.VALID, FailureClass.NONE.value
        return RecordOutcomeKind.ENTRANT_FAILURE, FailureClass.INVALID_ARTIFACT.value

    if err_cls:
        return RecordOutcomeKind.ENTRANT_FAILURE, err_cls
    status_map = {
        "timeout": FailureClass.TIMEOUT.value,
        "cancelled": FailureClass.CANCELLED.value,
        "missing_probabilities": FailureClass.MISSING_PROBABILITIES.value,
        "unsupported_task": FailureClass.UNSUPPORTED_TASK.value,
        "not_installed": FailureClass.INSTALL_FAILURE.value,
        "incompatible": FailureClass.UNSUPPORTED_TASK.value,
    }
    return RecordOutcomeKind.ENTRANT_FAILURE, status_map.get(status, FailureClass.MODEL_FAILURE.value)


def _eval_hedged_log_wealth_scalar(x: np.ndarray, m: float, *, a0: float = _ONS_A0) -> float:
    """Evaluate log(0.5 * K_t^+(m) + 0.5 * K_t^-(m)) at a single candidate mean m in [0, 1]."""
    if m <= 0.0:
        return math.inf if bool(np.any(x > 0.0)) else 0.0
    if m >= 1.0:
        return math.inf if bool(np.any(x < 1.0)) else 0.0

    c_pos = _BET_CLAMP_FACTOR / m
    c_neg = -_BET_CLAMP_FACTOR / (1.0 - m)
    lp = 0.0
    ln = 0.0
    log_kp = 0.0
    log_kn = 0.0
    ap = a0
    an = a0
    eta = _ONS_ETA

    for i in range(int(x.shape[0])):
        d = float(x[i]) - m
        fp = 1.0 + lp * d
        fn = 1.0 + ln * d
        log_kp += math.log(fp)
        log_kn += math.log(fn)
        gp = d / fp
        gn = d / fn
        ap += gp * gp
        an += gn * gn
        lp = min(c_pos, max(0.0, lp + eta * gp / ap))
        ln = max(c_neg, min(0.0, ln + eta * gn / an))

    hi_log = max(log_kp, log_kn)
    lo_log = min(log_kp, log_kn)
    return hi_log + math.log1p(math.exp(lo_log - hi_log)) - math.log(2.0)


def _eval_lower_log_wealth_scalar(x: np.ndarray, m: float, *, a0: float = _ONS_A0) -> float:
    """Evaluate log(K_t^-(m)) at a single candidate mean m in [0, 1] for one-sided UCB."""
    if m <= 0.0:
        return 0.0
    if m >= 1.0:
        return math.inf if bool(np.any(x < 1.0)) else 0.0

    c_neg = -_BET_CLAMP_FACTOR / (1.0 - m)
    ln = 0.0
    log_kn = 0.0
    an = a0
    eta = _ONS_ETA

    for i in range(int(x.shape[0])):
        d = float(x[i]) - m
        fn = 1.0 + ln * d
        log_kn += math.log(fn)
        gn = d / fn
        an += gn * gn
        ln = max(c_neg, min(0.0, ln + eta * gn / an))

    return log_kn


def _validate_and_rescale(
    values: Sequence[float],
    *,
    lower_bound: float,
    upper_bound: float,
) -> tuple[np.ndarray, np.ndarray]:
    lo = float(lower_bound)
    hi = float(upper_bound)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise ValueError(f"Expected finite lower_bound < upper_bound, got [{lower_bound}, {upper_bound}]")

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D sequence of observations, got ndim={arr.ndim}")
    if arr.size == 0:
        return arr, arr
    if not np.all(np.isfinite(arr)):
        raise ValueError("All observations must be finite numbers.")
    if float(np.min(arr)) < lo - 1e-9 or float(np.max(arr)) > hi + 1e-9:
        raise ValueError(
            f"Observations [{float(np.min(arr))}, {float(np.max(arr))}] exceed support [{lo}, {hi}]."
        )
    span = hi - lo
    x = np.clip((arr - lo) / span, 0.0, 1.0)
    return arr, x


def betting_confidence_sequence(
    diffs: Sequence[float],
    *,
    lower_bound: float = -2.0,
    upper_bound: float = 2.0,
    alpha: float = 1e-4,
    grid_size: int = 1001,
    bisection_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compute a hedged ONS betting confidence-sequence candidate on bounded differences.

    Rescales observations from [lower_bound, upper_bound] to [0, 1] and tracks predictable
    clamped betting strategies:
      - lambda_t^+(m) in [0, 0.75 / m] with lambda_t^+(0) = 0
      - lambda_t^-(m) in [-0.75 / (1 - m), 0] with lambda_t^-(1) = 0
    ensuring every wealth factor >= 0.25 > 0 a.s., and hedged wealth
    K_t(m) = 0.5 * K_t^+(m) + 0.5 * K_t^-(m).

    The betting-process argument is conditional on the predictable bounded-mean assumptions
    documented in the One-Day SAP. The finite grid scan and bisection do not yet have a
    certified global root-isolation proof, so this candidate interval is not release evidence
    for the 1% selection-risk target. It uses outward bracketing without assuming unimodality.
    """
    lo_b = float(lower_bound)
    hi_b = float(upper_bound)
    a = float(alpha)
    if not (0.0 < a < 1.0) or not math.isfinite(a):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    g_size = int(grid_size)
    if g_size < 1001:
        raise ValueError(f"grid_size must be >= 1001 for outward bracketing precision, got {grid_size!r}")
    b_tol = float(bisection_tol)
    if not math.isfinite(b_tol) or b_tol <= 0.0:
        raise ValueError(f"bisection_tol must be > 0, got {bisection_tol!r}")

    arr, x = _validate_and_rescale(diffs, lower_bound=lo_b, upper_bound=hi_b)
    n = int(arr.shape[0])
    if n == 0:
        return {
            "mean_diff": 0.0,
            "cs_low": lo_b,
            "cs_high": hi_b,
            "e_value_zero": 1.0,
            "n_units": 0,
            "alpha": a,
        }

    span = hi_b - lo_b
    m = np.linspace(0.0, 1.0, g_size, dtype=np.float64)
    c_pos = np.zeros(g_size, dtype=np.float64)
    c_pos[1:] = _BET_CLAMP_FACTOR / m[1:]
    c_neg = np.zeros(g_size, dtype=np.float64)
    c_neg[:-1] = -_BET_CLAMP_FACTOR / (1.0 - m[:-1])

    lp = np.zeros(g_size, dtype=np.float64)
    ln = np.zeros(g_size, dtype=np.float64)
    log_kp = np.zeros(g_size, dtype=np.float64)
    log_kn = np.zeros(g_size, dtype=np.float64)
    ap = np.full(g_size, _ONS_A0, dtype=np.float64)
    an = np.full(g_size, _ONS_A0, dtype=np.float64)

    d = np.empty(g_size, dtype=np.float64)
    fp = np.empty(g_size, dtype=np.float64)
    fn = np.empty(g_size, dtype=np.float64)
    eta = _ONS_ETA

    for i in range(n):
        xt = float(x[i])
        np.subtract(xt, m, out=d)
        np.multiply(lp, d, out=fp)
        fp += 1.0
        np.multiply(ln, d, out=fn)
        fn += 1.0
        log_kp += np.log(fp)
        log_kn += np.log(fn)
        np.divide(d, fp, out=fp)
        np.divide(d, fn, out=fn)
        ap += fp * fp
        an += fn * fn
        lp += eta * (fp / ap)
        np.clip(lp, 0.0, c_pos, out=lp)
        ln += eta * (fn / an)
        np.clip(ln, c_neg, 0.0, out=ln)

    log_thresh = math.log(1.0 / a)
    log_k = np.logaddexp(log_kp, log_kn) - math.log(2.0)

    # Boundary feasibility on [0, 1]: E[X]=0 => X=0 a.s.; E[X]=1 => X=1 a.s.
    unrej_mask = log_k < log_thresh
    if bool(np.any(x > 0.0)):
        unrej_mask[0] = False
    if bool(np.any(x < 1.0)):
        unrej_mask[-1] = False

    unrej = np.flatnonzero(unrej_mask)
    if unrej.size == 0:
        idx_min = int(np.argmin(log_k))
        m_low = float(m[max(0, idx_min - 1)])
        m_high = float(m[min(g_size - 1, idx_min + 1)])
    else:
        i_lo = int(unrej[0])
        i_hi = int(unrej[-1])
        tol_m = max(1e-12, b_tol / span)

        if i_lo == 0:
            m_low = 0.0
        else:
            b_lo = float(m[i_lo - 1])
            b_hi = float(m[i_lo])
            while (b_hi - b_lo) > tol_m:
                mid = 0.5 * (b_lo + b_hi)
                if _eval_hedged_log_wealth_scalar(x, mid) < log_thresh:
                    b_hi = mid
                else:
                    b_lo = mid
            m_low = b_lo  # outward conservative left endpoint

        if i_hi == g_size - 1:
            m_high = 1.0
        else:
            b_lo = float(m[i_hi])
            b_hi = float(m[i_hi + 1])
            while (b_hi - b_lo) > tol_m:
                mid = 0.5 * (b_lo + b_hi)
                if _eval_hedged_log_wealth_scalar(x, mid) < log_thresh:
                    b_lo = mid
                else:
                    b_hi = mid
            m_high = b_hi  # outward conservative right endpoint

    cs_low = max(lo_b, lo_b + m_low * span)
    cs_high = min(hi_b, lo_b + m_high * span)

    if lo_b <= 0.0 <= hi_b:
        m_zero = (0.0 - lo_b) / span
        log_ez = _eval_hedged_log_wealth_scalar(x, m_zero)
        e_value_zero = math.inf if log_ez >= 709.0 else float(math.exp(log_ez))
    else:
        e_value_zero = math.inf

    return {
        "mean_diff": float(np.mean(arr)),
        "cs_low": float(cs_low),
        "cs_high": float(cs_high),
        "e_value_zero": float(e_value_zero),
        "n_units": n,
        "alpha": a,
    }


def bernoulli_reliability_ucb(
    completions: Sequence[int | float],
    *,
    alpha: float = 1e-4,
    grid_size: int = 1001,
    bisection_tol: float = 1e-4,
) -> float:
    """Anytime-valid upper confidence bound for independent dataset-level rates in [0, 1].

    Each observation is one completed dataset unit. Fractional values are allowed so nested
    seed outcomes can be averaged within a dataset before inference.
    """
    a = float(alpha)
    if not (0.0 < a < 1.0) or not math.isfinite(a):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    g_size = int(grid_size)
    if g_size < 1001:
        raise ValueError(f"grid_size must be >= 1001, got {grid_size!r}")
    b_tol = float(bisection_tol)
    if not math.isfinite(b_tol) or b_tol <= 0.0:
        raise ValueError(f"bisection_tol must be > 0, got {bisection_tol!r}")

    if len(completions) == 0:
        return 1.0

    vals: list[float] = []
    for c in completions:
        if isinstance(c, bool) or not isinstance(c, (int, float, np.integer, np.floating)):
            raise ValueError(f"dataset completion rates must be finite numbers in [0, 1], got {c!r}")
        value = float(c)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"dataset completion rates must be finite numbers in [0, 1], got {c!r}")
        vals.append(value)

    x = np.asarray(vals, dtype=np.float64)
    m = np.linspace(0.0, 1.0, g_size, dtype=np.float64)
    c_neg = np.zeros(g_size, dtype=np.float64)
    c_neg[:-1] = -_BET_CLAMP_FACTOR / (1.0 - m[:-1])
    ln = np.zeros(g_size, dtype=np.float64)
    log_kn = np.zeros(g_size, dtype=np.float64)
    an = np.full(g_size, _ONS_A0, dtype=np.float64)
    d = np.empty(g_size, dtype=np.float64)
    fn = np.empty(g_size, dtype=np.float64)
    eta = _ONS_ETA

    for i in range(int(x.shape[0])):
        xt = float(x[i])
        np.subtract(xt, m, out=d)
        np.multiply(ln, d, out=fn)
        fn += 1.0
        log_kn += np.log(fn)
        np.divide(d, fn, out=fn)
        an += fn * fn
        ln += eta * (fn / an)
        np.clip(ln, c_neg, 0.0, out=ln)

    log_thresh = math.log(1.0 / a)
    unrej_mask = log_kn < log_thresh
    if bool(np.any(x < 1.0)):
        unrej_mask[-1] = False

    unrej = np.flatnonzero(unrej_mask)
    if unrej.size == 0:
        return float(min(1.0, max(0.0, float(np.mean(x)) + b_tol)))

    i_hi = int(unrej[-1])
    if i_hi == g_size - 1:
        return 1.0

    b_lo = float(m[i_hi])
    b_hi = float(m[i_hi + 1])
    tol_m = max(1e-12, b_tol)
    while (b_hi - b_lo) > tol_m:
        mid = 0.5 * (b_lo + b_hi)
        if _eval_lower_log_wealth_scalar(x, mid) < log_thresh:
            b_lo = mid
        else:
            b_hi = mid
    return float(min(1.0, max(0.0, b_hi)))


@dataclass
class _ScalarZeroMartingale:
    """Exact incremental scalar tracker at m_zero for fast O(1) zero-rejection screening."""

    m_zero: float
    lp: float = 0.0
    ln: float = 0.0
    log_kp: float = 0.0
    log_kn: float = 0.0
    ap: float = _ONS_A0
    an: float = _ONS_A0
    diffs: list[float] = field(default_factory=list)

    def push(self, diff_val: float, *, lower_bound: float, upper_bound: float) -> float:
        self.diffs.append(diff_val)
        span = upper_bound - lower_bound
        xt = min(1.0, max(0.0, (diff_val - lower_bound) / span))
        m = self.m_zero
        if m <= 0.0:
            return math.inf if xt > 0.0 else 0.0
        if m >= 1.0:
            return math.inf if xt < 1.0 else 0.0

        c_pos = _BET_CLAMP_FACTOR / m
        c_neg = -_BET_CLAMP_FACTOR / (1.0 - m)
        d = xt - m
        fp = 1.0 + self.lp * d
        fn = 1.0 + self.ln * d
        self.log_kp += math.log(fp)
        self.log_kn += math.log(fn)
        gp = d / fp
        gn = d / fn
        self.ap += gp * gp
        self.an += gn * gn
        self.lp = min(c_pos, max(0.0, self.lp + _ONS_ETA * gp / self.ap))
        self.ln = max(c_neg, min(0.0, self.ln + _ONS_ETA * gn / self.an))
        hi_log = max(self.log_kp, self.log_kn)
        lo_log = min(self.log_kp, self.log_kn)
        return hi_log + math.log1p(math.exp(lo_log - hi_log)) - math.log(2.0)


@dataclass
class _EntrantDatasetUnit:
    """Finalized unit summary for one (entrant_id, dataset_id) after all scheduled seeds complete."""

    entrant_id: str
    dataset_id: str
    valid_only_score: float | None
    conservative_score: float | None
    n_valid_seeds: int
    n_failed_seeds: int
    n_infra_seeds: int
    completion_rate: float | None


class SequentialBAIEngine:
    """Phase-1 sequential BAI engine with dataset-unit filtration and dual dominance.

    The conditional error-control outline uses:
      1. High-fidelity-only skill elimination (low/medium fidelities never enter skill martingales).
      2. Unordered-pair two-sided betting CS at alpha_pair = alpha_elim_skill / C(K, 2).
      3. Anytime-valid Bernoulli reliability UCB at alpha_rel = alpha_elim_reliability / K.

    This does not establish the advertised risk bound for the fixed deterministic dataset frame:
    the sampling/conditional-mean assumptions and numerical inversion proof remain unresolved.
      4. Minimum datasets before elimination >= 8 high-fidelity datasets.
      5. Unit-completion filtration rule (dataset enters once after all scheduled seeds complete; immutable).
      6. Dual dominance (both valid_only and conservative -1.0 failure-penalized CS must clear 0.0)
         plus anti-survivorship guards (comp_i >= comp_j - 0.05 and paired_cov >= 0.75).
      7. Survivor floor >= min(2, K) when returning Phase-1 confirmation set S_conf.
    """

    def __init__(
        self,
        entrants: Sequence[str],
        *,
        alpha_elim_skill: float = ONE_DAY_ALPHA_ELIM_SKILL,
        alpha_elim_reliability: float = ONE_DAY_ALPHA_ELIM_RELIABILITY,
        min_datasets_before_elim: int = ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM,
        min_completion_rate: float = ONE_DAY_MIN_COMPLETION_RATE,
        min_paired_coverage: float = ONE_DAY_MIN_PAIRED_COVERAGE,
        max_completion_deficit_for_elim: float = _MAX_COMPLETION_DEFICIT_FOR_ELIM,
        expected_seeds_per_dataset: int = 2,
        scheduled_seeds: Sequence[int] | None = None,
        failure_penalty_score: float = -1.0,
        lower_bound: float = -2.0,
        upper_bound: float = 2.0,
        grid_size: int = 1001,
        bisection_tol: float = 1e-4,
        max_datasets_per_entrant: int | None = None,
    ) -> None:
        entrant_list = [str(e).strip() for e in entrants]
        if len(entrant_list) < 2 or any(not e for e in entrant_list):
            raise ValueError("SequentialBAIEngine requires at least 2 non-empty entrant IDs.")
        if len(set(entrant_list)) != len(entrant_list):
            raise ValueError("SequentialBAIEngine received duplicate entrant IDs.")

        if int(min_datasets_before_elim) < ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM:
            raise ValueError(
                f"min_datasets_before_elim must be >= {ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM}, "
                f"got {min_datasets_before_elim!r}"
            )
        if not (0.0 < float(alpha_elim_skill) < 1.0) or not (0.0 < float(alpha_elim_reliability) < 1.0):
            raise ValueError("alpha_elim_skill and alpha_elim_reliability must lie in (0, 1).")
        if int(expected_seeds_per_dataset) < 1:
            raise ValueError("expected_seeds_per_dataset must be >= 1.")
        if max_datasets_per_entrant is not None and int(max_datasets_per_entrant) < 1:
            raise ValueError("max_datasets_per_entrant must be >= 1 when specified.")

        self.entrants: tuple[str, ...] = tuple(entrant_list)
        self.k_entrants: int = len(self.entrants)
        self.n_pairs: int = self.k_entrants * (self.k_entrants - 1) // 2
        self.alpha_elim_skill: float = float(alpha_elim_skill)
        self.alpha_elim_reliability: float = float(alpha_elim_reliability)
        self.alpha_pair: float = self.alpha_elim_skill / float(max(1, self.n_pairs))
        self.alpha_rel: float = self.alpha_elim_reliability / float(self.k_entrants)
        self.min_datasets_before_elim: int = int(min_datasets_before_elim)
        self.min_completion_rate: float = float(min_completion_rate)
        self.min_paired_coverage: float = float(min_paired_coverage)
        self.max_completion_deficit_for_elim: float = float(max_completion_deficit_for_elim)
        self.scheduled_seeds: tuple[int, ...] | None = tuple(int(s) for s in scheduled_seeds) if scheduled_seeds else None
        self.expected_seeds_per_dataset: int = (
            len(self.scheduled_seeds) if self.scheduled_seeds else int(expected_seeds_per_dataset)
        )
        self.failure_penalty_score: float = float(failure_penalty_score)
        self.lower_bound: float = float(lower_bound)
        self.upper_bound: float = float(upper_bound)
        self.grid_size: int = int(grid_size)
        self.bisection_tol: float = float(bisection_tol)
        self.max_datasets_per_entrant: int | None = (
            int(max_datasets_per_entrant) if max_datasets_per_entrant is not None else None
        )
        self.survivor_floor: int = min(2, self.k_entrants)

        self._active: dict[str, bool] = {e: True for e in self.entrants}
        self._eliminated: dict[str, dict[str, Any]] = {}
        self._elim_order: list[str] = []

        # Per (entrant_id, dataset_id) buffered seed runs before unit completion
        self._pending_seeds: dict[tuple[str, str], dict[int, tuple[RecordOutcomeKind, float | None]]] = defaultdict(dict)
        self._finalized_units: dict[tuple[str, str], _EntrantDatasetUnit] = {}
        self._entrant_dataset_order: dict[str, list[str]] = {e: [] for e in self.entrants}
        self._entrant_completions: dict[str, list[float]] = {e: [] for e in self.entrants}
        self._dataset_order: list[str] = []
        self._dataset_seen: set[str] = set()

        # Unordered pair states (a < b)
        m_zero = (0.0 - self.lower_bound) / (self.upper_bound - self.lower_bound)
        self._pair_valid_states: dict[tuple[str, str], _ScalarZeroMartingale] = {}
        self._pair_cons_states: dict[tuple[str, str], _ScalarZeroMartingale] = {}
        self._pair_pushed_datasets: dict[tuple[str, str], set[str]] = {}
        self._pair_attempted_datasets: dict[tuple[str, str], int] = {}
        self._pair_shared_valid_datasets: dict[tuple[str, str], int] = {}

        for idx_a, a in enumerate(self.entrants):
            for b in self.entrants[idx_a + 1 :]:
                key = (a, b) if a < b else (b, a)
                self._pair_valid_states[key] = _ScalarZeroMartingale(m_zero=m_zero)
                self._pair_cons_states[key] = _ScalarZeroMartingale(m_zero=m_zero)
                self._pair_pushed_datasets[key] = set()
                self._pair_attempted_datasets[key] = 0
                self._pair_shared_valid_datasets[key] = 0

        self._log_thresh_pair: float = math.log(1.0 / self.alpha_pair)

    @property
    def active_entrants(self) -> list[str]:
        return [e for e in self.entrants if self._active[e]]

    @property
    def eliminated_entrants(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._eliminated.items()}

    def n_completed_datasets(self, entrant_id: str) -> int:
        eid = str(entrant_id)
        if eid not in self._entrant_dataset_order:
            raise KeyError(f"Unknown entrant_id: {entrant_id!r}")
        return len(self._entrant_dataset_order[eid])

    def remaining_dataset_budget(self, entrant_id: str) -> int | None:
        if self.max_datasets_per_entrant is None:
            return None
        return max(0, self.max_datasets_per_entrant - self.n_completed_datasets(entrant_id))

    def can_schedule_entrant(self, entrant_id: str) -> bool:
        eid = str(entrant_id)
        if not self._active.get(eid, False):
            return False
        rem = self.remaining_dataset_budget(eid)
        return rem is None or rem > 0

    def completion_rate(self, entrant_id: str) -> float:
        comp = self._entrant_completions[str(entrant_id)]
        return float(sum(comp) / len(comp)) if comp else 1.0

    def mean_valid_skill(self, entrant_id: str) -> float | None:
        eid = str(entrant_id)
        vals = [
            self._finalized_units[(eid, ds)].valid_only_score
            for ds in self._entrant_dataset_order[eid]
            if self._finalized_units[(eid, ds)].valid_only_score is not None
        ]
        return float(sum(vals) / len(vals)) if vals else None

    def _finalize_unit(self, entrant_id: str, dataset_id: str) -> _EntrantDatasetUnit:
        key = (entrant_id, dataset_id)
        if key in self._finalized_units:
            raise RuntimeError(
                f"Unit-completion filtration violation: ({entrant_id!r}, {dataset_id!r}) already finalized."
            )
        seed_map = self._pending_seeds.pop(key, {})
        valid_scores: list[float] = []
        cons_scores: list[float] = []
        n_valid = 0
        n_failed = 0
        n_infra = 0

        for seed_id in sorted(seed_map):
            kind, score = seed_map[seed_id]
            if kind == RecordOutcomeKind.INFRA_INVALID:
                n_infra += 1
            elif kind == RecordOutcomeKind.VALID and score is not None:
                n_valid += 1
                clipped = float(min(1.0, max(-1.0, score)))
                valid_scores.append(clipped)
                cons_scores.append(clipped)
            else:
                n_failed += 1
                cons_scores.append(self.failure_penalty_score)

        valid_only_score = float(sum(valid_scores) / len(valid_scores)) if valid_scores else None
        conservative_score = float(sum(cons_scores) / len(cons_scores)) if cons_scores else None
        completion_rate = (
            float(n_valid / (n_valid + n_failed))
            if n_valid + n_failed > 0
            else None
        )

        unit = _EntrantDatasetUnit(
            entrant_id=entrant_id,
            dataset_id=dataset_id,
            valid_only_score=valid_only_score,
            conservative_score=conservative_score,
            n_valid_seeds=n_valid,
            n_failed_seeds=n_failed,
            n_infra_seeds=n_infra,
            completion_rate=completion_rate,
        )
        self._finalized_units[key] = unit
        if n_valid + n_failed > 0:
            self._entrant_dataset_order[entrant_id].append(dataset_id)
            # The inference unit is a dataset. Seeds are nested replicates and must not
            # inflate the reliability sample size.
            if completion_rate is not None:
                self._entrant_completions[entrant_id].append(completion_rate)
        if dataset_id not in self._dataset_seen:
            self._dataset_seen.add(dataset_id)
            self._dataset_order.append(dataset_id)

        # Push newly completed paired dataset steps once (unit-completion rule)
        self._push_pairs_for_unit(entrant_id, dataset_id)
        return unit

    def _push_pairs_for_unit(self, entrant_id: str, dataset_id: str) -> None:
        unit_e = self._finalized_units[(entrant_id, dataset_id)]
        if unit_e.n_valid_seeds + unit_e.n_failed_seeds == 0:
            return  # pure infra invalidation is excluded from pairwise martingales

        for other in self.entrants:
            if other == entrant_id:
                continue
            unit_o = self._finalized_units.get((other, dataset_id))
            if unit_o is None or (unit_o.n_valid_seeds + unit_o.n_failed_seeds == 0):
                continue

            pair_key = (entrant_id, other) if entrant_id < other else (other, entrant_id)
            if dataset_id in self._pair_pushed_datasets[pair_key]:
                continue
            self._pair_pushed_datasets[pair_key].add(dataset_id)
            self._pair_attempted_datasets[pair_key] += 1

            unit_a = self._finalized_units[(pair_key[0], dataset_id)]
            unit_b = self._finalized_units[(pair_key[1], dataset_id)]

            if unit_a.valid_only_score is not None and unit_b.valid_only_score is not None:
                self._pair_shared_valid_datasets[pair_key] += 1
                self._pair_valid_states[pair_key].push(
                    unit_a.valid_only_score - unit_b.valid_only_score,
                    lower_bound=self.lower_bound,
                    upper_bound=self.upper_bound,
                )

            if unit_a.conservative_score is not None and unit_b.conservative_score is not None:
                self._pair_cons_states[pair_key].push(
                    unit_a.conservative_score - unit_b.conservative_score,
                    lower_bound=self.lower_bound,
                    upper_bound=self.upper_bound,
                )

    def observe_run(
        self,
        record: Mapping[str, Any] | None = None,
        *,
        entrant_id: str | None = None,
        dataset_id: str | None = None,
        seed: int | None = None,
        fidelity: str | None = None,
        skill_score: float | None = None,
        status: str | None = None,
        failure_class: str | None = None,
        outcome_kind: str | None = None,
        expected_seeds: int | None = None,
        auto_evaluate: bool = False,
    ) -> dict[str, Any]:
        """Ingest one run observation; enters martingale only after all scheduled seeds for (entrant, dataset) finish."""
        rec: dict[str, Any] = dict(record) if record is not None else {}
        eid = str(entrant_id if entrant_id is not None else rec.get("entrant_id", "")).strip()
        ds_id = str(dataset_id if dataset_id is not None else rec.get("dataset_id", "")).strip()
        fid = str(fidelity if fidelity is not None else rec.get("fidelity", "high")).strip().lower()

        if eid not in self._active:
            raise KeyError(f"Unknown entrant_id: {eid!r}")
        if not ds_id:
            raise ValueError("dataset_id must be non-empty.")

        # Low/medium fidelities NEVER enter skill-based BAI martingales or eliminations
        if fid != "high":
            return {
                "accepted_for_bai": False,
                "reason": f"non_high_fidelity:{fid}",
                "unit_completed": False,
                "eliminations": [],
            }

        raw_seed = seed if seed is not None else rec.get("seed")
        if raw_seed is None or isinstance(raw_seed, bool):
            raise ValueError(f"Valid integer seed required, got {raw_seed!r}")
        seed_int = int(raw_seed)

        key = (eid, ds_id)
        if key in self._finalized_units:
            raise RuntimeError(
                f"Unit-completion filtration violation: ({eid!r}, {ds_id!r}) is already finalized and immutable."
            )

        if skill_score is not None:
            rec.setdefault("skill_score", skill_score)
        if status is not None:
            rec.setdefault("status", status)
        if failure_class is not None:
            rec.setdefault("failure_class", failure_class)
        if outcome_kind is not None:
            rec.setdefault("outcome_kind", outcome_kind)
        if "status" not in rec and "outcome_kind" not in rec and rec.get("skill_score") is not None:
            rec["status"] = "ok"

        kind, _ = _classify_outcome(rec)
        raw_sc = rec.get("skill_score", rec.get("score"))
        parsed_sc = float(raw_sc) if (kind == RecordOutcomeKind.VALID and raw_sc is not None) else None

        pending = self._pending_seeds[key]
        if seed_int in pending:
            raise RuntimeError(
                f"Duplicate seed {seed_int} for ({eid!r}, {ds_id!r}); past martingale steps are immutable."
            )
        pending[seed_int] = (kind, parsed_sc)

        req_seeds = int(expected_seeds) if expected_seeds is not None else self.expected_seeds_per_dataset
        if self.scheduled_seeds is not None:
            unit_ready = set(self.scheduled_seeds).issubset(pending.keys())
        else:
            unit_ready = len(pending) >= req_seeds

        elims: list[dict[str, Any]] = []
        if unit_ready:
            self._finalize_unit(eid, ds_id)
            if auto_evaluate:
                elims = self.evaluate_eliminations()

        return {
            "accepted_for_bai": True,
            "unit_completed": unit_ready,
            "entrant_id": eid,
            "dataset_id": ds_id,
            "n_completed_datasets": self.n_completed_datasets(eid),
            "eliminations": elims,
        }

    def step_dataset(
        self,
        dataset_id: str,
        entrant_outcomes: Mapping[str, Any],
        *,
        fidelity: str = "high",
    ) -> dict[str, Any]:
        """Finalize one dataset across supplied entrants and run sequential elimination checks."""
        ds_id = str(dataset_id).strip()
        if not ds_id:
            raise ValueError("dataset_id must be non-empty.")

        fid = str(fidelity).strip().lower()
        if fid != "high":
            return {
                "dataset_id": ds_id,
                "accepted_for_bai": False,
                "reason": f"non_high_fidelity:{fid}",
                "eliminations": [],
                "active_entrants": self.active_entrants,
            }

        seeds_to_use = self.scheduled_seeds or tuple(range(1, self.expected_seeds_per_dataset + 1))

        for eid, raw_val in entrant_outcomes.items():
            eid_s = str(eid)
            if eid_s not in self._active:
                raise KeyError(f"Unknown entrant_id: {eid_s!r}")
            if (eid_s, ds_id) in self._finalized_units:
                raise RuntimeError(
                    f"Unit-completion filtration violation: ({eid_s!r}, {ds_id!r}) already finalized."
                )

            if isinstance(raw_val, Mapping):
                if raw_val.get("infra_invalid"):
                    for s in seeds_to_use:
                        self.observe_run(
                            entrant_id=eid_s,
                            dataset_id=ds_id,
                            seed=s,
                            fidelity="high",
                            failure_class=FailureClass.HARDWARE_INTERRUPT.value,
                            outcome_kind=RecordOutcomeKind.INFRA_INVALID.value,
                        )
                elif "seed_scores" in raw_val:
                    seq = list(raw_val["seed_scores"])
                    for idx, sc in enumerate(seq):
                        s_id = seeds_to_use[idx] if idx < len(seeds_to_use) else (idx + 1)
                        if sc is None:
                            self.observe_run(
                                entrant_id=eid_s,
                                dataset_id=ds_id,
                                seed=s_id,
                                fidelity="high",
                                status="failed",
                                outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
                                expected_seeds=len(seq),
                            )
                        else:
                            self.observe_run(
                                entrant_id=eid_s,
                                dataset_id=ds_id,
                                seed=s_id,
                                fidelity="high",
                                skill_score=float(sc),
                                status="ok",
                                outcome_kind=RecordOutcomeKind.VALID.value,
                                expected_seeds=len(seq),
                            )
                else:
                    sc = raw_val.get("skill_score", raw_val.get("score"))
                    for s in seeds_to_use:
                        if sc is None:
                            self.observe_run(
                                entrant_id=eid_s,
                                dataset_id=ds_id,
                                seed=s,
                                fidelity="high",
                                status="failed",
                                outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
                            )
                        else:
                            self.observe_run(
                                entrant_id=eid_s,
                                dataset_id=ds_id,
                                seed=s,
                                fidelity="high",
                                skill_score=float(sc),
                                status="ok",
                                outcome_kind=RecordOutcomeKind.VALID.value,
                            )
            elif isinstance(raw_val, (list, tuple)):
                seq = list(raw_val)
                if not seq:
                    raise ValueError(f"Empty seed outcome sequence for ({eid_s!r}, {ds_id!r})")
                for idx, sc in enumerate(seq):
                    s_id = seeds_to_use[idx] if idx < len(seeds_to_use) else (idx + 1)
                    if sc is None or (isinstance(sc, float) and not math.isfinite(sc)):
                        self.observe_run(
                            entrant_id=eid_s,
                            dataset_id=ds_id,
                            seed=s_id,
                            fidelity="high",
                            status="failed",
                            outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
                            expected_seeds=len(seq),
                        )
                    else:
                        self.observe_run(
                            entrant_id=eid_s,
                            dataset_id=ds_id,
                            seed=s_id,
                            fidelity="high",
                            skill_score=float(sc),
                            status="ok",
                            outcome_kind=RecordOutcomeKind.VALID.value,
                            expected_seeds=len(seq),
                        )
            elif raw_val is None or (isinstance(raw_val, float) and not math.isfinite(raw_val)):
                for s in seeds_to_use:
                    self.observe_run(
                        entrant_id=eid_s,
                        dataset_id=ds_id,
                        seed=s,
                        fidelity="high",
                        status="failed",
                        outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
                    )
            else:
                val = float(raw_val)
                for s in seeds_to_use:
                    self.observe_run(
                        entrant_id=eid_s,
                        dataset_id=ds_id,
                        seed=s,
                        fidelity="high",
                        skill_score=val,
                        status="ok",
                        outcome_kind=RecordOutcomeKind.VALID.value,
                    )

        elims = self.evaluate_eliminations()
        return {
            "dataset_id": ds_id,
            "accepted_for_bai": True,
            "eliminations": elims,
            "active_entrants": self.active_entrants,
            "should_stop_phase1": self.should_stop_phase1(),
        }

    def evaluate_eliminations(self) -> list[dict[str, Any]]:
        """Run conditional betting-based skill and reliability checks across active entrants."""
        new_elims: list[dict[str, Any]] = []
        active_now = self.active_entrants
        if len(active_now) <= 1:
            return new_elims

        # 1. Reliability anti-survivorship check (never eliminate last active arm)
        rel_candidates: list[tuple[float, str, float]] = []
        for eid in active_now:
            n_ds = self.n_completed_datasets(eid)
            if n_ds < self.min_datasets_before_elim:
                continue
            comp_seq = self._entrant_completions[eid]
            if not comp_seq:
                continue
            ucb = bernoulli_reliability_ucb(
                comp_seq,
                alpha=self.alpha_rel,
                grid_size=self.grid_size,
                bisection_tol=self.bisection_tol,
            )
            if ucb < self.min_completion_rate:
                rel_candidates.append((ucb, eid, self.completion_rate(eid)))

        rel_candidates.sort(key=lambda item: (item[0], item[2], item[1]))
        for ucb, eid, c_rate in rel_candidates:
            if len(self.active_entrants) <= 1:
                break
            if not self._active[eid]:
                continue
            self._active[eid] = False
            event = {
                "entrant_id": eid,
                "reason": "reliability_ucb_below_threshold",
                "eliminated_by": None,
                "reliability_ucb": round(ucb, 6),
                "completion_rate": round(c_rate, 6),
                "min_completion_rate": self.min_completion_rate,
                "alpha_rel": self.alpha_rel,
                "at_dataset_count": self.n_completed_datasets(eid),
            }
            self._eliminated[eid] = event
            self._elim_order.append(eid)
            new_elims.append(event)

        # 2. Unordered-pair dual skill dominance check
        active_after_rel = self.active_entrants
        if len(active_after_rel) <= 1:
            return new_elims

        to_eliminate: dict[str, dict[str, Any]] = {}
        for idx_a, a in enumerate(active_after_rel):
            for b in active_after_rel[idx_a + 1 :]:
                pair_key = (a, b) if a < b else (b, a)
                ent_i, ent_j = pair_key  # diffs = ent_i - ent_j
                n_attempted = self._pair_attempted_datasets[pair_key]
                n_shared_valid = self._pair_shared_valid_datasets[pair_key]
                if (
                    self.n_completed_datasets(ent_i) < self.min_datasets_before_elim
                    or self.n_completed_datasets(ent_j) < self.min_datasets_before_elim
                    or n_attempted < self.min_datasets_before_elim
                    or n_shared_valid < self.min_datasets_before_elim
                ):
                    continue

                paired_cov = n_shared_valid / float(max(1, n_attempted))
                if paired_cov < self.min_paired_coverage:
                    continue

                v_state = self._pair_valid_states[pair_key]
                c_state = self._pair_cons_states[pair_key]
                # Exact scalar fast-path at 0.0: if wealth(0) < 1/alpha_pair, cs_low <= 0 <= cs_high guaranteed
                v_log_ez = (
                    max(v_state.log_kp, v_state.log_kn)
                    + math.log1p(math.exp(-abs(v_state.log_kp - v_state.log_kn)))
                    - math.log(2.0)
                )
                c_log_ez = (
                    max(c_state.log_kp, c_state.log_kn)
                    + math.log1p(math.exp(-abs(c_state.log_kp - c_state.log_kn)))
                    - math.log(2.0)
                )
                if v_log_ez < self._log_thresh_pair or c_log_ez < self._log_thresh_pair:
                    continue

                cs_valid = betting_confidence_sequence(
                    v_state.diffs,
                    lower_bound=self.lower_bound,
                    upper_bound=self.upper_bound,
                    alpha=self.alpha_pair,
                    grid_size=self.grid_size,
                    bisection_tol=self.bisection_tol,
                )
                cs_cons = betting_confidence_sequence(
                    c_state.diffs,
                    lower_bound=self.lower_bound,
                    upper_bound=self.upper_bound,
                    alpha=self.alpha_pair,
                    grid_size=self.grid_size,
                    bisection_tol=self.bisection_tol,
                )

                comp_i = self.completion_rate(ent_i)
                comp_j = self.completion_rate(ent_j)

                # ent_i dominates ent_j
                if (
                    cs_valid["cs_low"] > 0.0
                    and cs_cons["cs_low"] > 0.0
                    and (comp_i - comp_j) >= self.max_completion_deficit_for_elim
                ):
                    if ent_j not in to_eliminate:
                        to_eliminate[ent_j] = {
                            "entrant_id": ent_j,
                            "reason": "skill_dominance_dual_cs",
                            "eliminated_by": ent_i,
                            "cs_low_valid": round(cs_valid["cs_low"], 6),
                            "cs_high_valid": round(cs_valid["cs_high"], 6),
                            "cs_low_conservative": round(cs_cons["cs_low"], 6),
                            "mean_diff_valid": round(cs_valid["mean_diff"], 6),
                            "paired_coverage": round(paired_cov, 4),
                            "completion_delta": round(comp_i - comp_j, 4),
                            "n_shared_valid": n_shared_valid,
                            "alpha_pair": self.alpha_pair,
                            "at_dataset_count": self.n_completed_datasets(ent_j),
                        }
                # ent_j dominates ent_i
                elif (
                    cs_valid["cs_high"] < 0.0
                    and cs_cons["cs_high"] < 0.0
                    and (comp_j - comp_i) >= self.max_completion_deficit_for_elim
                ):
                    if ent_i not in to_eliminate:
                        to_eliminate[ent_i] = {
                            "entrant_id": ent_i,
                            "reason": "skill_dominance_dual_cs",
                            "eliminated_by": ent_j,
                            "cs_low_valid": round(-cs_valid["cs_high"], 6),
                            "cs_high_valid": round(-cs_valid["cs_low"], 6),
                            "cs_low_conservative": round(-cs_cons["cs_high"], 6),
                            "mean_diff_valid": round(-cs_valid["mean_diff"], 6),
                            "paired_coverage": round(paired_cov, 4),
                            "completion_delta": round(comp_j - comp_i, 4),
                            "n_shared_valid": n_shared_valid,
                            "alpha_pair": self.alpha_pair,
                            "at_dataset_count": self.n_completed_datasets(ent_i),
                        }

        # Apply eliminations while ensuring at least 1 active arm remains (never empty)
        ordered_elims = sorted(
            to_eliminate.values(),
            key=lambda ev: (
                self.mean_valid_skill(ev["entrant_id"]) if self.mean_valid_skill(ev["entrant_id"]) is not None else -999.0,
                ev["entrant_id"],
            ),
        )
        for ev in ordered_elims:
            eid = ev["entrant_id"]
            if len(self.active_entrants) <= 1:
                break
            if not self._active[eid]:
                continue
            # Also avoid eliminating a candidate if its eliminator is itself eliminated in the same batch
            elim_by = ev.get("eliminated_by")
            if elim_by is not None and not self._active.get(elim_by, False):
                continue
            self._active[eid] = False
            self._eliminated[eid] = ev
            self._elim_order.append(eid)
            new_elims.append(ev)

        return new_elims

    def should_stop_phase1(self) -> bool:
        active = self.active_entrants
        if len(active) <= 1:
            return True
        if self.max_datasets_per_entrant is not None:
            return all(not self.can_schedule_entrant(e) for e in active)
        return False

    def _rank_key(self, eid: str) -> tuple[bool, float, float, str]:
        ms = self.mean_valid_skill(eid)
        return (
            ms is None,
            -(ms if ms is not None else -999.0),
            -self.completion_rate(eid),
            eid,
        )

    def get_empirical_leader(self) -> str | None:
        pool = self.active_entrants or list(self.entrants)
        if not pool:
            return None
        return sorted(pool, key=self._rank_key)[0]

    def get_phase1_survivors(self, *, min_survivors: int | None = None) -> list[str]:
        """Return Phase-1 confirmation set S_conf enforcing survivor floor >= min(2, K)."""
        floor = max(self.survivor_floor, int(min_survivors)) if min_survivors is not None else self.survivor_floor
        floor = min(floor, self.k_entrants)

        survivors = sorted(self.active_entrants, key=self._rank_key)
        if len(survivors) < floor:
            # Retain top runner(s)-up: prefer skill-ranked (or most recently eliminated) arms
            candidates = [e for e in self.entrants if e not in survivors]
            candidates.sort(
                key=lambda e: (
                    self._eliminated.get(e, {}).get("reason") == "reliability_ucb_below_threshold",
                    self._rank_key(e),
                )
            )
            for cand in candidates:
                if len(survivors) >= floor:
                    break
                survivors.append(cand)
        return survivors

    def get_pair_stats(self, entrant_a: str, entrant_b: str) -> dict[str, Any]:
        a, b = str(entrant_a), str(entrant_b)
        if a == b or a not in self._active or b not in self._active:
            raise ValueError(f"Invalid entrant pair: ({entrant_a!r}, {entrant_b!r})")
        pair_key = (a, b) if a < b else (b, a)
        v_diffs = self._pair_valid_states[pair_key].diffs
        c_diffs = self._pair_cons_states[pair_key].diffs
        if a != pair_key[0]:
            v_diffs = [-x for x in v_diffs]
            c_diffs = [-x for x in c_diffs]
        cs_valid = betting_confidence_sequence(
            v_diffs,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            alpha=self.alpha_pair,
            grid_size=self.grid_size,
            bisection_tol=self.bisection_tol,
        )
        cs_cons = betting_confidence_sequence(
            c_diffs,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            alpha=self.alpha_pair,
            grid_size=self.grid_size,
            bisection_tol=self.bisection_tol,
        )
        n_att = self._pair_attempted_datasets[pair_key]
        n_sh = self._pair_shared_valid_datasets[pair_key]
        return {
            "entrant_a": a,
            "entrant_b": b,
            "n_attempted_datasets": n_att,
            "n_shared_valid": n_sh,
            "paired_coverage": round(n_sh / float(max(1, n_att)), 4),
            "valid_only": cs_valid,
            "conservative": cs_cons,
            "alpha_pair": self.alpha_pair,
        }

    def summary(self) -> dict[str, Any]:
        entrant_stats: dict[str, dict[str, Any]] = {}
        for eid in self.entrants:
            ms = self.mean_valid_skill(eid)
            entrant_stats[eid] = {
                "active": self._active[eid],
                "n_completed_datasets": self.n_completed_datasets(eid),
                "mean_valid_skill": round(ms, 6) if ms is not None else None,
                "completion_rate": round(self.completion_rate(eid), 4),
                "eliminated": self._eliminated.get(eid),
            }
        return {
            "k_entrants": self.k_entrants,
            "n_pairs": self.n_pairs,
            "alpha_elim_skill": self.alpha_elim_skill,
            "alpha_elim_reliability": self.alpha_elim_reliability,
            "alpha_pair": self.alpha_pair,
            "alpha_rel": self.alpha_rel,
            "min_datasets_before_elim": self.min_datasets_before_elim,
            "survivor_floor": self.survivor_floor,
            "active_entrants": self.active_entrants,
            "phase1_survivors": self.get_phase1_survivors(),
            "empirical_leader": self.get_empirical_leader(),
            "eliminated_entrants": self.eliminated_entrants,
            "entrant_stats": entrant_stats,
        }


__all__ = [
    "SequentialBAIEngine",
    "bernoulli_reliability_ucb",
    "betting_confidence_sequence",
]
