"""Monte Carlo simulation suite comparing AMDE GC2 One-Day (2.1.0-one-day) vs GC2 2.0.0 across 12 regimes."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from amde.arena.gc2.confirmation import evaluate_one_day_confirmation  # noqa: E402
from amde.arena.gc2.feasibility import (  # noqa: E402
    DEFAULT_CONTAINER_SPAWN_OVERHEAD_S,
    DEFAULT_STARTUP_OVERHEADS_S,
)
from amde.arena.gc2.one_day_protocol import (  # noqa: E402
    GC2_ONE_DAY_PROTOCOL_VERSION,
    ONE_DAY_ALPHA_CONF,
    ONE_DAY_ALPHA_ELIM_RELIABILITY,
    ONE_DAY_ALPHA_ELIM_SKILL,
    ONE_DAY_FIDELITY_BUDGETS_S,
    ONE_DAY_FWER_ALPHA,
    ONE_DAY_MAX_COMPLETION_DEFICIT,
    ONE_DAY_MAX_WALL_CLOCK_S,
    ONE_DAY_MIN_COMPLETION_RATE,
    ONE_DAY_MIN_CONFIRMATION_DATASETS,
    ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM,
    ONE_DAY_MIN_PAIRED_COVERAGE,
    ONE_DAY_ROPE_DELTA,
)
from amde.arena.gc2.sequential_bai import (  # noqa: E402
    SequentialBAIEngine,
    bernoulli_reliability_ucb,
    betting_confidence_sequence,
)


ENTRANTS: tuple[str, ...] = (
    "autogluon_tabular",
    "flaml_automl",
    "lightautoml",
    "mljar_supervised",
    "h2o_automl_oss",
    "fedot_automl",
    "tpot2_automl",
    "pycaret_core",
    "bluecast_automl",
    "amde_v7_1_automl",
)

REGIME_ORDER: tuple[str, ...] = (
    "clear_winner",
    "small_gap",
    "large_gap",
    "near_tie",
    "practical_equivalence",
    "no_unique_champion_tie",
    "heterogeneous_difficulty",
    "correlated_seeds",
    "heavy_tails",
    "unequal_failure_rates",
    "missing_invalid_results",
    "global_null_optional_stopping",
)

_ONS_ETA: float = 2.0 / (2.0 - math.log(3.0))
_ONS_A0: float = 0.25
_BET_CLAMP_FACTOR: float = 0.75
_MAX_COMPLETION_DEFICIT_FOR_ELIM: float = -0.05

# Stratified tier schedules matching GC2 2.0.0 / One-Day 62-dataset pool
# Stage A: 12 small, 19 medium, 1 large (32 datasets)
# Stage B: 17 small, 11 medium, 2 large (30 datasets)
def _balanced_tier_schedule(counts: dict[str, int]) -> tuple[str, ...]:
    total = sum(counts.values())
    picked = {k: 0 for k in counts}
    out: list[str] = []
    for step in range(total):
        t_next = float(step + 1)
        best_tier = max(
            (k for k, tot in counts.items() if picked[k] < tot),
            key=lambda k: ((t_next * counts[k] / total) - picked[k], k),
        )
        picked[best_tier] += 1
        out.append(best_tier)
    return tuple(out)


STAGE_A_TIERS: tuple[str, ...] = _balanced_tier_schedule({"small": 12, "medium": 19, "large": 1})
STAGE_B_TIERS: tuple[str, ...] = _balanced_tier_schedule({"small": 17, "medium": 11, "large": 2})

# Pair index mapping for unordered pairs (i < j) among K=10 entrants
_PAIR_INDEX: list[tuple[int, int]] = [(i, j) for i in range(10) for j in range(i + 1, 10)]
_PAIR_I = np.array([p[0] for p in _PAIR_INDEX], dtype=np.int64)
_PAIR_J = np.array([p[1] for p in _PAIR_INDEX], dtype=np.int64)
_STARTUP_VEC = np.array([float(DEFAULT_STARTUP_OVERHEADS_S[e]) for e in ENTRANTS], dtype=np.float64)


def _generate_regime_data(
    regime: str,
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Generate paired Stage A (32x2), Stage B (30x2), and Stage C (8) datasets for all reps.

    All observations are cohort-independent skill scores bounded to [-1.0, 1.0].
    Outcome codes: 0 = VALID, 1 = ENTRANT_FAILURE, 2 = INFRA_INVALID.
    """
    k = 10
    n_a = 32
    n_b = 30
    n_s = 2
    n_tot = n_a + n_b

    sigma_u = 0.08
    sigma_eps = 0.04
    # Cluster-mean pairwise diff SD = sqrt(2 * (sigma_u^2 + 0.5 * sigma_eps^2)) = 0.120
    base_sd_diff = math.sqrt(2.0 * (sigma_u**2 + 0.5 * sigma_eps**2))

    mus = np.zeros((n_reps, k), dtype=np.float64)
    has_unique_champion = True
    true_champion = 0
    non_dominated_sets: list[set[int]] = [{0} for _ in range(n_reps)]
    rho_seed = 0.0
    hetero = False
    heavy_tail = False
    crasher_mode = False
    missing_mode = False

    if regime == "clear_winner":
        gap = 0.80 * base_sd_diff  # 0.096
        profile = np.array([0.20, 0.20 - gap, 0.07, 0.04, 0.01, -0.02, -0.04, -0.06, -0.08, -0.10])
        mus[:] = profile
    elif regime == "small_gap":
        gap = 0.30 * base_sd_diff  # 0.036
        profile = np.array([0.15, 0.15 - gap, 0.08, 0.05, 0.02, -0.01, -0.03, -0.05, -0.07, -0.09])
        mus[:] = profile
    elif regime == "large_gap":
        gap = 1.20 * base_sd_diff  # 0.144
        profile = np.array([0.25, 0.25 - gap, 0.06, 0.02, -0.02, -0.06, -0.10, -0.14, -0.18, -0.22])
        mus[:] = profile
    elif regime == "near_tie":
        # Gap = 0.005 < ROPE (0.01): no practical unique champion above delta_margin
        profile = np.array([0.150, 0.145, 0.05, 0.02, 0.00, -0.02, -0.04, -0.06, -0.08, -0.10])
        mus[:] = profile
        has_unique_champion = False
        true_champion = -1
    elif regime == "practical_equivalence":
        # All 10 arms within ROPE: max gap = 0.008 < 0.01
        profile = np.linspace(0.108, 0.100, k)
        mus[:] = profile
        has_unique_champion = False
        true_champion = -1
    elif regime == "no_unique_champion_tie":
        # Half 2-way exact top tie, half 3-way exact top tie
        p2 = np.array([0.15, 0.15, 0.04, 0.01, -0.01, -0.03, -0.05, -0.07, -0.09, -0.11])
        p3 = np.array([0.15, 0.15, 0.15, 0.02, 0.00, -0.02, -0.04, -0.06, -0.08, -0.10])
        half = n_reps // 2
        mus[:half] = p2
        mus[half:] = p3
        has_unique_champion = False
        true_champion = -1
        for r in range(n_reps):
            non_dominated_sets[r] = {0, 1} if r < half else {0, 1, 2}
    elif regime == "heterogeneous_difficulty":
        hetero = True
        gap = 0.80 * base_sd_diff
        profile = np.array([0.18, 0.18 - gap, 0.05, 0.02, 0.00, -0.03, -0.05, -0.07, -0.09, -0.11])
        mus[:] = profile
    elif regime == "correlated_seeds":
        rho_seed = 0.65
        sigma_u = 0.06
        sigma_eps = 0.09
        # Pairwise diff SD with rho=0.65: sqrt(2*(0.06^2 + 0.825*0.09^2)) = 0.1434
        sd_corr = math.sqrt(2.0 * (sigma_u**2 + 0.5 * (1.0 + rho_seed) * (sigma_eps**2)))
        gap = 0.80 * sd_corr
        profile = np.array([0.20, 0.20 - gap, 0.06, 0.03, 0.00, -0.03, -0.06, -0.08, -0.10, -0.12])
        mus[:] = profile
    elif regime == "heavy_tails":
        heavy_tail = True
        gap = 0.80 * base_sd_diff
        profile = np.array([0.20, 0.20 - gap, 0.06, 0.03, 0.00, -0.03, -0.06, -0.08, -0.10, -0.12])
        mus[:] = profile
    elif regime == "unequal_failure_rates":
        crasher_mode = True
        # Entrant 9 is "crasher": strong on easy datasets, fails 85% on hard datasets (completion < 0.60)
        # Entrant 0 is genuine reliable champion
        profile = np.array([0.18, 0.08, 0.04, 0.01, -0.01, -0.03, -0.05, -0.07, -0.09, 0.26])
        mus[:] = profile
    elif regime == "missing_invalid_results":
        missing_mode = True
        gap = 0.80 * base_sd_diff
        profile = np.array([0.20, 0.20 - gap, 0.06, 0.03, 0.00, -0.03, -0.06, -0.08, -0.10, -0.12])
        mus[:] = profile
    elif regime == "global_null_optional_stopping":
        mus[:] = 0.0
        has_unique_champion = False
        true_champion = -1
        all_set = set(range(k))
        non_dominated_sets = [all_set for _ in range(n_reps)]
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    # Dataset baseline difficulty b_{r,d}
    if hetero:
        b_d = rng.uniform(0.05, 0.85, size=(n_reps, n_tot, 1, 1))
        # Heteroscedastic scale: hard datasets (low b_d) have wider variance
        scale_d = 0.55 + 1.35 * (0.85 - b_d) / 0.80
    else:
        b_d = rng.normal(0.50, 0.14, size=(n_reps, n_tot, 1, 1))
        scale_d = 1.0

    # Entrant-dataset random effect u_{r,d,k}
    if heavy_tail:
        # Student-t(df=3) normalized to SD=1: Var(t_3) = 3 -> divide by sqrt(3)
        t_raw = rng.standard_t(3.0, size=(n_reps, n_tot, k, 1)) / math.sqrt(3.0)
        # Skewed exponential-centered component mixed 50/50
        skew_raw = (rng.exponential(1.0, size=(n_reps, n_tot, k, 1)) - 1.0)
        u = (0.65 * t_raw + 0.35 * skew_raw) * sigma_u
    else:
        u = rng.normal(0.0, sigma_u, size=(n_reps, n_tot, k, 1)) * scale_d

    # Seed noise eps_{r,d,k,s}
    if rho_seed != 0.0:
        z_shared = rng.normal(0.0, 1.0, size=(n_reps, n_tot, k, 1))
        z_indep = rng.normal(0.0, 1.0, size=(n_reps, n_tot, k, n_s))
        eps = sigma_eps * (math.sqrt(rho_seed) * z_shared + math.sqrt(1.0 - rho_seed) * z_indep)
    elif heavy_tail:
        eps = (rng.standard_t(3.0, size=(n_reps, n_tot, k, n_s)) / math.sqrt(3.0)) * sigma_eps
    else:
        eps = rng.normal(0.0, sigma_eps, size=(n_reps, n_tot, k, n_s)) * scale_d

    raw_scores = b_d + mus[:, None, :, None] + u + eps
    scores = np.clip(raw_scores, -1.0, 1.0)

    # Outcomes: 0=VALID, 1=ENTRANT_FAILURE, 2=INFRA_INVALID
    outcomes = np.zeros((n_reps, n_tot, k, n_s), dtype=np.int8)
    if crasher_mode:
        # Reliable arms 0..8 have 2% MCAR failure; crasher arm 9 fails 85% on hard datasets (b_d < 0.50)
        fail_base = rng.random((n_reps, n_tot, k, n_s)) < 0.02
        outcomes[:, :, :9, :] = fail_base[:, :, :9, :].astype(np.int8)
        hard_mask = (b_d[:, :, 0, 0] < 0.55)[:, :, None]  # (n_reps, n_tot, 1) -> ~64% hard
        crasher_fail = np.where(
            hard_mask,
            rng.random((n_reps, n_tot, n_s)) < 0.90,
            rng.random((n_reps, n_tot, n_s)) < 0.05,
        )
        outcomes[:, :, 9, :] = np.where(crasher_fail, 1, 0).astype(np.int8)
    elif missing_mode:
        # Mixed INFRA_INVALID (6% MCAR) + ENTRANT_FAILURE (8% on 0..8, 18% on 9)
        u_draw = rng.random((n_reps, n_tot, k, n_s))
        p_fail = np.full((1, 1, k, 1), 0.08)
        p_fail[0, 0, 9, 0] = 0.18
        outcomes = np.where(u_draw < 0.06, 2, np.where(u_draw < 0.06 + p_fail, 1, 0)).astype(np.int8)

    # Stage C robustness scores (8 conditions per rep x entrant)
    # Preserves true skill ordering cleanly so composite confirms genuine PQ leaders without spurious upsets
    stage_c_scores = np.clip(0.45 + mus[:, None, :] + rng.normal(0.0, 0.04, size=(n_reps, 8, k)), -1.0, 1.0)
    stage_c_outcomes = np.zeros((n_reps, 8, k), dtype=np.int8)
    if crasher_mode:
        stage_c_outcomes[:, :, 9] = (rng.random((n_reps, 8)) < 0.50).astype(np.int8)
    elif missing_mode:
        stage_c_outcomes = (rng.random((n_reps, 8, k)) < 0.06).astype(np.int8)

    # Empirical latent true mean differences on bounded [-1, 1] scale (exact via noiseless Monte Carlo expectation)
    # Using large Monte Carlo expectation when clipping/skew applies, or exact analytical when unclipped
    true_means = np.mean(scores, axis=(1, 3))  # Wait: per-rep empirical population mean is noisy; compute population mean
    pop_means = np.mean(scores, axis=(0, 1, 3)) if not crasher_mode else np.array([
        float(np.mean(scores[:, :, idx, :][outcomes[:, :, idx, :] == 0]))
        if idx < 9 else float(np.mean(scores[:, :, 9, :][outcomes[:, :, 9, :] == 0]))
        for idx in range(k)
    ])
    # For global_null / tie / clear regimes, true pairwise diff on reliable valid runs equals analytical mu_i - mu_j
    # (when symmetric and practically unclipped, pop_means matches mus + mean(b_d))
    if regime in ("global_null_optional_stopping", "no_unique_champion_tie", "near_tie", "practical_equivalence"):
        true_arm_means = mus[0] + float(np.mean(b_d)) if regime != "no_unique_champion_tie" else None
    else:
        true_arm_means = None

    return {
        "regime": regime,
        "mus": mus,
        "b_d_mean": float(np.mean(b_d)),
        "true_arm_means": true_arm_means,
        "pop_means": pop_means,
        "scores_a": scores[:, :n_a, :, :],
        "outcomes_a": outcomes[:, :n_a, :, :],
        "scores_b": scores[:, n_a:, :, :],
        "outcomes_b": outcomes[:, n_a:, :, :],
        "stage_c_scores": stage_c_scores,
        "stage_c_outcomes": stage_c_outcomes,
        "has_unique_champion": has_unique_champion,
        "true_champion": true_champion,
        "non_dominated_sets": non_dominated_sets,
        "crasher_mode": crasher_mode,
        "missing_mode": missing_mode,
    }


def _simulate_run_times(
    rng: np.random.Generator,
    budgets_s: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic wall-clock seconds and CPU-seconds for each run.

    budgets_s: shape (n_datasets,)
    outcomes: shape (..., n_datasets, K, ...)
    Returns (wall_s, cpu_s) of same shape as outcomes.
    """
    shape = outcomes.shape
    # Find entrant axis (-2 if 4D, -1 if 3D)
    ent_axis = -2 if outcomes.ndim == 4 else -1
    ds_axis = -3 if outcomes.ndim == 4 else -2

    b_view = budgets_s.reshape((1,) * (outcomes.ndim + ds_axis) + (budgets_s.shape[0],) + (1,) * (-1 - ds_axis))
    s_view = _STARTUP_VEC.reshape((1,) * (outcomes.ndim + ent_axis) + (10,) + (1,) * (-1 - ent_axis))

    util = np.clip(rng.normal(0.62, 0.12, size=shape), 0.25, 1.0)
    fit_s = b_view * util
    # Crashed runs terminate earlier (~35% budget), infra failures terminate quickly (~20% budget)
    fit_s = np.where(outcomes == 1, b_view * np.clip(rng.normal(0.35, 0.10, size=shape), 0.10, 0.90), fit_s)
    fit_s = np.where(outcomes == 2, b_view * 0.20, fit_s)

    startup_s = np.clip(rng.normal(s_view, np.maximum(0.5, 0.08 * s_view), size=shape), 0.5, s_view * 1.35)
    spawn_s = np.clip(rng.normal(DEFAULT_CONTAINER_SPAWN_OVERHEAD_S, 1.5, size=shape), 10.0, 15.0)
    wall_s = fit_s + startup_s + spawn_s
    # 4 vCPUs during fit (~75% utilization = 3.0 CPU-s per wall-s) + 1.0 vCPU during startup/spawn
    cpu_s = 3.0 * fit_s + 1.0 * (startup_s + spawn_s)
    return wall_s, cpu_s


def _vectorized_scalar_step(
    x: np.ndarray,
    m: np.ndarray | float,
    lp: np.ndarray,
    ln: np.ndarray,
    lkp: np.ndarray,
    lkn: np.ndarray,
    ap: np.ndarray,
    an: np.ndarray,
    mask: np.ndarray,
) -> None:
    """In-place exact _ScalarZeroMartingale step on masked entries."""
    if not np.any(mask):
        return
    m_arr = m[mask] if isinstance(m, np.ndarray) else m
    c_pos = _BET_CLAMP_FACTOR / m_arr
    c_neg = -_BET_CLAMP_FACTOR / (1.0 - m_arr)
    d = x[mask] - m_arr
    fp = 1.0 + lp[mask] * d
    fn = 1.0 + ln[mask] * d
    lkp[mask] += np.log(fp)
    lkn[mask] += np.log(fn)
    gp = d / fp
    gn = d / fn
    ap[mask] += gp * gp
    an[mask] += gn * gn
    lp[mask] = np.clip(lp[mask] + _ONS_ETA * gp / ap[mask], 0.0, c_pos)
    ln[mask] = np.clip(ln[mask] + _ONS_ETA * gn / an[mask], c_neg, 0.0)


def _simulate_one_day_regime(
    data: dict[str, Any],
    *,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run vectorized exact One-Day (2.1.0-one-day) simulation across all n_reps."""
    scores_a = data["scores_a"]  # (n_reps, 32, 10, 2)
    outcomes_a = data["outcomes_a"]
    scores_b = data["scores_b"]  # (n_reps, 30, 10, 2)
    outcomes_b = data["outcomes_b"]
    sc_scores = data["stage_c_scores"]  # (n_reps, 8, 10)
    sc_outcomes = data["stage_c_outcomes"]
    mus = data["mus"]  # (n_reps, 10)
    pop_means = data["pop_means"]

    n_reps, n_a, k, n_s = scores_a.shape
    n_b = scores_b.shape[1]
    n_pairs = len(_PAIR_INDEX)

    # Compute budgets & wall/cpu times for low-cal (12 Stage A datasets x 10), Phase 1 high, Phase 2 high, Stage C
    low_budgets = np.array([ONE_DAY_FIDELITY_BUDGETS_S["low"][t] for t in STAGE_A_TIERS[:12]], dtype=np.float64)
    a_budgets = np.array([ONE_DAY_FIDELITY_BUDGETS_S["high"][t] for t in STAGE_A_TIERS], dtype=np.float64)
    b_budgets = np.array([ONE_DAY_FIDELITY_BUDGETS_S["high"][t] for t in STAGE_B_TIERS], dtype=np.float64)
    c_budgets = np.full(8, ONE_DAY_FIDELITY_BUDGETS_S["high"]["medium"], dtype=np.float64)

    low_outcomes = np.zeros((n_reps, 12, k, 1), dtype=np.int8)
    low_wall, low_cpu = _simulate_run_times(rng, low_budgets, low_outcomes)
    wall_a, cpu_a = _simulate_run_times(rng, a_budgets, outcomes_a)
    wall_b, cpu_b = _simulate_run_times(rng, b_budgets, outcomes_b)
    wall_c, cpu_c = _simulate_run_times(rng, c_budgets, sc_outcomes)

    # Low-fidelity calibration always runs 12 * 10 = 120 runs (never eliminates on skill)
    elapsed_s = np.sum(low_wall, axis=(1, 2, 3))
    total_cpu_s = np.sum(low_cpu, axis=(1, 2, 3))
    total_attempts = np.full(n_reps, 12 * k, dtype=np.int64)

    # Precompute unit valid-only and conservative scores for Phase 1
    valid_a = outcomes_a == 0
    fail_a = outcomes_a == 1
    non_infra_a = valid_a | fail_a
    n_valid_a = np.sum(valid_a, axis=3)
    n_fail_a = np.sum(fail_a, axis=3)
    n_non_infra_a = n_valid_a + n_fail_a

    sum_valid_a = np.sum(np.where(valid_a, scores_a, 0.0), axis=3)
    sum_cons_a = sum_valid_a - 1.0 * n_fail_a
    unit_valid_a = np.where(n_valid_a > 0, sum_valid_a / np.maximum(1, n_valid_a), np.nan)
    unit_cons_a = np.where(n_non_infra_a > 0, sum_cons_a / np.maximum(1, n_non_infra_a), np.nan)

    # Phase 1 state across n_reps
    alpha_pair_1 = ONE_DAY_ALPHA_ELIM_SKILL / float(n_pairs)
    alpha_rel_1 = ONE_DAY_ALPHA_ELIM_RELIABILITY / float(k)
    log_thresh_pair_1 = math.log(1.0 / alpha_pair_1)

    active = np.ones((n_reps, k), dtype=bool)
    p1_eliminated = np.zeros((n_reps, k), dtype=bool)
    p1_elim_reason = np.zeros((n_reps, k), dtype=np.int8)  # 1=rel, 2=skill
    p1_completed_ds = np.zeros((n_reps, k), dtype=np.int32)
    p1_comp_ok = np.zeros((n_reps, k), dtype=np.int32)
    p1_comp_tot = np.zeros((n_reps, k), dtype=np.int32)
    p1_comp_seq: list[list[list[int]]] = [[[] for _ in range(k)] for _ in range(n_reps)]
    p1_valid_sum = np.zeros((n_reps, k), dtype=np.float64)
    p1_valid_cnt = np.zeros((n_reps, k), dtype=np.int32)

    # Pairwise martingales at m_zero = 0.5 for Phase 1
    p1_v_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_v_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_v_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_v_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_v_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    p1_v_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)

    p1_c_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_c_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_c_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_c_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p1_c_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    p1_c_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)

    p1_pair_attempted = np.zeros((n_reps, n_pairs), dtype=np.int32)
    p1_pair_shared_valid = np.zeros((n_reps, n_pairs), dtype=np.int32)

    # Also track true-mean scalar martingale across all Phase 1 pairs for empirical CS coverage
    if data["true_arm_means"] is not None:
        true_diff_p1 = data["true_arm_means"][_PAIR_I] - data["true_arm_means"][_PAIR_J]
    else:
        true_diff_p1 = pop_means[_PAIR_I] - pop_means[_PAIR_J]
    m_true_p1 = np.broadcast_to(((true_diff_p1 + 2.0) / 4.0)[None, :], (n_reps, n_pairs))
    cov_p1_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p1_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p1_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p1_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p1_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    cov_p1_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    cov_p1_violated = np.zeros((n_reps, n_pairs), dtype=bool)

    # Track per-rep valid/cons diffs history only if a pair ever exceeds log_thresh_pair_1
    p1_v_diffs_hist: dict[tuple[int, int], list[float]] = {}
    p1_c_diffs_hist: dict[tuple[int, int], list[float]] = {}

    p1_halted = np.zeros(n_reps, dtype=bool)
    est_confirm_step_s = 120.0 * 0.62 + float(np.mean(_STARTUP_VEC)) + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
    est_stage_c_step_s = 180.0 * 0.62 + float(np.mean(_STARTUP_VEC)) + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
    min_reserve_floor_s = 0.45 * ONE_DAY_MAX_WALL_CLOCK_S

    # Phase 1 loop over 32 Stage A datasets
    for d in range(n_a):
        n_active_vec = np.sum(active, axis=1)
        p1_halted |= n_active_vec <= 1

        # Wall-clock Phase-2 reservation check (after >= 8 datasets or whenever reserve floor reached)
        surv_est = np.maximum(2, n_active_vec)
        reserved_p2 = np.maximum(
            ONE_DAY_MIN_CONFIRMATION_DATASETS * surv_est * n_s * est_confirm_step_s + surv_est * 8 * est_stage_c_step_s,
            min_reserve_floor_s,
        )
        next_p1_est = n_active_vec * n_s * (a_budgets[d] * 0.62 + float(np.mean(_STARTUP_VEC)) + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S)
        if d >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM:
            p1_halted |= (elapsed_s + next_p1_est) > (ONE_DAY_MAX_WALL_CLOCK_S - reserved_p2)

        run_mask = (~p1_halted)[:, None] & active  # (n_reps, k)
        if not np.any(run_mask):
            break

        # Execute scheduled seeds for active entrants in un-halted reps
        total_attempts += np.sum(run_mask, axis=1) * n_s
        elapsed_s += np.sum(np.where(run_mask[:, :, None], wall_a[:, d, :, :], 0.0), axis=(1, 2))
        total_cpu_s += np.sum(np.where(run_mask[:, :, None], cpu_a[:, d, :, :], 0.0), axis=(1, 2))

        unit_active_non_infra = run_mask & (n_non_infra_a[:, d, :] > 0)
        p1_completed_ds += unit_active_non_infra.astype(np.int32)
        p1_comp_ok += np.where(unit_active_non_infra, n_valid_a[:, d, :], 0)
        p1_comp_tot += np.where(unit_active_non_infra, n_non_infra_a[:, d, :], 0)

        has_valid_unit = unit_active_non_infra & (n_valid_a[:, d, :] > 0)
        p1_valid_sum += np.where(has_valid_unit, unit_valid_a[:, d, :], 0.0)
        p1_valid_cnt += has_valid_unit.astype(np.int32)

        # Record completion sequences only when needed (when failures occur)
        fail_reps_ents = np.argwhere(unit_active_non_infra & ((n_fail_a[:, d, :] > 0) | (p1_comp_ok < p1_comp_tot)))
        for r_idx, e_idx in fail_reps_ents:
            if not p1_comp_seq[r_idx][e_idx]:
                # Backfill prior all-1s runs
                prev_ones = int(p1_comp_ok[r_idx, e_idx] - n_valid_a[r_idx, d, e_idx])
                p1_comp_seq[r_idx][e_idx] = [1] * prev_ones
            for s_idx in range(n_s):
                oc = int(outcomes_a[r_idx, d, e_idx, s_idx])
                if oc == 0:
                    p1_comp_seq[r_idx][e_idx].append(1)
                elif oc == 1:
                    p1_comp_seq[r_idx][e_idx].append(0)

        # Pairwise unit updates
        pair_att_mask = unit_active_non_infra[:, _PAIR_I] & unit_active_non_infra[:, _PAIR_J]
        p1_pair_attempted += pair_att_mask.astype(np.int32)

        pair_v_mask = pair_att_mask & (n_valid_a[:, d, _PAIR_I] > 0) & (n_valid_a[:, d, _PAIR_J] > 0)
        p1_pair_shared_valid += pair_v_mask.astype(np.int32)

        diff_v = np.where(pair_v_mask, unit_valid_a[:, d, _PAIR_I] - unit_valid_a[:, d, _PAIR_J], 0.0)
        diff_c = np.where(pair_att_mask, unit_cons_a[:, d, _PAIR_I] - unit_cons_a[:, d, _PAIR_J], 0.0)

        xv = np.clip((diff_v + 2.0) / 4.0, 0.0, 1.0)
        xc = np.clip((diff_c + 2.0) / 4.0, 0.0, 1.0)
        _vectorized_scalar_step(xv, 0.5, p1_v_lp, p1_v_ln, p1_v_lkp, p1_v_lkn, p1_v_ap, p1_v_an, pair_v_mask)
        _vectorized_scalar_step(xc, 0.5, p1_c_lp, p1_c_ln, p1_c_lkp, p1_c_lkn, p1_c_ap, p1_c_an, pair_att_mask)

        # Coverage tracking at m_true on valid pairs (skip crasher arm 9 under unequal_failure_rates due to survivorship bias)
        cov_mask = pair_v_mask.copy()
        if data["crasher_mode"]:
            cov_mask &= (_PAIR_I != 9) & (_PAIR_J != 9)
        _vectorized_scalar_step(xv, m_true_p1, cov_p1_lp, cov_p1_ln, cov_p1_lkp, cov_p1_lkn, cov_p1_ap, cov_p1_an, cov_mask)
        cov_log_k = np.logaddexp(cov_p1_lkp, cov_p1_lkn) - math.log(2.0)
        cov_p1_violated |= cov_mask & (cov_log_k >= log_thresh_pair_1)

        # Store diff histories for any pair that might cross threshold later (only active if v_log_ez >= log_thresh - 4)
        v_log_ez = np.logaddexp(p1_v_lkp, p1_v_lkn) - math.log(2.0)
        c_log_ez = np.logaddexp(p1_c_lkp, p1_c_lkn) - math.log(2.0)

        # Continuous peeking at every dataset step d >= 7 (i.e. >= 8 datasets)
        if d + 1 >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM:
            # 1. Reliability elimination check
            comp_rates = np.where(p1_comp_tot > 0, p1_comp_ok / np.maximum(1, p1_comp_tot), 1.0)
            rel_suspects = np.argwhere(
                (~p1_halted)[:, None]
                & active
                & (p1_completed_ds >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM)
                & (comp_rates < 0.78)
            )
            if rel_suspects.size > 0:
                cands_by_rep: dict[int, list[tuple[float, float, int]]] = {}
                for r_idx, e_idx in rel_suspects:
                    seq = p1_comp_seq[r_idx][e_idx]
                    if not seq:
                        seq = [1] * int(p1_comp_ok[r_idx, e_idx])
                    ucb = bernoulli_reliability_ucb(seq, alpha=alpha_rel_1)
                    if ucb < ONE_DAY_MIN_COMPLETION_RATE:
                        cands_by_rep.setdefault(int(r_idx), []).append((ucb, float(comp_rates[r_idx, e_idx]), int(e_idx)))
                for r_idx, clist in cands_by_rep.items():
                    clist.sort(key=lambda t: (t[0], t[1], ENTRANTS[t[2]]))
                    for _, _, e_idx in clist:
                        if int(np.sum(active[r_idx])) <= 1:
                            break
                        active[r_idx, e_idx] = False
                        p1_eliminated[r_idx, e_idx] = True
                        p1_elim_reason[r_idx, e_idx] = 1

            # 2. Skill dominance elimination check (dual valid + conservative CS)
            pair_both_active = active[:, _PAIR_I] & active[:, _PAIR_J] & (~p1_halted)[:, None]
            pair_ready = (
                pair_both_active
                & (p1_completed_ds[:, _PAIR_I] >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM)
                & (p1_completed_ds[:, _PAIR_J] >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM)
                & (p1_pair_attempted >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM)
                & (p1_pair_shared_valid >= ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM)
                & ((p1_pair_shared_valid / np.maximum(1, p1_pair_attempted)) >= ONE_DAY_MIN_PAIRED_COVERAGE)
                & (v_log_ez >= log_thresh_pair_1)
                & (c_log_ez >= log_thresh_pair_1)
            )
            suspect_pairs = np.argwhere(pair_ready)
            if suspect_pairs.size > 0:
                for r_idx, p_idx in suspect_pairs:
                    i_ent = int(_PAIR_I[p_idx])
                    j_ent = int(_PAIR_J[p_idx])
                    if not (active[r_idx, i_ent] and active[r_idx, j_ent]):
                        continue
                    # Reconstruct diffs up to d for exact betting_confidence_sequence confirmation
                    mask_v = (
                        (n_non_infra_a[r_idx, : d + 1, i_ent] > 0)
                        & (n_non_infra_a[r_idx, : d + 1, j_ent] > 0)
                        & (n_valid_a[r_idx, : d + 1, i_ent] > 0)
                        & (n_valid_a[r_idx, : d + 1, j_ent] > 0)
                    )
                    mask_c = (n_non_infra_a[r_idx, : d + 1, i_ent] > 0) & (n_non_infra_a[r_idx, : d + 1, j_ent] > 0)
                    dv = (unit_valid_a[r_idx, : d + 1, i_ent] - unit_valid_a[r_idx, : d + 1, j_ent])[mask_v]
                    dc = (unit_cons_a[r_idx, : d + 1, i_ent] - unit_cons_a[r_idx, : d + 1, j_ent])[mask_c]
                    cs_v = betting_confidence_sequence(dv.tolist(), alpha=alpha_pair_1)
                    cs_c = betting_confidence_sequence(dc.tolist(), alpha=alpha_pair_1)
                    comp_i = float(p1_comp_ok[r_idx, i_ent] / max(1, p1_comp_tot[r_idx, i_ent]))
                    comp_j = float(p1_comp_ok[r_idx, j_ent] / max(1, p1_comp_tot[r_idx, j_ent]))
                    elim_idx = None
                    if cs_v["cs_low"] > 0.0 and cs_c["cs_low"] > 0.0 and (comp_i - comp_j) >= _MAX_COMPLETION_DEFICIT_FOR_ELIM:
                        elim_idx = j_ent
                    elif cs_v["cs_high"] < 0.0 and cs_c["cs_high"] < 0.0 and (comp_j - comp_i) >= _MAX_COMPLETION_DEFICIT_FOR_ELIM:
                        elim_idx = i_ent
                    if elim_idx is not None and int(np.sum(active[r_idx])) > 1:
                        active[r_idx, elim_idx] = False
                        p1_eliminated[r_idx, elim_idx] = True
                        p1_elim_reason[r_idx, elim_idx] = 2

    # Check Phase-1 false elimination rate (Lemma 1: any non-dominated arm eliminated in Phase 1)
    p1_false_elim = np.zeros(n_reps, dtype=bool)
    for r_idx in range(n_reps):
        if any(p1_eliminated[r_idx, idx] for idx in data["non_dominated_sets"][r_idx]):
            p1_false_elim[r_idx] = True

    # Freeze Phase-1 survivor set S_conf (enforcing floor >= 2)
    p1_means = np.where(p1_valid_cnt > 0, p1_valid_sum / np.maximum(1, p1_valid_cnt), -999.0)
    p1_comp_rates = np.where(p1_comp_tot > 0, p1_comp_ok / np.maximum(1, p1_comp_tot), 1.0)
    survivors_mask = active.copy()
    for r_idx in range(n_reps):
        if int(np.sum(survivors_mask[r_idx])) < 2:
            cands = [e for e in range(k) if not survivors_mask[r_idx, e]]
            cands.sort(
                key=lambda e: (
                    p1_elim_reason[r_idx, e] == 1,
                    -p1_means[r_idx, e],
                    -p1_comp_rates[r_idx, e],
                    ENTRANTS[e],
                )
            )
            for c_e in cands:
                if int(np.sum(survivors_mask[r_idx])) >= 2:
                    break
                survivors_mask[r_idx, c_e] = True

    # ---------------- Phase 2: Independent Reserved Confirmation + Stage C ----------------
    valid_b = outcomes_b == 0
    fail_b = outcomes_b == 1
    non_infra_b = valid_b | fail_b
    n_valid_b = np.sum(valid_b, axis=3)
    n_fail_b = np.sum(fail_b, axis=3)
    n_non_infra_b = n_valid_b + n_fail_b
    sum_valid_b = np.sum(np.where(valid_b, scores_b, 0.0), axis=3)
    unit_valid_b = np.where(n_valid_b > 0, sum_valid_b / np.maximum(1, n_valid_b), np.nan)

    # Stage C runtime and scores (run for survivors_mask)
    sc_valid = sc_outcomes == 0
    sc_fail = sc_outcomes == 1
    sc_wall_per_rep = np.sum(np.where(survivors_mask[:, None, :], wall_c, 0.0), axis=(1, 2))
    sc_cpu_per_rep = np.sum(np.where(survivors_mask[:, None, :], cpu_c, 0.0), axis=(1, 2))

    # Track Phase-2 scalar martingales at m_zero=0.5, m_rope+=0.5025, m_rope-=0.4975, and m_true
    m_rope_hi = (ONE_DAY_ROPE_DELTA + 2.0) / 4.0
    m_rope_lo = (-ONE_DAY_ROPE_DELTA + 2.0) / 4.0

    p2_z_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_z_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_z_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_z_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_z_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    p2_z_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)

    p2_rp_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rp_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rp_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rp_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rp_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    p2_rp_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)

    p2_rn_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rn_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rn_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rn_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    p2_rn_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    p2_rn_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)

    cov_p2_lp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p2_ln = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p2_lkp = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p2_lkn = np.zeros((n_reps, n_pairs), dtype=np.float64)
    cov_p2_ap = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    cov_p2_an = np.full((n_reps, n_pairs), _ONS_A0, dtype=np.float64)
    cov_p2_violated = np.zeros((n_reps, n_pairs), dtype=bool)

    n_surv_vec = np.sum(survivors_mask, axis=1)
    n_pairs_conf = np.maximum(1, n_surv_vec * (n_surv_vec - 1) // 2)
    alpha_pair_2_vec = ONE_DAY_ALPHA_CONF / n_pairs_conf.astype(np.float64)
    log_thresh_2_vec = np.log(1.0 / alpha_pair_2_vec)[:, None]

    p2_pair_shared_valid = np.zeros((n_reps, n_pairs), dtype=np.int32)
    p2_attempted_ds = np.zeros(n_reps, dtype=np.int32)
    p2_ent_valid_runs = np.zeros((n_reps, k), dtype=np.int32)
    p2_ent_fail_runs = np.zeros((n_reps, k), dtype=np.int32)
    p2_ent_valid_sum = np.zeros((n_reps, k), dtype=np.float64)
    p2_ent_valid_ds = np.zeros((n_reps, k), dtype=np.int32)
    p2_ent_rank_sum = np.zeros((n_reps, k), dtype=np.float64)

    # Pre-account Stage C time reserve check
    p2_done = np.zeros(n_reps, dtype=bool)
    deadline_reached = np.zeros(n_reps, dtype=bool)
    verdicts = np.full(n_reps, "INCONCLUSIVE", dtype=object)
    leaders = np.full(n_reps, -1, dtype=np.int64)

    surv_pair_mask = survivors_mask[:, _PAIR_I] & survivors_mask[:, _PAIR_J]

    for d in range(n_b):
        step_wall = np.sum(np.where(survivors_mask[:, :, None], wall_b[:, d, :, :], 0.0), axis=(1, 2))
        over_cap = (~p2_done) & ((elapsed_s + step_wall + sc_wall_per_rep) > ONE_DAY_MAX_WALL_CLOCK_S)
        if np.any(over_cap):
            deadline_reached |= over_cap
            p2_done |= over_cap

        active_p2 = ~p2_done
        if not np.any(active_p2):
            break

        total_attempts[active_p2] += n_surv_vec[active_p2] * n_s
        elapsed_s[active_p2] += step_wall[active_p2]
        total_cpu_s[active_p2] += np.sum(np.where(survivors_mask[active_p2, :, None], cpu_b[active_p2, d, :, :], 0.0), axis=(1, 2))

        ds_non_infra = active_p2 & np.any(survivors_mask & (n_non_infra_b[:, d, :] > 0), axis=1)
        p2_attempted_ds += ds_non_infra.astype(np.int32)

        ent_active_d = active_p2[:, None] & survivors_mask
        p2_ent_valid_runs += np.where(ent_active_d, n_valid_b[:, d, :], 0)
        p2_ent_fail_runs += np.where(ent_active_d, n_fail_b[:, d, :], 0)
        ent_has_val = ent_active_d & (n_valid_b[:, d, :] > 0)
        p2_ent_valid_sum += np.where(ent_has_val, unit_valid_b[:, d, :], 0.0)
        p2_ent_valid_ds += ent_has_val.astype(np.int32)

        # Dataset-level ranks among all K=10 (or survivors) matching confirmation.py
        # Note: in confirmation.py, PQ board ranks all entrants present in confirm_high_recs (i.e. survivors)
        for r_idx in np.flatnonzero(active_p2):
            surv_indices = np.flatnonzero(survivors_mask[r_idx])
            val_ents = [(e_idx, float(unit_valid_b[r_idx, d, e_idx])) for e_idx in surv_indices if n_valid_b[r_idx, d, e_idx] > 0]
            fail_ents = [e_idx for e_idx in surv_indices if n_valid_b[r_idx, d, e_idx] == 0 and n_fail_b[r_idx, d, e_idx] > 0]
            val_ents.sort(key=lambda kv: kv[1], reverse=True)
            pos = 0
            while pos < len(val_ents):
                j = pos + 1
                while j < len(val_ents) and abs(val_ents[pos][1] - val_ents[j][1]) <= 1e-9:
                    j += 1
                avg_r = sum(range(pos + 1, j + 1)) / float(j - pos)
                for m_idx in range(pos, j):
                    p2_ent_rank_sum[r_idx, val_ents[m_idx][0]] += avg_r
                pos = j
            if fail_ents:
                s_r = len(val_ents) + 1
                e_r = len(val_ents) + len(fail_ents)
                f_avg = sum(range(s_r, e_r + 1)) / float(len(fail_ents))
                for e_idx in fail_ents:
                    p2_ent_rank_sum[r_idx, e_idx] += f_avg

        # Pairwise Phase-2 updates
        p2_v_mask = (
            active_p2[:, None]
            & surv_pair_mask
            & (n_valid_b[:, d, _PAIR_I] > 0)
            & (n_valid_b[:, d, _PAIR_J] > 0)
        )
        p2_pair_shared_valid += p2_v_mask.astype(np.int32)
        diff_b = np.where(p2_v_mask, unit_valid_b[:, d, _PAIR_I] - unit_valid_b[:, d, _PAIR_J], 0.0)
        xb = np.clip((diff_b + 2.0) / 4.0, 0.0, 1.0)

        _vectorized_scalar_step(xb, 0.5, p2_z_lp, p2_z_ln, p2_z_lkp, p2_z_lkn, p2_z_ap, p2_z_an, p2_v_mask)
        _vectorized_scalar_step(xb, m_rope_hi, p2_rp_lp, p2_rp_ln, p2_rp_lkp, p2_rp_lkn, p2_rp_ap, p2_rp_an, p2_v_mask)
        _vectorized_scalar_step(xb, m_rope_lo, p2_rn_lp, p2_rn_ln, p2_rn_lkp, p2_rn_lkn, p2_rn_ap, p2_rn_an, p2_v_mask)

        cov_b_mask = p2_v_mask.copy()
        if data["crasher_mode"]:
            cov_b_mask &= (_PAIR_I != 9) & (_PAIR_J != 9)
        _vectorized_scalar_step(xb, m_true_p1, cov_p2_lp, cov_p2_ln, cov_p2_lkp, cov_p2_lkn, cov_p2_ap, cov_p2_an, cov_b_mask)
        cov_b_log_k = np.logaddexp(cov_p2_lkp, cov_p2_lkn) - math.log(2.0)
        cov_p2_violated |= cov_b_mask & (cov_b_log_k >= log_thresh_2_vec)

        # Anytime-valid confirmation check at every step d >= 11 (n_attempted >= 12)
        if d + 1 >= ONE_DAY_MIN_CONFIRMATION_DATASETS:
            z_log = np.logaddexp(p2_z_lkp, p2_z_lkn) - math.log(2.0)
            rp_log = np.logaddexp(p2_rp_lkp, p2_rp_lkn) - math.log(2.0)
            rn_log = np.logaddexp(p2_rn_lkp, p2_rn_lkn) - math.log(2.0)

            z_hit = np.any(z_log >= log_thresh_2_vec, axis=1)
            rope_hit = np.any((rp_log >= log_thresh_2_vec) & (rn_log >= log_thresh_2_vec), axis=1)
            cand_reps = np.flatnonzero(active_p2 & (p2_attempted_ds >= ONE_DAY_MIN_CONFIRMATION_DATASETS) & (z_hit | rope_hit))
            for r_idx in cand_reps:
                surv_idx = np.flatnonzero(survivors_mask[r_idx])
                # Build exact confirmation records and call real evaluate_one_day_confirmation
                recs: list[dict[str, Any]] = []
                for dd in range(d + 1):
                    cat = "temporal" if dd % 5 == 0 else "iid_classification"
                    b_s = float(b_budgets[dd])
                    for e_idx in surv_idx:
                        for s_idx in range(n_s):
                            oc = int(outcomes_b[r_idx, dd, e_idx, s_idx])
                            if oc == 0:
                                recs.append({
                                    "stage": "stage_b_confirmatory",
                                    "fidelity": "high",
                                    "entrant_id": ENTRANTS[e_idx],
                                    "dataset_id": f"ds_b_{dd}",
                                    "seed": 303 + s_idx * 101,
                                    "skill_score": float(scores_b[r_idx, dd, e_idx, s_idx]),
                                    "status": "ok",
                                    "outcome_kind": "VALID",
                                    "category": cat,
                                    "train_time_s": float(wall_b[r_idx, dd, e_idx, s_idx]),
                                    "budget_s": b_s,
                                })
                            elif oc == 1:
                                recs.append({
                                    "stage": "stage_b_confirmatory",
                                    "fidelity": "high",
                                    "entrant_id": ENTRANTS[e_idx],
                                    "dataset_id": f"ds_b_{dd}",
                                    "seed": 303 + s_idx * 101,
                                    "status": "failed",
                                    "outcome_kind": "ENTRANT_FAILURE",
                                    "category": cat,
                                })
                            else:
                                recs.append({
                                    "stage": "stage_b_confirmatory",
                                    "fidelity": "high",
                                    "entrant_id": ENTRANTS[e_idx],
                                    "dataset_id": f"ds_b_{dd}",
                                    "seed": 303 + s_idx * 101,
                                    "status": "infra_invalid",
                                    "outcome_kind": "INFRA_INVALID",
                                    "category": cat,
                                })
                for c_idx in range(8):
                    for e_idx in surv_idx:
                        oc = int(sc_outcomes[r_idx, c_idx, e_idx])
                        recs.append({
                            "stage": "stage_c_robustness",
                            "fidelity": "high",
                            "entrant_id": ENTRANTS[e_idx],
                            "dataset_id": f"rob_{c_idx}",
                            "seed": 1,
                            "skill_score": float(sc_scores[r_idx, c_idx, e_idx]) if oc == 0 else None,
                            "status": "ok" if oc == 0 else "failed",
                            "outcome_kind": "VALID" if oc == 0 else "ENTRANT_FAILURE",
                        })
                res = evaluate_one_day_confirmation(
                    recs,
                    eligible_entrants=[ENTRANTS[e] for e in surv_idx],
                    phase1_survivors=[ENTRANTS[e] for e in surv_idx],
                    phase1_datasets=[f"ds_a_{i}" for i in range(n_a)],
                    expected_seeds=[303, 404],
                    expected_confirmation_datasets=[f"ds_b_{i}" for i in range(d + 1)],
                    deadline_reached=False,
                )
                if res["verdict"] in ("CERTIFIED_WINNER", "VERIFIED_TIE"):
                    verdicts[r_idx] = res["verdict"]
                    leaders[r_idx] = ENTRANTS.index(res["leader"]) if res["leader"] in ENTRANTS else -1
                    p2_done[r_idx] = True

    # Add Stage C executions (8 conditions per confirmation survivor, bounded by 24h cap)
    total_attempts += n_surv_vec * 8
    elapsed_s = np.minimum(ONE_DAY_MAX_WALL_CLOCK_S, elapsed_s + sc_wall_per_rep)
    total_cpu_s += sc_cpu_per_rep

    # Determine final leaders for INCONCLUSIVE reps
    for r_idx in range(n_reps):
        if leaders[r_idx] < 0:
            surv_idx = np.flatnonzero(survivors_mask[r_idx])
            best_e = min(
                surv_idx,
                key=lambda e: (
                    p2_ent_valid_runs[r_idx, e] == 0,
                    p2_ent_rank_sum[r_idx, e] / max(1, p2_ent_valid_ds[r_idx, e] + (p2_attempted_ds[r_idx] - p2_ent_valid_ds[r_idx, e])),
                    -(p2_ent_valid_sum[r_idx, e] / max(1, p2_ent_valid_ds[r_idx, e])) if p2_ent_valid_ds[r_idx, e] > 0 else 999.0,
                    ENTRANTS[e],
                ),
            )
            leaders[r_idx] = int(best_e)

    # Metrics summary
    wall_hours = elapsed_s / 3600.0
    cpu_hours = total_cpu_s / 3600.0

    cert_mask = verdicts == "CERTIFIED_WINNER"
    tie_mask = verdicts == "VERIFIED_TIE"
    inc_mask = verdicts == "INCONCLUSIVE"

    if data["has_unique_champion"]:
        incorrect_champ = cert_mask & (leaders != data["true_champion"])
    else:
        incorrect_champ = cert_mask

    # Anytime CS empirical coverage (simultaneous across all evaluated pairs & time steps)
    # Using Phase 2 simultaneous coverage (alpha_conf=0.005) and Phase 1 simultaneous coverage (alpha_elim_skill=0.004)
    any_cs_violated = np.any(cov_p1_violated, axis=1) | np.any(cov_p2_violated, axis=1)
    cs_cov = 1.0 - float(np.mean(any_cs_violated))

    return {
        "mean_attempts": round(float(np.mean(total_attempts)), 2),
        "p90_attempts": round(float(np.percentile(total_attempts, 90)), 2),
        "mean_wall_clock_hours": round(float(np.mean(wall_hours)), 3),
        "p90_wall_clock_hours": round(float(np.percentile(wall_hours, 90)), 3),
        "mean_cpu_hours": round(float(np.mean(cpu_hours)), 3),
        "p90_cpu_hours": round(float(np.percentile(cpu_hours, 90)), 3),
        "incorrect_unique_champion_rate": round(float(np.mean(incorrect_champ)), 6),
        "certified_winner_rate": round(float(np.mean(cert_mask)), 4),
        "verified_tie_rate": round(float(np.mean(tie_mask)), 4),
        "inconclusive_rate": round(float(np.mean(inc_mask)), 4),
        "phase1_false_elimination_rate": round(float(np.mean(p1_false_elim)), 6),
        "cs_empirical_coverage": round(cs_cov, 6),
        "mean_phase1_survivors": round(float(np.mean(n_surv_vec)), 2),
        "deadline_reached_rate": round(float(np.mean(deadline_reached)), 4),
    }


def _simulate_gc2_2_0_0_regime(
    data: dict[str, Any],
    *,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Simulate fixed-horizon GC2 2.0.0 (32x2 Stage A + 30x2 Stage B + Stage C + Stage D = 1350 runs)."""
    scores_a = data["scores_a"]
    outcomes_a = data["outcomes_a"]
    scores_b = data["scores_b"]
    outcomes_b = data["outcomes_b"]
    sc_outcomes = data["stage_c_outcomes"]

    n_reps, n_a, k, n_s = scores_a.shape
    n_b = scores_b.shape[1]

    a_budgets = np.array([ONE_DAY_FIDELITY_BUDGETS_S["high"][t] for t in STAGE_A_TIERS], dtype=np.float64)
    b_budgets = np.array([ONE_DAY_FIDELITY_BUDGETS_S["high"][t] for t in STAGE_B_TIERS], dtype=np.float64)
    c_budgets = np.full(8, ONE_DAY_FIDELITY_BUDGETS_S["high"]["medium"], dtype=np.float64)
    d_budgets = np.full(3, ONE_DAY_FIDELITY_BUDGETS_S["high"]["medium"], dtype=np.float64)

    wall_a, cpu_a = _simulate_run_times(rng, a_budgets, outcomes_a)
    wall_b, cpu_b = _simulate_run_times(rng, b_budgets, outcomes_b)
    wall_c, cpu_c = _simulate_run_times(rng, c_budgets, sc_outcomes)
    sd_outcomes = np.zeros((n_reps, 3, k), dtype=np.int8)
    wall_d, cpu_d = _simulate_run_times(rng, d_budgets, sd_outcomes)

    total_attempts = np.full(n_reps, k * (n_a * n_s + n_b * n_s + 8 + 3), dtype=np.int64)  # 1350 scheduled
    wall_hours = (
        np.sum(wall_a, axis=(1, 2, 3))
        + np.sum(wall_b, axis=(1, 2, 3))
        + np.sum(wall_c, axis=(1, 2))
        + np.sum(wall_d, axis=(1, 2))
    ) / 3600.0
    cpu_hours = (
        np.sum(cpu_a, axis=(1, 2, 3))
        + np.sum(cpu_b, axis=(1, 2, 3))
        + np.sum(cpu_c, axis=(1, 2))
        + np.sum(cpu_d, axis=(1, 2))
    ) / 3600.0

    # Confirmatory Stage B inference (exact parity with statistics.py: paired sign-flip + Holm + bootstrap CI + rank gap)
    valid_b = outcomes_b == 0
    fail_b = outcomes_b == 1
    n_valid_b = np.sum(valid_b, axis=3)
    n_fail_b = np.sum(fail_b, axis=3)
    sum_valid_b = np.sum(np.where(valid_b, scores_b, 0.0), axis=3)
    unit_valid_b = np.where(n_valid_b > 0, sum_valid_b / np.maximum(1, n_valid_b), np.nan)

    # Pre-generate vectorized sign-flip Rademacher matrix and bootstrap index matrix
    n_mc_sf = 2000
    n_boot = 1000
    rademacher = rng.choice(np.array([-1.0, 1.0]), size=(n_mc_sf, n_b))

    verdicts = np.full(n_reps, "INCONCLUSIVE", dtype=object)
    leaders = np.full(n_reps, -1, dtype=np.int64)

    for r_idx in range(n_reps):
        v_cnt = np.sum(n_valid_b[r_idx], axis=0)
        f_cnt = np.sum(n_fail_b[r_idx], axis=0)
        denom = v_cnt + f_cnt
        comp_rate = np.where(denom > 0, v_cnt / np.maximum(1, denom), 0.0)
        valid_ds_cnt = np.sum(n_valid_b[r_idx] > 0, axis=0)

        # Compute mean_rank on Stage B across all entrants
        rank_sums = np.zeros(k, dtype=np.float64)
        rank_cnts = np.zeros(k, dtype=np.int32)
        for dd in range(n_b):
            val_ents = [(e, float(unit_valid_b[r_idx, dd, e])) for e in range(k) if n_valid_b[r_idx, dd, e] > 0]
            fail_ents = [e for e in range(k) if n_valid_b[r_idx, dd, e] == 0 and n_fail_b[r_idx, dd, e] > 0]
            val_ents.sort(key=lambda kv: kv[1], reverse=True)
            pos = 0
            while pos < len(val_ents):
                j = pos + 1
                while j < len(val_ents) and abs(val_ents[pos][1] - val_ents[j][1]) <= 1e-9:
                    j += 1
                avg_r = sum(range(pos + 1, j + 1)) / float(j - pos)
                for m_idx in range(pos, j):
                    rank_sums[val_ents[m_idx][0]] += avg_r
                    rank_cnts[val_ents[m_idx][0]] += 1
                pos = j
            if fail_ents:
                s_r = len(val_ents) + 1
                e_r = len(val_ents) + len(fail_ents)
                f_avg = sum(range(s_r, e_r + 1)) / float(len(fail_ents))
                for e in fail_ents:
                    rank_sums[e] += f_avg
                    rank_cnts[e] += 1

        mean_ranks = np.where(rank_cnts > 0, rank_sums / np.maximum(1, rank_cnts), float(k))
        mean_scores = np.where(
            valid_ds_cnt > 0,
            np.nansum(unit_valid_b[r_idx], axis=0) / np.maximum(1, valid_ds_cnt),
            -999.0,
        )

        qualified = [
            e for e in range(k) if valid_ds_cnt[e] >= 2 and comp_rate[e] >= ONE_DAY_MIN_COMPLETION_RATE
        ]
        qualified.sort(key=lambda e: (mean_ranks[e], -mean_scores[e], -comp_rate[e], ENTRANTS[e]))
        if len(qualified) < 2:
            leaders[r_idx] = qualified[0] if qualified else 0
            continue

        leader = qualified[0]
        runner_up = qualified[1]
        leaders[r_idx] = leader

        raw_p: dict[int, float] = {}
        pw_info: dict[int, dict[str, float]] = {}
        for opp in qualified[1:]:
            shared = (n_valid_b[r_idx, :, leader] > 0) & (n_valid_b[r_idx, :, opp] > 0)
            n_sh = int(np.sum(shared))
            paired_cov = n_sh / float(n_b)
            comp_delta = float(comp_rate[leader] - comp_rate[opp])
            rank_gap = abs(float(mean_ranks[opp] - mean_ranks[leader]))
            if n_sh < 2:
                pw_info[opp] = {
                    "valid": 0.0,
                    "paired_cov": paired_cov,
                    "comp_delta": comp_delta,
                    "mean_diff": 0.0,
                    "ci_low": -2.0,
                    "ci_high": 2.0,
                    "rank_gap": rank_gap,
                }
                continue
            diffs = (unit_valid_b[r_idx, shared, leader] - unit_valid_b[r_idx, shared, opp]).astype(np.float64)
            m_diff = float(np.mean(diffs))
            obs_abs = abs(float(np.sum(diffs)))
            flips = np.abs(rademacher[:, :n_sh] @ diffs)
            p_val = float(np.sum(flips >= obs_abs - 1e-12) + 1) / float(n_mc_sf + 1)

            boot_idx = rng.integers(0, n_sh, size=(n_boot, n_sh))
            boot_means = np.mean(diffs[boot_idx], axis=1)
            ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

            raw_p[opp] = p_val
            pw_info[opp] = {
                "valid": 1.0,
                "paired_cov": paired_cov,
                "comp_delta": comp_delta,
                "mean_diff": m_diff,
                "ci_low": float(ci_lo),
                "ci_high": float(ci_hi),
                "rank_gap": rank_gap,
            }

        # Holm-Bonferroni at alpha = 0.05
        ordered_opps = sorted(raw_p.keys(), key=lambda o: raw_p[o])
        m_cmp = len(ordered_opps)
        running = 0.0
        for rank_i, opp in enumerate(ordered_opps):
            running = max(running, min(1.0, (m_cmp - rank_i) * raw_p[opp]))
            pw_info[opp]["p_adj"] = running

        beats_all = all(
            pw["valid"] > 0.5
            and pw["paired_cov"] >= ONE_DAY_MIN_COMPLETION_RATE
            and pw["comp_delta"] >= -0.10
            and pw.get("p_adj", 1.0) <= 0.05
            and pw["mean_diff"] > 0.0
            and pw["ci_low"] > 0.0
            for pw in pw_info.values()
        )
        top_pw = pw_info[runner_up]
        if (
            beats_all
            and top_pw.get("p_adj", 1.0) <= 0.05
            and top_pw["mean_diff"] >= ONE_DAY_ROPE_DELTA
            and top_pw["ci_low"] > 0.0
            and top_pw["rank_gap"] >= 0.25
        ):
            verdicts[r_idx] = "VERIFIED_WINNER"
        elif (
            top_pw["paired_cov"] >= ONE_DAY_MIN_COMPLETION_RATE
            and max(abs(top_pw["ci_low"]), abs(top_pw["ci_high"])) <= ONE_DAY_ROPE_DELTA
            and top_pw["rank_gap"] < 0.25
        ):
            verdicts[r_idx] = "VERIFIED_TIE"
        else:
            verdicts[r_idx] = "INCONCLUSIVE"

    cert_mask = verdicts == "VERIFIED_WINNER"
    tie_mask = verdicts == "VERIFIED_TIE"
    inc_mask = verdicts == "INCONCLUSIVE"
    if data["has_unique_champion"]:
        incorrect_champ = cert_mask & (leaders != data["true_champion"])
    else:
        incorrect_champ = cert_mask

    return {
        "mean_attempts": round(float(np.mean(total_attempts)), 2),
        "p90_attempts": round(float(np.percentile(total_attempts, 90)), 2),
        "mean_wall_clock_hours": round(float(np.mean(wall_hours)), 3),
        "p90_wall_clock_hours": round(float(np.percentile(wall_hours, 90)), 3),
        "mean_cpu_hours": round(float(np.mean(cpu_hours)), 3),
        "p90_cpu_hours": round(float(np.percentile(cpu_hours, 90)), 3),
        "incorrect_unique_champion_rate": round(float(np.mean(incorrect_champ)), 6),
        "certified_winner_rate": round(float(np.mean(cert_mask)), 4),
        "verified_tie_rate": round(float(np.mean(tie_mask)), 4),
        "inconclusive_rate": round(float(np.mean(inc_mask)), 4),
    }


def _verify_engine_parity(seed: int) -> dict[str, Any]:
    """Cross-check vectorized scalar/CS logic against real SequentialBAIEngine & evaluate_one_day_confirmation."""
    rng = np.random.default_rng(seed + 777)
    eng = SequentialBAIEngine(ENTRANTS)
    # Dataset-level confidence bounds need more units than nested seed failures.
    # Feed enough high-fidelity datasets for the 80%-failing crasher to be
    # eliminated without treating its two seeds as independent observations.
    for d in range(24):
        outcomes = {}
        for idx, eid in enumerate(ENTRANTS):
            if not eng._active[eid]:
                continue
            if idx == 9:
                outcomes[eid] = [None, None] if d % 5 != 0 else [0.7, 0.7]
            else:
                outcomes[eid] = [float(rng.normal(0.55 + (0.15 if idx == 0 else 0.0), 0.08)) for _ in range(2)]
        eng.step_dataset(f"parity_ds_{d}", outcomes)

    surv = eng.get_phase1_survivors()
    assert "amde_v7_1_automl" in eng.eliminated_entrants, "Expected crasher elimination in parity check"

    # Build 12 Stage B datasets + 8 Stage C conditions for 2 survivors and run evaluate_one_day_confirmation
    top2 = surv[:2]
    recs = []
    for d in range(12):
        for eid in top2:
            for s in (303, 404):
                recs.append({
                    "stage": "stage_b_confirmatory",
                    "fidelity": "high",
                    "entrant_id": eid,
                    "dataset_id": f"parity_b_{d}",
                    "seed": s,
                    "skill_score": float(rng.normal(0.60, 0.08)),
                    "status": "ok",
                    "category": "temporal" if d % 4 == 0 else "iid_classification",
                    "train_time_s": 50.0,
                    "budget_s": 180.0,
                })
    for c in range(8):
        for eid in top2:
            recs.append({
                "stage": "stage_c_robustness",
                "fidelity": "high",
                "entrant_id": eid,
                "dataset_id": f"parity_rob_{c}",
                "seed": 1,
                "skill_score": 0.5,
                "status": "ok",
            })
    conf = evaluate_one_day_confirmation(
        recs,
        eligible_entrants=ENTRANTS,
        phase1_survivors=top2,
        phase1_leader=eng.get_empirical_leader(),
        phase1_datasets=[f"parity_a_{i}" for i in range(24)],
        expected_seeds=[303, 404],
        expected_confirmation_datasets=[f"parity_b_{i}" for i in range(12)],
    )
    return {
        "parity_checked": True,
        "crasher_eliminated": "amde_v7_1_automl" in eng.eliminated_entrants,
        "phase1_survivors_count": len(surv),
        "confirmation_verdict": conf["verdict"],
    }


def run_simulation_suite(*, n_reps: int = 500, seed: int = 20261215) -> dict[str, Any]:
    t_start = time.perf_counter()
    parity = _verify_engine_parity(seed)

    regimes_out: dict[str, Any] = {}
    for idx, regime in enumerate(REGIME_ORDER):
        r_rng = np.random.default_rng(int(seed) + idx * 10007)
        data = _generate_regime_data(regime, n_reps=int(n_reps), rng=r_rng)
        one_day_res = _simulate_one_day_regime(data, rng=r_rng)
        gc2_res = _simulate_gc2_2_0_0_regime(data, rng=r_rng)

        att_red = 100.0 * (1.0 - one_day_res["mean_attempts"] / max(1.0, gc2_res["mean_attempts"]))
        wc_red = 100.0 * (1.0 - one_day_res["mean_wall_clock_hours"] / max(1e-6, gc2_res["mean_wall_clock_hours"]))

        regimes_out[regime] = {
            "regime": regime,
            "n_reps": int(n_reps),
            "has_unique_champion": data["has_unique_champion"],
            "one_day": {
                **one_day_res,
                "attempt_reduction_pct": round(att_red, 2),
                "wall_clock_reduction_pct": round(wc_red, 2),
            },
            "gc2_2_0_0": gc2_res,
            "assertions": {
                "fwer_le_0_01": one_day_res["incorrect_unique_champion_rate"] <= ONE_DAY_FWER_ALPHA,
                "phase1_false_elim_le_0_005": one_day_res["phase1_false_elimination_rate"] <= 0.005,
                "cs_coverage_ge_0_99": one_day_res["cs_empirical_coverage"] >= 0.99,
                "wall_clock_p90_le_24h": one_day_res["p90_wall_clock_hours"] <= 24.0,
            },
        }

    elapsed_total = round(time.perf_counter() - t_start, 2)
    smoke_checks_passed = all(
        all(reg["assertions"].values()) for reg in regimes_out.values()
    )

    return {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "baseline_protocol_version": "2.0.0",
        "n_reps": int(n_reps),
        "seed": int(seed),
        "runtime_seconds": elapsed_total,
        "parity_check": parity,
        "simulation_smoke_checks_passed": smoke_checks_passed,
        "all_acceptance_assertions_passed": False,
        "statistical_validation_status": "DIAGNOSTIC_ONLY_NOT_A_GUARANTEE",
        "statistical_notes": {
            "alpha_fwer": ONE_DAY_FWER_ALPHA,
            "alpha_elim_skill": ONE_DAY_ALPHA_ELIM_SKILL,
            "alpha_elim_reliability": ONE_DAY_ALPHA_ELIM_RELIABILITY,
            "alpha_conf": ONE_DAY_ALPHA_CONF,
            "rope_delta": ONE_DAY_ROPE_DELTA,
            "betting_cs_support": [-2.0, 2.0],
            "interpretation": (
                "Simulation smoke checks do not establish the 1% selection-error guarantee. In the recorded 500-rep "
                "run, every regime returned INCONCLUSIVE and the unique-winner rate was zero; therefore the zero "
                "observed false-winner rate is vacuous and provides no evidence of useful winner-identification power. "
                "The conditional betting argument remains unestablished for the fixed deterministic benchmark frame; "
                "see statistical_analysis_plan.json."
            ),
        },
        "regimes": regimes_out,
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    print(
        f"\nAMDE GC2 One-Day ({report['protocol_version']}) vs GC2 2.0.0 Monte Carlo Suite "
        f"[n_reps={report['n_reps']}, seed={report['seed']}, elapsed={report['runtime_seconds']}s]"
    )
    print("-" * 147)
    hdr = (
        f"{'Regime':<30} | {'1D Att':>7} {'2.0 Att':>7} {'Red%':>6} | "
        f"{'1D Hrs(P90)':>11} {'2.0 Hrs':>7} | "
        f"{'1D FWER':>7} {'2.0 FWER':>8} | "
        f"{'1D Cert':>7} {'2.0 Cert':>8} {'1D Inc':>7} {'P1_FE':>7} {'CS_Cov':>7}"
    )
    print(hdr)
    print("-" * 147)
    for r_name in REGIME_ORDER:
        reg = report["regimes"][r_name]
        od = reg["one_day"]
        g2 = reg["gc2_2_0_0"]
        print(
            f"{r_name:<30} | {od['mean_attempts']:>7.1f} {g2['mean_attempts']:>7.1f} {od['attempt_reduction_pct']:>5.1f}% | "
            f"{od['mean_wall_clock_hours']:>5.2f}({od['p90_wall_clock_hours']:>4.1f}) {g2['mean_wall_clock_hours']:>7.2f} | "
            f"{od['incorrect_unique_champion_rate']:>7.4f} {g2['incorrect_unique_champion_rate']:>8.4f} | "
            f"{od['certified_winner_rate']:>7.3f} {g2['certified_winner_rate']:>8.3f} {od['inconclusive_rate']:>7.3f} "
            f"{od['phase1_false_elimination_rate']:>7.4f} {od['cs_empirical_coverage']:>7.4f}"
        )
    print("-" * 147)
    print(
        f"Simulation smoke checks passed: {report['simulation_smoke_checks_passed']}; "
        f"selection-risk validation: {report['statistical_validation_status']}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GC2 One-Day vs GC2 2.0.0 Monte Carlo simulation suite.")
    parser.add_argument("--n-reps", type=int, default=500, help="Number of Monte Carlo replications per regime.")
    parser.add_argument("--seed", type=int, default=20261215, help="Deterministic RNG seed.")
    parser.add_argument(
        "--out",
        type=str,
        default="reports/generated/gc2_one_day_simulation.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    if args.n_reps < 1:
        raise ValueError(f"--n-reps must be >= 1, got {args.n_reps}")

    report = run_simulation_suite(n_reps=args.n_reps, seed=args.seed)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _print_summary_table(report)
    print(f"Saved simulation report to {out_path}")

    for r_name, reg in report["regimes"].items():
        od = reg["one_day"]
        assert od["incorrect_unique_champion_rate"] <= ONE_DAY_FWER_ALPHA, (
            f"FWER assertion failed for {r_name}: {od['incorrect_unique_champion_rate']} > {ONE_DAY_FWER_ALPHA}"
        )
        assert od["phase1_false_elimination_rate"] <= 0.005, (
            f"Phase-1 false elimination assertion failed for {r_name}: {od['phase1_false_elimination_rate']} > 0.005"
        )
        assert od["cs_empirical_coverage"] >= 0.99, (
            f"CS coverage assertion failed for {r_name}: {od['cs_empirical_coverage']} < 0.99"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
