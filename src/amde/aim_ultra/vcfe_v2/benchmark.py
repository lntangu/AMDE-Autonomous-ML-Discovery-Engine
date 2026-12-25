"""VCFE v2 blinded causal-diagnosis benchmark generator.

Disjoint from v1 (3 dev + 12 holdout): defines 6 new dev families and 28 new holdout families.
Eliminates v1 structural shortcuts:
- Uniform intervention budget B=4 across ALL categories (including non-identifiable).
- Salted per-case shuffling of allowed_interventions (eliminates static-rule tuple-order luck).
- Decoy masked irrelevant interventions on selected non-NI cases (eliminates blocked_causes count shortcut).
- Rotated multi-cause pairs across 6 diverse combinations.
- True observationally-aliased non-identifiable twins (baseline_obs + all allowed actions match).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any, Callable

import numpy as np

from ..contracts import sha256_canonical
from ..ir import AlgIRProgram, OptimizerState, make_adam_like_program, make_sgd_program, step_program_reference
from ..vcfe.benchmark import (
    ALL_INTERVENTIONS,
    CANONICAL_CAUSES,
    CAUSE_TO_INTERVENTION,
    DEV_FAMILIES as V1_DEV_FAMILIES,
    HOLDOUT_FAMILIES as V1_HOLDOUT_FAMILIES,
    INTERVENTION_COSTS,
)
from ..verification import independent_scalar_step

FAULT_CAUSES: tuple[str, ...] = tuple(c for c in CANONICAL_CAUSES if c != "NO_FAULT")

DEV_FAMILIES_V2: tuple[str, ...] = (
    "v2_dev_quad_aniso",
    "v2_dev_charbonnier",
    "v2_dev_lse_smooth",
    "v2_dev_cubic_mix",
    "v2_dev_cos_bowl",
    "v2_dev_exp_tilt",
)

HOLDOUT_FAMILIES_V2: tuple[str, ...] = (
    "v2_ho_booth_coupled",
    "v2_ho_matyas_tilt",
    "v2_ho_zakharov_poly",
    "v2_ho_dixon_price_mild",
    "v2_ho_styblinski_convex",
    "v2_ho_powell_block",
    "v2_ho_sphere_skew",
    "v2_ho_sum_powers",
    "v2_ho_trid_chain",
    "v2_ho_rotated_huber",
    "v2_ho_pseudo_huber_asym",
    "v2_ho_berhu_smooth",
    "v2_ho_cauchy_robust",
    "v2_ho_welsch_damp",
    "v2_ho_tukey_mild",
    "v2_ho_l1l2_elastic",
    "v2_ho_cosh_valley",
    "v2_ho_poly6_flat",
    "v2_ho_arctan_sat",
    "v2_ho_log_barrier_soft",
    "v2_ho_band_hessian",
    "v2_ho_toeplitz_corr",
    "v2_ho_block_diag_stiff",
    "v2_ho_rank1_ridge",
    "v2_ho_harmonic_ripple",
    "v2_ho_gaussian_well",
    "v2_ho_biweight_reg",
    "v2_ho_mish_quad",
)

# Assert compile-time disjointness from v1 families (never contaminate v2 with v1!).
assert set(DEV_FAMILIES_V2).isdisjoint(HOLDOUT_FAMILIES_V2)
assert set(DEV_FAMILIES_V2).isdisjoint(V1_DEV_FAMILIES)
assert set(DEV_FAMILIES_V2).isdisjoint(V1_HOLDOUT_FAMILIES)
assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_DEV_FAMILIES)
assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_HOLDOUT_FAMILIES)

MULTI_CAUSE_ROTATION_V2: tuple[tuple[str, str], ...] = (
    ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"),
    ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"),
    ("RESOURCE_BUDGET_LIMIT", "BACKEND_DEFECT"),
    ("RESOURCE_BUDGET_LIMIT", "DISTRIBUTION_SHIFT"),
    ("DISTRIBUTION_SHIFT", "EVALUATOR_VERIFIER_FAULT"),
    ("RESOURCE_BUDGET_LIMIT", "REPRESENTATION_SCALING_DEFECT"),
)


def _clip_loss(val: float) -> float:
    return 1e6 if (not math.isfinite(val) or val > 1e6) else float(val)


def compute_incremental_positive(prev_obs: dict[str, Any], post_obs: dict[str, Any]) -> bool:
    """Unified observable incremental-improvement predicate shared by handle, oracle, and engines."""
    prev_l = float(prev_obs.get("final_loss", 1e6))
    post_l = float(post_obs.get("final_loss", 1e6))
    prev_osc = int(prev_obs.get("oscillation_count", 0))
    post_osc = int(post_obs.get("oscillation_count", 0))
    prev_steps = int(prev_obs.get("steps_executed", 0))
    post_steps = int(post_obs.get("steps_executed", 0))
    return bool(
        post_obs.get("eval_discrepancy_detected")
        or post_obs.get("backend_discrepancy_detected")
        or post_obs.get("shift_detected")
        or (post_obs.get("reached_target") and not prev_obs.get("reached_target"))
        or (post_l < prev_l * 0.5 and post_l < prev_l - 0.5)
        or (prev_osc >= 6 and post_osc <= max(2, prev_osc // 3))
        or (prev_steps <= 4 and post_steps >= prev_steps * 5)
    )

UNIFORM_BUDGET_V2 = 4


@dataclass(frozen=True)
class _ObjectiveV2:
    family: str
    dim: int
    base_weights: np.ndarray
    target: np.ndarray
    x0: np.ndarray
    base_lr: float
    base_steps: int
    target_loss: float
    loss_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float]
    grad_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _make_objective_v2(family: str, seed: int) -> _ObjectiveV2:
    rng = np.random.default_rng(seed)
    dim = int(rng.choice((4, 5, 6, 7, 8)))
    target = rng.normal(0.0, 0.2, size=dim)
    x0 = target + rng.normal(1.25, 0.2, size=dim) * rng.choice((-1.0, 1.0), size=dim)
    cond_hi = float(rng.uniform(2.0, 4.0))
    base_w = np.geomspace(1.0, cond_hi, dim)
    base_lr = 0.22
    base_steps = int(rng.choice((44, 48, 52)))
    target_loss = round(float(rng.uniform(0.24, 0.34)), 3)

    def _d(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return x - t

    if family in ("v2_dev_quad_aniso", "v2_ho_sphere_skew"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2))
        gf = lambda x, w, t: w * (x - t)
    elif family in ("v2_dev_charbonnier", "v2_ho_pseudo_huber_asym"):
        eps = 0.65
        lf = lambda x, w, t: float(np.sum(w * (np.sqrt((x - t) ** 2 + eps * eps) - eps)))
        gf = lambda x, w, t: w * (x - t) / np.sqrt((x - t) ** 2 + eps * eps)
        base_lr = 0.34
    elif family in ("v2_dev_lse_smooth", "v2_ho_cosh_valley"):
        lf = lambda x, w, t: float(np.sum(w * (np.logaddexp(x - t, -(x - t)) - math.log(2.0))))
        gf = lambda x, w, t: w * np.tanh(x - t)
        base_lr = 0.34
    elif family in ("v2_dev_cubic_mix", "v2_ho_sum_powers"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.08 * np.sum(np.abs(x - t) ** 3))
        gf = lambda x, w, t: w * (x - t) + 0.24 * (x - t) * np.abs(x - t)
        base_lr = 0.18
    elif family in ("v2_dev_cos_bowl", "v2_ho_harmonic_ripple"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.12 * np.sum(1.0 - np.cos(1.2 * (x - t))))
        gf = lambda x, w, t: w * (x - t) + 0.144 * np.sin(1.2 * (x - t))
    elif family in ("v2_dev_exp_tilt", "v2_ho_log_barrier_soft"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.06 * np.sum(np.exp(np.clip(0.4 * (x - t), -4.0, 2.0)) - 1.0 - 0.4 * (x - t)))
        gf = lambda x, w, t: w * (x - t) + 0.024 * (np.exp(np.clip(0.4 * (x - t), -4.0, 2.0)) - 1.0)
    elif family in ("v2_ho_booth_coupled", "v2_ho_trid_chain"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.14 * np.sum(((x[:-1] - t[:-1]) - (x[1:] - t[1:])) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            diff = d[:-1] - d[1:]
            g[:-1] += 0.28 * diff
            g[1:] -= 0.28 * diff
            return g
    elif family in ("v2_ho_matyas_tilt", "v2_ho_toeplitz_corr"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.10 * np.sum(((x[:-1] - t[:-1]) + (x[1:] - t[1:])) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            s = d[:-1] + d[1:]
            g[:-1] += 0.20 * s
            g[1:] += 0.20 * s
            return g
    elif family in ("v2_ho_zakharov_poly", "v2_ho_rank1_ridge"):
        v = np.linspace(0.2, 0.5, dim)
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.15 * (float(np.dot(v, x - t)) ** 2))
        gf = lambda x, w, t: w * (x - t) + 0.30 * float(np.dot(v, x - t)) * v
    elif family in ("v2_ho_dixon_price_mild", "v2_ho_band_hessian"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.08 * np.sum((2.0 * (x[1:] - t[1:]) - (x[:-1] - t[:-1])) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            r = 2.0 * d[1:] - d[:-1]
            g[1:] += 0.32 * r
            g[:-1] -= 0.16 * r
            return g
        base_lr = 0.20
    elif family in ("v2_ho_styblinski_convex", "v2_ho_poly6_flat"):
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.05 * np.sum((x - t) ** 4))
        gf = lambda x, w, t: w * (x - t) + 0.20 * ((x - t) ** 3)
        base_lr = 0.18
    elif family in ("v2_ho_powell_block", "v2_ho_block_diag_stiff"):
        n_even = (dim // 2) * 2
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.12 * np.sum(((x[0:n_even:2] - t[0:n_even:2]) + 0.5 * (x[1:n_even:2] - t[1:n_even:2])) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            s = d[0:n_even:2] + 0.5 * d[1:n_even:2]
            g[0:n_even:2] += 0.24 * s
            g[1:n_even:2] += 0.12 * s
            return g
    elif family in ("v2_ho_rotated_huber", "v2_ho_berhu_smooth"):
        delta = 0.7
        lf = lambda x, w, t: float(0.45 * np.sum(w * (x - t) ** 2) + 0.12 * np.sum(np.sqrt((x - t) ** 2 + delta * delta) - delta))
        gf = lambda x, w, t: 0.9 * w * (x - t) + 0.12 * (x - t) / np.sqrt((x - t) ** 2 + delta * delta)
    elif family in ("v2_ho_cauchy_robust", "v2_ho_welsch_damp"):
        lf = lambda x, w, t: float(0.45 * np.sum(w * (x - t) ** 2) + 0.25 * np.sum(np.log1p(0.5 * (x - t) ** 2)))
        gf = lambda x, w, t: 0.9 * w * (x - t) + 0.25 * (x - t) / (1.0 + 0.5 * (x - t) ** 2)
    elif family in ("v2_ho_tukey_mild", "v2_ho_biweight_reg"):
        lf = lambda x, w, t: float(0.45 * np.sum(w * (x - t) ** 2) + 0.10 * np.sum(1.0 - np.exp(-0.5 * (x - t) ** 2)))
        gf = lambda x, w, t: 0.9 * w * (x - t) + 0.10 * (x - t) * np.exp(-0.5 * (x - t) ** 2)
    elif family in ("v2_ho_l1l2_elastic", "v2_ho_gaussian_well"):
        eps = 0.25
        lf = lambda x, w, t: float(0.48 * np.sum(w * (x - t) ** 2) + 0.12 * np.sum(np.sqrt((x - t) ** 2 + eps * eps) - eps))
        gf = lambda x, w, t: 0.96 * w * (x - t) + 0.12 * (x - t) / np.sqrt((x - t) ** 2 + eps * eps)
    elif family in ("v2_ho_arctan_sat", "v2_ho_mish_quad"):
        lf = lambda x, w, t: float(0.48 * np.sum(w * (x - t) ** 2) + 0.15 * np.sum((x - t) * np.arctan(x - t) - 0.5 * np.log1p((x - t) ** 2)))
        gf = lambda x, w, t: 0.96 * w * (x - t) + 0.15 * np.arctan(x - t)
    else:
        raise ValueError(f"Unknown VCFE v2 generator family: {family!r}")

    return _ObjectiveV2(
        family=family,
        dim=dim,
        base_weights=base_w,
        target=target,
        x0=x0,
        base_lr=base_lr,
        base_steps=base_steps,
        target_loss=target_loss,
        loss_fn=lf,
        grad_fn=gf,
    )


@dataclass(frozen=True)
class HiddenCaseSpecV2:
    """Privileged hidden v2 benchmark case spec (never exposed to VCFE or baselines)."""

    case_token: str
    family: str
    split: str
    seed: int
    ground_truth_causes: tuple[str, ...]
    category: str  # healthy | single | multi | non_identifiable
    allowed_interventions: tuple[str, ...]
    intervention_budget: int
    twin_causes: tuple[str, ...] = ()
    lr_fault_direction: str = "low"
    # Optional aliased readout for true observationally-indistinguishable NI pairs.
    # Represents an adversarial evaluator/confounder producing identical observable telemetry.
    alias_baseline_override: dict[str, Any] | None = None


def execute_case_rollout_v2(
    spec: HiddenCaseSpecV2,
    remediated: frozenset[str],
    *,
    prior_remediated: frozenset[str] = frozenset(),
    lr_sweep_active: bool = False,
    use_independent_backend: bool = False,
    use_independent_evaluator: bool = False,
    check_shift_probe: bool = False,
) -> dict[str, Any]:
    """Execute real AlgIR v2 optimizer rollout with planted v2 faults minus remediations.

    Discrepancy flags compare strictly against pre-action active faults (prior_remediated),
    never spec.ground_truth_causes directly (closes G17 #4).
    """
    obj = _make_objective_v2(spec.family, spec.seed)
    sev_rng = np.random.default_rng(spec.seed + 7777)
    active = set(spec.ground_truth_causes) - set(remediated) - {"NO_FAULT"}
    prev_active = set(spec.ground_truth_causes) - set(prior_remediated) - {"NO_FAULT"}

    steps = obj.base_steps
    lr = obj.base_lr
    weights = obj.base_weights.copy()
    train_target = obj.target.copy()
    eval_target = obj.target.copy()
    x0 = obj.x0.copy()
    dim = obj.dim

    # Varied fault severities per case seed (note: trunc_steps fixed at 2 to reliably break convergence).
    trunc_steps = 2
    eval_bias = float(sev_rng.uniform(18.0, 36.0))
    spike_mag = float(sev_rng.uniform(22.0, 36.0))
    m_poison = float(sev_rng.uniform(45.0, 65.0))
    shift_mag = float(sev_rng.uniform(3.2, 4.8))
    bad_lr_high_mult = float(sev_rng.uniform(250.0, 400.0))

    if "RESOURCE_BUDGET_LIMIT" in active:
        steps = trunc_steps
    if "REPRESENTATION_SCALING_DEFECT" in active:
        scale = np.ones(dim, dtype=np.float64)
        scale[:2] = 6.0
        scale[-2:] = 0.5
        weights = weights * scale
        sign_tail = np.where((obj.x0 - eval_target) >= 0.0, 1.0, -1.0)
        disp = obj.x0 - eval_target
        disp[-2:] = sign_tail[-2:] * float(sev_rng.uniform(22.0, 30.0))
        x0 = eval_target + disp
    if "HYPERPARAM_SEARCH_POLICY" in active:
        lr = obj.base_lr * (0.008 if spec.lr_fault_direction == "low" else bad_lr_high_mult)
    if "ALGORITHMIC_EXPRESSIVITY_LIMIT" in active:
        prog: AlgIRProgram = make_sgd_program()
        weights = np.full(dim, 0.08, dtype=np.float64)
        weights[-2:] = 6.0
        disp_sgd = np.array([7.5 if i % 2 == 0 else -7.5 for i in range(dim)], dtype=np.float64)
        disp_sgd[-2:] = np.array([0.25, -0.25], dtype=np.float64)
        x0 = eval_target + disp_sgd
        lr = 0.015
    else:
        prog = make_adam_like_program(beta1=0.85, beta2=0.95)
        # G17 #2 fix: restore LR ONLY if ALGORITHMIC_EXPRESSIVITY_LIMIT was actually planted!
        if "ALGORITHMIC_EXPRESSIVITY_LIMIT" in spec.ground_truth_causes and "ALGORITHMIC_EXPRESSIVITY_LIMIT" in remediated:
            lr = max(lr, 0.24)

    # G17 #5 fix: real distribution shift — optimizer steps minimize shifted train_target,
    # while reported evaluation loss measures unshifted eval_target (zero hardcoded reached leak!).
    shift_vec = np.full(dim, shift_mag, dtype=np.float64)
    prev_train_target = (eval_target + shift_vec) if "DISTRIBUTION_SHIFT" in prev_active else eval_target
    if "DISTRIBUTION_SHIFT" in active:
        train_target = eval_target + shift_vec
    else:
        train_target = eval_target

    state = OptimizerState.zeros_like(x0)
    if "STATE_MEMORY_INTERFERENCE" in active:
        state = OptimizerState(
            x=x0.copy(),
            m=np.full(dim, m_poison, dtype=np.float64),
            v=np.full(dim, 1.0, dtype=np.float64),
            prev_g=np.full(dim, m_poison, dtype=np.float64),
            prev_x=x0.copy() + 5.0,
            t=10,
        )

    def _run_once(
        run_lr: float,
        use_ind: bool,
        *,
        force_active_backend_bug: bool = False,
    ) -> tuple[float, float, list[float], np.ndarray]:
        st = state.copy()
        init_l = obj.loss_fn(st.x, weights, eval_target)
        if "EVALUATOR_VERIFIER_FAULT" in active and not use_independent_evaluator:
            init_l = init_l + eval_bias
        losses = [init_l]
        for step_i in range(steps):
            raw_g = obj.grad_fn(st.x, weights, train_target)
            if "DATA_CORRUPTION_OR_NOISE" in active:
                # Biased heavy-tailed gradient corruption (prevents zero-mean cancellation across small LR!).
                spike = np.full(dim, spike_mag if (step_i % 3 != 0) else -0.35 * spike_mag, dtype=np.float64)
                raw_g = raw_g + spike
            if (not use_ind) and (
                "BACKEND_DEFECT" in active
                or (force_active_backend_bug and "BACKEND_DEFECT" in prev_active)
            ):
                raw_g = -0.6 * raw_g
            if use_ind:
                nxt_d = independent_scalar_step(
                    prog.to_dict(include_metadata=False),
                    x=st.x.tolist(), m=st.m.tolist(), v=st.v.tolist(),
                    prev_g=st.prev_g.tolist(), prev_x=st.prev_x.tolist(),
                    grad=raw_g.tolist(), t=st.t, lr=run_lr,
                )
                st = OptimizerState(
                    x=np.asarray(nxt_d["x"], dtype=np.float64),
                    m=np.asarray(nxt_d["m"], dtype=np.float64),
                    v=np.asarray(nxt_d["v"], dtype=np.float64),
                    prev_g=raw_g.copy(),
                    prev_x=st.x.copy(),
                    t=int(nxt_d["t"]),
                )
            else:
                try:
                    st = step_program_reference(prog, st, raw_g, run_lr)
                except Exception:
                    return init_l, 1e6, [init_l, 1e6], st.x
            true_l = obj.loss_fn(st.x, weights, eval_target)
            reported_l = (true_l + eval_bias) if ("EVALUATOR_VERIFIER_FAULT" in active and not use_independent_evaluator) else true_l
            if not math.isfinite(reported_l) or reported_l > 1e6:
                losses.append(1e6)
                break
            losses.append(float(reported_l))
        return float(losses[0]), float(losses[-1]), losses, st.x

    if lr_sweep_active:
        # Observable LR-bracket calibrator: probes safe factors around calibrated base_lr
        # when lr is outside [0.02, 10.0] * base_lr; narrow local tweak otherwise (prevents H2 false positives).
        cand_lrs = (lr * 0.9, lr, lr * 1.05)
        if lr < 0.02 * obj.base_lr or lr > 10.0 * obj.base_lr:
            cand_lrs = (obj.base_lr * 0.5, obj.base_lr, obj.base_lr * 1.5)
        best_res = None
        for r_lr in cand_lrs:
            cand = _run_once(r_lr, use_independent_backend)
            if best_res is None or cand[1] < best_res[1]:
                best_res = cand
        assert best_res is not None
        init_l, final_l, losses, final_x = best_res
    else:
        init_l, final_l, losses, final_x = _run_once(lr, use_independent_backend)

    best_l = min(losses)
    rel_red = (init_l - final_l) / max(1e-9, abs(init_l))
    oscillations = 0
    for i in range(1, len(losses) - 1):
        if (losses[i] - losses[i - 1]) * (losses[i + 1] - losses[i]) < 0:
            oscillations += 1
    reached = final_l <= obj.target_loss

    # G17 #4 + G23 H3 fixes: clip identically to final_l & compare observable train-vs-eval loss on shift!
    eval_bias_detected = False
    if use_independent_evaluator:
        unverified_raw = obj.loss_fn(final_x, weights, eval_target) + (eval_bias if "EVALUATOR_VERIFIER_FAULT" in prev_active else 0.0)
        unverified_l = _clip_loss(unverified_raw)
        eval_bias_detected = abs(unverified_l - final_l) > 1.0
    shift_detected = False
    if check_shift_probe:
        train_loss_at_x = _clip_loss(obj.loss_fn(final_x, weights, prev_train_target))
        eval_loss_at_x = _clip_loss(obj.loss_fn(final_x, weights, eval_target))
        shift_detected = abs(train_loss_at_x - eval_loss_at_x) > 1.0
    backend_mismatch_detected = False
    if use_independent_backend:
        _, active_l, _, _ = _run_once(lr, False, force_active_backend_bug=True)
        backend_mismatch_detected = abs(active_l - final_l) > 0.5

    obs: dict[str, Any] = {
        "initial_loss": round(init_l, 6),
        "final_loss": round(final_l, 6),
        "best_loss": round(best_l, 6),
        "relative_reduction": round(rel_red, 6),
        "reached_target": bool(reached),
        "oscillation_count": int(oscillations),
        "steps_executed": len(losses) - 1,
        "diverged": bool(final_l >= 1e5),
        "target_loss": obj.target_loss,
        "eval_discrepancy_detected": bool(eval_bias_detected),
        "backend_discrepancy_detected": bool(backend_mismatch_detected),
        "shift_detected": bool(shift_detected),
    }
    if spec.alias_baseline_override is not None:
        ev_revealed = use_independent_evaluator and ("EVALUATOR_VERIFIER_FAULT" in prev_active)
        be_revealed = use_independent_backend and ("BACKEND_DEFECT" in prev_active)
        if (not ev_revealed) and (not be_revealed) and any(
            f in active for f in ("EVALUATOR_VERIFIER_FAULT", "BACKEND_DEFECT", "REPRESENTATION_SCALING_DEFECT", "ALGORITHMIC_EXPRESSIVITY_LIMIT")
        ):
            for k, v in spec.alias_baseline_override.items():
                obs[k] = v
    return obs


class BlindCaseHandleV2:
    """Opaque blinded handle exposing zero hidden labels, seeds, family names, or oracle state."""

    def __init__(self, spec: HiddenCaseSpecV2, *, cumulative_mode: bool = True) -> None:
        self._case_token = spec.case_token
        self._allowed = spec.allowed_interventions
        self._budget = spec.intervention_budget
        self._spec = spec
        self._cumulative_mode = cumulative_mode
        self._applied_remediations: set[str] = set()
        self._used_probes: list[str] = []
        self._inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
        self._baseline_obs = execute_case_rollout_v2(spec, frozenset())
        self._current_obs = dict(self._baseline_obs)

    @property
    def case_token(self) -> str:
        return self._case_token

    @property
    def allowed_interventions(self) -> tuple[str, ...]:
        return self._allowed

    @property
    def intervention_budget(self) -> int:
        return self._budget

    @property
    def baseline_obs(self) -> dict[str, Any]:
        return dict(self._baseline_obs)

    @property
    def probes_used(self) -> tuple[str, ...]:
        return tuple(self._used_probes)

    def remaining_budget(self) -> int:
        return max(0, self._budget - len(self._used_probes))

    def execute_intervention(self, action: str) -> dict[str, Any]:
        if action not in self._allowed:
            raise PermissionError(f"Intervention {action!r} not permitted for case {self._case_token}")
        if self.remaining_budget() <= 0:
            raise RuntimeError(f"Intervention budget exhausted ({self._budget}) for case {self._case_token}")
        self._used_probes.append(action)
        cause_key = self._inv_to_cause[action]
        prior_rem = frozenset(self._applied_remediations) if self._cumulative_mode else frozenset()
        test_remedies = set(prior_rem)
        test_remedies.add(cause_key)
        obs = execute_case_rollout_v2(
            self._spec,
            frozenset(test_remedies),
            prior_remediated=prior_rem,
            lr_sweep_active=(action == "do_tune_lr_sweep"),
            use_independent_backend=(action == "do_switch_reference_backend"),
            use_independent_evaluator=(action == "do_independent_evaluator_check"),
            check_shift_probe=(action == "do_check_shift_reference"),
        )
        # G17 #3 + G23 C2 fix: unified incremental signal helper shared across handle, oracle, and engines!
        inc_pos = compute_incremental_positive(self._current_obs, obs)
        if self._cumulative_mode and inc_pos:
            self._applied_remediations.add(cause_key)
            self._current_obs = dict(obs)
        obs["action"] = action
        obs["cost"] = INTERVENTION_COSTS[action]
        obs["remaining_budget"] = self.remaining_budget()
        obs["incremental_positive"] = inc_pos
        return obs


def _opaque_token(salt: str, family: str, idx: int) -> str:
    return hashlib.sha256(f"{salt}|{family}|{idx}".encode("utf-8")).hexdigest()[:16]


def _shuffled_allowed(salt: str, token: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    items = list(allowed)
    rng = random.Random(int(hashlib.sha256(f"{salt}|menu|{token}".encode("utf-8")).hexdigest()[:12], 16))
    rng.shuffle(items)
    return tuple(items)


def _shared_alias_baseline(spec_a: HiddenCaseSpecV2) -> dict[str, Any]:
    """Compute a deterministic observable baseline readout shared by both NI twins."""
    obs_a = execute_case_rollout_v2(spec_a, frozenset())
    return {
        "initial_loss": obs_a["initial_loss"],
        "final_loss": obs_a["final_loss"],
        "best_loss": obs_a["best_loss"],
        "relative_reduction": obs_a["relative_reduction"],
        "reached_target": False,
        "oscillation_count": obs_a["oscillation_count"],
        "steps_executed": obs_a["steps_executed"],
        "diverged": obs_a["diverged"],
    }


def build_vcfe_suite_v2(
    *,
    split: str,
    master_seed: int = 20261220,
    salt: str = "vcfe-v2-blind-salt-20261219",
) -> list[HiddenCaseSpecV2]:
    """Generate deterministic v2 dev (6x16=96) or holdout (28x16=448) suite with anti-shortcut hygiene."""
    if split == "dev":
        families = DEV_FAMILIES_V2
        base_seed = master_seed + 1000
    elif split == "holdout":
        families = HOLDOUT_FAMILIES_V2
        base_seed = master_seed + 100_000
    else:
        raise ValueError(f"split must be 'dev' or 'holdout', got {split!r}")

    specs: list[HiddenCaseSpecV2] = []
    # Exact NI blocked sets are reused as decoy masks on non-NI cases where irrelevant (closes G23 C1!).
    _ni_drop_a = ("do_switch_reference_backend", "do_independent_evaluator_check")
    _ni_drop_b = ("do_recondition_features", "do_upgrade_optimizer_family", "do_tune_lr_sweep")

    for f_idx, fam in enumerate(families):
        pair_1 = MULTI_CAUSE_ROTATION_V2[f_idx % len(MULTI_CAUSE_ROTATION_V2)]
        pair_2 = MULTI_CAUSE_ROTATION_V2[(f_idx + 2) % len(MULTI_CAUSE_ROTATION_V2)]
        fam_rng = random.Random(base_seed + f_idx * 31 + 17)

        raw_templates: list[tuple[str, tuple[str, ...], tuple[str, ...], str, bool]] = [
            ("healthy", ("NO_FAULT",), (), "low", False),
            ("single", ("RESOURCE_BUDGET_LIMIT",), (), "low", False),
            ("single", ("STATE_MEMORY_INTERFERENCE",), (), "low", False),
            ("single", ("REPRESENTATION_SCALING_DEFECT",), (), "low", False),
            ("single", ("HYPERPARAM_SEARCH_POLICY",), (), "low", False),
            ("single", ("HYPERPARAM_SEARCH_POLICY",), (), "high", False),
            ("single", ("ALGORITHMIC_EXPRESSIVITY_LIMIT",), (), "low", False),
            ("single", ("BACKEND_DEFECT",), (), "low", False),
            ("single", ("EVALUATOR_VERIFIER_FAULT",), (), "low", False),
            ("single", ("DATA_CORRUPTION_OR_NOISE",), (), "low", False),
            ("single", ("DISTRIBUTION_SHIFT",), (), "low", False),
            ("single", ("RESOURCE_BUDGET_LIMIT",), (), "low", False),
            ("multi", pair_1, (), "low", False),
            ("multi", pair_2, (), "low", False),
            ("non_identifiable", ("BACKEND_DEFECT",), ("EVALUATOR_VERIFIER_FAULT",), "low", True),
            ("non_identifiable", ("REPRESENTATION_SCALING_DEFECT",), ("ALGORITHMIC_EXPRESSIVITY_LIMIT",), "low", True),
        ]
        # Balanced {ni_a, ni_b} decoy masking (closes G23 C1 Round 2!):
        # EVERY case (healthy, single, multi, NI) drops EITHER ni_a (len 2) OR ni_b (len 3),
        # yielding exact 50/50 marginal balance -> MI(blocked_set; is_ni) = 0 and MI(blocked_set; category) ~ 0!
        assigned_drops: list[tuple[str, ...]] = [()] * len(raw_templates)
        flex_single_idxs: list[int] = []
        non_ni_a = 0
        non_ni_b = 0
        for c_idx, (cat, causes, _twin, _lr_dir, _use_alias) in enumerate(raw_templates):
            if cat == "non_identifiable":
                assigned_drops[c_idx] = _ni_drop_a if "BACKEND_DEFECT" in causes else _ni_drop_b
            elif cat == "healthy":
                pick = _ni_drop_a if (f_idx % 2 == 0) else _ni_drop_b
                assigned_drops[c_idx] = pick
                if pick == _ni_drop_a:
                    non_ni_a += 1
                else:
                    non_ni_b += 1
            else:
                req = {CAUSE_TO_INTERVENTION[c] for c in causes if c in CAUSE_TO_INTERVENTION}
                can_a = not bool(req & set(_ni_drop_a))
                can_b = not bool(req & set(_ni_drop_b))
                if can_a and not can_b:
                    assigned_drops[c_idx] = _ni_drop_a
                    non_ni_a += 1
                elif can_b and not can_a:
                    assigned_drops[c_idx] = _ni_drop_b
                    non_ni_b += 1
                elif cat == "multi":
                    # Flexible multi pairs take ni_a to balance forced ni_b multi pairs across the 6-family cycle.
                    assigned_drops[c_idx] = _ni_drop_a
                    non_ni_a += 1
                else:
                    flex_single_idxs.append(c_idx)
        fam_rng.shuffle(flex_single_idxs)
        target_each = len([t for t in raw_templates if t[0] != "non_identifiable"]) // 2
        need_a = max(0, target_each - non_ni_a)
        for pos_i, c_idx in enumerate(flex_single_idxs):
            assigned_drops[c_idx] = _ni_drop_a if pos_i < need_a else _ni_drop_b

        for c_idx, (cat, causes, twin, lr_dir, use_alias) in enumerate(raw_templates):
            c_seed = base_seed + f_idx * 100 + c_idx
            tok = _opaque_token(salt, fam, c_seed)
            drop = assigned_drops[c_idx]
            allowed = tuple(a for a in ALL_INTERVENTIONS if a not in drop)

            shuffled = _shuffled_allowed(salt, tok, allowed)
            alias = None
            # Apply stale/aliased sensor readout to NI twins AND selected single BE/EV/RS confounders (closes G23 H1!)
            if use_alias or (cat == "single" and causes[0] in ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT") and (c_idx + f_idx) % 2 == 0):
                probe_spec = HiddenCaseSpecV2(tok, fam, split, c_seed, causes, cat, shuffled, UNIFORM_BUDGET_V2, twin, lr_dir, None)
                alias = _shared_alias_baseline(probe_spec)
            specs.append(
                HiddenCaseSpecV2(
                    case_token=tok,
                    family=fam,
                    split=split,
                    seed=c_seed,
                    ground_truth_causes=causes,
                    category=cat,
                    allowed_interventions=shuffled,
                    intervention_budget=UNIFORM_BUDGET_V2,
                    twin_causes=twin,
                    lr_fault_direction=lr_dir,
                    alias_baseline_override=alias,
                )
            )
    rng = random.Random(base_seed + 999)
    rng.shuffle(specs)
    return specs


def suite_manifest_sha256_v2(specs: list[HiddenCaseSpecV2]) -> str:
    return sha256_canonical(
        [
            {
                "case_token": s.case_token,
                "family": s.family,
                "split": s.split,
                "category": s.category,
                "causes": list(sorted(s.ground_truth_causes)),
                "allowed": list(s.allowed_interventions),
                "budget": s.intervention_budget,
                "twin": list(sorted(s.twin_causes)),
            }
            for s in sorted(specs, key=lambda x: x.case_token)
        ]
    )
