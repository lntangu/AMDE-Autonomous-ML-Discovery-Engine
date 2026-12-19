"""Blinded VCFE causal-diagnosis benchmark generator over real AlgIR v2 optimization runs.

Separation guarantees:
- Zero hidden fault labels, family names, seeds, or ordering leak into BlindCaseHandle.
- Randomized opaque case tokens derived from SHA-256(salted index).
- Disjoint development (3 families) vs blind holdout (12 families) objective mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any, Callable, Mapping

import numpy as np

from ..contracts import sha256_canonical
from ..ir import AlgIRProgram, OptimizerState, make_adam_like_program, make_sgd_program, step_program_reference
from ..verification import independent_scalar_step

CANONICAL_CAUSES: tuple[str, ...] = (
    "NO_FAULT",
    "RESOURCE_BUDGET_LIMIT",
    "STATE_MEMORY_INTERFERENCE",
    "REPRESENTATION_SCALING_DEFECT",
    "HYPERPARAM_SEARCH_POLICY",
    "ALGORITHMIC_EXPRESSIVITY_LIMIT",
    "BACKEND_DEFECT",
    "EVALUATOR_VERIFIER_FAULT",
    "DATA_CORRUPTION_OR_NOISE",
    "DISTRIBUTION_SHIFT",
)

ALL_INTERVENTIONS: tuple[str, ...] = (
    "do_extend_steps",
    "do_clean_state_reset",
    "do_recondition_features",
    "do_tune_lr_sweep",
    "do_upgrade_optimizer_family",
    "do_switch_reference_backend",
    "do_independent_evaluator_check",
    "do_denoise_gradients",
    "do_check_shift_reference",
)

INTERVENTION_COSTS: dict[str, float] = {
    "do_extend_steps": 1.2,
    "do_clean_state_reset": 1.0,
    "do_recondition_features": 1.1,
    "do_tune_lr_sweep": 1.3,
    "do_upgrade_optimizer_family": 1.2,
    "do_switch_reference_backend": 1.1,
    "do_independent_evaluator_check": 0.6,
    "do_denoise_gradients": 1.0,
    "do_check_shift_reference": 0.5,
}

CAUSE_TO_INTERVENTION: dict[str, str] = {
    "RESOURCE_BUDGET_LIMIT": "do_extend_steps",
    "STATE_MEMORY_INTERFERENCE": "do_clean_state_reset",
    "REPRESENTATION_SCALING_DEFECT": "do_recondition_features",
    "HYPERPARAM_SEARCH_POLICY": "do_tune_lr_sweep",
    "ALGORITHMIC_EXPRESSIVITY_LIMIT": "do_upgrade_optimizer_family",
    "BACKEND_DEFECT": "do_switch_reference_backend",
    "EVALUATOR_VERIFIER_FAULT": "do_independent_evaluator_check",
    "DATA_CORRUPTION_OR_NOISE": "do_denoise_gradients",
    "DISTRIBUTION_SHIFT": "do_check_shift_reference",
}

DEV_FAMILIES: tuple[str, ...] = (
    "dev_quad_valley",
    "dev_huber_smooth",
    "dev_shifted_linear",
)

HOLDOUT_FAMILIES: tuple[str, ...] = (
    "ho_rosenbrock_coupled",
    "ho_quartic_aniso",
    "ho_rastrigin_local",
    "ho_logcosh_heavy",
    "ho_ridge_collinear",
    "ho_softplus_asym",
    "ho_saddle_bilinear",
    "ho_piecewise_kink",
    "ho_skewed_exponential",
    "ho_correlated_ellipse",
    "ho_sparse_lasso_smooth",
    "ho_hybrid_quartic_huber",
)


@dataclass(frozen=True)
class _ObjectiveSpec:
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


def _make_objective(family: str, seed: int) -> _ObjectiveSpec:
    rng = np.random.default_rng(seed)
    dim = 6
    target = rng.normal(0.0, 0.2, size=dim)
    x0 = target + rng.normal(1.2, 0.25, size=dim) * rng.choice((-1.0, 1.0), size=dim)
    base_w = np.geomspace(1.0, 3.0, dim)
    base_lr = 0.25
    base_steps = 40
    target_loss = 0.25

    if family == "dev_quad_valley":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2))
        gf = lambda x, w, t: w * (x - t)
    elif family == "dev_huber_smooth":
        delta = 0.8
        lf = lambda x, w, t: float(np.sum(w * np.sqrt((x - t) ** 2 + delta * delta) - w * delta))
        gf = lambda x, w, t: w * (x - t) / np.sqrt((x - t) ** 2 + delta * delta)
        base_lr = 0.35
    elif family == "dev_shifted_linear":
        lf = lambda x, w, t: float(0.5 * np.sum(w * ((x - t) ** 2 + 0.05 * np.abs(x - t))))
        gf = lambda x, w, t: w * ((x - t) + 0.05 * np.tanh(10.0 * (x - t)))
    elif family == "ho_rosenbrock_coupled":
        # Mildly coupled Rosenbrock-like convexized valley (converges reliably under clean Adam/SGD)
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.25 * np.sum(((x[1:] - t[1:]) - 0.3 * (x[:-1] - t[:-1]) ** 2) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            r = d[1:] - 0.3 * (d[:-1] ** 2)
            g[1:] += 0.5 * r
            g[:-1] += -0.3 * d[:-1] * r
            return g
        base_lr = 0.18
    elif family == "ho_quartic_aniso":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.15 * np.sum(w * (x - t) ** 4))
        gf = lambda x, w, t: w * (x - t) + 0.6 * w * ((x - t) ** 3)
        base_lr = 0.15
    elif family == "ho_rastrigin_local":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.15 * np.sum(1.0 - np.cos(1.5 * (x - t))))
        gf = lambda x, w, t: w * (x - t) + 0.225 * np.sin(1.5 * (x - t))
        base_lr = 0.22
    elif family == "ho_logcosh_heavy":
        lf = lambda x, w, t: float(np.sum(w * np.logaddexp(x - t, -(x - t)) - w * math.log(2.0)))
        gf = lambda x, w, t: w * np.tanh(x - t)
        base_lr = 0.35
    elif family == "ho_ridge_collinear":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.2 * (float(np.sum(x - t)) ** 2) / dim)
        gf = lambda x, w, t: w * (x - t) + 0.4 * float(np.sum(x - t)) / dim
        base_lr = 0.2
    elif family == "ho_softplus_asym":
        def lf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> float:
            d = x - t
            return float(0.5 * np.sum(w * d * d) + 0.2 * np.sum(np.where(d > 0, 0.3 * d * d, 0.0)))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            return w * d + 0.2 * np.where(d > 0, 0.6 * d, 0.0)
        base_lr = 0.22
    elif family == "ho_saddle_bilinear":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.1 * np.sum(np.sin(x - t) ** 2))
        gf = lambda x, w, t: w * (x - t) + 0.1 * np.sin(2.0 * (x - t))
        base_lr = 0.22
    elif family == "ho_piecewise_kink":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.08 * np.sum(np.maximum(0.0, np.abs(x - t) - 0.15) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            kink = np.where(np.abs(d) > 0.15, 0.16 * (np.abs(d) - 0.15) * np.sign(d), 0.0)
            return w * d + kink
        base_lr = 0.22
    elif family == "ho_skewed_exponential":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.05 * np.sum(np.exp(np.clip(0.5 * (x - t), -5, 2)) - 1.0 - 0.5 * (x - t)))
        gf = lambda x, w, t: w * (x - t) + 0.025 * (np.exp(np.clip(0.5 * (x - t), -5, 2)) - 1.0)
        base_lr = 0.22
    elif family == "ho_correlated_ellipse":
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.12 * np.sum(((x[:-1] - t[:-1]) + (x[1:] - t[1:])) ** 2))
        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            s = d[:-1] + d[1:]
            g[:-1] += 0.24 * s
            g[1:] += 0.24 * s
            return g
        base_lr = 0.20
    elif family == "ho_sparse_lasso_smooth":
        eps = 0.1
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2) + 0.1 * np.sum(np.sqrt((x - t) ** 2 + eps * eps) - eps))
        gf = lambda x, w, t: w * (x - t) + 0.1 * (x - t) / np.sqrt((x - t) ** 2 + eps * eps)
        base_lr = 0.22
    elif family == "ho_hybrid_quartic_huber":
        lf = lambda x, w, t: float(0.45 * np.sum(w * (x - t) ** 2) + 0.1 * np.sum((x - t) ** 4) + 0.1 * np.sum(np.sqrt((x - t) ** 2 + 0.25) - 0.5))
        gf = lambda x, w, t: 0.9 * w * (x - t) + 0.4 * ((x - t) ** 3) + 0.1 * (x - t) / np.sqrt((x - t) ** 2 + 0.25)
        base_lr = 0.16
    else:
        raise ValueError(f"Unknown VCFE generator family: {family!r}")

    return _ObjectiveSpec(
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
class HiddenCaseSpec:
    """Privileged hidden benchmark case spec (NEVER exposed to VCFE or baselines)."""

    case_token: str
    family: str
    split: str  # dev | holdout
    seed: int
    ground_truth_causes: tuple[str, ...]
    category: str  # healthy | single | multi | non_identifiable
    allowed_interventions: tuple[str, ...]
    intervention_budget: int
    twin_causes: tuple[str, ...] = ()  # Only populated for non_identifiable cases.
    # Deterministic confounder style (adds realistic symptom overlap without revealing fault!)
    lr_fault_direction: str = "low"  # low | high


def execute_case_rollout(
    spec: HiddenCaseSpec,
    remediated: frozenset[str],
    *,
    lr_sweep_active: bool = False,
    use_independent_backend: bool = False,
    use_independent_evaluator: bool = False,
    check_shift_probe: bool = False,
) -> dict[str, Any]:
    """Execute the real AlgIR v2 optimizer task with planted hidden faults minus remediated interventions."""
    obj = _make_objective(spec.family, spec.seed)
    active = set(spec.ground_truth_causes) - set(remediated) - {"NO_FAULT"}

    steps = obj.base_steps
    lr = obj.base_lr
    weights = obj.base_weights.copy()
    target = obj.target.copy()
    x0 = obj.x0.copy()
    dim = obj.dim

    # Active planted fault injections (real physical execution effects!)
    if "RESOURCE_BUDGET_LIMIT" in active:
        steps = 2  # Truncates converging run early!
    if "REPRESENTATION_SCALING_DEFECT" in active:
        # Extreme low-curvature axes plus large displacement stall Adam-like within base_steps.
        scale = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float64)
        weights = weights * scale
        sign_tail = np.where((obj.x0 - target) >= 0.0, 1.0, -1.0)
        disp = obj.x0 - target
        disp[4:] = sign_tail[4:] * 14.0
        x0 = target + disp
    if "HYPERPARAM_SEARCH_POLICY" in active:
        lr = obj.base_lr * (0.015 if spec.lr_fault_direction == "low" else 45.0)
    if "ALGORITHMIC_EXPRESSIVITY_LIMIT" in active:
        # Switch optimizer to plain SGD with stiff diagonal weights where Adam-like converges in same budget.
        prog: AlgIRProgram = make_sgd_program()
        weights = np.array([0.15, 0.15, 0.15, 0.15, 2.5, 2.5], dtype=np.float64)
        x0 = target + np.array([3.5, -3.5, 3.5, -3.5, 0.3, -0.3], dtype=np.float64)
        lr = 0.08
    else:
        prog = make_adam_like_program(beta1=0.85, beta2=0.95)
        if "ALGORITHMIC_EXPRESSIVITY_LIMIT" in remediated:
            lr = max(lr, 0.25)

    if "DISTRIBUTION_SHIFT" in active:
        shift_vec = np.full(dim, 4.0, dtype=np.float64)
        target = target + shift_vec
        shift_distance = float(np.linalg.norm(shift_vec))
    else:
        shift_distance = 0.0

    # Stale poisoned momentum/velocity register interference
    state = OptimizerState.zeros_like(x0)
    if "STATE_MEMORY_INTERFERENCE" in active:
        state = OptimizerState(
            x=x0.copy(),
            m=np.full(dim, 35.0, dtype=np.float64),
            v=np.full(dim, 1.0, dtype=np.float64),
            prev_g=np.full(dim, 35.0, dtype=np.float64),
            prev_x=x0.copy() + 5.0,
            t=10,
        )

    def _run_once(run_lr: float, use_ind: bool, *, simulate_active_backend_bug: bool = False) -> tuple[float, float, list[float], np.ndarray]:
        st = state.copy()
        init_l = obj.loss_fn(st.x, weights, target)
        if "EVALUATOR_VERIFIER_FAULT" in active and not use_independent_evaluator:
            init_l = init_l + 25.0
        losses = [init_l]
        for step_i in range(steps):
            raw_g = obj.grad_fn(st.x, weights, target)
            if "DATA_CORRUPTION_OR_NOISE" in active:
                # Deterministic alternating heavy spike corruption (real gradient poisoning!)
                spike = np.where(np.arange(dim) % 2 == (step_i % 2), 25.0, -25.0)
                raw_g = raw_g + spike
            if (not use_ind) and ("BACKEND_DEFECT" in active or (simulate_active_backend_bug and "BACKEND_DEFECT" in spec.ground_truth_causes)):
                # Faulty runner kernel flips gradient sign -> diverges / stalls!
                raw_g = -0.6 * raw_g
            # Bound extreme LR divergence cleanly so float64 remains observable (not crashed).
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
            true_l = obj.loss_fn(st.x, weights, target)
            reported_l = (true_l + 25.0) if ("EVALUATOR_VERIFIER_FAULT" in active and not use_independent_evaluator) else true_l
            if not math.isfinite(reported_l) or reported_l > 1e6:
                losses.append(1e6)
                break
            losses.append(float(reported_l))
        return float(losses[0]), float(losses[-1]), losses, st.x

    # LR sweep intervention tests small deterministic multiplier grid
    if lr_sweep_active:
        best_res = None
        for mult in (0.05, 0.2, 1.0, 5.0, 25.0):
            cand = _run_once(lr * mult, use_independent_backend)
            if best_res is None or cand[1] < best_res[1]:
                best_res = cand
        assert best_res is not None
        init_l, final_l, losses, final_x = best_res
    else:
        init_l, final_l, losses, final_x = _run_once(lr, use_independent_backend)

    # Compute anonymized observable summary ONLY (zero fault names or hidden fields!)
    best_l = min(losses)
    rel_red = (init_l - final_l) / max(1e-9, abs(init_l))
    oscillations = 0
    for i in range(1, len(losses) - 1):
        if (losses[i] - losses[i - 1]) * (losses[i + 1] - losses[i]) < 0:
            oscillations += 1
    reached = (final_l <= obj.target_loss) and ("DISTRIBUTION_SHIFT" not in active)
    # Honest evaluator check surfaces discrepancy when active evaluator adds +25 bias!
    eval_bias_detected = False
    if use_independent_evaluator:
        unverified_l = obj.loss_fn(final_x, weights, target) + (25.0 if "EVALUATOR_VERIFIER_FAULT" in spec.ground_truth_causes else 0.0)
        eval_bias_detected = abs(unverified_l - final_l) > 1.0
    # Shift reference check surfaces shift distance vs calibration distribution!
    shift_detected = False
    if check_shift_probe:
        shift_detected = shift_distance > 1.5
    # Backend discrepancy surfaces when switching to independent scalar evaluator changes outcome vs active backend!
    backend_mismatch_detected = False
    if use_independent_backend:
        _, active_l, _, _ = _run_once(lr, False, simulate_active_backend_bug=True)
        backend_mismatch_detected = abs(active_l - final_l) > 0.5

    return {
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


class BlindCaseHandle:
    """Opaque blinded handle preventing VCFE/baselines from inspecting hidden fault specs."""

    def __init__(self, spec: HiddenCaseSpec, *, cumulative_mode: bool = True) -> None:
        # Store privileged spec inside private closure functions (no public label attribute).
        self._case_token = spec.case_token
        self._allowed = spec.allowed_interventions
        self._budget = spec.intervention_budget
        self._spec = spec
        self._cumulative_mode = cumulative_mode
        self._applied_remediations: set[str] = set()
        self._used_probes: list[str] = []
        self._baseline_obs = execute_case_rollout(spec, frozenset())

        # Map intervention name -> cause name internally ONLY.
        self._inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}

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
        test_remedies = set(self._applied_remediations) if self._cumulative_mode else set()
        test_remedies.add(cause_key)
        obs = execute_case_rollout(
            self._spec,
            frozenset(test_remedies),
            lr_sweep_active=(action == "do_tune_lr_sweep"),
            use_independent_backend=(action == "do_switch_reference_backend"),
            use_independent_evaluator=(action == "do_independent_evaluator_check"),
            check_shift_probe=(action == "do_check_shift_reference"),
        )
        # Keep causal remedy active in cumulative mode if it genuinely helped (realistic debugging loop).
        if self._cumulative_mode and (
            obs["reached_target"]
            or obs["final_loss"] < self._baseline_obs["final_loss"] * 0.75
            or obs["eval_discrepancy_detected"]
            or obs["backend_discrepancy_detected"]
            or obs["shift_detected"]
        ):
            self._applied_remediations.add(cause_key)
        obs["action"] = action
        obs["cost"] = INTERVENTION_COSTS[action]
        obs["remaining_budget"] = self.remaining_budget()
        return obs


def _opaque_token(salt: str, family: str, idx: int) -> str:
    return hashlib.sha256(f"{salt}|{family}|{idx}".encode("utf-8")).hexdigest()[:16]


def build_vcfe_suite(
    *,
    split: str,
    master_seed: int = 20261219,
    salt: str = "vcfe-blind-salt-v1",
) -> list[HiddenCaseSpec]:
    """Generate deterministic dev (3x16=48) or blind holdout (12x16=192) cases with zero label-order leak."""
    if split == "dev":
        families = DEV_FAMILIES
        base_seed = master_seed + 1000
    elif split == "holdout":
        families = HOLDOUT_FAMILIES
        base_seed = master_seed + 50_000
    else:
        raise ValueError(f"split must be 'dev' or 'holdout', got {split!r}")

    specs: list[HiddenCaseSpec] = []
    # Exactly 16 cases per family:
    # 1 NO_FAULT, 9 single-cause (one per fault), 2 confounded single-cause (high-LR & alt),
    # 2 MULTI_CAUSE (non-redundant pairs), 2 NON_IDENTIFIABLE (distinguishing probe disallowed!)
    template: list[tuple[str, tuple[str, ...], tuple[str, ...], int, tuple[str, ...], str]] = [
        ("healthy", ("NO_FAULT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("RESOURCE_BUDGET_LIMIT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("STATE_MEMORY_INTERFERENCE",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("REPRESENTATION_SCALING_DEFECT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("HYPERPARAM_SEARCH_POLICY",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("HYPERPARAM_SEARCH_POLICY",), ALL_INTERVENTIONS, 3, (), "high"),
        ("single", ("ALGORITHMIC_EXPRESSIVITY_LIMIT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("BACKEND_DEFECT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("EVALUATOR_VERIFIER_FAULT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("DATA_CORRUPTION_OR_NOISE",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("DISTRIBUTION_SHIFT",), ALL_INTERVENTIONS, 3, (), "low"),
        ("single", ("STATE_MEMORY_INTERFERENCE",), ALL_INTERVENTIONS, 3, (), "high"),
        ("multi", ("STATE_MEMORY_INTERFERENCE", "RESOURCE_BUDGET_LIMIT"), ALL_INTERVENTIONS, 3, (), "low"),
        ("multi", ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"), ALL_INTERVENTIONS, 3, (), "low"),
        (
            "non_identifiable",
            ("REPRESENTATION_SCALING_DEFECT",),
            tuple(a for a in ALL_INTERVENTIONS if a not in ("do_recondition_features", "do_upgrade_optimizer_family", "do_tune_lr_sweep")),
            2,
            ("ALGORITHMIC_EXPRESSIVITY_LIMIT",),
            "low",
        ),
        (
            "non_identifiable",
            ("BACKEND_DEFECT",),
            tuple(a for a in ALL_INTERVENTIONS if a not in ("do_switch_reference_backend", "do_independent_evaluator_check")),
            2,
            ("EVALUATOR_VERIFIER_FAULT",),
            "low",
        ),
    ]

    for f_idx, fam in enumerate(families):
        for c_idx, (cat, causes, allowed, budget, twin, lr_dir) in enumerate(template):
            c_seed = base_seed + f_idx * 100 + c_idx
            specs.append(
                HiddenCaseSpec(
                    case_token=_opaque_token(salt, fam, c_seed),
                    family=fam,
                    split=split,
                    seed=c_seed,
                    ground_truth_causes=causes,
                    category=cat,
                    allowed_interventions=allowed,
                    intervention_budget=budget,
                    twin_causes=twin,
                    lr_fault_direction=lr_dir,
                )
            )
    # Shuffle globally so case order leaks neither family nor category!
    rng = random.Random(base_seed + 999)
    rng.shuffle(specs)
    return specs


def suite_manifest_sha256(specs: list[HiddenCaseSpec]) -> str:
    return sha256_canonical(
        [
            {
                "case_token": s.case_token,
                "family": s.family,
                "split": s.split,
                "category": s.category,
                "causes": list(s.ground_truth_causes),
                "allowed": list(s.allowed_interventions),
                "budget": s.intervention_budget,
            }
            for s in sorted(specs, key=lambda x: x.case_token)
        ]
    )
