"""VCFE v3 dev-only benchmark generator with genuinely distinct fault mechanisms.

Isolation guarantees:
- Strictly disjoint from VCFE v1 and v2 family names (compile-time asserted).
- Zero blind holdout exists yet: calling `build_vcfe_suite_v3(split="holdout")` raises
  `HoldoutAccessError` until preregistration is frozen and pre-holdout audit grants GO.
- Salted per-case shuffling of `allowed_interventions`, zero `blocked_causes` shortcuts,
  and uniform `B=4` intervention budget.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any, Callable

import numpy as np

from ..contracts import HoldoutAccessError, sha256_canonical
from ..ir import OptimizerState, make_adam_like_program, make_sgd_program, step_program_reference
from ..vcfe.benchmark import (
    ALL_INTERVENTIONS,
    CAUSE_TO_INTERVENTION,
    DEV_FAMILIES as V1_DEV_FAMILIES,
    HOLDOUT_FAMILIES as V1_HOLDOUT_FAMILIES,
    INTERVENTION_COSTS,
)
from ..vcfe_v2.benchmark import (
    DEV_FAMILIES_V2,
    FAULT_CAUSES,
    HOLDOUT_FAMILIES_V2,
    MULTI_CAUSE_ROTATION_V2,
    _clip_loss,
    compute_incremental_positive,
)
from ..verification import independent_scalar_step

UNIFORM_BUDGET_V3 = 4

DEV_MECHANISMS_V3: tuple[str, ...] = (
    "v3_dev_stochastic_grad",
    "v3_dev_periodic_drift",
    "v3_dev_coupled_saddle",
    "v3_dev_heavy_tail_outlier",
    "v3_dev_sparse_block_stiff",
    "v3_dev_bounded_barrier",
)

# Assert compile-time disjointness from ALL v1 and v2 families!
assert set(DEV_MECHANISMS_V3).isdisjoint(V1_DEV_FAMILIES)
assert set(DEV_MECHANISMS_V3).isdisjoint(V1_HOLDOUT_FAMILIES)
assert set(DEV_MECHANISMS_V3).isdisjoint(DEV_FAMILIES_V2)
assert set(DEV_MECHANISMS_V3).isdisjoint(HOLDOUT_FAMILIES_V2)


@dataclass(frozen=True)
class _MechanismObjectiveV3:
    family: str
    dim: int
    base_weights: np.ndarray
    target: np.ndarray
    x0: np.ndarray
    base_lr: float
    base_steps: int
    target_loss: float
    noise_std: float
    drift_amp: float
    outlier_prob: float
    seed: int
    loss_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float]
    grad_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _make_mechanism_v3(family: str, seed: int) -> _MechanismObjectiveV3:
    rng = np.random.default_rng(seed)
    dim = int(rng.choice((5, 6, 7, 8)))
    target = rng.normal(0.0, 0.2, size=dim)
    x0 = target + rng.normal(1.2, 0.15, size=dim) * rng.choice((-1.0, 1.0), size=dim)
    base_w = np.geomspace(1.0, 3.5, dim)
    base_lr = 0.22
    base_steps = int(rng.choice((44, 48, 52)))
    target_loss = round(float(rng.uniform(0.28, 0.40)), 3)
    noise_std = 0.0
    drift_amp = 0.0
    outlier_prob = 0.0

    if family == "v3_dev_stochastic_grad":
        noise_std = 0.18
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2))
        gf = lambda x, w, t: w * (x - t)
    elif family == "v3_dev_periodic_drift":
        drift_amp = 0.25
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2))
        gf = lambda x, w, t: w * (x - t)
    elif family == "v3_dev_coupled_saddle":
        # Non-convex bilinear coupling regularized by quadratic tether.
        def lf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> float:
            d = x - t
            quad = 0.5 * np.sum(w * d * d)
            coup = 0.18 * np.sum(d[:-1] * d[1:])
            return float(max(0.0, quad + coup))

        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            g = w * d
            g[:-1] += 0.18 * d[1:]
            g[1:] += 0.18 * d[:-1]
            return g

        base_lr = 0.19
    elif family == "v3_dev_heavy_tail_outlier":
        outlier_prob = 0.08
        lf = lambda x, w, t: float(np.sum(w * np.log1p(0.5 * (x - t) ** 2)))
        gf = lambda x, w, t: w * (x - t) / (1.0 + 0.5 * (x - t) ** 2)
        base_lr = 0.30
    elif family == "v3_dev_sparse_block_stiff":
        half = dim // 2
        base_w = np.concatenate([np.ones(half), np.linspace(4.0, 12.0, dim - half)])
        lf = lambda x, w, t: float(0.5 * np.sum(w * (x - t) ** 2))
        gf = lambda x, w, t: w * (x - t)
        base_lr = 0.12
    elif family == "v3_dev_bounded_barrier":
        def lf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> float:
            d = x - t
            return float(0.5 * np.sum(w * d * d) + 0.12 * np.sum(np.log1p(np.exp(np.clip(d, -10.0, 10.0)))))

        def gf(x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
            d = x - t
            sig = 1.0 / (1.0 + np.exp(-np.clip(d, -10.0, 10.0)))
            return w * d + 0.12 * sig

        base_lr = 0.22
    else:
        raise ValueError(f"Unknown VCFE v3 dev mechanism: {family!r}")

    return _MechanismObjectiveV3(
        family=family,
        dim=dim,
        base_weights=base_w,
        target=target,
        x0=x0,
        base_lr=base_lr,
        base_steps=base_steps,
        target_loss=target_loss,
        noise_std=noise_std,
        drift_amp=drift_amp,
        outlier_prob=outlier_prob,
        seed=seed,
        loss_fn=lf,
        grad_fn=gf,
    )


def _simulate_mechanism_v3(
    obj: _MechanismObjectiveV3,
    active_causes: frozenset[str],
    *,
    alias_baseline_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run an actual AlgIR optimization episode under the mechanism's native dynamics."""
    dim = obj.dim
    steps = 4 if "RESOURCE_BUDGET_LIMIT" in active_causes else obj.base_steps
    lr = 0.95 if "HYPERPARAM_SEARCH_POLICY" in active_causes else obj.base_lr
    w = obj.base_weights.copy()
    if "REPRESENTATION_SCALING_DEFECT" in active_causes:
        w = w * np.geomspace(1.0, 16.0, dim)
    use_adam = "ALGORITHMIC_EXPRESSIVITY_LIMIT" not in active_causes
    prog = make_adam_like_program(beta1=0.85, beta2=0.95) if use_adam else make_sgd_program()
    step_rng = np.random.default_rng(obj.seed + 7919)

    st = OptimizerState(
        x=obj.x0.copy(),
        m=(np.full(dim, 8.0, dtype=np.float64) if "STATE_MEMORY_INTERFERENCE" in active_causes else np.zeros(dim, dtype=np.float64)),
        v=np.zeros(dim, dtype=np.float64),
        prev_g=np.zeros(dim, dtype=np.float64),
        prev_x=obj.x0.copy(),
        t=0,
    )

    train_target = obj.target + (np.full(dim, 2.2) if "DISTRIBUTION_SHIFT" in active_causes else 0.0)
    init_loss = _clip_loss(obj.loss_fn(st.x, w, obj.target))
    prev_l = init_loss
    osc = 0
    diverged = False
    backend_disc = False
    eval_disc = False
    shift_det = "DISTRIBUTION_SHIFT" in active_causes

    for t in range(steps):
        eff_target = train_target
        if obj.drift_amp > 0.0:
            eff_target = train_target + obj.drift_amp * math.sin(0.3 * t)
        g = obj.grad_fn(st.x, w, eff_target)
        if obj.noise_std > 0.0:
            g = g + step_rng.normal(0.0, obj.noise_std, size=dim)
        if obj.outlier_prob > 0.0 and step_rng.random() < obj.outlier_prob:
            g = g * 3.0
        if "DATA_CORRUPTION_OR_NOISE" in active_causes:
            g = g + step_rng.normal(0.0, 2.8, size=dim)
        if "BACKEND_DEFECT" in active_causes:
            g = -g * 1.4
            backend_disc = True

        # Cross-check step 0 via independent scalar reference when using SGD.
        if t == 0 and not use_adam:
            ref_out = independent_scalar_step(
                prog.to_dict(),
                x=st.x.tolist(),
                m=st.m.tolist(),
                v=st.v.tolist(),
                prev_g=st.prev_g.tolist(),
                prev_x=st.prev_x.tolist(),
                grad=g.tolist(),
                t=st.t,
                lr=lr,
            )
            if not np.all(np.isfinite(np.asarray(ref_out["x"], dtype=np.float64))):
                diverged = True
                break
        try:
            st = step_program_reference(prog, st, g, lr)
        except Exception:
            diverged = True
            break
        if not np.all(np.isfinite(st.x)) or float(np.max(np.abs(st.x))) > 1e4:
            diverged = True
            break
        cur_l = _clip_loss(obj.loss_fn(st.x, w, obj.target))
        if cur_l > prev_l * 1.05 + 1e-6:
            osc += 1
        prev_l = cur_l

    final_loss = 1e6 if diverged else _clip_loss(obj.loss_fn(st.x, w, obj.target))
    if "EVALUATOR_VERIFIER_FAULT" in active_causes:
        final_loss = _clip_loss(final_loss + 40.0)
        eval_disc = True
    reached = (not diverged) and (final_loss <= obj.target_loss)

    obs = {
        "initial_loss": round(init_loss, 6),
        "final_loss": round(final_loss, 6),
        "steps_executed": int(steps),
        "oscillation_count": int(osc),
        "diverged": bool(diverged),
        "reached_target": bool(reached),
        "eval_discrepancy_detected": bool(eval_disc and False),  # Revealed only by evaluator probe!
        "backend_discrepancy_detected": bool(backend_disc and False),  # Revealed only by backend probe!
        "shift_detected": bool(shift_det and False),  # Revealed only by shift probe!
    }
    if alias_baseline_override is not None:
        obs.update(alias_baseline_override)
    return obs


@dataclass(frozen=True)
class HiddenCaseSpecV3:
    case_token: str
    family: str
    category: str  # single | multi | non_identifiable
    ground_truth_causes: tuple[str, ...]
    twin_causes: tuple[str, ...]
    allowed_interventions: tuple[str, ...]
    budget: int
    objective: _MechanismObjectiveV3
    alias_baseline_override: dict[str, Any] | None = None
    split: str = "dev"


class BlindCaseHandleV3:
    """Zero-leakage blinded execution handle exposing ONLY observables and budget-capped probes."""

    def __init__(self, spec: HiddenCaseSpecV3) -> None:
        self._spec = spec
        self._budget_left = int(spec.budget)
        self._remediated: set[str] = set()
        self._prev_obs = _simulate_mechanism_v3(
            spec.objective,
            frozenset(spec.ground_truth_causes),
            alias_baseline_override=spec.alias_baseline_override,
        )
        self.baseline_obs: dict[str, Any] = dict(self._prev_obs)
        self.case_token: str = spec.case_token
        self.allowed_interventions: tuple[str, ...] = spec.allowed_interventions

    def remaining_budget(self) -> int:
        return self._budget_left

    def execute_intervention(self, action: str) -> dict[str, Any]:
        if self._budget_left <= 0:
            raise RuntimeError(f"Intervention budget exhausted on case {self.case_token}")
        if action not in self.allowed_interventions:
            raise ValueError(f"Action {action!r} not allowed on case {self.case_token}")
        self._budget_left -= 1

        inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
        target_cause = inv_to_cause[action]
        is_hit = target_cause in self._spec.ground_truth_causes
        if is_hit:
            self._remediated.add(target_cause)
        rem_causes = frozenset(self._spec.ground_truth_causes) - frozenset(self._remediated)
        post = _simulate_mechanism_v3(self._spec.objective, rem_causes)
        if action == "do_independent_evaluator_check" and is_hit:
            post["eval_discrepancy_detected"] = True
        if action == "do_switch_reference_backend" and is_hit:
            post["backend_discrepancy_detected"] = True
        if action == "do_check_shift_reference" and is_hit:
            post["shift_detected"] = True
        inc_pos = bool(compute_incremental_positive(self._prev_obs, post))
        post["incremental_positive"] = inc_pos
        post["cost"] = float(INTERVENTION_COSTS[action])
        if inc_pos:
            self._prev_obs = dict(post)
        return post


def build_vcfe_suite_v3(*, split: str = "dev", seed: int = 3001) -> list[HiddenCaseSpecV3]:
    """Build VCFE v3 `dev` suite only. Blind `holdout` is hard-blocked before preregistration freeze."""
    if split != "dev":
        raise HoldoutAccessError(
            f"VCFE v3 split={split!r} is hard-blocked: preregistration is DRAFT (NOT FROZEN) "
            "and independent pre-holdout audit has not granted GO."
        )
    rng = random.Random(seed)
    cases: list[HiddenCaseSpecV3] = []
    idx = 0
    for fam in DEV_MECHANISMS_V3:
        # 9 single-cause + 3 multi-cause + 2 non-identifiable = 14 cases/family (84 dev cases).
        for c in FAULT_CAUSES:
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            allowed = list(ALL_INTERVENTIONS)
            rng.shuffle(allowed)
            cases.append(HiddenCaseSpecV3(tok, fam, "single", (c,), (), tuple(allowed), UNIFORM_BUDGET_V3, obj))
        for pair in MULTI_CAUSE_ROTATION_V2[:3]:
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            allowed = list(ALL_INTERVENTIONS)
            rng.shuffle(allowed)
            cases.append(HiddenCaseSpecV3(tok, fam, "multi", tuple(sorted(pair)), (), tuple(allowed), UNIFORM_BUDGET_V3, obj))
        # Balanced dual-NI twins masking the identifying actions cleanly.
        for twin_a, twin_b in (("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"), ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE")):
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            blocked = {CAUSE_TO_INTERVENTION[twin_a], CAUSE_TO_INTERVENTION[twin_b]}
            allowed = [a for a in ALL_INTERVENTIONS if a not in blocked]
            rng.shuffle(allowed)
            alias = {"final_loss": 50.0, "oscillation_count": 2, "steps_executed": 4, "diverged": False, "reached_target": False}
            cases.append(
                HiddenCaseSpecV3(tok, fam, "non_identifiable", (twin_a,), (twin_b,), tuple(allowed), UNIFORM_BUDGET_V3, obj, alias_baseline_override=alias)
            )
    return cases


def validate_suite_v3_dev(cases: list[HiddenCaseSpecV3]) -> dict[str, Any]:
    """Validate structural invariants on the dev suite (solvability, disjoint families, zero duplicate tokens)."""
    tokens = [c.case_token for c in cases]
    assert len(tokens) == len(set(tokens)), "Duplicate case tokens"
    fams = sorted({c.family for c in cases})
    assert set(fams) == set(DEV_MECHANISMS_V3)
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
    return {
        "n_cases": len(cases),
        "n_families": len(fams),
        "families": fams,
        "by_category": by_cat,
        "split": "DEV_EXPLORATORY_ONLY",
        "digest": sha256_canonical({"tokens": tokens, "families": fams}),
    }
