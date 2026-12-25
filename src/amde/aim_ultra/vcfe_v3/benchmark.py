"""VCFE v3 dev-only benchmark generator (Iteration #2 — true NI observational equivalence).

Isolation & integrity guarantees:
- Strictly disjoint from VCFE v1 and v2 family names (compile-time asserted).
- Zero blind holdout exists yet: `build_vcfe_suite_v3(split="holdout")` raises `HoldoutAccessError`.
- TRUE non-identifiability: for every `non_identifiable` case `(twin_a, twin_b)`, BOTH baseline
  and ALL permitted post-intervention observations are generated strictly from the symmetric
  canonical twin state `frozenset(sorted((twin_a, twin_b)))` with common random-number stream
  `obj.seed + 7919` — never branching on `ground_truth_causes` vs `twin_causes`.
- Balanced decoy masking across identifiable and NI cases guarantees exact
  `MI(blocked_set; is_ni) == 0.0` and `MI(len(allowed); is_ni) == 0.0`.
- Defensive copies on all exposed dicts prevent policy mutation side channels.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import itertools
import math
import random
from typing import Any, Callable, Sequence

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
    _clip_loss,
    compute_incremental_positive,
)
from ..verification import independent_scalar_step

GENERATOR_VERSION_V3 = "vcfe-v3-dev-iter2-2.0.0"
UNIFORM_BUDGET_V3 = 4

DEV_MECHANISMS_V3: tuple[str, ...] = (
    "v3_dev_stochastic_grad",
    "v3_dev_periodic_drift",
    "v3_dev_coupled_saddle",
    "v3_dev_heavy_tail_outlier",
    "v3_dev_sparse_block_stiff",
    "v3_dev_bounded_barrier",
)

NI_TWIN_PAIRS_V3: tuple[tuple[str, str], ...] = (
    ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"),
    ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"),
)

# Public fields exposed to candidate policies (audited in tests & documentation).
PUBLIC_BASELINE_FIELDS_V3: tuple[str, ...] = (
    "initial_loss",
    "final_loss",
    "steps_executed",
    "oscillation_count",
    "diverged",
    "reached_target",
    "eval_discrepancy_detected",
    "backend_discrepancy_detected",
    "shift_detected",
)
PUBLIC_INTERVENTION_FIELDS_V3: tuple[str, ...] = PUBLIC_BASELINE_FIELDS_V3 + (
    "incremental_positive",
    "cost",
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
    reveal_backend: bool = False,
    reveal_eval: bool = False,
    reveal_shift: bool = False,
) -> dict[str, Any]:
    """Run an AlgIR episode under the mechanism's native dynamics with CRN stream `obj.seed + 7919`."""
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
    has_backend = "BACKEND_DEFECT" in active_causes
    has_eval = "EVALUATOR_VERIFIER_FAULT" in active_causes
    has_shift = "DISTRIBUTION_SHIFT" in active_causes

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
        if has_backend:
            g = -g * 1.4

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
    if has_eval:
        final_loss = _clip_loss(final_loss + 40.0)
    reached = (not diverged) and (final_loss <= obj.target_loss)

    return {
        "initial_loss": round(init_loss, 6),
        "final_loss": round(final_loss, 6),
        "steps_executed": int(steps),
        "oscillation_count": int(osc),
        "diverged": bool(diverged),
        "reached_target": bool(reached),
        "eval_discrepancy_detected": bool(has_eval and reveal_eval),
        "backend_discrepancy_detected": bool(has_backend and reveal_backend),
        "shift_detected": bool(has_shift and reveal_shift),
    }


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
    split: str = "dev"


def _canonical_ni_active_state(spec: HiddenCaseSpecV3) -> frozenset[str]:
    """Symmetric observational twin state depending ONLY on the unordered pair `{gt, twin}`."""
    return frozenset(sorted(set(spec.ground_truth_causes) | set(spec.twin_causes)))


class BlindCaseHandleV3:
    """Zero-leakage blinded execution handle exposing ONLY observables and budget-capped probes.

    For `non_identifiable` cases, BOTH baseline and ALL permitted post-intervention outputs
    are generated from the symmetric canonical state `_canonical_ni_active_state(spec)` under
    a common random-number stream (`obj.seed + 7919`). Because the identifying actions for
    both twins are excluded from `allowed_interventions`, no public field, error, or action
    sequence can distinguish `ground_truth_causes` from `twin_causes`.
    """

    def __init__(self, spec: HiddenCaseSpecV3) -> None:
        self._spec = spec
        self._budget_left = int(spec.budget)
        self._remediated: set[str] = set()
        if spec.category == "non_identifiable":
            initial_state = _canonical_ni_active_state(spec)
        else:
            initial_state = frozenset(spec.ground_truth_causes)
        self._prev_obs = _simulate_mechanism_v3(spec.objective, initial_state)
        self._baseline_obs = copy.deepcopy(self._prev_obs)
        self.case_token: str = spec.case_token
        self.allowed_interventions: tuple[str, ...] = spec.allowed_interventions

    def __repr__(self) -> str:
        return f"BlindCaseHandleV3(case_token={self.case_token!r}, budget_left={self._budget_left})"

    @property
    def baseline_obs(self) -> dict[str, Any]:
        return copy.deepcopy(self._baseline_obs)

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
        if self._spec.category == "non_identifiable":
            # Symmetric observation channel: NEVER consult ground_truth_causes vs twin_causes!
            # Both identifying interventions are excluded from allowed_interventions by contract.
            alias_state = _canonical_ni_active_state(self._spec)
            post = _simulate_mechanism_v3(
                self._spec.objective,
                alias_state,
                reveal_backend=False,
                reveal_eval=False,
                reveal_shift=False,
            )
        else:
            is_hit = target_cause in self._spec.ground_truth_causes
            if is_hit:
                self._remediated.add(target_cause)
            rem_causes = frozenset(self._spec.ground_truth_causes) - frozenset(self._remediated)
            post = _simulate_mechanism_v3(
                self._spec.objective,
                rem_causes,
                reveal_backend=(action == "do_switch_reference_backend" and is_hit),
                reveal_eval=(action == "do_independent_evaluator_check" and is_hit),
                reveal_shift=(action == "do_check_shift_reference" and is_hit),
            )
        inc_pos = bool(compute_incremental_positive(self._prev_obs, post))
        post["incremental_positive"] = inc_pos
        post["cost"] = float(INTERVENTION_COSTS[action])
        if inc_pos:
            self._prev_obs = copy.deepcopy(post)
        return copy.deepcopy(post)


def _pair_blocked_actions(pair: tuple[str, str]) -> tuple[str, str]:
    return tuple(sorted(CAUSE_TO_INTERVENTION[c] for c in pair))  # type: ignore[return-value]


def build_vcfe_suite_v3(*, split: str = "dev", seed: int = 3001) -> list[HiddenCaseSpecV3]:
    """Build VCFE v3 `dev` suite only. Blind `holdout` is hard-blocked before preregistration freeze."""
    if split != "dev":
        raise HoldoutAccessError(
            f"VCFE v3 split={split!r} is hard-blocked: preregistration is DRAFT (NOT FROZEN) "
            "and independent pre-holdout audit has not granted GO."
        )
    pair_1, pair_2 = NI_TWIN_PAIRS_V3
    mask_1 = set(_pair_blocked_actions(pair_1))
    mask_2 = set(_pair_blocked_actions(pair_2))

    rng = random.Random(seed)
    cases: list[HiddenCaseSpecV3] = []
    idx = 0
    for fam_idx, fam in enumerate(DEV_MECHANISMS_V3):
        # 9 single-cause cases with EXACT balanced decoy masking (no true cause ever masked!).
        single_masks: dict[str, set[str]] = {
            "BACKEND_DEFECT": mask_2,
            "EVALUATOR_VERIFIER_FAULT": mask_2,
            "RESOURCE_BUDGET_LIMIT": mask_1,
            "STATE_MEMORY_INTERFERENCE": mask_1,
            "REPRESENTATION_SCALING_DEFECT": mask_1,
            "HYPERPARAM_SEARCH_POLICY": mask_1,
            "DATA_CORRUPTION_OR_NOISE": mask_2,
            "DISTRIBUTION_SHIFT": mask_2,
            "ALGORITHMIC_EXPRESSIVITY_LIMIT": (mask_1 if fam_idx % 2 == 0 else mask_2),
        }
        for c in FAULT_CAUSES:
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{GENERATOR_VERSION_V3}|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            masked = single_masks[c]
            assert CAUSE_TO_INTERVENTION[c] not in masked
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(HiddenCaseSpecV3(tok, fam, "single", (c,), (), tuple(allowed), UNIFORM_BUDGET_V3, obj))

        # 3 multi-cause cases with EXACT balanced decoy masking (no true cause ever masked!).
        multi_specs: list[tuple[tuple[str, str], set[str]]] = [
            (("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"), mask_1),
            (("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"), mask_2),
            (
                (("RESOURCE_BUDGET_LIMIT", "REPRESENTATION_SCALING_DEFECT"), mask_1)
                if fam_idx % 2 == 0
                else (("DISTRIBUTION_SHIFT", "EVALUATOR_VERIFIER_FAULT"), mask_2)
            ),
        ]
        for pair, masked in multi_specs:
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{GENERATOR_VERSION_V3}|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            for c in pair:
                assert CAUSE_TO_INTERVENTION[c] not in masked
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV3(tok, fam, "multi", tuple(sorted(pair)), (), tuple(allowed), UNIFORM_BUDGET_V3, obj)
            )

        # 2 non-identifiable twin cases alternating twin direction evenly across families!
        for pair_idx, pair in enumerate(NI_TWIN_PAIRS_V3):
            idx += 1
            tok = hashlib.sha256(f"vcfe3|{GENERATOR_VERSION_V3}|{seed}|{idx}|{fam}".encode("utf-8")).hexdigest()[:16]
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            if (fam_idx + pair_idx) % 2 == 0:
                gt_c, tw_c = pair[0], pair[1]
            else:
                gt_c, tw_c = pair[1], pair[0]
            masked = set(_pair_blocked_actions(pair))
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV3(tok, fam, "non_identifiable", (gt_c,), (tw_c,), tuple(allowed), UNIFORM_BUDGET_V3, obj)
            )
    return cases


def compute_blocked_set_mutual_info(cases: Sequence[HiddenCaseSpecV3]) -> dict[str, float]:
    """Compute exact MI(blocked_set; is_ni) and MI(len(allowed); is_ni) in bits."""
    n = len(cases)
    if n == 0:
        return {"mi_blocked_set_is_ni": 0.0, "mi_len_allowed_is_ni": 0.0}
    all_set = set(ALL_INTERVENTIONS)

    def _mi(xs: Sequence[Any], ys: Sequence[int]) -> float:
        joint: dict[tuple[Any, int], int] = {}
        cx: dict[Any, int] = {}
        cy: dict[int, int] = {}
        for x, y in zip(xs, ys):
            joint[(x, y)] = joint.get((x, y), 0) + 1
            cx[x] = cx.get(x, 0) + 1
            cy[y] = cy.get(y, 0) + 1
        mi = 0.0
        for (x, y), c in joint.items():
            pxy = c / n
            px = cx[x] / n
            py = cy[y] / n
            if pxy > 0.0:
                mi += pxy * math.log2(pxy / (px * py))
        return max(0.0, round(mi, 12))

    blocked = [tuple(sorted(all_set - set(c.allowed_interventions))) for c in cases]
    lengths = [len(c.allowed_interventions) for c in cases]
    is_ni = [1 if c.category == "non_identifiable" else 0 for c in cases]
    return {
        "mi_blocked_set_is_ni": _mi(blocked, is_ni),
        "mi_len_allowed_is_ni": _mi(lengths, is_ni),
    }


def verify_twin_observational_equivalence(
    spec: HiddenCaseSpecV3,
    *,
    max_depth: int = UNIFORM_BUDGET_V3,
    exhaustive_max_sequences: int = 1200,
) -> dict[str, Any]:
    """Compare matched counterfactual worlds `(gt, twin)` vs `(twin, gt)` across ALL public fields.

    Exhaustively enumerates every permitted action sequence up to `max_depth` when the total
    count is <= `exhaustive_max_sequences` (for `len(allowed)=7, B=4`, total = 1+7+42+210+840 = 1,100!).
    """
    if spec.category != "non_identifiable":
        raise ValueError("verify_twin_observational_equivalence applies to non_identifiable cases only")
    spec_a = spec
    spec_b = HiddenCaseSpecV3(
        case_token=spec.case_token,
        family=spec.family,
        category=spec.category,
        ground_truth_causes=spec.twin_causes,
        twin_causes=spec.ground_truth_causes,
        allowed_interventions=spec.allowed_interventions,
        budget=spec.budget,
        objective=spec.objective,
        split=spec.split,
    )
    # First verify baseline and all 7 single-action calls completely uncached.
    ha0, hb0 = BlindCaseHandleV3(spec_a), BlindCaseHandleV3(spec_b)
    if ha0.baseline_obs != hb0.baseline_obs:
        return {"equivalent": False, "reason": "baseline_obs mismatch", "sequences_checked": 0}
    if set(ha0.baseline_obs.keys()) != set(PUBLIC_BASELINE_FIELDS_V3):
        return {"equivalent": False, "reason": "unexpected baseline fields", "sequences_checked": 0}

    allowed = list(spec.allowed_interventions)
    for act in allowed:
        ha1, hb1 = BlindCaseHandleV3(spec_a), BlindCaseHandleV3(spec_b)
        oa1, ob1 = ha1.execute_intervention(act), hb1.execute_intervention(act)
        if set(oa1.keys()) != set(PUBLIC_INTERVENTION_FIELDS_V3) or oa1 != ob1:
            return {
                "equivalent": False,
                "reason": f"uncached single-action mismatch on action={act}",
                "obs_a": oa1,
                "obs_b": ob1,
                "sequences_checked": 0,
                "exhaustive": False,
            }

    sequences: list[tuple[str, ...]] = []
    for k in range(1, min(max_depth, len(allowed)) + 1):
        for seq in itertools.permutations(allowed, k):
            sequences.append(seq)
            if len(sequences) > exhaustive_max_sequences:
                break
        if len(sequences) > exhaustive_max_sequences:
            break

    exhaustive = len(sequences) <= exhaustive_max_sequences
    if not exhaustive:
        sequences = sequences[:exhaustive_max_sequences]

    # Memoize ONLY the pure deterministic leaf simulator `_simulate_mechanism_v3` across
    # repeated identical `(obj_id, active_causes, reveal_flags)` calls while executing EVERY
    # `BlindCaseHandleV3` sequence transition (`__init__`, `execute_intervention`, `_prev_obs`,
    # `compute_incremental_positive`, `budget`, defensive copy) for all 1,099 permutations!
    global _simulate_mechanism_v3
    orig_sim = _simulate_mechanism_v3
    leaf_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _cached_leaf(
        obj: _MechanismObjectiveV3,
        active_causes: frozenset[str],
        *,
        reveal_backend: bool = False,
        reveal_eval: bool = False,
        reveal_shift: bool = False,
    ) -> dict[str, Any]:
        key = (obj.family, obj.seed, active_causes, reveal_backend, reveal_eval, reveal_shift)
        hit = leaf_cache.get(key)
        if hit is None:
            hit = orig_sim(
                obj,
                active_causes,
                reveal_backend=reveal_backend,
                reveal_eval=reveal_eval,
                reveal_shift=reveal_shift,
            )
            leaf_cache[key] = hit
        return copy.deepcopy(hit)

    checked = 0
    _simulate_mechanism_v3 = _cached_leaf
    try:
        for seq in sequences:
            ha = BlindCaseHandleV3(spec_a)
            hb = BlindCaseHandleV3(spec_b)
            for act in seq:
                oa = ha.execute_intervention(act)
                ob = hb.execute_intervention(act)
                if set(oa.keys()) != set(PUBLIC_INTERVENTION_FIELDS_V3) or oa != ob:
                    return {
                        "equivalent": False,
                        "reason": f"post-intervention mismatch on seq={seq} action={act}",
                        "obs_a": oa,
                        "obs_b": ob,
                        "sequences_checked": checked,
                        "exhaustive": exhaustive,
                    }
            checked += 1
    finally:
        _simulate_mechanism_v3 = orig_sim

    return {
        "equivalent": True,
        "case_token": spec.case_token,
        "family": spec.family,
        "twin_pair": tuple(sorted(set(spec.ground_truth_causes) | set(spec.twin_causes))),
        "sequences_checked": checked,
        "exhaustive": exhaustive,
        "max_depth": max_depth,
        "public_fields_checked": list(PUBLIC_INTERVENTION_FIELDS_V3),
    }


def validate_suite_v3_dev(cases: list[HiddenCaseSpecV3]) -> dict[str, Any]:
    """Validate structural invariants on the dev suite (solvability, disjointness, exact MI=0)."""
    tokens = [c.case_token for c in cases]
    assert len(tokens) == len(set(tokens)), "Duplicate case tokens"
    fams = sorted({c.family for c in cases})
    assert set(fams) == set(DEV_MECHANISMS_V3)
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
        if c.category != "non_identifiable":
            for cause in c.ground_truth_causes:
                assert CAUSE_TO_INTERVENTION[cause] in c.allowed_interventions
    mi = compute_blocked_set_mutual_info(cases)
    assert mi["mi_blocked_set_is_ni"] == 0.0, f"Blocked-set leakage detected: {mi}"
    assert mi["mi_len_allowed_is_ni"] == 0.0, f"Allowed-length leakage detected: {mi}"
    return {
        "generator_version": GENERATOR_VERSION_V3,
        "n_cases": len(cases),
        "n_families": len(fams),
        "families": fams,
        "by_category": by_cat,
        "mutual_info": mi,
        "split": "DEV_EXPLORATORY_ONLY",
        "digest": sha256_canonical(
            {
                "generator_version": GENERATOR_VERSION_V3,
                "tokens": tokens,
                "families": fams,
                "by_category": by_cat,
                "mi": mi,
            }
        ),
    }
