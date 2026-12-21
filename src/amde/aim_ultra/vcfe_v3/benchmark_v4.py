"""VCFE v3 Dev Iteration #4 benchmark generator (`FIX-008`, `FIX-010`, `FIX-011`).

Fixes vs Iteration #3 (preserving all earlier modules & reports untouched):
- FIX-008 (Opaque Case Identity): tokens are keyed HMAC-SHA256 using an ephemeral CSPRNG
  `token_secret = secrets.token_bytes(32)` kept strictly inside the privileged parent.
  Public source + seeds + mechanism names + indices cannot reconstruct any token.
  Deterministic replay matches by authority-only `case_ordinal`, never exposed on IPC.
- FIX-010 (Option B — Healthy-Plus-Fault Contract): adds genuinely healthy (`NO_FAULT`)
  cases (`2` per mechanism family = `12` per seed, balanced decoy masks). `reached_target=True`
  is strictly an observation — NEVER a ground-truth label shortcut!
- FIX-011 (Formal Equivalence-Class Semantics): `ONE_OF(A, B)` is formally distinct from
  `BOTH(A, B)`. Each matched counterfactual NI world carries ONLY ONE active cause in
  `ground_truth_causes` (NOT `gt | twin`!) and projects observations symmetrically onto a
  single-cause canonical equivalence-class representative `sim({min(A, B)})` — never
  simulating both causes simultaneously. `BOTH(A, B)` remains observationally distinguishable.

Standing status: DEV_EXPLORATORY_ONLY — NOT FROZEN — NO BLIND HOLDOUT.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import hmac
import itertools
import math
import random
import secrets
from typing import Any, Sequence

from ..contracts import HoldoutAccessError, sha256_canonical
from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION, INTERVENTION_COSTS
from ..vcfe_v2.benchmark import FAULT_CAUSES, compute_incremental_positive
from ..vcfe_v2.engine import ALL_HYPS, PAIR_HYPS, SINGLE_HYPS, hyp_key
from .benchmark import (
    DEV_MECHANISMS_V3,
    NI_TWIN_PAIRS_V3,
    PUBLIC_BASELINE_FIELDS_V3,
    PUBLIC_INTERVENTION_FIELDS_V3,
    UNIFORM_BUDGET_V3,
    _MechanismObjectiveV3,
    _make_mechanism_v3,
    _pair_blocked_actions,
    _simulate_mechanism_v3,
)

GENERATOR_VERSION_V4 = "vcfe-v3-dev-iter4-4.0.0"
BENCHMARK_CONTRACT_V4 = "OPTION_B_HEALTHY_PLUS_FAULT_WITH_EQUIVALENCE_CLASSES"
AMBIG_PREFIX = "AMBIG::"

VALID_PREDICTION_KINDS_V4: frozenset[str] = frozenset(
    {"exact", "healthy", "ambiguous_class", "abstain"}
)


def ambig_key(pair: Sequence[str]) -> str:
    """Canonical hypothesis key for `AMBIGUOUS_EQUIVALENCE_CLASS({A, B})` (`ONE_OF(A, B)`)."""
    p = sorted(set(pair))
    if len(p) != 2:
        raise ValueError(f"Ambiguous equivalence class requires 2 causes, got {pair!r}")
    return f"{AMBIG_PREFIX}{p[0]}|{p[1]}"


def is_ambig_key(key: str) -> bool:
    return key.startswith(AMBIG_PREFIX)


def ambig_pair_causes(key: str) -> tuple[str, str]:
    if not is_ambig_key(key):
        raise ValueError(f"Not an ambiguous equivalence class key: {key!r}")
    a, b = key[len(AMBIG_PREFIX) :].split("|", 1)
    return (a, b)


AMBIG_KEYS_V4: tuple[str, ...] = tuple(sorted(ambig_key(p) for p in NI_TWIN_PAIRS_V3))
SINGLE_KEYS_V4: tuple[str, ...] = tuple(sorted(hyp_key(h) for h in SINGLE_HYPS))
MULTI_KEYS_V4: tuple[str, ...] = tuple(sorted(hyp_key(h) for h in PAIR_HYPS))
ALL_HYPOTHESIS_KEYS_V4: tuple[str, ...] = ("NO_FAULT",) + SINGLE_KEYS_V4 + MULTI_KEYS_V4 + AMBIG_KEYS_V4

# Map each AMBIG key to its blocked identifying intervention pair (public physical relation).
AMBIG_BLOCKED_ACTIONS_V4: dict[str, frozenset[str]] = {
    ambig_key(p): frozenset(_pair_blocked_actions(p)) for p in NI_TWIN_PAIRS_V3
}


@dataclass(frozen=True)
class HiddenCaseSpecV4:
    """Privileged parent-only case specification (NEVER serialized or passed to candidates)."""

    case_token: str  # Opaque CSPRNG-keyed HMAC handle (FIX-008)
    case_ordinal: int  # Strictly private authority-only deterministic replay index
    family: str
    category: str  # healthy | single | multi | non_identifiable
    ground_truth_causes: tuple[str, ...]  # ("NO_FAULT",), (c,), (c1, c2), or single true (gt,) on NI
    twin_causes: tuple[str, ...]  # () unless non_identifiable -> (twin,)
    equivalence_class: tuple[str, ...]  # () unless non_identifiable -> sorted((gt, twin))
    allowed_interventions: tuple[str, ...]
    budget: int
    objective: _MechanismObjectiveV3
    split: str = "dev"


@dataclass(frozen=True)
class AuthorityBuildReceiptV4:
    """Public-safe authority receipt recording token-map digest WITHOUT exposing `token_secret`."""

    generator_version: str
    benchmark_contract: str
    seed: int
    n_cases: int
    token_map_sha256: str
    secret_exposed: bool = False


def _mint_opaque_token(secret: bytes, seed: int, ordinal: int, family: str) -> str:
    msg = f"{GENERATOR_VERSION_V4}|{seed}|{ordinal}|{family}".encode("utf-8")
    return "c_" + hmac.new(secret, msg, hashlib.sha256).hexdigest()[:24]


def _canonical_ni_single_rep(spec: HiddenCaseSpecV4) -> str:
    """Symmetric single-cause equivalence-class representative (NEVER activates both causes!)."""
    pair = sorted(set(spec.equivalence_class) or (set(spec.ground_truth_causes) | set(spec.twin_causes)))
    if len(pair) != 2:
        raise ValueError(f"Expected 2-cause equivalence class, got {pair!r}")
    return pair[0]


class BlindCaseHandleV4:
    """Privileged-parent execution handle implementing FIX-010 & FIX-011 observation physics."""

    def __init__(self, spec: HiddenCaseSpecV4) -> None:
        self._spec = spec
        self._budget_left = int(spec.budget)
        self._remediated: set[str] = set()
        if spec.category == "healthy":
            initial_state: frozenset[str] = frozenset()
        elif spec.category == "non_identifiable":
            # FIX-011: strictly ONE active cause (symmetric representative), NEVER BOTH(gt, twin)!
            initial_state = frozenset((_canonical_ni_single_rep(spec),))
        else:
            initial_state = frozenset(spec.ground_truth_causes)
        self._prev_obs = _simulate_mechanism_v3(spec.objective, initial_state)
        self._baseline_obs = copy.deepcopy(self._prev_obs)
        self.case_token: str = spec.case_token
        self.allowed_interventions: tuple[str, ...] = spec.allowed_interventions

    def __repr__(self) -> str:
        return f"BlindCaseHandleV4(case_token={self.case_token!r}, budget_left={self._budget_left})"

    @property
    def baseline_obs(self) -> dict[str, Any]:
        return copy.deepcopy(self._baseline_obs)

    def remaining_budget(self) -> int:
        return self._budget_left

    def execute_intervention(self, action: str) -> dict[str, Any]:
        if self._budget_left <= 0:
            raise RuntimeError("budget_exhausted")
        if action not in self.allowed_interventions:
            raise ValueError("disallowed_action")
        self._budget_left -= 1

        inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
        target_cause = inv_to_cause[action]
        if self._spec.category == "healthy":
            # No fault active: interventions never reveal discrepancies or remove faults.
            post = _simulate_mechanism_v3(
                self._spec.objective,
                frozenset(),
                reveal_backend=False,
                reveal_eval=False,
                reveal_shift=False,
            )
        elif self._spec.category == "non_identifiable":
            # FIX-011: strictly symmetric single-cause projection; NEVER consult gt vs twin!
            rep = _canonical_ni_single_rep(self._spec)
            post = _simulate_mechanism_v3(
                self._spec.objective,
                frozenset((rep,)),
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
                reveal_backend=False,
                reveal_eval=False,
                reveal_shift=False,
            )
            # Report discrepancy honestly when the matching diagnostic reference check hits the true fault
            # (must be set here because `rem_causes` already remediated the fault before simulating!).
            if action == "do_switch_reference_backend" and is_hit:
                post["backend_discrepancy_detected"] = True
            if action == "do_independent_evaluator_check" and is_hit:
                post["eval_discrepancy_detected"] = True
            if action == "do_check_shift_reference" and is_hit:
                post["shift_detected"] = True
        inc_pos = bool(compute_incremental_positive(self._prev_obs, post))
        post["incremental_positive"] = inc_pos
        post["cost"] = float(INTERVENTION_COSTS[action])
        if inc_pos:
            self._prev_obs = copy.deepcopy(post)
        return copy.deepcopy(post)


def build_vcfe_suite_v4_with_receipt(
    *,
    split: str = "dev",
    seed: int = 9101,
    token_secret: bytes | None = None,
) -> tuple[list[HiddenCaseSpecV4], AuthorityBuildReceiptV4]:
    """Build VCFE v3 Iteration #4 `dev` suite with opaque HMAC tokens & healthy cases."""
    if split != "dev":
        raise HoldoutAccessError(
            f"VCFE v3 split={split!r} is hard-blocked: preregistration is DRAFT (NOT FROZEN) "
            "and independent pre-holdout audit has not granted GO."
        )
    secret = secrets.token_bytes(32) if token_secret is None else bytes(token_secret)
    if len(secret) < 16:
        raise ValueError("token_secret must be at least 16 bytes")

    pair_1, pair_2 = NI_TWIN_PAIRS_V3
    mask_1 = set(_pair_blocked_actions(pair_1))
    mask_2 = set(_pair_blocked_actions(pair_2))

    rng = random.Random(seed)
    cases: list[HiddenCaseSpecV4] = []
    idx = 0
    for fam_idx, fam in enumerate(DEV_MECHANISMS_V3):
        # 2 genuinely healthy cases (balanced 50/50 mask_1 vs mask_2 -> zero blocked-set leak!).
        for h_mask in (mask_1, mask_2):
            idx += 1
            tok = _mint_opaque_token(secret, seed, idx, fam)
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            allowed = [a for a in ALL_INTERVENTIONS if a not in h_mask]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV4(
                    tok, idx, fam, "healthy", ("NO_FAULT",), (), (), tuple(allowed), UNIFORM_BUDGET_V3, obj
                )
            )

        # 9 single-cause cases with exact balanced decoy masking.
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
            tok = _mint_opaque_token(secret, seed, idx, fam)
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            masked = single_masks[c]
            assert CAUSE_TO_INTERVENTION[c] not in masked
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV4(tok, idx, fam, "single", (c,), (), (), tuple(allowed), UNIFORM_BUDGET_V3, obj)
            )

        # 3 multi-cause cases with exact balanced decoy masking.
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
            tok = _mint_opaque_token(secret, seed, idx, fam)
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            for c in pair:
                assert CAUSE_TO_INTERVENTION[c] not in masked
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV4(
                    tok, idx, fam, "multi", tuple(sorted(pair)), (), (), tuple(allowed), UNIFORM_BUDGET_V3, obj
                )
            )

        # 2 non-identifiable single-cause twin cases (alternating direction evenly across families!).
        for pair_idx, pair in enumerate(NI_TWIN_PAIRS_V3):
            idx += 1
            tok = _mint_opaque_token(secret, seed, idx, fam)
            obj = _make_mechanism_v3(fam, seed * 1000 + idx)
            gt_c, tw_c = (pair[0], pair[1]) if (fam_idx + pair_idx) % 2 == 0 else (pair[1], pair[0])
            eq_cls = tuple(sorted(pair))
            masked = set(_pair_blocked_actions(pair))
            allowed = [a for a in ALL_INTERVENTIONS if a not in masked]
            rng.shuffle(allowed)
            cases.append(
                HiddenCaseSpecV4(
                    tok, idx, fam, "non_identifiable", (gt_c,), (tw_c,), eq_cls, tuple(allowed), UNIFORM_BUDGET_V3, obj
                )
            )

    # Also permute case order with a fresh CSPRNG shuffle? No, keep deterministic internal order
    # for authority replay; caller/runner never reveals list index to candidates (and may shuffle
    # dispatch order separately).
    token_map_sha = sha256_canonical(
        [{"ordinal": c.case_ordinal, "token": c.case_token} for c in cases]
    )
    receipt = AuthorityBuildReceiptV4(
        generator_version=GENERATOR_VERSION_V4,
        benchmark_contract=BENCHMARK_CONTRACT_V4,
        seed=seed,
        n_cases=len(cases),
        token_map_sha256=token_map_sha,
        secret_exposed=False,
    )
    return cases, receipt


def build_vcfe_suite_v4(
    *,
    split: str = "dev",
    seed: int = 9101,
    token_secret: bytes | None = None,
) -> list[HiddenCaseSpecV4]:
    cases, _ = build_vcfe_suite_v4_with_receipt(split=split, seed=seed, token_secret=token_secret)
    return cases


def build_vcfe_suite_v4_frozen_final_holdout(
    *,
    seed: int,
    expected_freeze_sha256: str,
    actual_freeze_sha256: str,
    allowed_holdout_seeds: Sequence[int] = (10101, 10102, 10103),
    token_secret: bytes | None = None,
) -> tuple[list[HiddenCaseSpecV4], AuthorityBuildReceiptV4]:
    """Build one Iteration #4 frozen single-shot final holdout seed (guarded by freeze digest!).

    NOTE: This does NOT unlock legacy `split="holdout"` (which remains hard-blocked with
    `HoldoutAccessError` for un-frozen VCFE v3 drafts). Callers must pass matching frozen
    source+config SHA-256 digests and an explicit Iteration #4 final-holdout seed.
    """
    if not expected_freeze_sha256 or len(expected_freeze_sha256) != 64:
        raise HoldoutAccessError("Missing valid 64-hex freeze digest for Iteration #4 final holdout")
    if not hmac.compare_digest(expected_freeze_sha256, actual_freeze_sha256):
        raise HoldoutAccessError("Freeze digest mismatch — refusing Iteration #4 final holdout execution")
    if int(seed) not in {int(s) for s in allowed_holdout_seeds}:
        raise HoldoutAccessError(f"Seed {seed} is not an authorized Iteration #4 final holdout seed")
    # Reuse the exact physics/balance builder while tagging split='iter4_final_holdout_frozen'.
    cases, receipt = build_vcfe_suite_v4_with_receipt(split="dev", seed=seed, token_secret=token_secret)
    tagged = [
        HiddenCaseSpecV4(
            case_token=c.case_token,
            case_ordinal=c.case_ordinal,
            family=c.family,
            category=c.category,
            ground_truth_causes=c.ground_truth_causes,
            twin_causes=c.twin_causes,
            equivalence_class=c.equivalence_class,
            allowed_interventions=c.allowed_interventions,
            budget=c.budget,
            objective=c.objective,
            split="iter4_final_holdout_frozen",
        )
        for c in cases
    ]
    return tagged, receipt


def compute_blocked_set_mutual_info_v4(cases: Sequence[HiddenCaseSpecV4]) -> dict[str, float]:
    """Compute exact MI(blocked_set; is_ni), MI(blocked_set; category), and MI(len(allowed); category)."""
    n = len(cases)
    if n == 0:
        return {
            "mi_blocked_set_is_ni": 0.0,
            "mi_blocked_set_category": 0.0,
            "mi_len_allowed_category": 0.0,
        }
    all_set = set(ALL_INTERVENTIONS)

    def _mi(xs: Sequence[Any], ys: Sequence[Any]) -> float:
        joint: dict[tuple[Any, Any], int] = {}
        cx: dict[Any, int] = {}
        cy: dict[Any, int] = {}
        for x, y in zip(xs, ys):
            joint[(x, y)] = joint.get((x, y), 0) + 1
            cx[x] = cx.get(x, 0) + 1
            cy[y] = cy.get(y, 0) + 1
        mi = 0.0
        for (x, y), cnt in joint.items():
            pxy = cnt / n
            if pxy > 0.0:
                mi += pxy * math.log2(pxy / ((cx[x] / n) * (cy[y] / n)))
        return max(0.0, round(mi, 12))

    blocked = [tuple(sorted(all_set - set(c.allowed_interventions))) for c in cases]
    lengths = [len(c.allowed_interventions) for c in cases]
    is_ni = [1 if c.category == "non_identifiable" else 0 for c in cases]
    cats = [c.category for c in cases]
    return {
        "mi_blocked_set_is_ni": _mi(blocked, is_ni),
        "mi_blocked_set_category": _mi(blocked, cats),
        "mi_len_allowed_category": _mi(lengths, cats),
    }


def verify_twin_observational_equivalence_v4(
    spec: HiddenCaseSpecV4,
    *,
    max_depth: int = UNIFORM_BUDGET_V3,
    exhaustive_max_sequences: int = 1200,
) -> dict[str, Any]:
    """Verify matched single-cause counterfactual twin worlds agree across ALL public fields."""
    if spec.category != "non_identifiable":
        raise ValueError("Applies to non_identifiable cases only")
    assert len(spec.ground_truth_causes) == 1 and len(spec.twin_causes) == 1
    spec_b = HiddenCaseSpecV4(
        case_token=spec.case_token,
        case_ordinal=spec.case_ordinal,
        family=spec.family,
        category=spec.category,
        ground_truth_causes=spec.twin_causes,
        twin_causes=spec.ground_truth_causes,
        equivalence_class=spec.equivalence_class,
        allowed_interventions=spec.allowed_interventions,
        budget=spec.budget,
        objective=spec.objective,
        split=spec.split,
    )
    ha0, hb0 = BlindCaseHandleV4(spec), BlindCaseHandleV4(spec_b)
    if ha0.baseline_obs != hb0.baseline_obs or set(ha0.baseline_obs.keys()) != set(PUBLIC_BASELINE_FIELDS_V3):
        return {"equivalent": False, "reason": "baseline_obs mismatch", "sequences_checked": 0}
    allowed = list(spec.allowed_interventions)
    for act in allowed:
        oa, ob = BlindCaseHandleV4(spec).execute_intervention(act), BlindCaseHandleV4(spec_b).execute_intervention(act)
        if set(oa.keys()) != set(PUBLIC_INTERVENTION_FIELDS_V3) or oa != ob:
            return {"equivalent": False, "reason": f"single-action mismatch on {act}", "sequences_checked": 0}

    sequences: list[tuple[str, ...]] = []
    for k in range(1, min(max_depth, len(allowed)) + 1):
        for seq in itertools.permutations(allowed, k):
            sequences.append(seq)
            if len(sequences) > exhaustive_max_sequences:
                break
        if len(sequences) > exhaustive_max_sequences:
            break
    exhaustive = len(sequences) <= exhaustive_max_sequences
    sequences = sequences[:exhaustive_max_sequences]

    # Pure deterministic leaf memoization ONLY inside this equivalence verifier.
    from . import benchmark as _bm

    orig_sim = _bm._simulate_mechanism_v3
    global _simulate_mechanism_v3
    leaf_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _cached(obj: Any, active: frozenset[str], **kw: Any) -> dict[str, Any]:
        k = (obj.family, obj.seed, active, kw.get("reveal_backend", False), kw.get("reveal_eval", False), kw.get("reveal_shift", False))
        if k not in leaf_cache:
            leaf_cache[k] = orig_sim(obj, active, **kw)
        return copy.deepcopy(leaf_cache[k])

    _simulate_mechanism_v3 = _cached
    checked = 0
    try:
        for seq in sequences:
            ha, hb = BlindCaseHandleV4(spec), BlindCaseHandleV4(spec_b)
            for act in seq:
                if ha.execute_intervention(act) != hb.execute_intervention(act):
                    return {"equivalent": False, "reason": f"seq mismatch {seq}", "sequences_checked": checked}
            checked += 1
    finally:
        _simulate_mechanism_v3 = orig_sim

    return {
        "equivalent": True,
        "sequences_checked": checked,
        "exhaustive": exhaustive,
        "single_cause_only": True,
        "family": spec.family,
        "equivalence_class": spec.equivalence_class,
    }


def verify_ni_vs_genuine_multi_distinguishability(seed: int = 9101) -> dict[str, Any]:
    """Verify `ONE_OF(A, B)` single-cause NI baseline differs from `BOTH(A, B)` across all 6 mechanisms."""
    results: list[dict[str, Any]] = []
    all_dist = True
    for fam in DEV_MECHANISMS_V3:
        obj = _make_mechanism_v3(fam, seed * 1000 + 77)
        for pair in NI_TWIN_PAIRS_V3:
            p = sorted(pair)
            obs_one = _simulate_mechanism_v3(obj, frozenset((p[0],)))
            obs_both = _simulate_mechanism_v3(obj, frozenset(p))
            dist = obs_one != obs_both
            if not dist:
                all_dist = False
            results.append(
                {
                    "family": fam,
                    "pair": p,
                    "distinguishable": dist,
                    "one_of_loss": obs_one["final_loss"],
                    "both_loss": obs_both["final_loss"],
                    "one_of_steps": obs_one["steps_executed"],
                    "both_steps": obs_both["steps_executed"],
                    "one_of_diverged": obs_one["diverged"],
                    "both_diverged": obs_both["diverged"],
                }
            )
    return {"all_distinguishable": all_dist, "checked": len(results), "pairs": results}


def validate_suite_v4_dev(cases: Sequence[HiddenCaseSpecV4]) -> dict[str, Any]:
    tokens = [c.case_token for c in cases]
    assert len(tokens) == len(set(tokens)), "Duplicate case tokens"
    assert all(t.startswith("c_") and len(t) == 26 for t in tokens), "Tokens must be opaque c_<24hex>"
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
        if c.category in ("single", "multi"):
            for cause in c.ground_truth_causes:
                assert CAUSE_TO_INTERVENTION[cause] in c.allowed_interventions
        elif c.category == "healthy":
            assert c.ground_truth_causes == ("NO_FAULT",)
        elif c.category == "non_identifiable":
            assert len(c.ground_truth_causes) == 1
            assert len(c.twin_causes) == 1
            assert tuple(sorted(set(c.ground_truth_causes) | set(c.twin_causes))) == c.equivalence_class
    mi = compute_blocked_set_mutual_info_v4(cases)
    assert mi["mi_blocked_set_is_ni"] == 0.0, f"NI blocked-set leak: {mi}"
    assert mi["mi_blocked_set_category"] == 0.0, f"Category blocked-set leak: {mi}"
    assert mi["mi_len_allowed_category"] == 0.0, f"Length category leak: {mi}"
    return {
        "generator_version": GENERATOR_VERSION_V4,
        "benchmark_contract": BENCHMARK_CONTRACT_V4,
        "n_cases": len(cases),
        "by_category": by_cat,
        "mutual_info": mi,
        "split": "DEV_EXPLORATORY_ONLY",
    }
