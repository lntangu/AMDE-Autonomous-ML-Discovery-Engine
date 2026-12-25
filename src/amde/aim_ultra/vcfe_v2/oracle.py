"""Independent VCFE v2 Oracle — enforces dual baseline+intervention indistinguishability on NI twins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..contracts import CanonicalRecord, SCHEMA_VERSION
from ..vcfe.benchmark import CAUSE_TO_INTERVENTION
from .benchmark import HiddenCaseSpecV2, compute_incremental_positive, execute_case_rollout_v2


@dataclass(frozen=True)
class OracleValidationResultV2(CanonicalRecord):
    case_token: str
    family: str
    category: str
    valid: bool
    reason: str
    baseline_reached: bool
    joint_remedy_reached: bool | None
    partial_remedies_blocked: bool | None
    baseline_obs_match: bool | None
    action_signature_mismatches: int | None
    schema_version: str = SCHEMA_VERSION


def _rollout_with_action(spec: HiddenCaseSpecV2, action: str) -> dict[str, Any]:
    inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
    c = inv_to_cause[action]
    return execute_case_rollout_v2(
        spec,
        frozenset({c}),
        lr_sweep_active=(action == "do_tune_lr_sweep"),
        use_independent_backend=(action == "do_switch_reference_backend"),
        use_independent_evaluator=(action == "do_independent_evaluator_check"),
        check_shift_probe=(action == "do_check_shift_reference"),
    )


def _baseline_obs_indistinguishable(obs_a: dict[str, Any], obs_b: dict[str, Any]) -> bool:
    for key in ("reached_target", "diverged", "steps_executed"):
        if obs_a[key] != obs_b[key]:
            return False
    if abs(int(obs_a["oscillation_count"]) - int(obs_b["oscillation_count"])) > 1:
        return False
    for key in ("initial_loss", "final_loss", "best_loss", "relative_reduction"):
        a = float(obs_a[key])
        b = float(obs_b[key])
        tol = max(1e-2, 0.01 * max(abs(a), abs(b)))
        if abs(a - b) > tol:
            return False
    return True


def _signature(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "reached_target": bool(obs["reached_target"]),
        "eval_discrepancy_detected": bool(obs["eval_discrepancy_detected"]),
        "backend_discrepancy_detected": bool(obs["backend_discrepancy_detected"]),
        "shift_detected": bool(obs["shift_detected"]),
    }


def validate_case_v2(spec: HiddenCaseSpecV2) -> OracleValidationResultV2:
    base = execute_case_rollout_v2(spec, frozenset())
    base_reached = bool(base["reached_target"])

    if spec.category == "healthy":
        ok = base_reached
        return OracleValidationResultV2(
            spec.case_token, spec.family, spec.category, ok,
            "healthy_ok" if ok else "healthy_failed_baseline",
            base_reached, None, None, None, None,
        )

    if spec.category == "single":
        cause = spec.ground_truth_causes[0]
        if base_reached:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                f"single_fault_{cause}_did_not_break_baseline",
                base_reached, None, None, None, None,
            )
        inv = CAUSE_TO_INTERVENTION[cause]
        if inv not in spec.allowed_interventions:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                f"single_fault_{cause}_required_action_blocked",
                base_reached, None, None, None, None,
            )
        rem_obs = _rollout_with_action(spec, inv)
        ok = bool(
            rem_obs["reached_target"]
            or rem_obs["eval_discrepancy_detected"]
            or rem_obs["backend_discrepancy_detected"]
            or rem_obs["shift_detected"]
            or (rem_obs["final_loss"] < base["final_loss"] * 0.5 and rem_obs["final_loss"] < base["final_loss"] - 0.5)
        )
        # G17 #2 + G23 H2 fix: verify FULL incremental_positive specificity on every non-planted allowed action!
        if ok:
            for other_act in spec.allowed_interventions:
                if other_act == inv:
                    continue
                o_obs = _rollout_with_action(spec, other_act)
                if compute_incremental_positive(base, o_obs):
                    return OracleValidationResultV2(
                        spec.case_token, spec.family, spec.category, False,
                        f"non_specific_action_{other_act}_triggered_{cause}",
                        base_reached, bool(rem_obs["reached_target"]), None, None, None,
                    )
        return OracleValidationResultV2(
            spec.case_token, spec.family, spec.category, ok,
            "causal_necessity_and_specificity_verified" if ok else f"remedy_{inv}_failed_{cause}",
            base_reached, bool(rem_obs["reached_target"]), None, None, None,
        )

    if spec.category == "multi":
        if base_reached or len(spec.ground_truth_causes) != 2 or len(set(spec.ground_truth_causes)) != 2:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                "invalid_multi_baseline_or_arity",
                base_reached, None, None, None, None,
            )
        c1, c2 = spec.ground_truth_causes
        if "NO_FAULT" in (c1, c2):
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                "multi_contains_no_fault",
                base_reached, None, None, None, None,
            )
        i1, i2 = CAUSE_TO_INTERVENTION[c1], CAUSE_TO_INTERVENTION[c2]
        if i1 not in spec.allowed_interventions or i2 not in spec.allowed_interventions:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                "multi_required_action_blocked",
                base_reached, None, None, None, None,
            )
        r1 = execute_case_rollout_v2(
            spec, frozenset({c1}),
            lr_sweep_active=(c1 == "HYPERPARAM_SEARCH_POLICY"),
            use_independent_backend=(c1 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c1 == "EVALUATOR_VERIFIER_FAULT"),
            check_shift_probe=(c1 == "DISTRIBUTION_SHIFT"),
        )
        r2 = execute_case_rollout_v2(
            spec, frozenset({c2}),
            lr_sweep_active=(c2 == "HYPERPARAM_SEARCH_POLICY"),
            use_independent_backend=(c2 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c2 == "EVALUATOR_VERIFIER_FAULT"),
            check_shift_probe=(c2 == "DISTRIBUTION_SHIFT"),
        )
        rb = execute_case_rollout_v2(
            spec, frozenset({c1, c2}),
            lr_sweep_active=("HYPERPARAM_SEARCH_POLICY" in (c1, c2)),
            use_independent_backend=("BACKEND_DEFECT" in (c1, c2)),
            use_independent_evaluator=("EVALUATOR_VERIFIER_FAULT" in (c1, c2)),
            check_shift_probe=("DISTRIBUTION_SHIFT" in (c1, c2)),
        )
        # G23 C2 fix: verify BOTH orders unlock sequentially via incremental_positive (zero AND-gate deadlocks!).
        o1_inc = compute_incremental_positive(base, r1)
        o2_inc = compute_incremental_positive(base, r2)
        rb_after_1 = execute_case_rollout_v2(
            spec, frozenset({c1, c2}), prior_remediated=frozenset({c1}),
            lr_sweep_active=(c2 == "HYPERPARAM_SEARCH_POLICY"),
            use_independent_backend=(c2 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c2 == "EVALUATOR_VERIFIER_FAULT"),
            check_shift_probe=(c2 == "DISTRIBUTION_SHIFT"),
        )
        rb_after_2 = execute_case_rollout_v2(
            spec, frozenset({c1, c2}), prior_remediated=frozenset({c2}),
            lr_sweep_active=(c1 == "HYPERPARAM_SEARCH_POLICY"),
            use_independent_backend=(c1 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c1 == "EVALUATOR_VERIFIER_FAULT"),
            check_shift_probe=(c1 == "DISTRIBUTION_SHIFT"),
        )
        both_orders_unlock = o1_inc and o2_inc and bool(rb_after_1["reached_target"]) and bool(rb_after_2["reached_target"])
        p_blocked = (not r1["reached_target"]) and (not r2["reached_target"])
        joint_ok = bool(rb["reached_target"])
        ok = p_blocked and joint_ok and both_orders_unlock
        return OracleValidationResultV2(
            spec.case_token, spec.family, spec.category, ok,
            "multi_non_redundant_both_orders_verified" if ok else f"multi_invalid(p1={r1['reached_target']},p2={r2['reached_target']},both={rb['reached_target']},inc1={o1_inc},inc2={o2_inc})",
            base_reached, joint_ok, p_blocked, None, None,
        )

    if spec.category == "non_identifiable":
        if base_reached or not spec.twin_causes:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                "ni_requires_failing_baseline_and_twin",
                base_reached, None, None, None, None,
            )
        twin = HiddenCaseSpecV2(
            spec.case_token + "_twin",
            spec.family,
            spec.split,
            spec.seed,
            spec.twin_causes,
            "single",
            spec.allowed_interventions,
            spec.intervention_budget,
            lr_fault_direction=spec.lr_fault_direction,
            alias_baseline_override=spec.alias_baseline_override,
        )
        t_base = execute_case_rollout_v2(twin, frozenset())
        if t_base["reached_target"]:
            return OracleValidationResultV2(
                spec.case_token, spec.family, spec.category, False,
                "ni_twin_reached_target_at_baseline",
                base_reached, None, None, False, None,
            )
        # Dual check 1: full baseline observations indistinguishable!
        base_match = _baseline_obs_indistinguishable(base, t_base)
        # Dual check 2: FULL observable dict matches across every allowed intervention (closes G17 #1)!
        mismatches = 0
        for act in spec.allowed_interventions:
            oa = _rollout_with_action(spec, act)
            ob = _rollout_with_action(twin, act)
            if _signature(oa) != _signature(ob) or not _baseline_obs_indistinguishable(oa, ob):
                mismatches += 1
        ok = base_match and (mismatches == 0)
        reason = "ni_dual_indistinguishable_verified" if ok else f"ni_distinguishable(base_match={base_match},act_mismatches={mismatches})"
        return OracleValidationResultV2(
            spec.case_token, spec.family, spec.category, ok,
            reason, base_reached, None, None, base_match, mismatches,
        )

    return OracleValidationResultV2(
        spec.case_token, spec.family, spec.category, False,
        f"unknown_category:{spec.category}",
        base_reached, None, None, None, None,
    )


def validate_suite_v2(specs: Sequence[HiddenCaseSpecV2]) -> tuple[list[HiddenCaseSpecV2], list[OracleValidationResultV2]]:
    valid: list[HiddenCaseSpecV2] = []
    results: list[OracleValidationResultV2] = []
    for s in specs:
        vr = validate_case_v2(s)
        results.append(vr)
        if vr.valid:
            valid.append(s)
    return valid, results
