"""Independent VCFE Oracle — validates causal necessity, multi-cause non-redundancy, and non-identifiability.

Never imports vcfe/engine.py. Re-executes counterfactuals directly against hidden specs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..contracts import CanonicalRecord, SCHEMA_VERSION
from .benchmark import CAUSE_TO_INTERVENTION, HiddenCaseSpec, execute_case_rollout


@dataclass(frozen=True)
class OracleValidationResult(CanonicalRecord):
    case_token: str
    family: str
    category: str
    valid: bool
    reason: str
    baseline_reached: bool
    joint_remedy_reached: bool | None
    partial_remedies_blocked: bool | None
    twin_obs_max_diff: float | None
    schema_version: str = SCHEMA_VERSION


def _run_action_signature(spec: HiddenCaseSpec, action: str) -> dict[str, object]:
    inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
    rem = frozenset({inv_to_cause[action]})
    obs = execute_case_rollout(
        spec,
        rem,
        lr_sweep_active=(action == "do_tune_lr_sweep"),
        use_independent_backend=(action == "do_switch_reference_backend"),
        use_independent_evaluator=(action == "do_independent_evaluator_check"),
        check_shift_probe=(action == "do_check_shift_reference"),
    )
    return {
        "reached_target": obs["reached_target"],
        "eval_discrepancy_detected": obs["eval_discrepancy_detected"],
        "backend_discrepancy_detected": obs["backend_discrepancy_detected"],
        "shift_detected": obs["shift_detected"],
    }


def validate_case_independently(spec: HiddenCaseSpec) -> OracleValidationResult:
    """Verify counterfactual causal truth BEFORE any VCFE scoring occurs."""
    base = execute_case_rollout(spec, frozenset())
    base_reached = bool(base["reached_target"])

    if spec.category == "healthy":
        ok = base_reached
        return OracleValidationResult(
            spec.case_token, spec.family, spec.category, ok,
            "healthy_control_reaches_target" if ok else "healthy_control_failed_to_reach_target",
            base_reached, None, None, None,
        )

    if spec.category == "single":
        cause = spec.ground_truth_causes[0]
        if base_reached:
            return OracleValidationResult(
                spec.case_token, spec.family, spec.category, False,
                f"single_fault_{cause}_did_not_break_baseline", base_reached, None, None, None,
            )
        inv = CAUSE_TO_INTERVENTION[cause]
        rem_obs = execute_case_rollout(
            spec,
            frozenset({cause}),
            lr_sweep_active=(inv == "do_tune_lr_sweep"),
            use_independent_backend=(inv == "do_switch_reference_backend"),
            use_independent_evaluator=(inv == "do_independent_evaluator_check"),
            check_shift_probe=(inv == "do_check_shift_reference"),
        )
        ok = bool(
            rem_obs["reached_target"]
            or rem_obs["eval_discrepancy_detected"]
            or rem_obs["backend_discrepancy_detected"]
            or rem_obs["shift_detected"]
            or (rem_obs["final_loss"] < base["final_loss"] * 0.5)
        )
        return OracleValidationResult(
            spec.case_token, spec.family, spec.category, ok,
            "causal_necessity_verified" if ok else f"remedy_{inv}_failed_to_resolve_{cause}",
            base_reached, bool(rem_obs["reached_target"]), None, None,
        )

    if spec.category == "multi":
        if base_reached or len(spec.ground_truth_causes) != 2:
            return OracleValidationResult(
                spec.case_token, spec.family, spec.category, False,
                "invalid_multi_cause_baseline_or_arity", base_reached, None, None, None,
            )
        c1, c2 = spec.ground_truth_causes
        r1 = execute_case_rollout(
            spec, frozenset({c1}),
            use_independent_backend=(c1 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c1 == "EVALUATOR_VERIFIER_FAULT"),
        )
        r2 = execute_case_rollout(
            spec, frozenset({c2}),
            use_independent_backend=(c2 == "BACKEND_DEFECT"),
            use_independent_evaluator=(c2 == "EVALUATOR_VERIFIER_FAULT"),
        )
        r_both = execute_case_rollout(
            spec, frozenset({c1, c2}),
            use_independent_backend=("BACKEND_DEFECT" in (c1, c2)),
            use_independent_evaluator=("EVALUATOR_VERIFIER_FAULT" in (c1, c2)),
        )
        partial_blocked = (not r1["reached_target"]) and (not r2["reached_target"])
        joint_ok = bool(r_both["reached_target"])
        ok = partial_blocked and joint_ok
        return OracleValidationResult(
            spec.case_token, spec.family, spec.category, ok,
            "multi_cause_non_redundant_verified" if ok else f"multi_cause_invalid(p1={r1['reached_target']},p2={r2['reached_target']},both={r_both['reached_target']})",
            base_reached, joint_ok, partial_blocked, None,
        )

    if spec.category == "non_identifiable":
        # Verify BOTH twin hypotheses fail under baseline AND yield identical binary causal signatures
        # across EVERY action in allowed_interventions!
        if base_reached or not spec.twin_causes:
            return OracleValidationResult(
                spec.case_token, spec.family, spec.category, False,
                "non_identifiable_requires_failing_baseline_and_twin", base_reached, None, None, None,
            )
        twin_spec = HiddenCaseSpec(
            case_token=spec.case_token + "_twin",
            family=spec.family,
            split=spec.split,
            seed=spec.seed,
            ground_truth_causes=spec.twin_causes,
            category="single",
            allowed_interventions=spec.allowed_interventions,
            intervention_budget=spec.intervention_budget,
        )
        twin_base = execute_case_rollout(twin_spec, frozenset())
        if twin_base["reached_target"]:
            return OracleValidationResult(
                spec.case_token, spec.family, spec.category, False,
                "twin_reached_target_distinguishable_at_baseline", base_reached, None, None, 1.0,
            )
        mismatches = 0
        for act in spec.allowed_interventions:
            sa = _run_action_signature(spec, act)
            sb = _run_action_signature(twin_spec, act)
            if sa != sb:
                mismatches += 1
        ok = mismatches == 0
        return OracleValidationResult(
            spec.case_token, spec.family, spec.category, ok,
            "non_identifiable_signatures_indistinguishable" if ok else f"distinguishable_on_{mismatches}_allowed_actions",
            base_reached, None, None, float(mismatches),
        )

    return OracleValidationResult(
        spec.case_token, spec.family, spec.category, False,
        f"unknown_category:{spec.category}", base_reached, None, None, None,
    )


def validate_suite_independently(specs: Sequence[HiddenCaseSpec]) -> tuple[list[HiddenCaseSpec], list[OracleValidationResult]]:
    """Return (valid_specs, all_validation_results); excluded cases stay explicitly recorded."""
    valid: list[HiddenCaseSpec] = []
    results: list[OracleValidationResult] = []
    for s in specs:
        vr = validate_case_independently(s)
        results.append(vr)
        if vr.valid:
            valid.append(s)
    return valid, results
