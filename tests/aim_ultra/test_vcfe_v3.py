"""VCFE v3 Iteration #2 verification & adversarial tests (dev-only; zero holdout access)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from amde.aim_ultra.contracts import HoldoutAccessError
from amde.aim_ultra.vcfe.benchmark import DEV_FAMILIES as V1_DEV, HOLDOUT_FAMILIES as V1_HO
from amde.aim_ultra.vcfe_v2.benchmark import DEV_FAMILIES_V2, HOLDOUT_FAMILIES_V2
from amde.aim_ultra.vcfe_v3 import (
    ALL_METHODS_V3,
    BlindCaseHandleV3,
    CALIBRATION_SEEDS_V3,
    DEV_MECHANISMS_V3,
    EVALUATION_SEEDS_V3,
    PUBLIC_BASELINE_FIELDS_V3,
    PUBLIC_INTERVENTION_FIELDS_V3,
    UNIFORM_BUDGET_V3,
    VcfeV3Certificate,
    build_vcfe_suite_v3,
    compute_blocked_set_mutual_info,
    evaluate_vcfe_v3_dev,
    fit_calibrated_model_v3,
    run_vcfe_v3_method,
    summarize_certificate_outcomes,
    validate_suite_v3_dev,
    verify_twin_observational_equivalence,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_V3_REPORT_SHA256 = "ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3"


# ---------------------------------------------------------------------------
# 1. Boundaries, Disjointness & Holdout Seal
# ---------------------------------------------------------------------------


def test_vcfe_v3_disjoint_from_v1_v2_and_blocks_holdout() -> None:
    s3 = set(DEV_MECHANISMS_V3)
    assert s3.isdisjoint(V1_DEV)
    assert s3.isdisjoint(V1_HO)
    assert s3.isdisjoint(DEV_FAMILIES_V2)
    assert s3.isdisjoint(HOLDOUT_FAMILIES_V2)
    with pytest.raises(HoldoutAccessError, match="DRAFT"):
        build_vcfe_suite_v3(split="holdout")


def test_historical_eeda039_report_and_v2_evidence_unchanged() -> None:
    rep_path = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_EXPLORATORY_REPORT.json"
    assert hashlib.sha256(rep_path.read_bytes()).hexdigest() == HISTORICAL_V3_REPORT_SHA256
    v2_sums = (REPO_ROOT / "docs" / "research" / "vcfe_v2_evidence" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert len([ln for ln in v2_sums.splitlines() if ln.strip()]) == 4487


# ---------------------------------------------------------------------------
# 2. FIX-001 — True Non-Identifiability & Observation-Channel Integrity
# ---------------------------------------------------------------------------


def test_fix001_balanced_masking_zero_mi_and_suite_counts() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)
    meta = validate_suite_v3_dev(cases)
    assert meta["n_cases"] == 84
    assert meta["n_families"] == 6
    assert meta["by_category"] == {"single": 54, "multi": 18, "non_identifiable": 12}
    mi = compute_blocked_set_mutual_info(cases)
    assert mi["mi_blocked_set_is_ni"] == 0.0
    assert mi["mi_len_allowed_is_ni"] == 0.0


def test_fix001_exhaustive_twin_observational_equivalence_all_6_mechanisms() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)
    ni_cases = [c for c in cases if c.category == "non_identifiable"]
    assert len(ni_cases) == 12
    # Confirm both twin directions appear for each pair across the 6 mechanisms!
    directions = {
        (c.ground_truth_causes[0], c.twin_causes[0])
        for c in ni_cases
    }
    assert ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT") in directions
    assert ("EVALUATOR_VERIFIER_FAULT", "BACKEND_DEFECT") in directions
    assert ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE") in directions
    assert ("STATE_MEMORY_INTERFERENCE", "RESOURCE_BUDGET_LIMIT") in directions

    for spec in ni_cases:
        res = verify_twin_observational_equivalence(spec, max_depth=UNIFORM_BUDGET_V3, exhaustive_max_sequences=1200)
        assert res["equivalent"] is True, f"Twin leakage detected in {spec.family}: {res}"
        assert res["exhaustive"] is True
        # For 7 allowed actions and budget 4: 7 + 42 + 210 + 840 = 1,099 non-empty sequences.
        assert res["sequences_checked"] == 1099
        assert res["public_fields_checked"] == list(PUBLIC_INTERVENTION_FIELDS_V3)


def test_fix001_no_side_channel_leakage_in_handle_props_copies_or_errors() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)
    ni = [c for c in cases if c.category == "non_identifiable"][0]
    h = BlindCaseHandleV3(ni)
    public_names = [n for n in dir(h) if not n.startswith("_")]
    for forbidden in ("ground_truth_causes", "twin_causes", "family", "category", "objective", "split"):
        assert forbidden not in public_names
    rep_s = repr(h)
    for cause in ni.ground_truth_causes + ni.twin_causes:
        assert cause not in rep_s
    assert ni.family not in rep_s

    # Defensive copy check: mutating returned baseline_obs must not alter handle state.
    b1 = h.baseline_obs
    assert set(b1.keys()) == set(PUBLIC_BASELINE_FIELDS_V3)
    b1["final_loss"] = -999.0
    assert h.baseline_obs["final_loss"] != -999.0

    # Disallowed action error message must not leak ground truth or family.
    with pytest.raises(ValueError) as exc_dis:
        h.execute_intervention("do_nonexistent_action")
    msg = str(exc_dis.value)
    assert ni.family not in msg
    for cause in ni.ground_truth_causes + ni.twin_causes:
        assert cause not in msg

    # Exhaust budget check (B=4).
    for act in ni.allowed_interventions[:UNIFORM_BUDGET_V3]:
        out = h.execute_intervention(act)
        assert set(out.keys()) == set(PUBLIC_INTERVENTION_FIELDS_V3)
        out["final_loss"] = -123.0
    assert h.remaining_budget() == 0
    with pytest.raises(RuntimeError, match="exhausted"):
        h.execute_intervention(ni.allowed_interventions[UNIFORM_BUDGET_V3])


# ---------------------------------------------------------------------------
# 3. FIX-002 — Adversarial Metric Denominator Regressions
# ---------------------------------------------------------------------------


def _fake_cert(token: str, *, abstained: bool, conf: float, probs: dict[str, float] | None = None) -> VcfeV3Certificate:
    return VcfeV3Certificate(
        certificate_id=f"c_{token}",
        case_token=token,
        method="synthetic",
        predicted_causes=("ABSTAIN",) if abstained else ("BACKEND_DEFECT",),
        abstained=abstained,
        posterior_used=(probs is not None),
        calibrated_model_sha256=None,
        hypothesis_probs=probs,
        confidence=conf,
        probes=(),
        total_probe_cost=0.0,
        unnecessary_post_y2_probes=0,
        wall_seconds=0.0,
        cpu_seconds=0.0,
    )


def test_fix002_adversarial_conditional_false_conf_denominators() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)
    assert len(cases) == 84
    ni_cases = [c for c in cases if c.category == "non_identifiable"]
    assert len(ni_cases) == 12

    # 0/12 conditional false confidence
    recs_0 = [(c, _fake_cert(c.case_token, abstained=(c.category == "non_identifiable"), conf=0.8)) for c in cases]
    s0 = summarize_certificate_outcomes(recs_0)
    assert s0["false_conf_count"] == 0
    assert s0["false_conf_ni_rate"] == 0.0
    assert s0["false_conf_overall_rate"] == 0.0
    assert s0["abstention_f1"] == 1.0
    assert s0["brier_proper"] is None
    assert s0["log_loss"] is None
    assert s0["ece_top1"] is None

    # 1/12 conditional false confidence (with conf=0.40 < tau_high=0.55 to distinguish definitions!)
    ni_first = ni_cases[0].case_token
    recs_1 = [
        (
            c,
            _fake_cert(
                c.case_token,
                abstained=(c.category == "non_identifiable" and c.case_token != ni_first),
                conf=(0.40 if c.case_token == ni_first else 0.80),
            ),
        )
        for c in cases
    ]
    s1 = summarize_certificate_outcomes(recs_1, tau_high=0.55)
    assert s1["non_identifiable_case_count"] == 12
    assert s1["non_abstaining_ni_count"] == 1
    assert s1["false_conf_above_tau_count"] == 0
    assert s1["false_conf_ni_rate"] == round(1 / 12, 6)
    assert s1["false_conf_overall_rate"] == round(1 / 84, 6)

    # 12/12 conditional false confidence (must equal 1.0, NOT 12/84=0.1429!)
    recs_12 = [(c, _fake_cert(c.case_token, abstained=False, conf=0.85)) for c in cases]
    s12 = summarize_certificate_outcomes(recs_12)
    assert s12["false_conf_count"] == 12
    assert s12["false_conf_ni_rate"] == 1.0
    assert s12["false_conf_overall_rate"] == round(12 / 84, 6)
    assert s12["abstention_precision"] is None  # 0 predicted abstentions -> null, NOT 0.0!
    assert s12["abstention_f1"] is None

    # 0 NI cases -> false_conf_ni_rate and abstention_recall MUST be None (null)!
    ident_only = [(c, _fake_cert(c.case_token, abstained=False, conf=0.85)) for c in cases if c.category != "non_identifiable"]
    s_no_ni = summarize_certificate_outcomes(ident_only)
    assert s_no_ni["non_identifiable_case_count"] == 0
    assert s_no_ni["false_conf_ni_rate"] is None
    assert s_no_ni["abstention_recall"] is None


# ---------------------------------------------------------------------------
# 4. FIX-003 — Calibration Determinism, Split Disjointness & Policy Checks
# ---------------------------------------------------------------------------


def test_fix003_calibration_disjoint_deterministic_and_no_zero_collapse() -> None:
    assert set(CALIBRATION_SEEDS_V3).isdisjoint(EVALUATION_SEEDS_V3)
    with pytest.raises(ValueError, match="seed leakage"):
        fit_calibrated_model_v3(calibration_seeds=(3001,))

    m1 = fit_calibrated_model_v3(calibration_seeds=(4101,), laplace_alpha=1.0)
    m2 = fit_calibrated_model_v3(calibration_seeds=(4101,), laplace_alpha=1.0)
    assert m1.calibration_config_sha256 == m2.calibration_config_sha256
    assert m1.included_mechanisms == DEV_MECHANISMS_V3
    assert m1.excluded_mechanisms == ()
    assert m1.total_baseline_samples == 72  # 1 seed * 72 identifiable cases (NI excluded!)
    assert m1.total_probe_samples == 72 * 9
    for mech, table in m1.probe_likelihood_2bit.items():
        for key, vec in table.items():
            assert len(vec) == 4
            assert all(p > 0.0 for p in vec), f"Zero probability collapse in {mech} {key}"
            assert abs(sum(vec) - 1.0) < 1e-4

    # LOMO excludes requested family cleanly.
    ml = fit_calibrated_model_v3(calibration_seeds=(4101,), exclude_families=(DEV_MECHANISMS_V3[0],))
    assert DEV_MECHANISMS_V3[0] not in ml.included_mechanisms
    assert ml.excluded_mechanisms == (DEV_MECHANISMS_V3[0],)


def test_fix003_oracle_calibrated_policies_and_immediate_stop() -> None:
    cal = fit_calibrated_model_v3(calibration_seeds=(4101,), laplace_alpha=1.0)
    eval_cases = build_vcfe_suite_v3(split="dev", seed=3001)
    assert "vcfe_v3_vod_calibrated" in ALL_METHODS_V3
    assert "vcfe_v3_eig_calibrated" in ALL_METHODS_V3

    res = evaluate_vcfe_v3_dev(
        eval_cases[:28],
        [
            "oracle_upper_bound",
            "posterior_free_dynamic_rules",
            "vcfe_v3_vod_calibrated",
            "vcfe_v3_ec2_calibrated",
            "vcfe_v3_eig_calibrated",
        ],
        calibrated_model=cal,
        bootstrap_resamples=100,
    )
    o = res["methods"]["oracle_upper_bound"]
    assert o["eca"] == 1.0
    assert o["multi_exact"] == 1.0
    assert o["abstention_f1"] == 1.0
    assert o["false_conf_ni_rate"] == 0.0
    assert o["unnecessary_post_y2_probes"] == 0

    pf = res["methods"]["posterior_free_dynamic_rules"]
    assert pf["posterior_used"] is False
    assert pf["brier_proper"] is None
    assert pf["log_loss"] is None

    for m in ("vcfe_v3_vod_calibrated", "vcfe_v3_ec2_calibrated", "vcfe_v3_eig_calibrated"):
        assert res["methods"][m]["unnecessary_post_y2_probes"] == 0
        assert res["methods"][m]["calibrated_model_sha256"] == cal.calibration_config_sha256
        assert res["methods"][m]["brier_proper"] is not None

    # Determinism check on calibrated VoD-lookahead.
    c1 = run_vcfe_v3_method("vcfe_v3_vod_calibrated", BlindCaseHandleV3(eval_cases[0]), calibrated_model=cal)
    c2 = run_vcfe_v3_method("vcfe_v3_vod_calibrated", BlindCaseHandleV3(eval_cases[0]), calibrated_model=cal)
    assert c1.predicted_causes == c2.predicted_causes
    assert [p.action for p in c1.probes] == [p.action for p in c2.probes]
    assert c1.hypothesis_probs == c2.hypothesis_probs
