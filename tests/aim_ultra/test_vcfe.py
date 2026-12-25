"""G14/G15 VCFE unit, contract, and adversarial regression tests (strictly uses dev split; never opens holdout)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.contracts import AuthorityRole, HoldoutAccessError
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.vcfe import (
    ALL_INTERVENTIONS,
    ALL_METHODS,
    BlindCaseHandle,
    CANONICAL_CAUSES,
    DEV_FAMILIES,
    HOLDOUT_FAMILIES,
    build_vcfe_suite,
    evaluate_vcfe_benchmark,
    replay_vcfe_certificate,
    run_vcfe_method,
    validate_case_independently,
    validate_suite_independently,
)
from amde.aim_ultra.vcfe.benchmark import HiddenCaseSpec


def test_vcfe_import_stays_lightweight() -> None:
    """Importing amde.aim_ultra.vcfe must not pull heavy ML frameworks."""
    code = (
        "import sys; import amde.aim_ultra.vcfe; "
        "heavy = [m for m in ('torch','sklearn','lightgbm','scipy','pandas') if m in sys.modules]; "
        "assert not heavy, f'heavy modules imported: {heavy}'; print('OK')"
    )
    proc = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_vcfe_family_disjointness_and_zero_label_leakage() -> None:
    assert len(DEV_FAMILIES) == 3
    assert len(HOLDOUT_FAMILIES) == 12
    assert set(DEV_FAMILIES).isdisjoint(set(HOLDOUT_FAMILIES))

    dev_specs = build_vcfe_suite(split="dev")
    assert len(dev_specs) == 48
    # Tokens must be unique opaque hex strings containing zero cause or family names.
    tokens = [s.case_token for s in dev_specs]
    assert len(set(tokens)) == len(tokens)
    forbidden = {c.lower() for c in CANONICAL_CAUSES} | {f.lower() for f in DEV_FAMILIES} | {"multi", "non_identifiable", "twin"}
    for spec in dev_specs:
        tok_low = spec.case_token.lower()
        assert len(spec.case_token) == 16 and all(ch in "0123456789abcdef" for ch in tok_low)
        for bad in forbidden:
            assert bad not in tok_low
        # Check BlindCaseHandle public surface leaks no hidden label fields.
        handle = BlindCaseHandle(spec)
        pub_attrs = [a for a in dir(handle) if not a.startswith("_")]
        for attr in pub_attrs:
            assert "ground_truth" not in attr and "family" not in attr and "category" not in attr and "twin" not in attr and "seed" not in attr
        obs = handle.baseline_obs
        for k in obs:
            assert "cause" not in k and "label" not in k and "family" not in k and "ground_truth" not in k


def test_vcfe_dev_oracle_validates_all_and_rejects_corrupted_specs() -> None:
    dev_specs = build_vcfe_suite(split="dev")
    valid, results = validate_suite_independently(dev_specs)
    invalid = [r for r in results if not r.valid]
    assert len(valid) == 48, f"Unexpected invalid dev cases: {[r.to_dict() for r in invalid]}"

    # Corrupted 1: healthy spec falsely labeled with a fault that breaks baseline
    sample_healthy = next(s for s in dev_specs if s.category == "healthy")
    bad_healthy = replace(sample_healthy, ground_truth_causes=("BACKEND_DEFECT",))
    vr1 = validate_case_independently(bad_healthy)
    assert vr1.valid is False

    # Corrupted 2: single fault falsely claiming healthy NO_FAULT breaks nothing
    sample_single = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",))
    bad_single = replace(sample_single, ground_truth_causes=("NO_FAULT",))
    vr2 = validate_case_independently(bad_single)
    assert vr2.valid is False

    # Corrupted 3: multi-cause with redundant NO_FAULT fails non-redundancy
    sample_multi = next(s for s in dev_specs if s.category == "multi")
    bad_multi = replace(sample_multi, ground_truth_causes=("BACKEND_DEFECT", "NO_FAULT"))
    vr3 = validate_case_independently(bad_multi)
    assert vr3.valid is False

    # Corrupted 4: non-identifiable case where distinguishing intervention IS allowed must be rejected!
    sample_ni = next(s for s in dev_specs if s.category == "non_identifiable")
    bad_ni = replace(sample_ni, allowed_interventions=ALL_INTERVENTIONS)
    vr4 = validate_case_independently(bad_ni)
    assert vr4.valid is False
    assert "distinguishable" in vr4.reason


def test_vcfe_handle_enforces_budget_and_allowed_interventions() -> None:
    dev_specs = build_vcfe_suite(split="dev")
    ni = next(s for s in dev_specs if s.category == "non_identifiable")
    disallowed = next(a for a in ALL_INTERVENTIONS if a not in ni.allowed_interventions)
    handle = BlindCaseHandle(ni)
    with pytest.raises(PermissionError):
        handle.execute_intervention(disallowed)

    for a in ni.allowed_interventions[: ni.intervention_budget]:
        handle.execute_intervention(a)
    assert handle.remaining_budget() == 0
    with pytest.raises(RuntimeError):
        handle.execute_intervention(ni.allowed_interventions[-1])


def test_vcfe_multi_cause_partial_remedy_does_not_resolve() -> None:
    dev_specs = build_vcfe_suite(split="dev")
    mc = next(s for s in dev_specs if s.category == "multi" and "BACKEND_DEFECT" in s.ground_truth_causes)
    h1 = BlindCaseHandle(mc)
    o1 = h1.execute_intervention("do_independent_evaluator_check")
    assert o1["eval_discrepancy_detected"] is True
    assert o1["reached_target"] is False
    o2 = h1.execute_intervention("do_switch_reference_backend")
    assert o2["backend_discrepancy_detected"] is True
    assert o2["reached_target"] is True


def test_vcfe_determinism_abstention_residual_cap_and_evidence_replay(tmp_path: Path) -> None:
    dev_specs = build_vcfe_suite(split="dev")
    store = ArtifactStore(tmp_path / "artifacts")
    ledger = AppendOnlyEventLedger(tmp_path / "ledger.jsonl")

    # Determinism + ArtifactStore + AppendOnlyEventLedger binding + Replay
    target_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",))
    c1 = run_vcfe_method("vcfe_mvi", BlindCaseHandle(target_case), rng_seed=7, artifact_store=store, ledger=ledger)
    c2 = run_vcfe_method("vcfe_mvi", BlindCaseHandle(target_case), rng_seed=7)
    assert c1.predicted_causes == c2.predicted_causes
    assert c1.probes == c2.probes
    assert c1.evidence_pointer is not None
    assert c1.evidence_pointer.ledger_seq == 1
    assert ledger.verify_chain()["valid"] is True

    rep = replay_vcfe_certificate(c1, target_case, artifact_store=store)
    assert rep["outcome"] == "VERIFIED_MATCH"

    # Tampered probe loss must be caught by replay
    if c1.probes:
        bad_probe = replace(c1.probes[0], observed_final_loss=c1.probes[0].observed_final_loss + 42.0)
        tampered = replace(c1, probes=(bad_probe,) + c1.probes[1:])
        bad_rep = replay_vcfe_certificate(tampered, target_case, artifact_store=store)
        assert bad_rep["outcome"] == "VALUE_MISMATCH"
        assert any("loss_mismatch" in m for m in bad_rep["mismatches"])
        assert "artifact_draft_mismatch" in bad_rep["mismatches"]

    # Wrong case_token tamper must be caught
    other_case = next(s for s in dev_specs if s.case_token != target_case.case_token)
    wrong_rep = replay_vcfe_certificate(c1, other_case, artifact_store=store)
    assert wrong_rep["outcome"] == "VALUE_MISMATCH"
    assert "case_token_mismatch" in wrong_rep["mismatches"]

    # Unresolved residual failure must cap confidence <= 0.65 (no false high confidence!)
    mc_case = next(s for s in dev_specs if s.category == "multi" and "BACKEND_DEFECT" in s.ground_truth_causes)
    mc_cert = run_vcfe_method("vcfe_mvi", BlindCaseHandle(mc_case), rng_seed=0)
    if len(mc_cert.predicted_causes) == 1 and not any(p.observed_reached_target for p in mc_cert.probes):
        assert mc_cert.confidence <= 0.65

    # Non-identifiable case must produce abstention in vcfe_mvi
    ni_case = next(s for s in dev_specs if s.category == "non_identifiable")
    ni_cert = run_vcfe_method("vcfe_mvi", BlindCaseHandle(ni_case), rng_seed=0)
    assert ni_cert.abstained is True
    assert ni_cert.predicted_causes == ("ABSTAIN",)
    assert ni_cert.confidence <= 0.50


def test_vcfe_holdout_vault_blocks_peeking_and_proposers(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "vault", max_access_per_key=1)
    vault.seal("vcfe_test_key", {"secret": "hidden"}, role=AuthorityRole.VERIFIER)
    with pytest.raises(HoldoutAccessError):
        vault.access("vcfe_test_key", role=AuthorityRole.PROPOSER, purpose="peek")
    data = vault.access("vcfe_test_key", role=AuthorityRole.VERIFIER, purpose="single_eval")
    assert data["secret"] == "hidden"
    with pytest.raises(HoldoutAccessError):
        vault.access("vcfe_test_key", role=AuthorityRole.VERIFIER, purpose="second_peek")


def test_vcfe_dev_eval_smoke_and_misleading_symptoms() -> None:
    dev_specs = build_vcfe_suite(split="dev")
    res = evaluate_vcfe_benchmark(dev_specs, methods=ALL_METHODS, boot_reps=500)
    assert res["n_oracle_valid"] == 48
    assert res["n_oracle_excluded"] == 0
    m = res["metrics"]
    assert m["oracle_upper_bound"]["exact_cause_accuracy"] == 1.0
    assert m["vcfe_mvi"]["exact_cause_accuracy"] > m["symptom_heuristic"]["exact_cause_accuracy"]
    assert m["vcfe_mvi"]["exact_cause_accuracy"] > m["vcfe_no_causal_evidence"]["exact_cause_accuracy"]
    assert m["vcfe_mvi"]["false_confidence_rate"] <= 0.15
