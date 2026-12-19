"""G22/G23 VCFE v2 unit, contract, and adversarial qualification tests (strictly dev split; never opens v2 holdout)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.contracts import AuthorityRole, HoldoutAccessError
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.vcfe.benchmark import ALL_INTERVENTIONS, DEV_FAMILIES as V1_DEV, HOLDOUT_FAMILIES as V1_HO
from amde.aim_ultra.vcfe_v2 import (
    ALL_METHODS_V2,
    BlindCaseHandleV2,
    DEV_FAMILIES_V2,
    HOLDOUT_FAMILIES_V2,
    HYPOTHESIS_KEYS,
    UNIFORM_BUDGET_V2,
    build_vcfe_suite_v2,
    evaluate_vcfe_v2_benchmark,
    replay_vcfe_v2_from_store,
    replay_vcfe_v2_live,
    run_vcfe_v2_method,
    validate_case_v2,
    validate_suite_v2,
)
from amde.aim_ultra.vcfe_v2.benchmark import execute_case_rollout_v2


def test_vcfe_v2_import_stays_lightweight() -> None:
    code = (
        "import sys; import amde.aim_ultra.vcfe_v2; "
        "heavy = [m for m in ('torch','sklearn','lightgbm','scipy','pandas') if m in sys.modules]; "
        "assert not heavy, f'heavy imported: {heavy}'; print('OK')"
    )
    proc = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_vcfe_v2_disjoint_from_v1_and_anti_shortcut_hygiene() -> None:
    assert len(DEV_FAMILIES_V2) == 6
    assert len(HOLDOUT_FAMILIES_V2) == 28
    assert set(DEV_FAMILIES_V2).isdisjoint(HOLDOUT_FAMILIES_V2)
    assert set(DEV_FAMILIES_V2).isdisjoint(V1_DEV)
    assert set(DEV_FAMILIES_V2).isdisjoint(V1_HO)
    assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_DEV)
    assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_HO)

    dev_specs = build_vcfe_suite_v2(split="dev")
    assert len(dev_specs) == 96
    # Every case has uniform budget B=4 (eliminates v1 budget==2 NI leak!)
    assert all(s.intervention_budget == UNIFORM_BUDGET_V2 for s in dev_specs)
    # Identifiable cases include decoy blocked probes (eliminates len(blocked_causes)>=1 shortcut!)
    ident_with_blocked = [s for s in dev_specs if s.category != "non_identifiable" and len(s.allowed_interventions) < len(ALL_INTERVENTIONS)]
    assert len(ident_with_blocked) >= 12
    # Allowed menu order is NOT identical canonical tuple across all cases
    menus = {s.allowed_interventions for s in dev_specs if len(s.allowed_interventions) == len(ALL_INTERVENTIONS)}
    assert len(menus) > 5
    # Zero label leak in opaque case tokens & public attributes
    for s in dev_specs:
        assert len(s.case_token) == 16 and all(ch in "0123456789abcdef" for ch in s.case_token)
        h = BlindCaseHandleV2(s)
        for attr in dir(h):
            if not attr.startswith("_"):
                assert not any(tok in attr for tok in ("ground_truth", "family", "category", "twin", "seed", "alias"))
        for k in h.baseline_obs:
            assert not any(tok in k for tok in ("cause", "label", "family", "ground_truth", "alias"))


def test_vcfe_v2_g17_fixes_specificity_incremental_and_no_repeat_discrepancy() -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")

    # G17 #2: do_upgrade_optimizer_family must NOT resolve HYPERPARAM_SEARCH_POLICY (low)!
    hp_low = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("HYPERPARAM_SEARCH_POLICY",) and s.lr_fault_direction == "low")
    h_hp = BlindCaseHandleV2(hp_low)
    o_wrong = h_hp.execute_intervention("do_upgrade_optimizer_family")
    assert o_wrong["reached_target"] is False
    assert o_wrong["incremental_positive"] is False

    # G17 #4: calling evaluator check or backend check TWICE must return False on call 2!
    ev_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("EVALUATOR_VERIFIER_FAULT",))
    h_ev = BlindCaseHandleV2(ev_case)
    assert h_ev.execute_intervention("do_independent_evaluator_check")["eval_discrepancy_detected"] is True
    assert h_ev.execute_intervention("do_independent_evaluator_check")["eval_discrepancy_detected"] is False

    be_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",))
    h_be = BlindCaseHandleV2(be_case)
    assert h_be.execute_intervention("do_switch_reference_backend")["backend_discrepancy_detected"] is True
    assert h_be.execute_intervention("do_switch_reference_backend")["backend_discrepancy_detected"] is False

    # G17 #5: DISTRIBUTION_SHIFT fails baseline genuinely via eval loss > target_loss (NOT hidden flag!)
    sh_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("DISTRIBUTION_SHIFT",))
    sh_base = BlindCaseHandleV2(sh_case).baseline_obs
    assert sh_base["final_loss"] > sh_base["target_loss"]
    assert sh_base["reached_target"] is False

    # G17 #3: incremental signal after partial fix on multi-cause must NOT falsely flag unrelated probe!
    mc_case = next(s for s in dev_specs if s.category == "multi" and s.ground_truth_causes == ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"))
    h_mc = BlindCaseHandleV2(mc_case)
    o1 = h_mc.execute_intervention("do_clean_state_reset")
    assert o1["incremental_positive"] is True
    assert o1["reached_target"] is False
    o_irrel = h_mc.execute_intervention("do_recondition_features")
    assert o_irrel["incremental_positive"] is False
    assert o_irrel["reached_target"] is False


def test_vcfe_v2_dev_oracle_validates_all_and_dual_ni_check_rejects_leaky_twins() -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")
    valid, results = validate_suite_v2(dev_specs)
    invalid = [r for r in results if not r.valid]
    assert len(valid) == 96, f"Invalid dev_v2 cases: {[r.to_dict() for r in invalid]}"

    # Removing alias_baseline_override makes NI twin distinguishable -> oracle MUST reject!
    ni = next(s for s in dev_specs if s.category == "non_identifiable")
    leaky_ni = replace(ni, alias_baseline_override=None)
    vr = validate_case_v2(leaky_ni)
    assert vr.valid is False
    assert vr.baseline_obs_match is False or (vr.action_signature_mismatches or 0) > 0

    # Allowing distinguishing probe on NI twin -> oracle MUST reject!
    dist_ni = replace(ni, allowed_interventions=ALL_INTERVENTIONS)
    vr2 = validate_case_v2(dist_ni)
    assert vr2.valid is False
    assert (vr2.action_signature_mismatches or 0) > 0

    # Multi-cause with redundant NO_FAULT -> oracle MUST reject!
    mc = next(s for s in dev_specs if s.category == "multi")
    bad_mc = replace(mc, ground_truth_causes=(mc.ground_truth_causes[0], "NO_FAULT"))
    assert validate_case_v2(bad_mc).valid is False


def test_vcfe_v2_simplex_no_blocked_shortcut_and_offline_replay(tmp_path: Path) -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")
    store = ArtifactStore(tmp_path / "persisted_store")
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AppendOnlyEventLedger(ledger_path)

    # Identifiable case with 2 decoy blocked probes MUST NOT blindly abstain if real fault is hit!
    decoy_case = next(
        s for s in dev_specs
        if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",) and len(s.allowed_interventions) < len(ALL_INTERVENTIONS)
    )
    cert = run_vcfe_v2_method("vcfe_v2_gde_eig", BlindCaseHandleV2(decoy_case), rng_seed=0, artifact_store=store, ledger=ledger)
    assert cert.evidence_pointer is not None
    assert abs(sum(cert.hypothesis_probs.values()) - 1.0) <= 1e-3
    assert set(cert.hypothesis_probs.keys()) == set(HYPOTHESIS_KEYS)
    assert cert.predicted_causes == ("BACKEND_DEFECT",)
    assert cert.abstained is False

    # Offline replay strictly from persisted store + ledger (ZERO re-execution of VCFE!)
    events = ledger.verify_chain(require_anchor=True)
    assert events["valid"] is True and events["count"] == 1
    ev_row = json.loads(ledger_path.read_text(encoding="utf-8").strip())
    off = replay_vcfe_v2_from_store(cert.evidence_pointer.artifact_sha256, ev_row, store)
    assert off["outcome"] == "VERIFIED_OFFLINE_MATCH"

    # Live replay parity & tamper detection
    live = replay_vcfe_v2_live(cert, decoy_case, artifact_store=store)
    assert live["outcome"] == "VERIFIED_MATCH"
    if cert.probes:
        bad = replace(cert, probes=(replace(cert.probes[0], observed_y1_signal=not cert.probes[0].observed_y1_signal),) + cert.probes[1:])
        assert replay_vcfe_v2_live(bad, decoy_case, artifact_store=store)["outcome"] == "VALUE_MISMATCH"

    # Tampered ledger artifact SHA caught by offline replay
    bad_ev = {**ev_row, "payload": {**ev_row["payload"], "case_token": "deadbeefdeadbeef"}}
    assert replay_vcfe_v2_from_store(cert.evidence_pointer.artifact_sha256, bad_ev, store)["outcome"] == "VALUE_MISMATCH"


def test_vcfe_v2_budget_disallowed_and_oracle_upper_bound_exact_1() -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")
    ni = next(s for s in dev_specs if s.category == "non_identifiable")
    disallowed = next(a for a in ALL_INTERVENTIONS if a not in ni.allowed_interventions)
    h = BlindCaseHandleV2(ni)
    with pytest.raises(PermissionError):
        h.execute_intervention(disallowed)
    for a in ni.allowed_interventions[: ni.intervention_budget]:
        h.execute_intervention(a)
    with pytest.raises(RuntimeError):
        h.execute_intervention(ni.allowed_interventions[-1])

    res = evaluate_vcfe_v2_benchmark(dev_specs, methods=("oracle_upper_bound", "vcfe_v2_gde_eig", "vcfe_v2_gde_no_multi"), boot_reps=1000, sign_flip_reps=10000)
    assert res["n_oracle_valid"] == 96
    assert sum(res["errors_by_method"].values()) == 0
    om = res["metrics"]["oracle_upper_bound"]
    assert om["exact_cause_accuracy"] == 1.0
    assert om["multi_cause_exact_set_accuracy"] == 1.0
    assert om["macro_f1_exact_set"] == 1.0
    assert om["balanced_acc_exact_set"] == 1.0
    assert om["abstention_f1"] == 1.0
    assert om["brier_subset_proper"] == 0.0
    assert om["log_loss_subset_proper"] == 0.0

    # VCFE v2 GDE strictly beats single-cause ablation on multi-cause exact-set accuracy on dev!
    assert res["metrics"]["vcfe_v2_gde_eig"]["multi_cause_exact_set_accuracy"] > res["metrics"]["vcfe_v2_gde_no_multi"]["multi_cause_exact_set_accuracy"]
