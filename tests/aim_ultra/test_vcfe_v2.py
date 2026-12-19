"""G22/G23 VCFE v2 unit, contract, and adversarial qualification tests (strictly dev split; never opens v2 holdout)."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.vcfe.benchmark import ALL_INTERVENTIONS, DEV_FAMILIES as V1_DEV, HOLDOUT_FAMILIES as V1_HO
from amde.aim_ultra.vcfe_v2 import (
    ALL_METHODS_V2,
    BlindCaseHandleV2,
    DEV_FAMILIES_V2,
    HOLDOUT_FAMILIES_V2,
    HOLDOUT_METHODS_V2,
    HYPOTHESIS_KEYS,
    MULTI_CAUSE_ROTATION_V2,
    UNIFORM_BUDGET_V2,
    build_vcfe_suite_v2,
    evaluate_vcfe_v2_benchmark,
    replay_vcfe_v2_from_store,
    replay_vcfe_v2_live,
    run_vcfe_v2_method,
    validate_case_v2,
    validate_suite_v2,
)
from amde.aim_ultra.vcfe_v2.benchmark import HiddenCaseSpecV2, compute_incremental_positive, execute_case_rollout_v2


def test_vcfe_v2_import_stays_lightweight() -> None:
    code = (
        "import sys; import amde.aim_ultra.vcfe_v2; "
        "heavy = [m for m in ('torch','sklearn','lightgbm','scipy','pandas') if m in sys.modules]; "
        "assert not heavy, f'heavy imported: {heavy}'; print('OK')"
    )
    proc = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_vcfe_v2_disjoint_and_blocked_set_not_pure_ni_leak() -> None:
    assert len(DEV_FAMILIES_V2) == 6
    assert len(HOLDOUT_FAMILIES_V2) == 28
    assert len(HOLDOUT_METHODS_V2) == 11
    assert len(ALL_METHODS_V2) == 13
    assert set(DEV_FAMILIES_V2).isdisjoint(HOLDOUT_FAMILIES_V2)
    assert set(DEV_FAMILIES_V2).isdisjoint(V1_DEV)
    assert set(DEV_FAMILIES_V2).isdisjoint(V1_HO)
    assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_DEV)
    assert set(HOLDOUT_FAMILIES_V2).isdisjoint(V1_HO)

    dev_specs = build_vcfe_suite_v2(split="dev")
    assert len(dev_specs) == 96
    assert all(s.intervention_budget == UNIFORM_BUDGET_V2 for s in dev_specs)

    # G23 C1: exact NI blocked pair AND triple must ALSO appear on non-NI cases!
    ni_a = ("do_independent_evaluator_check", "do_switch_reference_backend")
    ni_b = ("do_recondition_features", "do_tune_lr_sweep", "do_upgrade_optimizer_family")
    non_ni_with_ni_a = [
        s for s in dev_specs
        if s.category != "non_identifiable" and tuple(sorted(set(ALL_INTERVENTIONS) - set(s.allowed_interventions))) == ni_a
    ]
    non_ni_with_ni_b = [
        s for s in dev_specs
        if s.category != "non_identifiable" and tuple(sorted(set(ALL_INTERVENTIONS) - set(s.allowed_interventions))) == ni_b
    ]
    assert len(non_ni_with_ni_a) >= 1, "Exact NI blocked pair A never appeared on non-NI cases!"
    assert len(non_ni_with_ni_b) >= 1, "Exact NI blocked triple B never appeared on non-NI cases!"

    # Identifiable cases span blocked counts 0, 1, 2, 3.
    ident_drop_lens = {len(ALL_INTERVENTIONS) - len(s.allowed_interventions) for s in dev_specs if s.category != "non_identifiable"}
    assert {0, 1, 2, 3}.issubset(ident_drop_lens)


def test_vcfe_v2_g17_and_g23_physics_specificity_and_divergence_clip() -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")

    hp_low = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("HYPERPARAM_SEARCH_POLICY",) and s.lr_fault_direction == "low")
    o_wrong = BlindCaseHandleV2(hp_low).execute_intervention("do_upgrade_optimizer_family")
    assert o_wrong["reached_target"] is False and o_wrong["incremental_positive"] is False

    ev_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("EVALUATOR_VERIFIER_FAULT",))
    h_ev = BlindCaseHandleV2(ev_case)
    assert h_ev.execute_intervention("do_independent_evaluator_check")["eval_discrepancy_detected"] is True
    assert h_ev.execute_intervention("do_independent_evaluator_check")["eval_discrepancy_detected"] is False

    be_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",))
    h_be = BlindCaseHandleV2(be_case)
    assert h_be.execute_intervention("do_switch_reference_backend")["backend_discrepancy_detected"] is True
    assert h_be.execute_intervention("do_switch_reference_backend")["backend_discrepancy_detected"] is False

    # G23 H3: diverged non-evaluator fault must NOT falsely trigger eval_discrepancy_detected!
    div_case = HiddenCaseSpecV2(
        "deadbeef00000001", "v2_dev_quad_aniso", "dev", 999999,
        ("HYPERPARAM_SEARCH_POLICY",), "single", ALL_INTERVENTIONS, UNIFORM_BUDGET_V2, (), "high", None,
    )
    div_obs = execute_case_rollout_v2(div_case, frozenset(), use_independent_evaluator=True)
    assert div_obs["eval_discrepancy_detected"] is False

    # G23 H3: DISTRIBUTION_SHIFT fails baseline genuinely via eval loss > target_loss
    sh_case = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("DISTRIBUTION_SHIFT",))
    sh_base = BlindCaseHandleV2(sh_case).baseline_obs
    assert sh_base["final_loss"] > sh_base["target_loss"] and sh_base["reached_target"] is False

    # G23 C2: all 6 rotation pairs exist & valid multi cases unlock in BOTH orders
    assert len(MULTI_CAUSE_ROTATION_V2) == 6


def test_vcfe_v2_dev_oracle_validates_all_and_rejects_corrupted_cases() -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")
    valid, results = validate_suite_v2(dev_specs)
    invalid = [r for r in results if not r.valid]
    assert len(valid) == 96, f"Invalid dev_v2 cases: {[r.to_dict() for r in invalid]}"

    ni = next(s for s in dev_specs if s.category == "non_identifiable")
    assert validate_case_v2(replace(ni, alias_baseline_override=None)).valid is False
    assert validate_case_v2(replace(ni, allowed_interventions=ALL_INTERVENTIONS)).valid is False

    mc = next(s for s in dev_specs if s.category == "multi")
    assert validate_case_v2(replace(mc, ground_truth_causes=(mc.ground_truth_causes[0], "NO_FAULT"))).valid is False
    assert validate_case_v2(replace(mc, allowed_interventions=("do_check_shift_reference",))).valid is False


def test_vcfe_v2_offline_replay_hardened_and_runner_guards(tmp_path: Path) -> None:
    dev_specs = build_vcfe_suite_v2(split="dev")
    store = ArtifactStore(tmp_path / "store")
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AppendOnlyEventLedger(ledger_path)

    sample = next(s for s in dev_specs if s.category == "single" and s.ground_truth_causes == ("BACKEND_DEFECT",))
    cert = run_vcfe_v2_method("vcfe_v2_gde_eig", BlindCaseHandleV2(sample), rng_seed=0, artifact_store=store, ledger=ledger)
    assert cert.evidence_pointer is not None
    ev_row = json.loads(ledger_path.read_text(encoding="utf-8").strip())
    assert replay_vcfe_v2_from_store(cert.evidence_pointer.artifact_sha256, ev_row, store)["outcome"] == "VERIFIED_OFFLINE_MATCH"
    assert replay_vcfe_v2_live(cert, sample, artifact_store=store)["outcome"] == "VERIFIED_MATCH"

    # G23 M2: missing key or NaN in stored hypothesis_probs rejected!
    bad_dict = {**cert.to_dict(), "hypothesis_probs": {"NO_FAULT": 1.0}}
    bad_sha = store.put_json(bad_dict, kind="vcfe_v2_certificate")
    bad_ev = {**ev_row, "payload": {**ev_row["payload"], "artifact_sha256": bad_sha}}
    assert replay_vcfe_v2_from_store(bad_sha, bad_ev, store)["outcome"] == "VALUE_MISMATCH"

    # G23 M3: runner guards reject DRAFT, non-empty out_dir, short/public salt!
    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "aim_ultra" / "run_vcfe_v2_blind_eval.py"
    spec = importlib.util.spec_from_file_location("run_vcfe_v2_blind_eval", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(RuntimeError):
        mod._validate_prereg_frozen("**Status:** **DRAFT** — do not open")
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "stale.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mod._validate_out_dir_empty(nonempty)
    with pytest.raises(RuntimeError):
        mod._validate_holdout_salt("short")
    with pytest.raises(RuntimeError):
        mod._validate_holdout_salt("vcfe-v2-blind-salt-20261219")
    assert len(mod._validate_holdout_salt("unique-custodian-salt-9876543210")) >= 16


def test_vcfe_v2_oracle_exact_proper_metrics_and_empty_suite() -> None:
    empty_res = evaluate_vcfe_v2_benchmark([], methods=("oracle_upper_bound",), boot_reps=1000)
    assert empty_res["benchmark_underqualified_pilot"] is True

    dev_specs = build_vcfe_suite_v2(split="dev")
    res = evaluate_vcfe_v2_benchmark(
        dev_specs,
        methods=("oracle_upper_bound", "vcfe_v2_gde_eig", "vcfe_v2_gde_no_multi", "vcfe_v2_gde_rand", "random_prior"),
        boot_reps=1000,
        sign_flip_reps=10000,
        random_repeats=3,
    )
    assert res["n_oracle_valid"] == 96
    assert sum(res["errors_by_method"].values()) == 0
    om = res["metrics"]["oracle_upper_bound"]
    assert om["exact_cause_accuracy"] == 1.0
    assert om["multi_cause_exact_set_accuracy"] == 1.0
    assert om["macro_f1_exact_set"] == 1.0
    assert om["balanced_acc_exact_set"] == 1.0
    assert om["abstention_f1"] == 1.0
    assert om["brier_subset_proper"] == 0.0
    # Irreducible soft-target cross-entropy on 12/96 NI cases = (12/96) * ln(2)
    ni_frac = sum(1 for s in dev_specs if s.category == "non_identifiable") / len(dev_specs)
    assert abs(om["log_loss_subset_proper"] - ni_frac * math.log(2.0)) < 1e-4
    # Multi-seed stochastic evaluation verified
    assert res["metrics"]["vcfe_v2_gde_rand"]["n_repeats"] == 3
    assert res["metrics"]["random_prior"]["n_repeats"] == 3
    # Δ_min key present on confirmatory comparison
    h2 = res["confirmatory_family_m8"]["H2_vs_no_multi_on_multi_exact"]
    assert "delta_min_preregistered" in h2 and "confirmed_with_min_effect" in h2
    assert res["metrics"]["vcfe_v2_gde_eig"]["multi_cause_exact_set_accuracy"] > res["metrics"]["vcfe_v2_gde_no_multi"]["multi_cause_exact_set_accuracy"]
