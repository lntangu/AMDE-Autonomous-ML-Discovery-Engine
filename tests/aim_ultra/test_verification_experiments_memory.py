"""Tests for independent verification authority, experiment engine/stats, and continual knowledge store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amde.aim_ultra.contracts import (
    AuthorityRole,
    AuthorityViolationError,
    DataLeakageError,
    DataFingerprintSummary,
    EvidencePointer,
    ExperimentProtocolError,
    QualificationStatus,
    QuarantineBlockedError,
    ResourceBudget,
    SplitRole,
    TamperDetectedError,
    TestOutcome as RunOutcome,
    VerificationDecision,
    VerificationPolicy,
)
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.experiments import (
    AllOutcomeLedger,
    PreregisteredExperimentPlan,
    RunOutcomeRecord,
    apply_holm_bonferroni,
    bonett_wright_spearman_ci,
    check_regression_and_rollback,
    cluster_paired_comparison,
    evaluate_heldout_families,
    rao_scott_wilson_upper,
)
from amde.aim_ultra.ir import (
    AlgIRProgram,
    const_node,
    make_adam_like_program,
    make_sign_momentum_program,
    op_node,
    step_program_reference,
    OptimizerState,
    var_node,
)
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry, compute_psi
from amde.aim_ultra.verification import IndependentVerificationAuthority, independent_scalar_step


def test_independent_scalar_evaluator_covers_all_23_ops() -> None:
    """Exercise every single AlgIR operator across independent pure-Python scalar vs NumPy reference."""
    # Pack multiple ops into 3 valid bounded expressions across two programs
    p1 = AlgIRProgram(
        name="ops_a",
        m_expr=op_node(
            "add",
            op_node("neg", op_node("tanh", var_node("g"))),
            op_node("softsign", op_node("log1p_abs", op_node("abs", var_node("x")))),
        ),
        v_expr=op_node(
            "lerp",
            op_node("rsqrt_safe", op_node("square", var_node("g"))),
            op_node("exp_neg", op_node("sqrt_abs", var_node("prev_g"))),
            op_node("clip_unit", op_node("rms_norm", var_node("g"))),
        ),
        delta_expr=op_node(
            "clip_sym",
            op_node("div_pos", op_node("sign", var_node("m")), op_node("mean_abs", var_node("v"))),
            op_node("max", op_node("max_abs", var_node("g")), op_node("min", var_node("gn"), const_node(2.0))),
        ),
    )
    p2 = AlgIRProgram(
        name="ops_b",
        m_expr=op_node("sub", var_node("m"), op_node("mul", op_node("mean_dot", var_node("g"), var_node("prev_x")), var_node("g"))),
        v_expr=var_node("v"),
        delta_expr=var_node("m"),
    )
    rng = np.random.default_rng(19)
    for prog in (p1, p2):
        x = rng.normal(size=5)
        m = rng.normal(size=5)
        v = np.abs(rng.normal(size=5))
        pg = rng.normal(size=5)
        px = rng.normal(size=5)
        g = rng.normal(size=5)
        st = OptimizerState(x=x, m=m, v=v, prev_g=pg, prev_x=px, t=3)
        np_out = step_program_reference(prog, st, g, 0.03)
        ind_out = independent_scalar_step(
            prog.to_dict(include_metadata=False),
            x=x.tolist(), m=m.tolist(), v=v.tolist(), prev_g=pg.tolist(), prev_x=px.tolist(), grad=g.tolist(), t=3, lr=0.03
        )
        np.testing.assert_allclose(np_out.x, ind_out["x"], atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(np_out.m, ind_out["m"], atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(np_out.v, ind_out["v"], atol=1e-11, rtol=1e-9)


def test_independent_verification_authority_and_policy_separation(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    ledger = AppendOnlyEventLedger(tmp_path / "ledger.jsonl")
    policy = VerificationPolicy(property_test_trials=16, property_test_seed=99)
    auth = IndependentVerificationAuthority(policy, artifact_store=store, ledger=ledger)

    # Untrusted roles cannot modify verifier policy!
    for bad_role in (AuthorityRole.PROPOSER, AuthorityRole.LLM_ADAPTER, AuthorityRole.MODEL_TRAINER, AuthorityRole.CANDIDATE_RUNNER):
        with pytest.raises(AuthorityViolationError):
            auth.update_policy(VerificationPolicy(abs_tol=1e-2), role=bad_role)

    # Verify sign-momentum (has formal interval bound [-1, 1] on delta_expr!)
    prog = make_sign_momentum_program(0.9)
    rep = auth.verify_candidate(prog, use_isolated_worker=True, steps=8, lr=0.05)
    assert rep.decision == VerificationDecision.PASS, rep.failures
    assert rep.determinism_check_passed is True
    assert rep.independent_reference_passed is True
    assert rep.differential_check_passed is True
    assert rep.property_tests_passed is True
    assert rep.metamorphic_tests_passed is True
    assert rep.formal_bounds_summary["delta_expr_bound"] == [-1.0, 1.0]
    assert rep.max_ind_diff is not None and rep.max_ind_diff < 1e-10
    assert len(rep.evidence_pointers) == 1
    assert ledger.verify_chain(require_anchor=True)["valid"] is True

    # Detect candidate failing empirical baseline check
    bad_prog = make_adam_like_program()
    auth_emp = IndependentVerificationAuthority(VerificationPolicy(require_formal_bounds=False, require_replay_check=False))
    rep_fail = auth_emp.verify_candidate(bad_prog, use_isolated_worker=False, baseline_final_loss=0.0)
    assert rep_fail.decision == VerificationDecision.FAIL
    assert rep_fail.empirical_passed is False


def test_experiment_engine_anti_survival_bias_and_cluster_stats() -> None:
    fp = DataFingerprintSummary(
        dataset_id="d1",
        generator_family="fam_train",
        split_role=SplitRole.TRAIN,
        materialized_sha256="a" * 64,
        schema_sha256="b" * 64,
        ordering_sha256="c" * 64,
        n_rows=10,
    )
    # Family overlap rejected at preregistration!
    with pytest.raises(DataLeakageError):
        PreregisteredExperimentPlan(
            plan_id="bad",
            hypothesis_id="H0",
            hypothesis_statement="leak",
            primary_metric="loss",
            higher_is_better=False,
            arms=("base", "cand"),
            seeds=(1,),
            dataset_fingerprints=(fp,),
            train_families=("fam_x",),
            holdout_families=("fam_x",),
            evaluator_policy_hash="d" * 64,
            required_backend_id="aim_ultra.compiled_numpy.v2",
            compute_budget=ResourceBudget(),
        )

    plan = PreregisteredExperimentPlan(
        plan_id="exp_01",
        hypothesis_id="H1",
        hypothesis_statement="cand reduces loss",
        primary_metric="loss",
        higher_is_better=False,
        arms=("base", "cand"),
        seeds=(1, 2),
        dataset_fingerprints=(fp,),
        train_families=("fam_train",),
        holdout_families=("fam_ho",),
        evaluator_policy_hash="d" * 64,
        required_backend_id="aim_ultra.compiled_numpy.v2",
        compute_budget=ResourceBudget(),
        min_independent_clusters_for_qualification=10,
    )
    eledger = AllOutcomeLedger(plan, require_matched_backend=True)

    # Backend confound rejected!
    with pytest.raises(ExperimentProtocolError):
        eledger.record(
            RunOutcomeRecord(
                plan.plan_hash(), "bad_be", "base", 1, "c0", "fam_train", SplitRole.TRAIN,
                "wrong_backend", RunOutcome.PASSED, 0.5
            )
        )

    # 3 clusters only -> must be PILOT_INCONCLUSIVE (underpowered)! Plus 1 TIMEOUT + 1 FAILED retained!
    for i in range(3):
        eledger.record(RunOutcomeRecord(plan.plan_hash(), f"b_{i}", "base", 1, f"c{i}", "fam_ho", SplitRole.OOD_GENERATOR_HOLDOUT, plan.required_backend_id, RunOutcome.PASSED, 1.0))
        eledger.record(RunOutcomeRecord(plan.plan_hash(), f"c_{i}", "cand", 1, f"c{i}", "fam_ho", SplitRole.OOD_GENERATOR_HOLDOUT, plan.required_backend_id, RunOutcome.PASSED, 0.4))
    eledger.record(RunOutcomeRecord(plan.plan_hash(), "c_timeout", "cand", 2, "c0", "fam_ho", SplitRole.OOD_GENERATOR_HOLDOUT, plan.required_backend_id, RunOutcome.TIMEOUT, None, error_reason="wall_cap"))
    eledger.record(RunOutcomeRecord(plan.plan_hash(), "c_fail", "cand", 2, "c1", "fam_ho", SplitRole.OOD_GENERATOR_HOLDOUT, plan.required_backend_id, RunOutcome.FAILED, None, error_reason="diverged"))

    summary = eledger.summary_report()
    assert summary["outcome_counts"]["TIMEOUT"] == 1
    assert summary["outcome_counts"]["FAILED"] == 1
    assert summary["by_arm"]["cand"]["total_recorded"] == 5
    assert summary["by_arm"]["cand"]["completion_rate_over_all"] == pytest.approx(0.6)

    cmp_res = cluster_paired_comparison(eledger, "base", "cand", n_boot=400)
    assert cmp_res["underpowered_pilot"] is True
    assert cmp_res["status"] == QualificationStatus.PILOT_INCONCLUSIVE.value

    ho = evaluate_heldout_families(eledger)
    assert ho["total_holdout_runs"] == 8

    # Stats helpers
    holm = apply_holm_bonferroni([0.01, 0.04, 0.20])
    assert holm[0]["reject_null"] is True and holm[2]["reject_null"] is False
    bw = bonett_wright_spearman_ci([1, 2, 3, 4, 5, 6], [2, 3, 5, 6, 8, 9])
    assert bw["rho"] is not None and bw["rho"] > 0.9
    upper = rao_scott_wilson_upper(1, 50, [10, 10, 10, 10, 10], icc=0.05)
    assert 0.0 < upper < 0.2
    assert check_regression_and_rollback(1.0, 1.5, higher_is_better=False)["action"] == "ROLLBACK"


def test_continual_memory_ledger_verification_quarantine_contradiction_and_rollback(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    ledger = AppendOnlyEventLedger(tmp_path / "ledger.jsonl")
    mem = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)

    # 1. Untrusted LLM output without evidence -> QUARANTINED (never ground truth!)
    q = mem.ingest(
        KnowledgeEntry(
            entry_id="llm_guess",
            kind="verified_fact",
            key="best_lr",
            value=0.99,
            source_role=AuthorityRole.LLM_ADAPTER,
            split_role=SplitRole.TRAIN,
            generator_family="fam1",
            verified=True,
            evidence_pointer=None,
        )
    )
    assert q["status"] == "QUARANTINED"
    assert len(mem.verified_entries()) == 0

    # 2. Forged ledger pointer -> REJECTED (closes AIM V3 RR-10!)
    art = store.put_json({"metric": 0.25})
    ev = ledger.append("FACT", {"artifact_sha256": art}, actor_role=AuthorityRole.VERIFIER)
    forged_ptr = EvidencePointer(art, "fact", "forged", ledger_seq=ev["seq"], ledger_event_sha256="f" * 64)
    with pytest.raises(TamperDetectedError):
        mem.ingest(
            KnowledgeEntry(
                "forged_1", "verified_fact", "loss", 0.25, AuthorityRole.VERIFIER,
                SplitRole.TRAIN, "fam1", True, "a" * 64, forged_ptr
            )
        )

    # 3. Valid verified ingest + dedup + contradiction + snapshot rollback!
    valid_ptr = EvidencePointer(art, "fact", "ok", ledger_seq=ev["seq"], ledger_event_sha256=ev["event_sha256"])
    e_ok = KnowledgeEntry(
        "ok_1", "trajectory_success", "loss", 0.25, AuthorityRole.VERIFIER,
        SplitRole.TRAIN, "fam1", True, "a" * 64, valid_ptr
    )
    assert mem.ingest(e_ok)["status"] == "INGESTED"
    assert mem.ingest(e_ok)["status"] == "DUPLICATE_SKIPPED"
    snap = mem.snapshot("s0")

    # Contradicting entry routed to quarantine
    e_contra = KnowledgeEntry(
        "contra_1", "trajectory_success", "loss", 9.99, AuthorityRole.VERIFIER,
        SplitRole.TRAIN, "fam1", True, "a" * 64, valid_ptr
    )
    assert mem.ingest(e_contra)["status"] == "QUARANTINED_CONTRADICTION"
    assert len(mem.contradictions()) == 1

    # Sealed holdout entry with its own bound artifact/ledger event: allowed in verified memory but BLOCKED from training export!
    art_ho = store.put_json({"metric": 0.1, "split": "sealed_holdout"})
    ev_ho = ledger.append("FACT_HO", {"artifact_sha256": art_ho}, actor_role=AuthorityRole.HOLDOUT_CUSTODIAN)
    ptr_ho = EvidencePointer(art_ho, "fact", "ho", ledger_seq=ev_ho["seq"], ledger_event_sha256=ev_ho["event_sha256"])
    e_ho = KnowledgeEntry(
        "ho_1", "verified_fact", "ho_loss", 0.1, AuthorityRole.HOLDOUT_CUSTODIAN,
        SplitRole.SEALED_HOLDOUT, "fam_ho", True, "b" * 64, ptr_ho
    )
    assert mem.ingest(e_ho)["status"] == "INGESTED"
    train_batch = mem.export_training_records()
    assert [e.entry_id for e in train_batch] == ["ok_1"]
    with pytest.raises(DataLeakageError):
        mem.assert_no_holdout_in_training_batch([e_ho])
    with pytest.raises(QuarantineBlockedError):
        mem.assert_no_holdout_in_training_batch([KnowledgeEntry("u", "verified_fact", "k", 1, AuthorityRole.LLM_ADAPTER, SplitRole.TRAIN, "f", False)])

    # Full atomic rollback restores dedup keys, contradictions, quarantine, and entries!
    mem.rollback_to_snapshot(snap.snapshot_id)
    assert [e.entry_id for e in mem.verified_entries()] == ["ok_1"]
    assert len(mem.contradictions()) == 0
    assert mem.ingest(e_ok)["status"] == "DUPLICATE_SKIPPED"

    # Drift & forgetting monitors
    assert compute_psi([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx(0.0, abs=1e-6)
    assert compute_psi([1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15, 16, 17]) > 0.2
    mem.set_anchors({"task_a": 0.9})
    assert mem.check_forgetting({"task_a": 0.8}, max_allowed_drop=0.05)["forgetting_detected"] is True
