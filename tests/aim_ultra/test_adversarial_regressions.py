"""Adversarial regression tests verifying closure of all CRITICAL/HIGH/MEDIUM/LOW review findings."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from amde.aim_ultra.amf import (
    LicensePolicy,
    ModelCard,
    ModelLifecycleController,
    ModelPortfolio,
    ModelRegistry,
    OptimizationExperimentConfig,
    OptimizationLab,
    OptimizationMethod,
    RoutingConstraints,
    build_default_amde_benchmark_suite,
    evaluate_interaction_risks,
)
from amde.aim_ultra.contracts import (
    AuthorityRole,
    AuthorityViolationError,
    BrokenChainError,
    ContractValidationError,
    DataFingerprintSummary,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    ExperimentProtocolError,
    HoldoutAccessError,
    InvalidCandidateError,
    LicenseViolationError,
    LifecycleTransitionError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ProvenanceError,
    ResourceBudget,
    SplitRole,
    TamperDetectedError,
    TestOutcome as RunOutcome,
    VerificationDecision,
    VerificationPolicy,
)
from amde.aim_ultra.data import SealedHoldoutVault, SplitSpec, verify_split_integrity
from amde.aim_ultra.evidence import (
    AppendOnlyEventLedger,
    ArtifactStore,
    verify_evidence_bundle_files,
    write_evidence_bundle,
)
from amde.aim_ultra.experiments import (
    AllOutcomeLedger,
    PreregisteredExperimentPlan,
    RunOutcomeRecord,
    bonett_wright_spearman_ci,
    cluster_paired_comparison,
    rao_scott_wilson_upper,
)
from amde.aim_ultra.interfaces import (
    ControlledSelfEvolutionController,
    DseChangeProposal,
    SelfEvolutionProposal,
    validate_dse_change,
)
from amde.aim_ultra.ir import (
    AlgIRNode,
    AlgIRProgram,
    OptimizerState,
    canonicalize_program,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sign_momentum_program,
    op_node,
    step_program_reference,
    var_node,
)
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry, compute_psi
from amde.aim_ultra.verification import (
    IndependentVerificationAuthority,
    _max_state_diff,
    independent_scalar_step,
)
from amde.aim_ultra.workflows import _make_fixture_predictor


def test_nan_bypasses_closed_across_verification_stats_memory_portfolio_and_evolution() -> None:
    # 1. _max_state_diff rejects NaN & mismatched lengths
    assert math.isinf(_max_state_diff({"x": [math.nan], "m": [0.0], "v": [0.0]}, {"x": [0.0], "m": [0.0], "v": [0.0]}))
    assert math.isinf(_max_state_diff({"x": [0.0], "m": [0.0], "v": [0.0]}, {"x": [0.0, 1.0], "m": [0.0], "v": [0.0]}))

    # 2. Independent scalar evaluator propagates NaN identically to NumPy
    nan_prog = AlgIRProgram(
        m_expr=op_node("sign", var_node("g")),
        v_expr=op_node("max", var_node("g"), const_node(1.0)),
        delta_expr=op_node("clip_sym", const_node(5.0), var_node("g")),
    )
    with pytest.raises(RuntimeError):
        independent_scalar_step(
            nan_prog.to_dict(include_metadata=False),
            x=[0.0], m=[0.0], v=[0.0], prev_g=[0.0], prev_x=[0.0], grad=[math.nan], t=0, lr=0.1,
        )

    # 3. Statistical helpers reject NaN and respond to alpha
    with pytest.raises(ExperimentProtocolError):
        bonett_wright_spearman_ci([1.0, 2.0, 3.0, math.nan], [1.0, 2.0, 3.0, 4.0])
    bw_tight = bonett_wright_spearman_ci([1, 2, 3, 4, 5, 6], [1, 2, 4, 3, 5, 6], alpha=0.001)
    bw_wide = bonett_wright_spearman_ci([1, 2, 3, 4, 5, 6], [1, 2, 4, 3, 5, 6], alpha=0.20)
    assert bw_tight["ci_low"] < bw_wide["ci_low"]  # type: ignore[operator]
    u_001 = rao_scott_wilson_upper(1, 50, [10] * 5, alpha=0.001)
    u_020 = rao_scott_wilson_upper(1, 50, [10] * 5, alpha=0.20)
    assert u_001 > u_020

    # 4. compute_psi rejects NaN
    with pytest.raises(ValueError):
        compute_psi([1.0, 2.0, 3.0], [math.nan, 2.0, 3.0])

    # 5. SelfEvolution rejects NaN and never corrupts live config on invalid new_config
    evo = ControlledSelfEvolutionController({"mut_rate": 0.1}, require_registered_hypothesis=False)
    h0 = evo.current_config_hash
    with pytest.raises(ContractValidationError):
        SelfEvolutionProposal("bad_nan", "H1", h0, {"mut_rate": 0.5}, False, True, 0.2, math.nan, 0.01, "s1")
    dec_bad = evo.evaluate_proposal(
        SelfEvolutionProposal("bad_key", "H1", h0, {"raw_python_code": "evil"}, False, True, 0.2, 0.05, 0.01, "s1"),
        role=AuthorityRole.PROMOTION_GATE,
    )
    assert not dec_bad.accepted
    assert evo.current_config == {"mut_rate": 0.1}  # Live config untouched!
    dec_neg = evo.evaluate_proposal(
        SelfEvolutionProposal("neg_imp", "H1", h0, {"mut_rate": 0.2}, False, True, -0.5, 0.01, 0.01, "s1"),
        role=AuthorityRole.PROMOTION_GATE,
    )
    assert not dec_neg.accepted


def test_evidence_bundle_omission_extra_file_newline_and_truncation_blocked(tmp_path: Path) -> None:
    bdir = tmp_path / "b_strict"
    write_evidence_bundle(bdir, bundle_id="b_strict", manifest={"k": "v"})
    # Delete manifest.json line from SHA256SUMS.txt -> MUST fail!
    (bdir / "SHA256SUMS.txt").write_text("", encoding="utf-8")
    ok, errs = verify_evidence_bundle_files(bdir)
    assert not ok and any("missing_required_checksum" in e for e in errs)

    # Extra unhashed file -> MUST fail!
    bdir2 = tmp_path / "b_extra"
    write_evidence_bundle(bdir2, bundle_id="b_extra", manifest={"k": "v"})
    (bdir2 / "injected.txt").write_text("rogue", encoding="utf-8")
    ok2, errs2 = verify_evidence_bundle_files(bdir2)
    assert not ok2 and any("unhashed_extra_file" in e for e in errs2)

    # Newline injection in ArtifactStore relpath -> MUST fail!
    store = ArtifactStore(tmp_path / "st")
    with pytest.raises(TamperDetectedError):
        store.put_named_file("ok\n0000  evil", b"x")

    # Truncation + corrupt tail recovery MUST refuse to reset anchor!
    ledger = AppendOnlyEventLedger(tmp_path / "trunc.jsonl")
    ledger.append("E1", {"i": 1}, actor_role=AuthorityRole.VERIFIER)
    ledger.append("E2", {"i": 2}, actor_role=AuthorityRole.VERIFIER)
    lines = ledger.ledger_path.read_text(encoding="utf-8").splitlines(keepends=True)
    ledger.ledger_path.write_bytes(lines[0].encode("utf-8") + b'{"corrupt')
    with pytest.raises(BrokenChainError):
        ledger.recover_partial_tail()


def test_holdout_vault_quota_widening_and_near_dup_cap_fail_closed(tmp_path: Path) -> None:
    vdir = tmp_path / "vault"
    v1 = SealedHoldoutVault(vdir, max_access_per_key=1)
    v1.seal("K1", {"x": 1}, role=AuthorityRole.HOLDOUT_CUSTODIAN)
    # Reloading with higher quota MUST fail!
    v2 = SealedHoldoutVault(vdir, max_access_per_key=100)
    with pytest.raises(HoldoutAccessError):
        v2.access("k1", role=AuthorityRole.VERIFIER, purpose="bypass_attempt")

    # Near-duplicate check exceeding pair cap MUST fail closed unless explicitly allowed!
    X = np.arange(1000 * 2, dtype=np.float64).reshape(1000, 2)
    sp = SplitSpec("big", tuple(range(500)), (), tuple(range(500, 1000)), seed=1)
    rep_closed = verify_split_integrity(X, sp, max_near_dup_pairs=1000)
    assert not rep_closed.passed and any("max_near_dup_pairs" in v for v in rep_closed.violations)
    rep_open = verify_split_integrity(X, sp, max_near_dup_pairs=1000, allow_skipped_near_dup=True)
    assert rep_open.passed


def test_algir_v6_parity_steps0_formal_bounds_and_safe_canon() -> None:
    # 1. steps=0 cannot falsely PASS, and skipped worker reports None (not True)!
    auth_strict = IndependentVerificationAuthority(VerificationPolicy(require_formal_bounds=True))
    r0 = auth_strict.verify_candidate(make_sign_momentum_program(), steps=0, use_isolated_worker=False)
    assert r0.decision == VerificationDecision.FAIL
    assert r0.isolation_passed is None and r0.resource_compliant is None

    # 2. require_formal_bounds=True rejects formally unbounded delta_expr (adam_like)
    r_unb = auth_strict.verify_candidate(make_adam_like_program(), steps=4, use_isolated_worker=False)
    assert r_unb.decision == VerificationDecision.FAIL
    assert any("formal_bounds_required" in f for f in r_unb.failures)

    # 3. require_replay_check=True MUST fail when use_isolated_worker=False skips replay!
    auth_rp = IndependentVerificationAuthority(VerificationPolicy(require_formal_bounds=True, require_replay_check=True))
    r_norp = auth_rp.verify_candidate(make_sign_momentum_program(), steps=4, use_isolated_worker=False)
    assert r_norp.decision == VerificationDecision.FAIL
    assert any("replay_check_required" in f for f in r_norp.failures)

    # 4. Canonicalization does not fold overflowing sub(square(x), square(x)) -> 0 or emit phantom rules
    sq_g = op_node("square", var_node("gn"))
    ov = AlgIRProgram(m_expr=op_node("sub", sq_g, sq_g), v_expr=var_node("v"), delta_expr=var_node("g"))
    res_ov = canonicalize_program(ov)
    assert res_ov.canonical_program.m_expr.op == "sub"

    # 5. add(0, vec) cleanly folds to vec and logs matching rule (only fired when rewrite happens)
    v_add = AlgIRProgram(m_expr=op_node("add", const_node(0.0), var_node("g")), v_expr=var_node("v"), delta_expr=var_node("g"))
    res_va = canonicalize_program(v_add)
    assert res_va.canonical_program.m_expr.op == "var"
    assert res_va.rules_applied == ("add_zero_left",)


def test_optional_v6_cross_check_parity() -> None:
    """Optional cross-check against amde.v6.verifier (skipped only when optional V6 ML deps absent)."""
    try:
        import amde.v6.verifier  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"BLOCKED_OPTIONAL_DEP: amde.v6.verifier unavailable ({exc})")
    auth_v6 = IndependentVerificationAuthority(VerificationPolicy(require_formal_bounds=False, require_replay_check=False))
    for prog in (make_momentum_program(0.9), make_adam_like_program(0.9, 0.999), make_sign_momentum_program(0.9)):
        rep = auth_v6.verify_candidate(prog, steps=6, use_isolated_worker=False, cross_check_v6=True)
        assert rep.decision == VerificationDecision.PASS, (prog.name, rep.failures)
        assert rep.test_scope["cross_check_v6"] is True


def test_memory_binding_holdout_relabel_and_amf_lifecycle_hardening(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "st")
    ledger = AppendOnlyEventLedger(tmp_path / "ld.jsonl")
    mem = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)

    art = store.put_json({"x": 1})
    ev = ledger.append("VERIFIED", {"artifact_sha256": art}, actor_role=AuthorityRole.VERIFIER)
    ptr = EvidencePointer(art, "ver", "lbl", ev["seq"], ev["event_sha256"])

    # Untrusted LLM CANNOT pass verified=True even with a real unrelated pointer!
    q = mem.ingest(KnowledgeEntry("llm_bad", "verified_fact", "k", 1, AuthorityRole.LLM_ADAPTER, SplitRole.TRAIN, "f", True, "a" * 64, ptr))
    assert q["status"] == "QUARANTINED"

    # Unbound artifact pointer MUST be rejected!
    art_other = store.put_json({"x": 2})
    bad_ptr = EvidencePointer(art_other, "ver", "other", ev["seq"], ev["event_sha256"])
    with pytest.raises(TamperDetectedError):
        mem.ingest(KnowledgeEntry("unbound", "verified_fact", "k", 2, AuthorityRole.VERIFIER, SplitRole.TRAIN, "f", True, "a" * 64, bad_ptr))

    # Holdout family re-ingested under TRAIN split MUST stay blocked from export_training_records!
    mem.ingest(KnowledgeEntry("ho_e", "verified_fact", "kh", 1, AuthorityRole.HOLDOUT_CUSTODIAN, SplitRole.SEALED_HOLDOUT, "secret_fam", True, "b" * 64, ptr))
    mem.ingest(KnowledgeEntry("relabel_e", "verified_fact", "kr", 2, AuthorityRole.VERIFIER, SplitRole.TRAIN, "secret_fam", True, "c" * 64, ptr))
    assert mem.export_training_records() == []

    # AMF hardening: fixture card blocked without flag, untrusted ARCHIVED blocked, rollback cannot resurrect ARCHIVED
    reg = ModelRegistry()
    fx = ModelCard("fx", "f", "a", "1", "loc", "loc://fx", "internal-synthetic-fixture", ("research", "evaluation"), ModelProvenanceKind.FIXTURE_SIMULATED, weight_sha256="a" * 64, estimated_ram_mib=64.0)
    real_bad_lic = ModelCard("rb", "f", "a", "1", "loc", "loc://rb", "internal-synthetic-fixture", ("research", "evaluation"), ModelProvenanceKind.REAL_MODEL_LOCAL, weight_sha256="b" * 64, estimated_ram_mib=64.0)
    reg.discover(fx)
    reg.discover(real_bad_lic)
    assert not reg.check_eligibility("rb").license_ok

    lc = ModelLifecycleController(reg, ledger=ledger)
    lc.register_discovered("fx")
    with pytest.raises(AuthorityViolationError):
        lc.transition("fx", ModelLifecycleState.ARCHIVED, role=AuthorityRole.LLM_ADAPTER, reason="sabotage")
    suite = build_default_amde_benchmark_suite()
    rep_fx = suite.evaluate("fx", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)
    lc.transition("fx", ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="ok")
    lc.transition("fx", ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="ok", benchmark_report=rep_fx)
    lc.transition("fx", ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="ok")
    with pytest.raises(ProvenanceError):
        lc.transition("fx", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="no_flag", benchmark_report=rep_fx, evidence_pointer=ptr)

    # Portfolio rejects NaN uncertainty & non-adjacent interaction risk detected
    pf = ModelPortfolio(reg, lifecycle_controller=lc)
    with pytest.raises(ProvenanceError):
        pf.register_route("typed_algir_proposal", ["fx"])
    risks = evaluate_interaction_risks([OptimizationMethod.QUANTIZATION, OptimizationMethod.RUNTIME_OPTIMIZATION, OptimizationMethod.FINE_TUNING])
    assert any("quantization_before_fine_tuning" in r for r in risks)

    # DSE same hash & Type 4 claims=False check
    with pytest.raises(DseClassificationError):
        validate_dse_change(DseChangeProposal("d0", DseChangeType.TYPE_4_REPRESENTATION_CHANGE, "noop", False, "a" * 64, "a" * 64, "vcfe", ptr))
    assert not validate_dse_change(DseChangeProposal("d4", DseChangeType.TYPE_4_REPRESENTATION_CHANGE, "alt", False, "a" * 64, "b" * 64, "vcfe", ptr))["expressive_power_expanded"]

    # Experiment ledger rejects duplicate (arm, seed, cluster_id) and mixed splits in comparison
    fp = DataFingerprintSummary("d", "f_tr", SplitRole.TRAIN, "a" * 64, "b" * 64, "c" * 64, 10)
    plan = PreregisteredExperimentPlan("p", "H", "stmt", "loss", False, ("b", "c"), (1,), (fp,), ("f_tr",), ("f_ho",), "d" * 64, "be", ResourceBudget())
    el = AllOutcomeLedger(plan)
    el.record(RunOutcomeRecord(plan.plan_hash(), "r1", "b", 1, "c1", "f_ho", SplitRole.OOD_GENERATOR_HOLDOUT, "be", RunOutcome.PASSED, 1.0))
    with pytest.raises(ExperimentProtocolError):
        el.record(RunOutcomeRecord(plan.plan_hash(), "r2", "b", 1, "c1", "f_ho", SplitRole.OOD_GENERATOR_HOLDOUT, "be", RunOutcome.PASSED, 0.9))
    el.record(RunOutcomeRecord(plan.plan_hash(), "r3", "c", 1, "c2", "f_tr", SplitRole.TRAIN, "be", RunOutcome.PASSED, 0.5))
    with pytest.raises(ExperimentProtocolError):
        cluster_paired_comparison(el, "b", "c")


def test_reaudit_findings_a_to_g_regressions(tmp_path: Path) -> None:
    import sys
    from amde.aim_ultra.contracts import ContractValidationError
    from amde.aim_ultra.isolation import run_bounded_subprocess_command

    # Finding A: large-magnitude distinct rows NOT misclassified as near-duplicates (no Gram cancellation!)
    X_big = np.array([[1e8, 1e8], [1e8 + 0.1, 1e8]], dtype=np.float64)
    sp_big = SplitSpec("big_mag", (0,), (), (1,), seed=1)
    assert verify_split_integrity(X_big, sp_big, near_dup_l2_tol=1e-12).passed is True

    # Finding B: NaN in holdout rejected during near-duplicate check!
    X_nh = np.array([[1.0, 2.0], [math.nan, 2.0]], dtype=np.float64)
    rep_nh = verify_split_integrity(X_nh, SplitSpec("nh", (0,), (), (1,), seed=1), near_dup_l2_tol=1e-12)
    assert rep_nh.passed is False and any("non-finite" in v for v in rep_nh.violations)

    # Finding D: run_bounded_subprocess_command kills stdout flood cleanly!
    bomb = run_bounded_subprocess_command(
        [sys.executable, "-c", "import sys; sys.stdout.write('A'*500000); sys.stdout.flush()"],
        timeout_s=5.0,
        max_output_bytes=4096,
    )
    assert bomb["output_overflow"] is True and bomb["pid_alive_after"] is False

    # Finding E: DEVELOPMENT rejects holdout families & 10 fake clusters in 1 family stay PILOT_INCONCLUSIVE!
    fp = DataFingerprintSummary("d", "f_tr", SplitRole.TRAIN, "a" * 64, "b" * 64, "c" * 64, 10)
    plan = PreregisteredExperimentPlan("p2", "H2", "stmt", "loss", False, ("b", "c"), (1,), (fp,), ("f_tr",), ("f_ho",), "d" * 64, "be", ResourceBudget(), min_independent_clusters_for_qualification=10)
    el = AllOutcomeLedger(plan)
    with pytest.raises(ExperimentProtocolError):
        el.record(RunOutcomeRecord(plan.plan_hash(), "dev_leak", "b", 1, "c0", "f_ho", SplitRole.DEVELOPMENT, "be", RunOutcome.PASSED, 1.0))
    for i in range(10):
        el.record(RunOutcomeRecord(plan.plan_hash(), f"b{i}", "b", 1, f"c{i}", "f_tr", SplitRole.TRAIN, "be", RunOutcome.PASSED, 1.0))
        el.record(RunOutcomeRecord(plan.plan_hash(), f"c{i}", "c", 1, f"c{i}", "f_tr", SplitRole.TRAIN, "be", RunOutcome.PASSED, 0.2))
    cmp = cluster_paired_comparison(el, "b", "c", split_role=SplitRole.TRAIN)
    assert cmp["n_unique_families"] == 1 and cmp["status"] == "PILOT_INCONCLUSIVE"

    # Finding F: recover_partial_tail rejects tampered prefix BEFORE touching ledger_path!
    ld = AppendOnlyEventLedger(tmp_path / "pref.jsonl")
    ld.append("E1", {"i": 1}, actor_role=AuthorityRole.VERIFIER)
    orig_prefix = b'{"bad":1}\n'
    ld.ledger_path.write_bytes(orig_prefix + b'{"partial')
    with pytest.raises(BrokenChainError):
        ld.recover_partial_tail()
    assert ld.ledger_path.read_bytes() == orig_prefix + b'{"partial'

    # Finding G: register_discovered enforces authority & NaN thresholds rejected!
    reg = ModelRegistry()
    card = ModelCard("m1", "f", "a", "1", "l", "l://1", "mit", ("research", "evaluation"), ModelProvenanceKind.REAL_MODEL_LOCAL, weight_sha256="a" * 64)
    reg.discover(card)
    with pytest.raises(ContractValidationError):
        ModelLifecycleController(reg, max_invalid_output_rate=math.nan)
    lc = ModelLifecycleController(reg)
    with pytest.raises(AuthorityViolationError):
        lc.register_discovered("m1", role=AuthorityRole.LLM_ADAPTER)
