"""Black-box acceptance & adversarial tests for Milestone M3: Discovery Completion (CHAL-001, DSE-001, WM-001, PORT-001..005, ALG-002)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pytest

from amde.aim_ultra.challenger import (
    LANDSCAPE_FAMILIES,
    DiverseChallengerEnv,
    DiverseTaskSpec,
)
from amde.aim_ultra.contracts import (
    ContractValidationError,
    DataLeakageError,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    ExperimentProtocolError,
    HoldoutAccessError,
    SplitRole,
    VerificationPolicy,
    sha256_bytes,
)
from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
from amde.aim_ultra.dse_engine import (
    CompositionalDseEngine,
    CompositionalMotifLibrary,
    SemanticRole,
    classify_subtree_role,
    verify_state_dependency,
)
from amde.aim_ultra.interfaces import (
    CapabilityGapCertificate,
    default_research_tracks,
)
from amde.aim_ultra.ir import (
    AlgIRProgram,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    op_node,
    validate_program,
    var_node,
)
from amde.aim_ultra.portfolio_tracks import (
    CeOceArchiveTrack,
    MetaSearchEvolutionTrack,
    MultiDomainAlgorithmPortfolio,
    SgNnePortfolioTrack,
    SolverArm,
    TestTimeAdaptationTrack as TtaPortfolioTrack,
    WsCpsTrack,
)
from amde.aim_ultra.world_model import (
    CalibratedDiscoveryWorldModel,
    DiscoveryPolicyValueModel,
    EmpiricalDiscoveryWorldModel,
    extract_discovery_features,
)


def test_challenger_diverse_families_solvability_and_split_isolation() -> None:
    """CHAL-001: >=5 distinct landscape mechanisms, strict split disjointness, and reference solvability."""
    env = DiverseChallengerEnv()
    assert len(LANDSCAPE_FAMILIES) == 5
    assert env.landscape_families == LANDSCAPE_FAMILIES

    # Strict disjointness across TRAIN, VALIDATION, and OOD_GENERATOR_HOLDOUT.
    assert env.train_families & env.validation_families == frozenset()
    assert env.train_families & env.holdout_families == frozenset()
    assert env.validation_families & env.holdout_families == frozenset()

    # SEALED_HOLDOUT is strictly refused.
    with pytest.raises(HoldoutAccessError):
        env.build_suite(SplitRole.SEALED_HOLDOUT)
    with pytest.raises(HoldoutAccessError):
        env.emit_task({}, seed=7, split_role=SplitRole.SEALED_HOLDOUT)

    train_suite = env.build_suite(SplitRole.TRAIN, seed=42, count_per_family=1)
    assert len(train_suite) == 5
    assert {t.landscape_kind for t in train_suite} == set(LANDSCAPE_FAMILIES)
    for task in train_suite:
        assert isinstance(task, DiverseTaskSpec)
        assert task.split_role == SplitRole.TRAIN
        assert task.family in env.train_families
        assert task.solvable_by_reference is True
        assert 0.0 <= task.diversity_score <= 1.0
        assert len(task.fingerprint) == 64
        g0 = task.grad_fn(task.x0)
        l0 = task.loss_fn(task.x0)
        assert np.all(np.isfinite(g0)) and np.isfinite(l0)

    # Mechanism checks: anisotropic_coupled mixes coordinates; noisy_stochastic_quad is deterministic per (seed, x).
    by_kind = {t.landscape_kind: t for t in train_suite}
    aniso = by_kind["anisotropic_coupled"]
    e0 = np.zeros(aniso.dim, dtype=np.float64)
    e1 = np.zeros(aniso.dim, dtype=np.float64)
    e1[0] = 1.0
    g_diff = aniso.grad_fn(e1) - aniso.grad_fn(e0)
    assert np.any(np.abs(g_diff[1:]) > 1e-6), "anisotropic_coupled must have off-diagonal Hessian coupling"

    noisy = by_kind["noisy_stochastic_quad"]
    np.testing.assert_array_equal(noisy.grad_fn(noisy.x0), noisy.grad_fn(noisy.x0))

    # OOD holdout suite has 5 unseen solvable families.
    ood_suite = env.build_suite(SplitRole.OOD_GENERATOR_HOLDOUT, seed=101, count_per_family=1)
    assert len(ood_suite) == 5
    assert all(t.split_role == SplitRole.OOD_GENERATOR_HOLDOUT and t.solvable_by_reference for t in ood_suite)
    assert {t.family for t in ood_suite} == env.holdout_families

    # propose_task_family emits TRAIN only and targets weak families + stepping stones.
    spec = env.propose_task_family({"best_task_id": "prev_best", "weak_families": ["rosenbrock_nonconvex"]}, seed=3)
    assert spec.generator_family == "rosenbrock_nonconvex"
    assert spec.stepping_stone_parent_id == "prev_best"
    div_unseen = env.compute_mechanism_diversity("rosenbrock_nonconvex", landscape_kind="rosenbrock_nonconvex", params={"cond": 10.0, "dim": 6}, archive_summary=[])
    div_covered = env.compute_mechanism_diversity("rosenbrock_nonconvex", landscape_kind="rosenbrock_nonconvex", params={"cond": 10.0, "dim": 6}, archive_summary=["rosenbrock_nonconvex", "rosenbrock_nonconvex"])
    assert div_covered < div_unseen


def test_compositional_dse_motifs_dependency_and_expressivity_gate() -> None:
    """DSE-001 + SUB-004: dependency flow, role classification, macro abstraction, and Type 1-5 witness gate."""
    # Dead-register m_expr (computed but ignored in v_expr and delta_expr) must be rejected.
    dead_m_prog = AlgIRProgram(
        name="dead_m",
        m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.9)),
        v_expr=var_node("v"),
        delta_expr=var_node("g"),
    )
    dep_dead = verify_state_dependency(dead_m_prog)
    assert dep_dead["dead_m"] is True
    assert dep_dead["valid_dependency_flow"] is False

    adam = make_adam_like_program()
    dep_adam = verify_state_dependency(adam)
    assert dep_adam["valid_dependency_flow"] is True and dep_adam["uses_coupled_m_v"] is True

    # Role classification covers all 4 SemanticRoles.
    assert classify_subtree_role(adam.m_expr) == SemanticRole.STATE_DECAY
    assert classify_subtree_role(adam.delta_expr) == SemanticRole.PRECONDITIONER
    assert classify_subtree_role(op_node("tanh", var_node("g"))) == SemanticRole.GRADIENT_TRANSFORM
    assert classify_subtree_role(op_node("rms_norm", var_node("g"))) == SemanticRole.STEP_SCALER

    engine = CompositionalDseEngine()
    portfolio = engine.propose_portfolio(round_id="m3", seed=17, n_compositional=5)
    assert len(portfolio) > 7
    raw_hashes = [b.program_sha256 for b in portfolio]
    canon_hashes = [b.canonical_program_hash for b in portfolio]
    assert len(raw_hashes) == len(set(raw_hashes))
    assert len(canon_hashes) == len(set(canon_hashes))
    for bundle in portfolio:
        assert validate_program(bundle.program).within_limits is True
        assert bundle.dependency_flow.get("valid_dependency_flow") is True

    # Type-2 macro abstraction from recurring winners.
    winners = [
        (make_adam_like_program(0.9, 0.999), 0.92),
        (make_adam_like_program(0.85, 0.99), 0.88),
        (make_momentum_program(0.9), 0.80),
    ]
    abstracted = engine.abstract_motifs_from_winners(winners, min_occurrences=2, round_id="m3", seed=5)
    assert abstracted["motifs_discovered"]
    assert abstracted["registered_macros"]
    assert all(p.change_type == DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION for p in abstracted["proposals"])
    assert all(p.claims_new_expressive_power is False for p in abstracted["proposals"])
    assert abstracted["synthesized_candidates"]

    # Expressivity gate: Type 1/2 cannot claim new expressive power.
    with pytest.raises(DseClassificationError):
        engine.propose_dse_expansion(
            proposal_id="bad_t1",
            change_type=DseChangeType.TYPE_1_MACRO,
            description="Illegal expressive claim",
            claims_new_expressive_power=True,
        )
    with pytest.raises(DseClassificationError):
        engine.validate_expressive_extension(
            proposal_id="bad_t2",
            raw_program=adam,
            change_type=DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION,
            description="Illegal expressive claim",
            claims_new_expressive_power=True,
        )

    # Type 3 requires old_space_witness + CapabilityGapCertificate + independent_verification_ref.
    ptr = EvidencePointer(artifact_sha256=sha256_bytes(b"witness"), kind="verification_report", label="m3_witness")
    cert = CapabilityGapCertificate(
        certificate_id="cert-m3-1",
        task_family="rosenbrock_nonconvex",
        suspected_cause="operator_expressivity",
        minimal_remedy="add_coupled_op",
        intervention_cost=1.0,
        evidence_pointer=ptr,
        confidence=0.95,
    )
    with pytest.raises(DseClassificationError):
        engine.propose_dse_expansion(
            proposal_id="bad_t3_nowitness",
            change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
            description="Missing witness",
            certificate=cert,
            independent_verification_ref=ptr,
        )
    with pytest.raises(DseClassificationError):
        engine.propose_dse_expansion(
            proposal_id="bad_t3_nonimproving",
            change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
            description="No improvement",
            certificate=cert,
            independent_verification_ref=ptr,
            old_space_witness={
                "old_space_sha256": engine.current_space_sha256,
                "old_space_best_loss": 0.2,
                "new_candidate_loss": 0.3,
                "insufficiency_verified": True,
            },
        )

    old_space = engine.current_space_sha256
    accepted = engine.propose_dse_expansion(
        proposal_id="ok_t3",
        change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
        description="Verified Type-3 extension",
        candidate_program=adam,
        certificate=cert,
        independent_verification_ref=ptr,
        old_space_witness={
            "old_space_sha256": old_space,
            "old_space_best_loss": 0.45,
            "new_candidate_loss": 0.12,
            "insufficiency_verified": True,
        },
        apply_space_update=True,
    )
    assert accepted.claims_new_expressive_power is True
    assert engine.current_space_sha256 != old_space


def test_calibrated_world_model_ood_savings_and_policy_value() -> None:
    """WM-001: advisory-only calibration, holdout refusal, OOD guard, compute savings & PolicyValueContract."""
    assert EmpiricalDiscoveryWorldModel is CalibratedDiscoveryWorldModel
    env = DiverseChallengerEnv()
    wm = CalibratedDiscoveryWorldModel(
        uncertainty_force_threshold=0.28,
        audit_sample_rate=0.0,
        ood_distance_threshold=1.8,
        warmup_observations=3,
    )
    assert wm.advisory_only is True and wm.can_certify is False and wm.can_promote is False
    for hf in env.holdout_families:
        wm.register_holdout_family(hf)

    train_tasks = env.build_suite(SplitRole.TRAIN, seed=10, count_per_family=2)
    val_task = env.build_suite(SplitRole.VALIDATION, seed=20, count_per_family=1)[0]
    ood_task = env.build_suite(SplitRole.OOD_GENERATOR_HOLDOUT, seed=30, count_per_family=1)[0]

    # Holdout / non-TRAIN leakage refusal.
    for forbidden_task in (val_task, ood_task):
        with pytest.raises(DataLeakageError):
            wm.observe(program=make_sgd_program(), task=forbidden_task, score=0.5, cost_s=0.02)

    # Calibrate on TRAIN observations across diagonal_quadratic tasks and simple programs.
    id_tasks = [t for t in train_tasks if t.family == "diagonal_quadratic"]
    dse = CompositionalDseEngine()
    bundles = dse.propose_portfolio(round_id="wm", n_compositional=0)
    for task in id_tasks:
        for b in bundles[:4]:
            wm.observe(program=b.program, task=task, score=0.65, cost_s=0.02)
    # Repeat a few observations to drive in-distribution posterior uncertainty below threshold.
    for _ in range(4):
        for b in bundles[:4]:
            wm.observe(program=b.program, task=id_tasks[0], score=0.66, cost_s=0.02)

    # In-distribution ranking produces real DEFER_ADVISORY compute savings while forcing promotion candidates.
    cand_tuples = [(b.proposal.proposal_id, b.program, b.is_promotion_candidate) for b in bundles[:4]]
    ranked_id = wm.rank_candidates(cand_tuples, id_tasks[0], top_k_prioritize=1, seed=7)
    decisions_id = [r.decision for r in ranked_id]
    assert "EVALUATE_FORCED_PROMOTION" in decisions_id
    assert "DEFER_ADVISORY" in decisions_id, f"Expected compute savings on calibrated ID candidates: {ranked_id}"
    assert wm.telemetry()["compute_savings_ratio"] > 0.0

    # OOD task/candidate triggers OOD guard & forces evaluation rather than pruning.
    phi_id = extract_discovery_features(bundles[0].program, id_tasks[0])
    phi_ood = extract_discovery_features(bundles[-1].program, ood_task)
    det_id = wm.predict_detailed_from_features(phi_id)
    det_ood = wm.predict_detailed_from_features(phi_ood)
    assert det_ood.is_ood is True
    assert det_ood.prediction.uncertainty_std > det_id.prediction.uncertainty_std

    ranked_ood = wm.rank_candidates([("ood_cand", bundles[-1].program, False)], ood_task, top_k_prioritize=0, seed=7)
    assert ranked_ood[0].is_ood is True
    assert ranked_ood[0].decision == "EVALUATE_FORCED_UNCERTAINTY"
    assert ranked_ood[0].forced_eval_reason == "ood_feature_distance_guard"

    # Explicit audit regret tracking.
    wm.record_audit_outcome(audited_score=0.80, best_prioritized_score=0.70)
    tel = wm.telemetry()
    assert tel["advisory_only"] is True and tel["zero_frontier_loss_claimed"] is False
    assert tel["false_prune_checks"] == 1 and tel["false_prune_count"] == 1
    assert tel["false_prune_rate"] == 1.0 and tel["mean_missed_frontier_regret"] == pytest.approx(0.1)

    # PolicyValueContract evaluation & budget guard.
    pv = DiscoveryPolicyValueModel(world_model=wm, min_budget_remaining_s=0.05)
    assert pv.advisory_only is True and pv.can_certify is False and pv.can_promote is False
    pv.observe_outcome("c1", 0.9)
    est_ok = pv.evaluate(
        {
            "task_fingerprint": id_tasks[0].fingerprint,
            "remaining_budget_s": 5.0,
            "candidate_features": {"c1": phi_id, "c2": phi_ood},
        },
        ["c1", "c2"],
    )
    assert len(est_ok) == 2
    assert sum(e.policy_prior for e in est_ok) == pytest.approx(1.0, abs=1e-4)
    assert all(e.hard_budget_allowed is True for e in est_ok)

    est_exhausted = pv.evaluate({"remaining_budget_s": 0.01, "budget_exhausted": True}, ["c1", "c2"])
    assert all(e.hard_budget_allowed is False for e in est_exhausted)


def test_all_five_portfolio_tracks_and_multidomain_ablation_gates() -> None:
    """PORT-001..005 + ALG-002: all 5 research tracks, ablations, and matched-budget Holm-Bonferroni gates."""
    contracts = {t.track_id: t for t in default_research_tracks()}
    assert set(contracts) == {"SG-NNE", "CE-OCE", "WS-CPS", "META-SEARCH", "TTA"}

    # 1. SG-NNE
    sgnne = SgNnePortfolioTrack()
    sgnne.observe_vector([0.8, 1.0, 0.0, 0.5, 0.1, 0.0], 0.85)
    sg_out = sgnne.step({"n_proposals": 3}, seed=11)
    assert sg_out["advisory_only"] is True and len(sg_out["proposals"]) == 3
    for p in sgnne.propose_programs({"n_proposals": 2}, seed=12):
        assert validate_program(p).within_limits is True
    sgnne.set_ablation("surrogate", enabled=False)
    assert sgnne.step({"n_proposals": 2}, seed=11)["ablated_components"] == ["surrogate"]

    # 2. CE-OCE
    ceoce = CeOceArchiveTrack()
    ceoce.observe_elite(make_adam_like_program(), fitness=0.9, operator="seed")
    ce_out = ceoce.propose_open_ended({"n_proposals": 3, "counterexamples": [{"task_family": "rosenbrock_nonconvex"}]}, seed=9)
    assert ce_out["advisory_only"] is True and len(ce_out["proposals"]) == 3
    assert ce_out["occupied_niches"] >= 1

    # 3. WS-CPS (including split isolation & reconciled wake/sleep cycle)
    wscps = WsCpsTrack()
    train_trajs = [
        {"program_dict": make_adam_like_program().to_dict(include_metadata=False), "generator_family": "diagonal_quadratic", "split_role": SplitRole.TRAIN.value, "verified": True, "score": 0.9},
        {"program_dict": make_momentum_program(0.9).to_dict(include_metadata=False), "generator_family": "anisotropic_coupled", "split_role": SplitRole.TRAIN.value, "verified": True, "score": 0.7},
        {"program_dict": make_sgd_program().to_dict(include_metadata=False), "generator_family": "diagonal_quadratic", "split_role": SplitRole.TRAIN.value, "verified": False, "score": 0.99},
    ]
    ws_out = wscps.wake_sleep_cycle("task_fp_001", {"task_family": "diagonal_quadratic", "n_proposals": 3}, train_trajs, seed=5)
    assert ws_out["advisory_only"] is True and ws_out["sleep_summary"]["rejected_unverified"] == 1
    assert ws_out["motif_count"] >= 1 and len(ws_out["warm_start_candidates"]) >= 1
    with pytest.raises(DataLeakageError):
        wscps.sleep_compress([{"program_dict": make_sgd_program().to_dict(include_metadata=False), "split_role": SplitRole.OOD_GENERATOR_HOLDOUT.value}])

    # 4. META-SEARCH (with rollback gate)
    meta = MetaSearchEvolutionTrack()
    m1 = meta.evolve_policy([{"operator": "motif_inject", "reward": 0.9, "validation_fitness": 0.85}])
    assert m1["advisory_only"] is True and m1["rolled_back"] is False
    w_before = meta.current_weights()
    m2 = meta.evolve_policy([{"operator": "mutate_point", "reward": 0.95, "validation_fitness": 0.50}])
    assert m2["rolled_back"] is True
    assert meta.current_weights() == w_before

    # 5. TTA (max_steps cap & divergence guard)
    tta = TtaPortfolioTrack(initial_lr_scale=1.0)
    obs = [
        {"loss_before": 1.0, "loss_after": 0.7, "sign_flip_rate": 0.1},
        {"loss_before": 0.7, "loss_after": 2.0, "sign_flip_rate": 0.6},
        {"loss_before": 2.0, "loss_after": float("nan"), "sign_flip_rate": 0.6},
        {"loss_before": 1.0, "loss_after": 0.5, "sign_flip_rate": 0.1},
    ]
    tta_out = tta.adapt(obs, max_steps=3)
    assert tta_out["steps_executed"] == 3 and tta_out["reverted_to_safe"] is True
    assert tta_out["adapted_params"]["lr_scale"] <= 0.5

    # 6. ALG-002 MultiDomainAlgorithmPortfolio
    portfolio = MultiDomainAlgorithmPortfolio(include_default_baselines=True)
    assert len(portfolio.list_arms()) == 4
    with pytest.raises(ExperimentProtocolError):
        portfolio.remove_arm("baseline_sgd")
    with pytest.raises(ExperimentProtocolError):
        portfolio.register_arm(SolverArm("baseline_sgd", "optimizer_ir", "override"))

    portfolio.register_track(sgnne, domain="optimizer_ir")
    portfolio.register_arm(SolverArm("weak_arm", "optimizer_ir", "research_track"))

    fams = ("f1", "f2", "f3", "f4", "f5", "f6")
    base_sc = {f: 0.50 for f in fams}
    strong_sc = {f: 0.80 for f in fams}
    weak_sc = {f: 0.45 for f in fams}

    # Unmatched budget rejected.
    with pytest.raises(ExperimentProtocolError):
        portfolio.evaluate_entry_ablation(
            {"SG-NNE": strong_sc},
            base_sc,
            baseline_arm_id="baseline_sgd",
            candidate_budgets={"SG-NNE": 2.0},
            baseline_budget=1.0,
            bootstrap_repetitions=1000,
        )

    entry_rep = portfolio.evaluate_entry_ablation(
        {"SG-NNE": strong_sc, "weak_arm": weak_sc},
        base_sc,
        baseline_arm_id="baseline_sgd",
        bootstrap_repetitions=1000,
    )
    assert entry_rep["decisions"]["SG-NNE"]["promoted"] is True
    assert entry_rep["decisions"]["weak_arm"]["promoted"] is False

    rem_rep = portfolio.evaluate_batch_removal_ablation(
        {
            "SG-NNE": (strong_sc, base_sc),
            "weak_arm": (weak_sc, base_sc),
            "baseline_sgd": (base_sc, base_sc),
        },
        bootstrap_repetitions=1000,
    )
    assert rem_rep["decisions"]["SG-NNE"]["retained"] is True
    assert rem_rep["decisions"]["weak_arm"]["retained"] is False
    assert rem_rep["decisions"]["baseline_sgd"]["action"] == "PROTECTED_BASELINE"

    solved = portfolio.solve_domain("optimizer_ir", {"n_proposals": 2}, seed=3)
    assert any(item["arm_id"] == "SG-NNE" and item["advisory_only"] is True for item in solved)
    assert len(portfolio.gate_history()) == 2


def test_unified_discovery_m3_closed_loop_blind_holdout_and_ood_ablation(tmp_path: Path) -> None:
    """End-to-end M3 UnifiedDiscoveryEngine closed-loop, WAL/JSONL parity, blind holdout, and OOD ablation."""
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=11, require_formal_bounds=False)
    with UnifiedDiscoveryEngine(tmp_path / "m3_e2e", verification_policy=policy) as engine:
        c1 = engine.run_cycle(
            round_id="m3_r1",
            seed=11,
            max_evals=5,
            use_world_model=True,
            update_world_model=True,
            use_portfolio_tracks=True,
        )
        assert c1["split_role"] == SplitRole.TRAIN.value
        assert c1["candidates_verified_pass"] >= 1
        assert c1["policy_value_advisory_count"] >= 1
        assert c1["meta_search_policy"]["advisory_only"] is True
        assert c1["tta_summary"]["advisory_only"] is True

        c2 = engine.run_cycle(
            round_id="m3_r2",
            seed=12,
            max_evals=5,
            use_world_model=True,
            update_world_model=True,
            use_portfolio_tracks=True,
        )
        assert c2["split_role"] == SplitRole.TRAIN.value
        assert c2["candidates_verified_pass"] >= 1
        assert c2["dse_abstraction"] is not None

        snap = engine.status_snapshot()
        assert snap["policy_value_advisory_only"] is True
        assert set(snap["portfolio_tracks"]) == {"SG-NNE", "CE-OCE", "WS-CPS", "META-SEARCH", "TTA"}
        assert snap["algorithm_portfolio_arms"] >= 9
        assert snap["knowledge_verified_count"] >= 2
        assert snap["world_model"]["advisory_only"] is True

        parity = engine.verify_and_export(tmp_path / "export" / "m3_events.jsonl")
        assert parity["parity_verified"] is True
        assert parity["wal_audit"]["full_history_verified"] is True
        assert parity["jsonl_replay"]["valid"] is True

        holdout_cands = engine.dse.propose_portfolio(round_id="bh", n_compositional=0)[:2]
        bh = engine.evaluate_blind_holdout(round_id="m3_bh", candidates=holdout_cands, seed=9001)
        assert bh["split_role"] == SplitRole.OOD_GENERATOR_HOLDOUT.value
        assert bh["cas_hits_delta"] == 0
        assert bh["cas_misses_delta"] == 0
        assert bh["blind_holdout_reads_blocked_delta"] == 2
        assert bh["blind_holdout_writes_blocked_delta"] == 2

        wm_train_fams = set(engine.world_model.telemetry()["train_families"])
        assert wm_train_fams.isdisjoint(engine.challenger.holdout_families)
        exported_train = engine.knowledge_store.export_training_records(allow_dev_split=True)
        assert all(rec.split_role != SplitRole.OOD_GENERATOR_HOLDOUT for rec in exported_train)
        assert all(rec.generator_family not in engine.challenger.holdout_families for rec in exported_train)

    # Smoke-verify scripts/aim_ultra/run_discovery_ablation.py matched-budget statistics & Holm-Bonferroni CIs.
    ablation_path = Path(__file__).resolve().parents[2] / "scripts" / "aim_ultra" / "run_discovery_ablation.py"
    spec = importlib.util.spec_from_file_location("run_discovery_ablation", ablation_path)
    assert spec is not None and spec.loader is not None
    abl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abl_mod)

    abl_report = abl_mod.run_ablation(seeds=(101, 102), budget_evals_per_arm=10, include_extended_ood=True)
    assert abl_report["split_isolation_verified"] is True
    assert abl_report["n_ood_families"] == 7
    assert abl_report["matched_train_eval_budget_cap"] == 10
    assert set(abl_report["selected_programs"]) == {
        "NOOP_DEFAULT",
        "RANDOM_SEARCH",
        "V7_BASELINE",
        "AIM_ULTRA_FULL",
        "AIM_ULTRA_NO_WM",
        "AIM_ULTRA_NO_PORTFOLIO",
    }
    for arm_info in abl_report["selected_programs"].values():
        assert arm_info["train_evals_consumed"] <= 10
    for comp in abl_report["pairwise_holm_bonferroni_comparisons"].values():
        assert len(comp["bootstrap_ci_95"]) == 2
        assert 0.0 <= comp["p_value"] <= 1.0
        assert 0.0 <= comp["p_adjusted_holm"] <= 1.0
    assert abl_report["world_model_telemetry"]["advisory_only"] is True
    assert abl_report["alg002_entry_ablation_gate"]["correction"] == "Holm-Bonferroni"


def test_m3_regression_wscps_rejects_enum_forbidden_splits() -> None:
    """Regression: WsCpsTrack must reject SplitRole Enum instances (not only .value strings) on Python 3.14."""
    adam_dict = make_adam_like_program().to_dict(include_metadata=False)
    for forbidden_enum in (
        SplitRole.VALIDATION,
        SplitRole.SEALED_HOLDOUT,
        SplitRole.OOD_GENERATOR_HOLDOUT,
    ):
        ws = WsCpsTrack()
        with pytest.raises(DataLeakageError):
            ws.sleep_compress(
                [
                    {
                        "program_dict": adam_dict,
                        "generator_family": "leak_family",
                        "split_role": forbidden_enum,
                        "verified": True,
                        "score": 0.9,
                    }
                ]
            )
        assert ws.motifs() == ()

        ws_warm = WsCpsTrack()
        with pytest.raises(DataLeakageError):
            ws_warm.warm_start(
                "target_fp",
                {
                    "verified_entries": [
                        {
                            "program_dict": adam_dict,
                            "generator_family": "leak_family",
                            "split_role": forbidden_enum,
                            "verified": True,
                            "improvement_score": 0.9,
                        }
                    ]
                },
            )


def test_m3_regression_run_cycle_rejects_or_isolates_non_train_task_override(tmp_path: Path) -> None:
    """Regression: UnifiedDiscoveryEngine.run_cycle must fail closed or avoid CAS contamination on non-TRAIN task_override."""
    from amde.aim_ultra.data import _build_probe_fingerprint, _quad_grad, _quad_loss, fingerprint_generator

    env = DiverseChallengerEnv()
    val_task = env.build_suite(SplitRole.VALIDATION, seed=21, count_per_family=1)[0]
    ood_task = env.build_suite(SplitRole.OOD_GENERATOR_HOLDOUT, seed=22, count_per_family=1)[0]

    dim = 6
    weights = np.geomspace(1.0, 10.0, dim)
    target = np.zeros(dim, dtype=np.float64)
    x0 = np.ones(dim, dtype=np.float64)
    params = {"dim": dim, "cond": 10.0, "shift_scale": 0.0, "landscape_kind": "diagonal_quadratic"}
    gfp = fingerprint_generator(_quad_loss, family_id="sealed_probe_fam", seed=99, params=params)
    lf = lambda x: _quad_loss(x, weights, target)
    gf = lambda x: _quad_grad(x, weights, target)
    pfp = _build_probe_fingerprint("sealed_probe", "sealed_probe_fam", SplitRole.SEALED_HOLDOUT, x0, lf, gf, 99, gfp)
    sealed_task = DiverseTaskSpec(
        task_id="sealed_probe",
        generator_family="sealed_probe_fam",
        split_role=SplitRole.SEALED_HOLDOUT,
        x0=x0,
        loss_fn=lf,
        grad_fn=gf,
        seed=99,
        params=params,
        generator_fp=gfp,
        probe_fingerprint=pfp,
        optimal_loss=0.0,
        lr=0.04,
        steps=10,
        target_loss=0.1,
        landscape_kind="diagonal_quadratic",
    )

    policy = VerificationPolicy(property_test_trials=3, property_test_seed=1, require_formal_bounds=False)
    with UnifiedDiscoveryEngine(tmp_path / "run_cycle_leak", verification_policy=policy) as engine:
        cands = engine.dse.propose_portfolio(round_id="rc_leak", n_compositional=0)[:1]
        for forbidden_task in (sealed_task, val_task, ood_task):
            before = engine.cas_cache.audit_counts()
            try:
                engine.run_cycle(
                    round_id=f"leak_{forbidden_task.split_role.value}",
                    seed=7,
                    task_override=forbidden_task,
                    extra_candidates=cands,
                    max_evals=1,
                )
            except (DataLeakageError, HoldoutAccessError, ValueError, ExperimentProtocolError):
                continue
            after = engine.cas_cache.audit_counts()
            assert after["hits"] == before["hits"] and after["misses"] == before["misses"], (
                f"run_cycle contaminated CAS cache on {forbidden_task.split_role.value}: before={before}, after={after}"
            )


def test_m3_regression_compositional_dse_validate_expressive_extension_witness_gate() -> None:
    """Regression: CompositionalDseEngine.validate_expressive_extension must enforce old_space_witness on Type 3/4/5."""
    engine = CompositionalDseEngine()
    adam = make_adam_like_program()
    ptr = EvidencePointer(artifact_sha256=sha256_bytes(b"witness"), kind="verification_report", label="m3_w")
    cert = CapabilityGapCertificate(
        certificate_id="cert-m3-reg",
        task_family="rosenbrock_nonconvex",
        suspected_cause="operator_expressivity",
        minimal_remedy="add_coupled_op",
        intervention_cost=1.0,
        evidence_pointer=ptr,
        confidence=0.95,
    )
    for ctype in (
        DseChangeType.TYPE_3_NEW_SEMANTICS,
        DseChangeType.TYPE_4_REPRESENTATION_CHANGE,
        DseChangeType.TYPE_5_META_SPACE_CHANGE,
    ):
        for bad_witness in (
            None,
            {},
            {
                "old_space_sha256": engine.current_space_sha256,
                "old_space_best_loss": 0.1,
                "new_candidate_loss": 0.9,
                "insufficiency_verified": True,
            },
        ):
            with pytest.raises(DseClassificationError):
                engine.validate_expressive_extension(
                    proposal_id=f"reg_{ctype.value}",
                    raw_program=adam,
                    change_type=ctype,
                    description="Missing or non-improving old_space_witness",
                    claims_new_expressive_power=True,
                    certificate=cert,
                    independent_verification_ref=ptr,
                    old_space_witness=bad_witness,
                )


def test_m3_regression_alg002_baseline_overwrite_and_metasearch_nan_guard() -> None:
    """Regression: ALG-002 protected baselines cannot be overwritten with is_baseline=False; MetaSearch ignores NaN without corrupting _safe_weights."""
    portfolio = MultiDomainAlgorithmPortfolio(include_default_baselines=True)
    with pytest.raises(ExperimentProtocolError):
        portfolio.register_arm(
            SolverArm("baseline_sgd", "optimizer_ir", "override", is_baseline=False),
            overwrite=True,
        )
        portfolio.remove_arm("baseline_sgd")

    meta = MetaSearchEvolutionTrack()
    meta.evolve_policy([{"operator": "motif_inject", "reward": 0.9, "validation_fitness": 0.90}])
    safe_weights = meta.current_weights()
    try:
        meta.evolve_policy([{"operator": "mutate_point", "reward": 0.99, "validation_fitness": float("nan")}])
    except (ValueError, ContractValidationError):
        pass
    m_deg = meta.evolve_policy([{"operator": "mutate_point", "reward": 0.99, "validation_fitness": 0.70}])
    assert m_deg["rolled_back"] is True
    assert meta.current_weights() == safe_weights
