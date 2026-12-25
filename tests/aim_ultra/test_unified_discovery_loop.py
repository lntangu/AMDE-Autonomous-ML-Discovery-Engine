"""End-to-end tests for the unified AIM ULTRA discovery loop & WAL wiring."""

from __future__ import annotations

from pathlib import Path
import random
import sqlite3

import numpy as np
import pytest

from amde.aim_ultra.cas_cache import ExecutionMode
from amde.aim_ultra.contracts import (
    AuthorityRole,
    BrokenChainError,
    DataLeakageError,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    SplitRole,
    VerificationDecision,
    VerificationPolicy,
    sha256_bytes,
)
from amde.aim_ultra.discovery_loop import (
    EmpiricalDiscoveryWorldModel,
    TypedDseEngine,
    UnifiedDiscoveryEngine,
    ValidatedChallengerEnv,
    extract_discovery_features,
)
from amde.aim_ultra.failure_atlas import FailureCategory
from amde.aim_ultra.interfaces import CapabilityGapCertificate, SelfEvolutionProposal
from amde.aim_ultra.ir import AlgIRProgram, const_node, make_adam_like_program, make_sgd_program, op_node, var_node
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry
from amde.research.hypotheses import HypothesisRegistry


def _make_diverging_program() -> AlgIRProgram:
    """Valid AlgIR program whose huge step explodes loss on quadratic tasks."""
    huge = op_node("mul", const_node(1e4), op_node("mul", const_node(1e4), var_node("g")))
    return AlgIRProgram(
        name="diverging_bomb",
        m_expr=var_node("m"),
        v_expr=var_node("v"),
        delta_expr=huge,
    )


def test_wal_get_verified_event_and_verify_chain_alias(tmp_path: Path) -> None:
    db = tmp_path / "wal.sqlite"
    with WalEventLedger(db) as ledger:
        ev1 = ledger.append("E1", {"k": "v1"}, actor_role=AuthorityRole.VERIFIER, event_id="ev-1")
        ev2 = ledger.append("E2", {"k": "v2"}, actor_role=AuthorityRole.VERIFIER, event_id="ev-2")

        got1 = ledger.get_verified_event(ev1["seq"], ev1["event_sha256"])
        assert got1 is not None and got1["payload"] == {"k": "v1"}
        assert ledger.contains_event(ev2["seq"], ev2["event_sha256"]) is True
        assert ledger.get_verified_event(ev1["seq"], "0" * 64) is None
        assert ledger.get_verified_event(99, ev1["event_sha256"]) is None

        audit = ledger.verify_chain(require_anchor=False)
        assert audit["valid"] is True and audit["count"] == 2 and audit["full_history_verified"] is True

    # Tamper directly with row 1 payload in SQLite and confirm fail-closed detection.
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE events SET payload_json = '{\"k\":\"evil\"}' WHERE seq = 1;")
    conn.commit()
    conn.close()

    with WalEventLedger(db) as ledger:
        with pytest.raises(BrokenChainError):
            ledger.get_verified_event(ev1["seq"], ev1["event_sha256"])
        with pytest.raises(BrokenChainError):
            ledger.verify_chain(require_anchor=False)


def test_unified_discovery_cycle_cache_replay_and_memory(tmp_path: Path) -> None:
    policy = VerificationPolicy(property_test_trials=6, property_test_seed=7, require_formal_bounds=False)
    dse = TypedDseEngine()
    small_portfolio = dse.propose_portfolio(round_id="c1")[:3]  # sgd, momentum_0.80, momentum_0.90

    with UnifiedDiscoveryEngine(tmp_path / "run", verification_policy=policy) as engine:
        # Cycle 1 populates WAL, artifacts, CAS cache, and verified knowledge.
        c1 = engine.run_cycle(round_id="c1", seed=11, steps=8, lr=0.02, extra_candidates=small_portfolio, top_k_prioritize=3)
        assert c1["candidates_executed"] == 3
        assert c1["candidates_verified_pass"] == 3
        assert c1["consensus_is_proof"] is False
        assert c1["strategic_mode"] == "noop_deterministic"
        assert c1["cache_audit"]["misses"] == 3
        assert c1["cache_audit"]["hits"] == 0
        assert len(engine.knowledge_store.verified_entries()) == 3

        # Cycle 2 with identical task & candidates hits CAS cache but STILL verifies independently.
        c2 = engine.run_cycle(round_id="c2", seed=11, steps=8, lr=0.02, extra_candidates=small_portfolio, top_k_prioritize=3)
        assert c2["candidates_verified_pass"] == 3
        assert c2["cache_audit"]["hits"] == 3
        assert all(o["cache_status"] == "CACHE_HIT" for o in c2["outcomes"])
        assert all(o["verification_decision"] == VerificationDecision.PASS.value for o in c2["outcomes"])

        # Full WAL streaming audit + JSONL export + AppendOnlyEventLedger replay parity.
        parity = engine.verify_and_export(tmp_path / "export" / "events.jsonl")
        assert parity["parity_verified"] is True
        assert parity["wal_audit"]["full_history_verified"] is True
        assert parity["jsonl_replay"]["valid"] is True

        snap = engine.status_snapshot()
        assert snap["world_model"]["zero_frontier_loss_claimed"] is False
        assert snap["resource_v2"]["active_threads"] == 0
        assert snap["knowledge_verified_count"] >= 3


def test_negative_outcome_recorded_in_failure_atlas_and_quarantined(tmp_path: Path) -> None:
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=5, require_formal_bounds=False)
    dse = TypedDseEngine()
    bad_bundle = dse._wrap_and_validate(
        proposal_id="neg:bomb",
        raw_program=_make_diverging_program(),
        change_type=DseChangeType.TYPE_1_MACRO,
        description="Deliberately diverging candidate for negative-evidence verification",
    )
    with UnifiedDiscoveryEngine(tmp_path / "neg", verification_policy=policy) as engine:
        res = engine.run_cycle(
            round_id="neg1",
            seed=13,
            steps=8,
            lr=0.05,
            extra_candidates=[bad_bundle],
            top_k_prioritize=1,
        )
        assert res["candidates_verified_pass"] == 0
        assert res["candidates_failed_or_quarantined"] == 1
        assert len(engine.knowledge_store.verified_entries()) == 0
        assert len(engine.knowledge_store.quarantine_items()) == 1
        atlas_rows = engine.failure_atlas.query()
        assert len(atlas_rows) == 1
        assert atlas_rows[0]["_custody"]["ledger_status"] == "LINKED"
        assert atlas_rows[0]["category"] in (FailureCategory.DIVERGED.value, FailureCategory.FAILED.value)


def test_blind_holdout_blocks_cas_and_isolates_memory_and_world_model(tmp_path: Path) -> None:
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=3, require_formal_bounds=False)
    dse = TypedDseEngine()
    portfolio = dse.propose_portfolio(round_id="bh")[:2]

    with UnifiedDiscoveryEngine(tmp_path / "bh", verification_policy=policy) as engine:
        bh = engine.evaluate_blind_holdout(round_id="bh1", candidates=portfolio, seed=9001, steps=6, lr=0.01)
        assert bh["split_role"] == SplitRole.OOD_GENERATOR_HOLDOUT.value
        assert bh["cas_hits_delta"] == 0
        assert bh["cas_misses_delta"] == 0
        assert bh["blind_holdout_reads_blocked_delta"] == 2
        assert bh["blind_holdout_writes_blocked_delta"] == 2

        # Holdout families must NEVER appear in training exports.
        train_export = engine.knowledge_store.export_training_records(allow_dev_split=True)
        assert train_export == []

        # World Model MUST refuse fitting on holdout tasks.
        _, ood_task = engine.challenger.emit_task({}, seed=9002, split_role=SplitRole.OOD_GENERATOR_HOLDOUT)
        with pytest.raises(DataLeakageError):
            engine.world_model.observe(program=make_sgd_program(), task=ood_task, score=0.5, cost_s=0.1)


def test_dse_strict_expressivity_gate() -> None:
    dse = TypedDseEngine()
    prog = make_adam_like_program()

    # Type 1 / Type 2 cannot claim new expressive power.
    with pytest.raises(DseClassificationError):
        dse.validate_expressive_extension(
            proposal_id="bad_t1",
            raw_program=prog,
            change_type=DseChangeType.TYPE_1_MACRO,
            description="Illegal claim",
            claims_new_expressive_power=True,
        )
    with pytest.raises(DseClassificationError):
        dse.validate_expressive_extension(
            proposal_id="bad_t2",
            raw_program=prog,
            change_type=DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION,
            description="Illegal claim",
            claims_new_expressive_power=True,
        )

    # Type 3 without certificate or independent verification pointer fails closed.
    with pytest.raises(DseClassificationError):
        dse.validate_expressive_extension(
            proposal_id="bad_t3_nocert",
            raw_program=prog,
            change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
            description="Missing certificate",
            claims_new_expressive_power=True,
        )

    ptr = EvidencePointer(
        artifact_sha256=sha256_bytes(b"proof_blob"),
        kind="verification_report",
        label="gap_proof",
    )
    cert = CapabilityGapCertificate(
        certificate_id="gap-001",
        task_family="quad_ill_cond",
        suspected_cause="operator_expressivity",
        minimal_remedy="add_new_op",
        intervention_cost=1.0,
        evidence_pointer=ptr,
        confidence=0.9,
    )
    ok_bundle = dse.validate_expressive_extension(
        proposal_id="ok_t3",
        raw_program=prog,
        change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
        description="Properly certified extension",
        claims_new_expressive_power=True,
        certificate=cert,
        independent_verification_ref=ptr,
    )
    assert ok_bundle.validation_result["expressive_power_expanded"] is True


def test_world_model_ood_uncertainty_and_advisory_guardrail() -> None:
    wm = EmpiricalDiscoveryWorldModel(uncertainty_force_threshold=0.25, audit_sample_rate=0.0)
    chal = ValidatedChallengerEnv()
    _, id_task = chal.emit_task({}, seed=1, split_role=SplitRole.TRAIN, family_index=0)
    _, ood_task = chal.emit_task({}, seed=99, split_role=SplitRole.OOD_GENERATOR_HOLDOUT, family_index=1)

    for s in range(6):
        _, t = chal.emit_task({}, seed=s, split_role=SplitRole.TRAIN, family_index=0)
        wm.observe(program=make_sgd_program(), task=t, score=0.4, cost_s=0.05)

    p_id = wm.predict_from_features(extract_discovery_features(make_sgd_program(), id_task))
    p_ood = wm.predict_from_features(extract_discovery_features(make_adam_like_program(), ood_task))
    assert p_ood.uncertainty_std > p_id.uncertainty_std

    # Promotion candidate is ALWAYS forced to real evaluation.
    ranked = wm.rank_candidates(
        [("p_sgd", make_sgd_program(), False), ("p_promo", make_adam_like_program(), True)],
        id_task,
        top_k_prioritize=1,
        seed=42,
    )
    promo = [r for r in ranked if r.proposal_id == "p_promo"][0]
    assert promo.decision == "EVALUATE_FORCED_PROMOTION"
    assert wm.telemetry()["zero_frontier_loss_claimed"] is False


def test_self_evolution_promotion_and_verified_rollback(tmp_path: Path) -> None:
    reg = HypothesisRegistry(tmp_path / "evo" / "hypotheses.sqlite")
    reg.register(
        {
            "hypothesis_id": "H-UNIFIED-001",
            "claim": "Lower default lr improves convergence on ill-conditioned quadratics",
            "mechanism": "Smaller step size avoids oscillation along high-curvature directions",
            "population": "Smooth quadratic optimization benchmark tasks across six families",
            "intervention": {"default_lr": 0.02, "default_steps": 16},
            "comparator": {"default_lr": 0.05, "default_steps": 12},
            "outcome": "Relative loss reduction after fixed optimization rollout budget",
            "direction": "greater",
            "minimum_effect": 0.02,
            "alpha": 0.05,
            "benchmark_families": ["fam1", "fam2", "fam3", "fam4", "fam5", "fam6"],
            "seeds": [11, 22, 33],
            "expected_sd": 0.05,
            "target_power": 0.8,
            "exclusion_criteria": ["non_finite_initial_loss"],
            "analysis_plan": "Paired sign-flip test with bootstrap CI on heldout families",
        }
    )
    with UnifiedDiscoveryEngine(tmp_path / "evo", hypothesis_registry=reg) as engine:
        orig_hash = engine.evolution.current_config_hash
        prop = SelfEvolutionProposal(
            proposal_id="evo-1",
            hypothesis_id="H-UNIFIED-001",
            base_config_sha256=orig_hash,
            new_config={"default_lr": 0.02, "default_steps": 16, "world_model_enabled": True},
            touches_source_tree=False,
            resource_compliant=True,
            heldout_improvement=0.12,
            ci_low=0.04,
            adjusted_p_value=0.01,
            rollback_snapshot_id="snap-before-evo-1",
        )
        # Proposer role is unauthorized.
        denied = engine.propose_config_evolution(prop, role=AuthorityRole.PROPOSER)
        assert denied.accepted is False
        assert engine.evolution.current_config_hash == orig_hash

        accepted = engine.propose_config_evolution(prop, role=AuthorityRole.PROMOTION_GATE)
        assert accepted.accepted is True
        assert engine.evolution.current_config_hash != orig_hash

        restored = engine.rollback_config_evolution(expected_snapshot_id="snap-before-evo-1")
        assert restored["default_lr"] == 0.05
        assert engine.evolution.current_config_hash == orig_hash


def test_world_model_vs_random_ranking_ablation(tmp_path: Path) -> None:
    """Quick reproducible ablation confirming World Model advisory path behaves cleanly."""
    chal = ValidatedChallengerEnv()
    dse = TypedDseEngine()
    bundles = dse.propose_portfolio(round_id="abl")

    # Fast reference-only simulation to train & compare ranking policies deterministically.
    from amde.aim_ultra.ir import rollout_program

    wm = EmpiricalDiscoveryWorldModel(uncertainty_force_threshold=0.22, audit_sample_rate=0.25)
    for seed in range(1, 5):
        _, t = chal.emit_task({}, seed=seed, split_role=SplitRole.TRAIN)
        safe_lr = min(0.04, 0.5 / max(1.0, float(t.params["cond"])))
        for b in bundles:
            try:
                ro = rollout_program(b.program, t.x0, t.grad_fn, t.loss_fn, steps=12, lr=safe_lr)
                score = (ro["initial_loss"] - ro["final_loss"]) / max(1e-12, ro["initial_loss"])
            except Exception:
                score = -1.0
            wm.observe(program=b.program, task=t, score=score, cost_s=0.01)

    _, eval_task = chal.emit_task({}, seed=17, split_role=SplitRole.TRAIN)
    safe_lr = min(0.04, 0.5 / max(1.0, float(eval_task.params["cond"])))
    true_scores: dict[str, float] = {}
    for b in bundles:
        try:
            ro = rollout_program(b.program, eval_task.x0, eval_task.grad_fn, eval_task.loss_fn, steps=12, lr=safe_lr)
            true_scores[b.proposal.proposal_id] = (ro["initial_loss"] - ro["final_loss"]) / max(1e-12, ro["initial_loss"])
        except Exception:
            true_scores[b.proposal.proposal_id] = -1.0

    ranked = wm.rank_candidates(
        [(b.proposal.proposal_id, b.program, b.is_promotion_candidate) for b in bundles],
        eval_task,
        top_k_prioritize=2,
        seed=17,
    )
    wm_top2 = [r.proposal_id for r in ranked[:2]]
    wm_best = max(true_scores[pid] for pid in wm_top2)
    rng = random.Random(17)
    rand_top2 = rng.sample([b.proposal.proposal_id for b in bundles], k=2)
    rand_best = max(true_scores[pid] for pid in rand_top2)
    oracle_best = max(true_scores.values())

    assert len(wm_top2) == 2
    assert np.isfinite(wm_best) and np.isfinite(rand_best) and np.isfinite(oracle_best)
    assert oracle_best >= wm_best - 1e-12
    assert wm.telemetry()["n_train_observations"] == 4 * len(bundles)
