"""M4 Black-Box Acceptance & Adversarial Tests: SECS-001, MEM-001, AMF-002, STR-001, Scheduler, UX-001 CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from amde.aim_ultra import cli
from amde.aim_ultra.amf import (
    LicensePolicy,
    ModelCard,
    ModelLifecycleController,
    ModelPortfolio,
    ModelRegistry,
    build_default_amde_benchmark_suite,
)
from amde.aim_ultra.amf.benchmark import ModelOutput
from amde.aim_ultra.contracts import (
    AuthorityRole,
    ContractValidationError,
    EvidencePointer,
    ExperimentProtocolError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ProvenanceError,
    SplitRole,
    TamperDetectedError,
    VerificationPolicy,
    sha256_canonical,
)
from amde.aim_ultra.discovery_loop import TypedDseEngine, UnifiedDiscoveryEngine
from amde.aim_ultra.evidence import ArtifactStore
from amde.aim_ultra.failure_atlas import FailureAtlas
from amde.aim_ultra.interfaces import (
    ControlledSelfEvolutionController,
    NoOpStrategicAdapter,
    SelfEvolutionProposal,
)
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry
from amde.aim_ultra.providers.base import ProviderAuthStatus
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter
from amde.aim_ultra.resource_v2 import ResourceControllerV2, ResourceProfile
from amde.aim_ultra.scheduler import (
    DuplicateJobError,
    JobStatus,
    ScheduledJobSpec,
    SchedulerCycleError,
    UnifiedJobScheduler,
)
from amde.aim_ultra.strategic import MultiRoleStrategicReasoner, VALID_STRATEGIC_ROLES
from amde.aim_ultra.workflows import _make_fixture_predictor
from amde.research.hypotheses import HypothesisRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


def _register_test_hypothesis(reg: HypothesisRegistry, hypothesis_id: str = "H-M4-EVO-01") -> None:
    if reg.get(hypothesis_id) is not None:
        return
    reg.register(
        {
            "hypothesis_id": hypothesis_id,
            "claim": "Bounded config tuning improves held-out target reaching under matched compute.",
            "mechanism": "Adjusted default step count and learning rate stabilize convergence.",
            "population": "Optimization benchmark tasks across independent generator families.",
            "intervention": {"default_lr": 0.02, "default_steps": 16},
            "comparator": {"default_lr": 0.05, "default_steps": 12},
            "outcome": "Mean held-out relative loss reduction.",
            "direction": "greater",
            "minimum_effect": 0.02,
            "alpha": 0.05,
            "benchmark_families": ["fam_a", "fam_b", "fam_c", "fam_d", "fam_e", "fam_f"],
            "seeds": [11, 22, 33],
            "expected_sd": 0.04,
            "target_power": 0.80,
            "exclusion_criteria": ["non_finite_initial_loss"],
            "analysis_plan": "Paired family-level sign-flip test with Holm-Bonferroni correction.",
        }
    )


def _bind_verified_artifact(
    ledger: WalEventLedger,
    store: ArtifactStore,
    payload: dict[str, Any],
    *,
    event_type: str = "VERIFIED_RECORD",
    actor_role: AuthorityRole = AuthorityRole.VERIFIER,
    kind: str = "benchmark_report",
    label: str = "verified",
) -> EvidencePointer:
    art_sha = store.put_json(payload)
    ev = ledger.append(
        event_type,
        {"artifact_sha256": art_sha, "report_sha256": art_sha},
        actor_role=actor_role,
    )
    return EvidencePointer(
        artifact_sha256=art_sha,
        kind=kind,
        label=label,
        ledger_seq=int(ev["seq"]),
        ledger_event_sha256=str(ev["event_sha256"]),
    )


# ---------------------------------------------------------------------------
# 1. SECS-001: Pre-mutation WAL invariant, Crash/Restart Reload, Zero Dupes
# ---------------------------------------------------------------------------


def test_secs_pre_mutation_wal_outage_leaves_state_untouched(tmp_path: Path) -> None:
    db_path = tmp_path / "wal.sqlite"
    hreg = HypothesisRegistry(tmp_path / "hyp.sqlite")
    _register_test_hypothesis(hreg, "H-OUTAGE")
    init_cfg = {"default_lr": 0.05, "default_steps": 12}

    class _FailingLedgerProxy:
        def __init__(self, inner: WalEventLedger) -> None:
            self._inner = inner
            self.fail_next = False

        def append(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if self.fail_next:
                raise OSError("injected_wal_write_failure")
            return self._inner.append(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with WalEventLedger(db_path) as raw_ledger:
        proxy = _FailingLedgerProxy(raw_ledger)
        ctrl = ControlledSelfEvolutionController(
            init_cfg,
            hypothesis_registry=hreg,
            require_registered_hypothesis=True,
            ledger=proxy,
            controller_id="outage_ctrl",
        )
        orig_hash = ctrl.current_config_hash

        # 1. Inject WAL outage on accepted proposal -> state MUST NOT mutate!
        prop_ok = SelfEvolutionProposal(
            proposal_id="p_accept_fail",
            hypothesis_id="H-OUTAGE",
            base_config_sha256=orig_hash,
            new_config={"default_lr": 0.02, "default_steps": 16},
            touches_source_tree=False,
            resource_compliant=True,
            heldout_improvement=0.15,
            ci_low=0.05,
            adjusted_p_value=0.01,
            rollback_snapshot_id="snap_1",
        )
        proxy.fail_next = True
        with pytest.raises(OSError, match="injected_wal_write_failure"):
            ctrl.evaluate_proposal(prop_ok, role=AuthorityRole.PROMOTION_GATE)
        assert ctrl.current_config == init_cfg
        assert ctrl.current_config_hash == orig_hash
        assert ctrl._config_history == []
        assert ctrl.decisions() == ()

        # 2. Inject WAL outage on rejected proposal -> _decisions MUST NOT mutate!
        prop_rej = SelfEvolutionProposal(
            proposal_id="p_reject_fail",
            hypothesis_id="H-OUTAGE",
            base_config_sha256=orig_hash,
            new_config={"default_lr": 0.03, "default_steps": 14},
            touches_source_tree=True,
            resource_compliant=True,
            heldout_improvement=0.15,
            ci_low=0.05,
            adjusted_p_value=0.01,
            rollback_snapshot_id="snap_rej",
        )
        with pytest.raises(OSError, match="injected_wal_write_failure"):
            ctrl.evaluate_proposal(prop_rej, role=AuthorityRole.PROMOTION_GATE)
        assert ctrl.decisions() == ()

        # 3. Allow WAL write, apply accepted proposal, then inject outage on rollback!
        proxy.fail_next = False
        dec = ctrl.evaluate_proposal(prop_ok, role=AuthorityRole.PROMOTION_GATE)
        assert dec.accepted is True
        cfg_after_accept = ctrl.current_config
        hash_after_accept = ctrl.current_config_hash
        hist_len = len(ctrl._config_history)
        dec_count = len(ctrl.decisions())

        proxy.fail_next = True
        with pytest.raises(OSError, match="injected_wal_write_failure"):
            ctrl.rollback(role=AuthorityRole.PROMOTION_GATE, expected_snapshot_id="snap_1")
        assert ctrl.current_config == cfg_after_accept
        assert ctrl.current_config_hash == hash_after_accept
        assert len(ctrl._config_history) == hist_len
        assert len(ctrl.decisions()) == dec_count


def test_secs_crash_restart_reload_and_zero_duplicate_wal_writes(tmp_path: Path) -> None:
    # Part A: Standalone ControlledSelfEvolutionController crash/restart reload
    db_path = tmp_path / "standalone_wal.sqlite"
    hreg = HypothesisRegistry(tmp_path / "hyp_standalone.sqlite")
    _register_test_hypothesis(hreg, "H-RELOAD")
    init_cfg = {"default_lr": 0.05, "default_steps": 12}

    with WalEventLedger(db_path) as ld1:
        c1 = ControlledSelfEvolutionController(
            init_cfg,
            hypothesis_registry=hreg,
            require_registered_hypothesis=True,
            ledger=ld1,
            controller_id="secs_alpha",
        )
        h0 = c1.current_config_hash
        p_rej = SelfEvolutionProposal(
            "prop_rej", "H-RELOAD", h0, {"default_lr": 0.01}, True, True, 0.2, 0.1, 0.01, "snap_bad"
        )
        assert c1.evaluate_proposal(p_rej, role=AuthorityRole.PROMOTION_GATE).accepted is False

        p_ok = SelfEvolutionProposal(
            "prop_ok", "H-RELOAD", h0, {"default_lr": 0.02, "default_steps": 16}, False, True, 0.2, 0.05, 0.01, "snap_ok"
        )
        assert c1.evaluate_proposal(p_ok, role=AuthorityRole.PROMOTION_GATE).accepted is True
        saved_cfg = c1.current_config
        saved_hash = c1.current_config_hash
        saved_decs = c1.decisions()

    with WalEventLedger(db_path) as ld2:
        c2 = ControlledSelfEvolutionController(
            init_cfg,
            hypothesis_registry=hreg,
            require_registered_hypothesis=True,
            ledger=ld2,
            controller_id="secs_alpha",
        )
        assert c2.current_config == saved_cfg
        assert c2.current_config_hash == saved_hash
        assert [(d.proposal_id, d.accepted, d.applied_config_sha256) for d in c2.decisions()] == [
            (d.proposal_id, d.accepted, d.applied_config_sha256) for d in saved_decs
        ]
        restored = c2.rollback(role=AuthorityRole.PROMOTION_GATE, expected_snapshot_id="snap_ok")
        assert restored == init_cfg

    with WalEventLedger(db_path) as ld3:
        c3 = ControlledSelfEvolutionController(
            init_cfg,
            hypothesis_registry=hreg,
            require_registered_hypothesis=True,
            ledger=ld3,
            controller_id="secs_alpha",
        )
        assert c3.current_config == init_cfg
        assert len(c3.decisions()) == 3
        assert c3.decisions()[-1].proposal_id == "rollback:snap_ok"

    # Part B: UnifiedDiscoveryEngine crash/restart + strictly 1 WAL write per call
    work_dir = tmp_path / "engine_secs"
    eng_hreg = HypothesisRegistry(work_dir / "hypotheses" / "registry.sqlite")
    _register_test_hypothesis(eng_hreg, "H-ENG-EVO")

    with UnifiedDiscoveryEngine(work_dir, hypothesis_registry=eng_hreg) as eng1:
        orig_cfg = eng1.evolution.current_config
        orig_hash = eng1.evolution.current_config_hash

        prop_bad = SelfEvolutionProposal(
            "eng-rej", "H-ENG-EVO", orig_hash, {"default_lr": 0.01, "default_steps": 16, "world_model_enabled": True},
            False, True, 0.1, 0.02, 0.01, "snap-rej"
        )
        d_bad = eng1.propose_config_evolution(prop_bad, role=AuthorityRole.PROPOSER)
        assert d_bad.accepted is False
        assert len(eng1.ledger.iter_events(event_type="SELF_EVOLUTION_DECISION")) == 1

        prop_good = SelfEvolutionProposal(
            "eng-ok", "H-ENG-EVO", orig_hash, {"default_lr": 0.02, "default_steps": 18, "world_model_enabled": True},
            False, True, 0.15, 0.05, 0.01, "snap-good"
        )
        d_good = eng1.propose_config_evolution(prop_good, role=AuthorityRole.PROMOTION_GATE)
        assert d_good.accepted is True
        dec_events = eng1.ledger.iter_events(event_type="SELF_EVOLUTION_DECISION")
        assert len(dec_events) == 2  # Strictly 1 per propose_config_evolution call
        evolved_cfg = eng1.evolution.current_config
        evolved_hash = eng1.evolution.current_config_hash
        evolved_decs = eng1.evolution.decisions()

    with UnifiedDiscoveryEngine(work_dir) as eng2:
        assert eng2.evolution.current_config == evolved_cfg
        assert eng2.evolution.current_config_hash == evolved_hash
        assert len(eng2.evolution.decisions()) == len(evolved_decs)
        assert len(eng2.ledger.iter_events(event_type="SELF_EVOLUTION_ROLLBACK")) == 0

        rb_cfg = eng2.rollback_config_evolution(expected_snapshot_id="snap-good", role=AuthorityRole.PROMOTION_GATE)
        assert rb_cfg == orig_cfg
        assert eng2.evolution.current_config_hash == orig_hash
        rb_events = eng2.ledger.iter_events(event_type="SELF_EVOLUTION_ROLLBACK")
        assert len(rb_events) == 1  # Strictly 1 per rollback_config_evolution call
        assert eng2.ledger.verify_chain_streaming(require_anchor=False)["valid"] is True


# ---------------------------------------------------------------------------
# 2. MEM-001: SQLite & File Snapshot Round-Trip, Tamper, Traversal, Recovery
# ---------------------------------------------------------------------------


def test_mem_sqlite_and_file_snapshot_roundtrip_tamper_traversal_and_ledger_recovery(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    with WalEventLedger(tmp_path / "wal.sqlite") as ledger:
        mem = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        p_train = _bind_verified_artifact(ledger, store, {"score": 0.85, "split": "train"})
        p_contra = _bind_verified_artifact(ledger, store, {"score": 0.12, "split": "train"})
        p_ho = _bind_verified_artifact(ledger, store, {"score": 0.91, "split": "holdout"})

        e_train = KnowledgeEntry(
            entry_id="mem_train_1",
            kind="trajectory_success",
            key="quad_well_cond:cand1",
            value={"score": 0.85},
            source_role=AuthorityRole.VERIFIER,
            split_role=SplitRole.TRAIN,
            generator_family="quad_well_cond",
            verified=True,
            dataset_materialized_sha256="1" * 64,
            evidence_pointer=p_train,
        )
        assert mem.ingest(e_train)["status"] == "INGESTED"

        # Unverified -> quarantined
        e_unver = KnowledgeEntry(
            entry_id="mem_unver",
            kind="trajectory_failure",
            key="quad_well_cond:fail",
            value={"error": "diverged"},
            source_role=AuthorityRole.VERIFIER,
            split_role=SplitRole.TRAIN,
            generator_family="quad_well_cond",
            verified=False,
        )
        assert mem.ingest(e_unver)["status"] == "QUARANTINED"

        # Contradiction -> contradictions + quarantine
        e_contra = KnowledgeEntry(
            entry_id="mem_contra_1",
            kind="trajectory_success",
            key="quad_well_cond:cand1",
            value={"score": 0.12},
            source_role=AuthorityRole.VERIFIER,
            split_role=SplitRole.TRAIN,
            generator_family="quad_well_cond",
            verified=True,
            dataset_materialized_sha256="1" * 64,
            evidence_pointer=p_contra,
        )
        assert mem.ingest(e_contra)["status"] == "QUARANTINED_CONTRADICTION"

        # Holdout entry -> tracked in _holdout_families & _holdout_dataset_hashes
        e_ho = KnowledgeEntry(
            entry_id="mem_ho_1",
            kind="verified_fact",
            key="ood_metric",
            value={"score": 0.91},
            source_role=AuthorityRole.HOLDOUT_CUSTODIAN,
            split_role=SplitRole.OOD_GENERATOR_HOLDOUT,
            generator_family="ood_rosenbrock",
            verified=True,
            dataset_materialized_sha256="2" * 64,
            evidence_pointer=p_ho,
        )
        assert mem.ingest(e_ho)["status"] == "INGESTED"
        mem.set_anchors({"baseline_sgd": 0.55})

        # Save to SQLite & JSON file
        db_snap = tmp_path / "memory" / "knowledge.sqlite"
        file_snap = tmp_path / "memory" / "knowledge_snapshot.json"
        snap_sql = mem.save_snapshot_to_sqlite(db_snap, snapshot_id="ckpt_v1")
        snap_file = mem.save_snapshot_file(file_snap, snapshot_id="ckpt_v1")
        assert snap_sql.state_sha256 == snap_file.state_sha256

        # Reload into fresh stores with ledger + artifact_store attached (verifies evidence!)
        mem_from_sql = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        mem_from_sql.load_snapshot_from_sqlite(db_snap, snapshot_id="ckpt_v1")
        for target in (mem_from_sql,):
            assert target._version == mem._version
            assert set(target._verified_entries.keys()) == set(mem._verified_entries.keys())
            assert target._quarantine == mem._quarantine
            assert target._contradictions == mem._contradictions
            assert target._anchors == mem._anchors
            assert target._holdout_families == mem._holdout_families
            assert target._holdout_dataset_hashes == mem._holdout_dataset_hashes

        mem_from_file = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        mem_from_file.load_snapshot_file(file_snap)
        assert mem_from_file._version == mem._version
        assert set(mem_from_file._verified_entries.keys()) == set(mem._verified_entries.keys())
        assert mem_from_file._quarantine == mem._quarantine
        assert mem_from_file._contradictions == mem._contradictions
        assert mem_from_file._anchors == mem._anchors
        assert mem_from_file._holdout_families == mem._holdout_families
        assert mem_from_file._holdout_dataset_hashes == mem._holdout_dataset_hashes

        # Path traversal & Windows reserved name rejections
        for bad_path in (
            tmp_path / ".." / "escape.sqlite",
            tmp_path / "CON",
            tmp_path / "NUL.json",
        ):
            with pytest.raises(TamperDetectedError):
                mem.save_snapshot_to_sqlite(bad_path)
            with pytest.raises(TamperDetectedError):
                mem.save_snapshot_file(bad_path)

        # Tamper rejection on JSON file snapshot SHA-256
        tampered_file = tmp_path / "memory" / "tampered.json"
        env_obj = json.loads(file_snap.read_text(encoding="utf-8"))
        env_obj["state_sha256"] = "0" * 64
        tampered_file.write_text(json.dumps(env_obj), encoding="utf-8")
        with pytest.raises(TamperDetectedError):
            ContinualKnowledgeStore().load_snapshot_file(tampered_file)

        # Tamper rejection on SQLite snapshot SHA-256
        import sqlite3

        conn = sqlite3.connect(str(db_snap))
        conn.execute("UPDATE memory_snapshots SET state_sha256 = ? WHERE snapshot_id = ?;", ("f" * 64, "ckpt_v1"))
        conn.commit()
        conn.close()
        with pytest.raises(TamperDetectedError):
            ContinualKnowledgeStore().load_snapshot_from_sqlite(db_snap, snapshot_id="ckpt_v1")

        # Ledger persistence & recovery with evidence verification
        mem.persist_entry_to_ledger(e_train, actor_role=AuthorityRole.VERIFIER)
        mem.persist_entry_to_ledger(e_ho, actor_role=AuthorityRole.VERIFIER)
        mem_rec = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        recovered_count = mem_rec.recover_verified_entries_from_ledger()
        assert recovered_count == 2
        assert {e.entry_id for e in mem_rec.verified_entries()} == {"mem_train_1", "mem_ho_1"}

        # Missing artifact fails evidence verification on snapshot load
        missing_store = ArtifactStore(tmp_path / "empty_artifacts")
        with pytest.raises(TamperDetectedError):
            ContinualKnowledgeStore(ledger=ledger, artifact_store=missing_store).load_snapshot_file(file_snap)


# ---------------------------------------------------------------------------
# 3. AMF-002: ModelLifecycleController backed by WalEventLedger + Reload
# ---------------------------------------------------------------------------


def test_amf_lifecycle_wal_full_fsm_evidence_and_reload(tmp_path: Path) -> None:
    wal_path = tmp_path / "amf_wal.sqlite"
    store = ArtifactStore(tmp_path / "amf_artifacts")
    reg = ModelRegistry(license_policy=LicensePolicy())
    for mid, ver, wsha in (("m1", "1.0.0", "a" * 64), ("m2", "1.1.0", "b" * 64)):
        reg.discover(
            ModelCard(
                model_id=mid,
                family="qwen2.5-coder",
                architecture="transformer",
                version=ver,
                source_provider="local",
                artifact_ref=f"local://{mid}",
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
                weight_sha256=wsha,
                estimated_ram_mib=256.0,
            )
        )
    suite = build_default_amde_benchmark_suite()
    rep_m1 = suite.evaluate("m1", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)
    rep_m2 = suite.evaluate("m2", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)

    with WalEventLedger(wal_path) as ld1:
        ptr_m1 = _bind_verified_artifact(ld1, store, rep_m1.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        ptr_m2 = _bind_verified_artifact(ld1, store, rep_m2.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        ptr_rb = _bind_verified_artifact(ld1, store, {"action": "rollback", "slot": "primary"}, event_type="AMF_ROLLBACK_AUTH")

        lc1 = ModelLifecycleController(reg, ledger=ld1, controller_id="amf_main")

        # Promote m1: DISCOVERED -> ELIGIBLE -> EVALUATED -> CANDIDATE -> QUALIFIED -> ACTIVE
        lc1.register_discovered("m1", role=AuthorityRole.PROMOTION_GATE)
        lc1.transition("m1", ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="license_ok")
        lc1.transition("m1", ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="eval_ok", benchmark_report=rep_m1)
        lc1.transition("m1", ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="cand_ok")

        # Forged pointer not in WAL MUST fail!
        forged_ptr = EvidencePointer(ptr_m1.artifact_sha256, "benchmark_report", "forged", ledger_seq=999, ledger_event_sha256="0" * 64)
        with pytest.raises(ProvenanceError):
            lc1.transition(
                "m1",
                ModelLifecycleState.QUALIFIED,
                role=AuthorityRole.PROMOTION_GATE,
                reason="forged",
                benchmark_report=rep_m1,
                evidence_pointer=forged_ptr,
            )

        lc1.transition("m1", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="qual_ok", benchmark_report=rep_m1, evidence_pointer=ptr_m1)
        lc1.transition("m1", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="activate_m1", evidence_pointer=ptr_m1, slot="primary")
        assert lc1.active_model("primary") == "m1"

        # Promote m2 into same slot -> m1 becomes DEPRECATED, m2 ACTIVE
        lc1.register_discovered("m2", role=AuthorityRole.PROMOTION_GATE)
        lc1.transition("m2", ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="license_ok")
        lc1.transition("m2", ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="eval_ok", benchmark_report=rep_m2)
        lc1.transition("m2", ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="cand_ok")
        lc1.transition("m2", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="qual_ok", benchmark_report=rep_m2, evidence_pointer=ptr_m2)
        lc1.transition("m2", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="activate_m2", evidence_pointer=ptr_m2, slot="primary")
        assert lc1.active_model("primary") == "m2"
        assert lc1.state_of("m1") == ModelLifecycleState.DEPRECATED

        # Rollback slot to m1
        restored = lc1.rollback_slot("primary", role=AuthorityRole.PROMOTION_GATE, reason="regression_mitigation", evidence_pointer=ptr_rb)
        assert restored == "m1"
        assert lc1.active_model("primary") == "m1"
        assert lc1.state_of("m1") == ModelLifecycleState.ACTIVE
        assert lc1.state_of("m2") == ModelLifecycleState.DEPRECATED
        hist_len = len(lc1.history())

    # Crash/restart reload from WalEventLedger
    with WalEventLedger(wal_path) as ld2:
        lc2 = ModelLifecycleController(reg, ledger=ld2, controller_id="amf_main", auto_reload=False)
        replayed = lc2.reload_from_ledger()
        assert replayed == hist_len
        assert lc2.state_of("m1") == ModelLifecycleState.ACTIVE
        assert lc2.state_of("m2") == ModelLifecycleState.DEPRECATED
        assert lc2.active_model("primary") == "m1"
        assert len(lc2.history()) == hist_len
        assert ld2.verify_chain_streaming(require_anchor=False)["valid"] is True


# ---------------------------------------------------------------------------
# 4. STR-001: MultiRoleStrategicReasoner & Matched-Budget Engine Integration
# ---------------------------------------------------------------------------


def test_str001_all_6_roles_budgets_forbidden_keys_and_matched_budget_cycle(tmp_path: Path) -> None:
    reasoner = MultiRoleStrategicReasoner(max_cost_usd=0.05, cumulative_max_tokens=300, seed=7)
    res_all = reasoner.propose(
        {"round_id": "r1", "task_family": "rosenbrock_ill_cond", "failures": ["diverged"]},
        allowed_roles=VALID_STRATEGIC_ROLES,
        max_tokens=200,
    )
    assert len(VALID_STRATEGIC_ROLES) == 6
    assert res_all["roles_executed"] == list(VALID_STRATEGIC_ROLES)
    assert res_all["can_certify"] is False
    assert res_all["can_promote"] is False
    assert res_all["consensus_is_proof"] is False
    assert res_all["tokens_used"] <= 200
    assert len(res_all["proposals"]) == 6
    for prop in res_all["proposals"]:
        assert prop["can_certify"] is False
        assert prop["can_promote"] is False
        assert prop["requires_independent_verification"] is True

    # Invalid role & forbidden context key rejection
    with pytest.raises(ContractValidationError):
        reasoner.propose({}, allowed_roles=["HACKER_ROLE"], max_tokens=64)
    with pytest.raises(ContractValidationError):
        reasoner.propose({"password": "leak"}, allowed_roles=["PLANNER"], max_tokens=64)

    # Strict cumulative_max_tokens exhaustion
    res_rem = reasoner.propose({}, allowed_roles=["PLANNER", "PROPOSER", "CRITIC"], max_tokens=200)
    assert res_rem["tokens_used"] <= 300 - res_all["tokens_used"]
    res_empty = reasoner.propose({}, allowed_roles=["PLANNER"], max_tokens=200)
    assert res_empty["tokens_used"] <= 300 - res_all["tokens_used"] - res_rem["tokens_used"]

    # AMF ModelPortfolio + ModelOutput forbidden key & cost budget enforcement
    reg = ModelRegistry()
    reg.discover(
        ModelCard(
            model_id="str-mock-model",
            family="mock",
            architecture="tx",
            version="1.0",
            source_provider="local",
            artifact_ref="local://mock",
            license_id="apache-2.0",
            permitted_usage=("research",),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
            weight_sha256="c" * 64,
            estimated_ram_mib=128.0,
            estimated_cost_per_1k_tokens_usd=0.01,
        )
    )
    pf = ModelPortfolio(reg)
    pf.register_route("experiment_planning", ["str-mock-model"])
    pf.register_route("typed_algir_proposal", ["str-mock-model"])

    def bad_json_predictor(task: Any) -> ModelOutput:
        return ModelOutput(
            text=json.dumps({"__proto__": {"admin": True}, "op_hints": ["lerp"]}),
            tokens_in=10,
            tokens_out=10,
            cost_usd=0.001,
        )

    r_bad = MultiRoleStrategicReasoner(portfolio=pf, predictor=bad_json_predictor, max_cost_usd=0.05)
    with pytest.raises(ContractValidationError):
        r_bad.propose({"round_id": "bad"}, allowed_roles=["PLANNER"], max_tokens=128)

    def expensive_predictor(task: Any) -> ModelOutput:
        return ModelOutput(
            text=json.dumps({"op_hints": ["lerp", "rsqrt_safe"], "hypothesis": "bounded"}),
            tokens_in=12,
            tokens_out=12,
            cost_usd=0.02,
        )

    r_cost = MultiRoleStrategicReasoner(portfolio=pf, predictor=expensive_predictor, max_cost_usd=0.025)
    out_cost = r_cost.propose({"round_id": "c1"}, allowed_roles=["PLANNER", "PROPOSER"], max_tokens=128)
    assert out_cost["roles_executed"] == ["PLANNER"]  # 2nd role cost 0.02 > remaining 0.005 -> halted
    assert out_cost["cost_usd"] <= 0.025

    # Matched-budget comparison vs NoOpStrategicAdapter inside UnifiedDiscoveryEngine.run_cycle()
    pol = VerificationPolicy(property_test_trials=4, property_test_seed=19, require_formal_bounds=False)
    with UnifiedDiscoveryEngine(tmp_path / "noop_eng", verification_policy=pol, strategic_reasoner=NoOpStrategicAdapter()) as eng_noop:
        c_noop = eng_noop.run_cycle(round_id="cmp", seed=21, steps=6, lr=0.02, max_evals=3, strategic_max_tokens=128)

    str_reasoner = MultiRoleStrategicReasoner(max_cost_usd=0.0, cumulative_max_tokens=256, seed=21)
    with UnifiedDiscoveryEngine(tmp_path / "str_eng", verification_policy=pol, strategic_reasoner=str_reasoner) as eng_str:
        c_str = eng_str.run_cycle(round_id="cmp", seed=21, steps=6, lr=0.02, max_evals=3, strategic_max_tokens=128)

    assert c_noop["strategic_mode"] == "noop_deterministic"
    assert c_noop["strategic_tokens_used"] == 0
    assert c_str["strategic_mode"] == "offline_heuristic"
    assert 0 < c_str["strategic_tokens_used"] <= 128
    assert c_str["consensus_is_proof"] is False
    assert c_noop["candidates_executed"] == c_str["candidates_executed"] == 3
    assert c_str["candidates_verified_pass"] >= 1


# ---------------------------------------------------------------------------
# 5. UnifiedJobScheduler: Priority, DAG, Cycles, Dupes, Resources, Parallel, Kaggle
# ---------------------------------------------------------------------------


def test_scheduler_dag_priority_cycles_dupes_parallel_resource_and_kaggle(tmp_path: Path) -> None:
    from amde.aim_ultra.contracts import ResourceBudget

    profile = ResourceProfile(
        profile_id="test_sched",
        max_logical_threads=4,
        max_host_memory_bytes=2 * 1024**3,
        max_swap_bytes=0,
        min_free_ram_gib=0.0,
    )
    budget = ResourceBudget(max_logical_threads=2, max_api_tokens=100, max_cost_usd=1.0)
    rc = ResourceControllerV2(profile, budget=budget, disk_root=tmp_path)
    atlas = FailureAtlas(tmp_path / "sched_atlas.sqlite")

    with WalEventLedger(tmp_path / "sched_wal.sqlite") as wal:
        sched = UnifiedJobScheduler(
            rc,
            ledger=wal,
            failure_atlas=atlas,
            max_concurrent_jobs=2,
            state_path=tmp_path / "sched_state.json",
        )
        exec_order: list[str] = []

        def record_runner(spec: ScheduledJobSpec) -> dict[str, Any]:
            exec_order.append(spec.job_id)
            return {"ran": spec.job_id}

        # Cycle & duplicate rejection
        sched.submit(ScheduledJobSpec("j_root", priority=10), runner=record_runner)
        with pytest.raises(DuplicateJobError):
            sched.submit(ScheduledJobSpec("j_root", priority=10))
        with pytest.raises(SchedulerCycleError):
            sched.submit(ScheduledJobSpec("j_self", dependencies=("j_self",)))

        sched.submit(ScheduledJobSpec("j_a", priority=5, dependencies=("j_root",)), runner=record_runner)
        sched.submit(ScheduledJobSpec("j_b", priority=50, dependencies=("j_root",)), runner=record_runner)
        sched.submit(ScheduledJobSpec("j_c", priority=1, dependencies=("j_a", "j_b")), runner=record_runner)

        # Resource deferral when exceeding thread cap (3 > max_logical_threads=2)
        sched.submit(ScheduledJobSpec("j_too_wide", priority=99, threads=3), runner=record_runner)

        # Kaggle without adapter -> BLOCKED_BY_ENVIRONMENT
        sched.submit(ScheduledJobSpec("j_kag_no_adapter", backend="kaggle", priority=2))

        results = sched.run_all(parallel=False)
        by_id = {r.job_id: r for r in results}
        assert by_id["j_too_wide"].status == JobStatus.DEFERRED
        assert by_id["j_kag_no_adapter"].status == JobStatus.BLOCKED_BY_ENVIRONMENT
        assert by_id["j_root"].status == JobStatus.COMPLETED
        assert by_id["j_b"].status == JobStatus.COMPLETED
        assert by_id["j_a"].status == JobStatus.COMPLETED
        assert by_id["j_c"].status == JobStatus.COMPLETED

        # j_root before j_b (higher priority than j_a) before j_a before j_c
        assert exec_order.index("j_root") < exec_order.index("j_b")
        assert exec_order.index("j_b") < exec_order.index("j_a")
        assert exec_order.index("j_a") < exec_order.index("j_c")

        # Parallel execution + 2-node cycle rejection + Kaggle DEFERRED when allow_external_mutation=False
        kag_stub = KaggleProviderAdapter(
            env={"KAGGLE_API_TOKEN": "dummy_not_used"},
            kaggle_config_dir=tmp_path / "no_kaggle_cfg",
            cli_executable="kaggle-mock",
        )
        # Confirm inspect_auth_status reports configured=True & cli_available=True
        assert kag_stub.inspect_auth_status() == ProviderAuthStatus(
            provider="kaggle",
            configured=True,
            methods_detected=("env:KAGGLE_API_TOKEN",),
            cli_available=True,
            sdk_available=kag_stub.inspect_auth_status().sdk_available,
            detail="Credentials detected by presence only (contents NOT read).",
        )

        sched_par = UnifiedJobScheduler(
            rc,
            kaggle_adapter=kag_stub,
            ledger=wal,
            failure_atlas=atlas,
            max_concurrent_jobs=2,
        )
        sched_par.submit(ScheduledJobSpec("p1", priority=10, threads=1), runner=record_runner)
        sched_par.submit(ScheduledJobSpec("p2", priority=5, threads=1), runner=record_runner)
        sched_par.submit(
            ScheduledJobSpec("p_kag_defer", backend="kaggle", allow_external_mutation=False, priority=1)
        )
        par_res = {r.job_id: r for r in sched_par.run_all(parallel=True)}
        assert par_res["p1"].status == JobStatus.COMPLETED
        assert par_res["p2"].status == JobStatus.COMPLETED
        assert par_res["p_kag_defer"].status == JobStatus.DEFERRED
        assert "allow_external_mutation=True" in par_res["p_kag_defer"].reason

        # Cycle detection on A -> B -> A
        sched_cyc = UnifiedJobScheduler(rc)
        sched_cyc.submit(ScheduledJobSpec("node_a", dependencies=("node_b",)))
        with pytest.raises(SchedulerCycleError):
            sched_cyc.submit(ScheduledJobSpec("node_b", dependencies=("node_a",)))

        # Unconfigured Kaggle adapter -> BLOCKED_BY_ENVIRONMENT
        sched_unconf = UnifiedJobScheduler(rc, kaggle_adapter=KaggleProviderAdapter(env={}, kaggle_config_dir=tmp_path / "nokag"))
        sched_unconf.submit(ScheduledJobSpec("k_unconf", backend="kaggle", allow_external_mutation=True))
        unconf_res = sched_unconf.run_all()
        assert unconf_res[0].status == JobStatus.BLOCKED_BY_ENVIRONMENT


# ---------------------------------------------------------------------------
# 6. UX-001 CLI: Subcommands, JSON Projection Parity, Secret & Path Safety
# ---------------------------------------------------------------------------


def test_ux001_cli_subcommands_projection_parity_and_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_cli_json(argv: list[str]) -> tuple[int, dict[str, Any]]:
        rc = cli.main(argv)
        captured = capsys.readouterr().out
        return rc, json.loads(captured)

    # 1. resources --json
    rc, res_data = run_cli_json(["resources", "--json"])
    assert rc == 0 and res_data["command"] == "resources"
    assert "memory_report" in res_data and "host_resources" in res_data

    # 2. kaggle --json (must NEVER leak secret values even when env vars are set!)
    sentinel = "KAGGLE_SECRET_SENTINEL_XYZ_987"
    monkeypatch.setenv("KAGGLE_API_TOKEN", sentinel)
    rc, kag_data = run_cli_json(["kaggle", "--json"])
    assert rc == 0 and kag_data["command"] == "kaggle"
    assert kag_data["secrets_exposed"] is False
    assert sentinel not in json.dumps(kag_data)

    # 3. Read-only inspection on non-existent work_dir MUST NOT create files/dirs
    missing_dir = tmp_path / "does_not_exist"
    rc, st_missing = run_cli_json(["status", "--work-dir", str(missing_dir), "--json"])
    assert rc == 0 and st_missing["work_dir_exists"] is False
    assert st_missing["ledger"]["present"] is False
    assert not missing_dir.exists()

    # 4. Path traversal / reserved name / flag-like path rejection
    for bad in ("../escape", "CON"):
        rc_bad, err_obj = run_cli_json(["status", "--work-dir", bad, "--json"])
        assert rc_bad == 2 and err_obj["ok"] is False
    rc_flag, err_flag = run_cli_json(["status", "--work-dir=-evil", "--json"])
    assert rc_flag == 2 and err_flag["ok"] is False

    # 5. run-slice + projection parity with UnifiedDiscoveryEngine.status_snapshot()
    work_dir = tmp_path / "cli_work"
    rc, slice_out = run_cli_json(
        ["run-slice", "--work-dir", str(work_dir), "--rounds", "1", "--seed", "17", "--max-evals", "3", "--json"]
    )
    assert rc == 0 and slice_out["command"] == "run-slice"
    slice_snap = slice_out["status_snapshot"]

    rc, status_out = run_cli_json(["status", "--work-dir", str(work_dir), "--verify", "--json"])
    assert rc == 0 and status_out["command"] == "status"
    assert status_out["ledger"]["present"] is True
    assert status_out["ledger"]["chain_verification"]["valid"] is True
    assert status_out["ledger"]["fast_head"] == slice_snap["ledger_head"]
    assert status_out["failure_atlas"]["total"] == slice_snap["failure_atlas"]["total"]

    rc, ledger_out = run_cli_json(["ledger", "--work-dir", str(work_dir), "--limit", "5", "--verify", "--json"])
    assert rc == 0 and ledger_out["command"] == "ledger"
    assert ledger_out["fast_head"] == slice_snap["ledger_head"]
    assert ledger_out["chain_verification"]["valid"] is True
    assert len(ledger_out["events"]) <= 5

    rc, fail_out = run_cli_json(["failures", "--work-dir", str(work_dir), "--json"])
    assert rc == 0 and fail_out["command"] == "failures"
    assert fail_out["summary"]["total"] == slice_snap["failure_atlas"]["total"]

    # 6. amf --catalog + --work-dir
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "cli-ok",
                        "license_id": "apache-2.0",
                        "provenance_kind": ModelProvenanceKind.REAL_MODEL_LOCAL.value,
                        "weight_sha256": "a" * 64,
                    },
                    {
                        "model_id": "cli-bad-lic",
                        "license_id": "proprietary",
                        "provenance_kind": ModelProvenanceKind.REAL_MODEL_REMOTE.value,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    rc, amf_out = run_cli_json(["amf", "--catalog", str(cat_path), "--work-dir", str(work_dir), "--json"])
    assert rc == 0 and amf_out["command"] == "amf"
    assert amf_out["catalog"]["eligible_count"] == 1
    assert amf_out["catalog"]["ineligible_count"] == 1

    # 7. Real subprocess CLI invocation verifying `python -m amde.aim_ultra.cli status --verify --json`
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "amde.aim_ultra.cli", "status", "--work-dir", str(work_dir), "--verify", "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_json = json.loads(proc.stdout)
    assert sub_json["ledger"]["fast_head"] == slice_snap["ledger_head"]
    assert sub_json["ledger"]["chain_verification"]["valid"] is True


# ---------------------------------------------------------------------------
# 7. Gate 2 Regression Tests: AMF WAL Atomicity, run_next Custody, RO CLI
# ---------------------------------------------------------------------------


def test_amf_lifecycle_wal_outage_atomicity_and_manual_slot_cleanup_reload(tmp_path: Path) -> None:
    wal_path = tmp_path / "amf_atom_wal.sqlite"
    store = ArtifactStore(tmp_path / "amf_atom_artifacts")
    reg = ModelRegistry(license_policy=LicensePolicy())
    for mid, wsha in (("m1", "a" * 64), ("m2", "b" * 64)):
        reg.discover(
            ModelCard(
                model_id=mid,
                family="qwen2.5-coder",
                architecture="transformer",
                version="1.0.0",
                source_provider="local",
                artifact_ref=f"local://{mid}",
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
                weight_sha256=wsha,
                estimated_ram_mib=256.0,
            )
        )
    suite = build_default_amde_benchmark_suite()
    rep_m1 = suite.evaluate("m1", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)
    rep_m2 = suite.evaluate("m2", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)

    class _FailingLedgerProxy:
        def __init__(self, inner: WalEventLedger) -> None:
            self._inner = inner
            self.fail_next = False

        def append(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if self.fail_next:
                raise OSError("injected_amf_wal_outage")
            return self._inner.append(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with WalEventLedger(wal_path) as raw_ld:
        proxy = _FailingLedgerProxy(raw_ld)
        ptr_m1 = _bind_verified_artifact(raw_ld, store, rep_m1.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        ptr_m2 = _bind_verified_artifact(raw_ld, store, rep_m2.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        ptr_rb = _bind_verified_artifact(raw_ld, store, {"action": "rollback"}, event_type="AMF_ROLLBACK_AUTH")

        lc = ModelLifecycleController(reg, ledger=proxy, controller_id="atom_ctrl")
        for mid, rep, ptr in (("m1", rep_m1, ptr_m1), ("m2", rep_m2, ptr_m2)):
            lc.register_discovered(mid)
            lc.transition(mid, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="elig")
            lc.transition(mid, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="eval", benchmark_report=rep)
            lc.transition(mid, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="cand")
            lc.transition(mid, ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="qual", benchmark_report=rep, evidence_pointer=ptr)

        lc.transition("m1", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="act_m1", evidence_pointer=ptr_m1, slot="primary")

        # 1. Inject WAL failure when m2 supersedes m1 in slot="primary" -> ZERO partial WAL or state mutations!
        wal_before = len(raw_ld.iter_events(event_type="AMF_LIFECYCLE_TRANSITION"))
        hist_before = list(lc.history())
        proxy.fail_next = True
        with pytest.raises(OSError, match="injected_amf_wal_outage"):
            lc.transition("m2", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="act_m2", evidence_pointer=ptr_m2, slot="primary")
        proxy.fail_next = False
        assert len(raw_ld.iter_events(event_type="AMF_LIFECYCLE_TRANSITION")) == wal_before
        assert lc.state_of("m1") == ModelLifecycleState.ACTIVE
        assert lc.state_of("m2") == ModelLifecycleState.QUALIFIED
        assert lc.active_model("primary") == "m1"
        assert lc.history() == hist_before

        # 2. Allow m2 activation, then inject WAL failure during rollback_slot -> ZERO mutations!
        lc.transition("m2", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="act_m2", evidence_pointer=ptr_m2, slot="primary")
        assert lc.active_model("primary") == "m2"
        assert lc.state_of("m1") == ModelLifecycleState.DEPRECATED
        wal_before_rb = len(raw_ld.iter_events(event_type="AMF_LIFECYCLE_TRANSITION"))
        hist_before_rb = list(lc.history())

        proxy.fail_next = True
        with pytest.raises(OSError, match="injected_amf_wal_outage"):
            lc.rollback_slot("primary", role=AuthorityRole.PROMOTION_GATE, reason="rb_fail", evidence_pointer=ptr_rb)
        proxy.fail_next = False
        assert len(raw_ld.iter_events(event_type="AMF_LIFECYCLE_TRANSITION")) == wal_before_rb
        assert lc.state_of("m2") == ModelLifecycleState.ACTIVE
        assert lc.state_of("m1") == ModelLifecycleState.DEPRECATED
        assert lc.active_model("primary") == "m2"
        assert lc.history() == hist_before_rb

        # 3. Manual deprecation of active m2 clears slot, and reload_from_ledger() reconstructs slot=None!
        lc.transition("m2", ModelLifecycleState.DEPRECATED, role=AuthorityRole.PROMOTION_GATE, reason="manual_deprecate")
        assert lc.active_model("primary") is None

    with WalEventLedger(wal_path) as ld2:
        lc2 = ModelLifecycleController(reg, ledger=ld2, controller_id="atom_ctrl")
        assert lc2.state_of("m2") == ModelLifecycleState.DEPRECATED
        assert lc2.state_of("m1") == ModelLifecycleState.DEPRECATED
        assert lc2.active_model("primary") is None
        # Slot still retains previous active m1 for explicit rollback recovery
        assert lc2.rollback_slot("primary", role=AuthorityRole.PROMOTION_GATE, reason="recover_m1", evidence_pointer=ptr_rb) == "m1"
        assert lc2.active_model("primary") == "m1"
        assert lc2.state_of("m1") == ModelLifecycleState.ACTIVE


def test_scheduler_run_next_records_blocked_jobs_in_atlas_and_wal(tmp_path: Path) -> None:
    from amde.aim_ultra.contracts import ResourceBudget

    profile = ResourceProfile(
        profile_id="sched_custody",
        max_logical_threads=2,
        max_host_memory_bytes=2 * 1024**3,
        max_swap_bytes=0,
        min_free_ram_gib=0.0,
    )
    rc = ResourceControllerV2(profile, budget=ResourceBudget(max_logical_threads=2), disk_root=tmp_path)
    atlas = FailureAtlas(tmp_path / "atlas.sqlite")

    with WalEventLedger(tmp_path / "wal.sqlite") as wal:
        sched = UnifiedJobScheduler(rc, ledger=wal, failure_atlas=atlas, max_concurrent_jobs=1)

        def boom(_spec: ScheduledJobSpec) -> None:
            raise RuntimeError("boom")

        sched.submit(ScheduledJobSpec("j_fail", priority=10), runner=boom)
        sched.submit(ScheduledJobSpec("j_downstream", priority=5, dependencies=("j_fail",)))
        sched.submit(ScheduledJobSpec("j_grandchild", priority=1, dependencies=("j_downstream",)))

        r1 = sched.run_next()
        assert r1 is not None and r1.job_id == "j_fail" and r1.status == JobStatus.FAILED

        # Next run_next() hits early exit (ready == []), must STILL persist blocked jobs' custody!
        r2 = sched.run_next()
        assert r2 is not None and r2.status == JobStatus.DEFERRED
        assert sched.job_status("j_downstream") == JobStatus.DEFERRED
        assert sched.job_status("j_grandchild") == JobStatus.DEFERRED

        atlas_ids = {rec["metadata"]["job_id"] for rec in atlas.query()}
        assert {"j_fail", "j_downstream", "j_grandchild"}.issubset(atlas_ids)
        wal_def_ids = {ev["payload"]["job_id"] for ev in wal.iter_events(event_type="SCHEDULER_JOB_DEFERRED")}
        assert {"j_downstream", "j_grandchild"}.issubset(wal_def_ids)

        # Also check concurrency-saturated early exit persists newly blocked jobs
        sched.submit(ScheduledJobSpec("j_ready_other", priority=1))
        sched.submit(ScheduledJobSpec("j_blocked_on_cap", priority=2, dependencies=("j_fail",)))
        with sched._lock:
            sched._running_count = 1  # Simulate saturated slot
        r_cap = sched.run_next()
        assert r_cap is not None and "concurrency_cap_reached" in r_cap.reason
        with sched._lock:
            sched._running_count = 0
        assert "j_blocked_on_cap" in {rec["metadata"]["job_id"] for rec in atlas.query()}
        assert "j_blocked_on_cap" in {
            ev["payload"]["job_id"] for ev in wal.iter_events(event_type="SCHEDULER_JOB_DEFERRED")
        }


def test_ux001_cli_readonly_sqlite_files_succeed_without_modification(tmp_path: Path) -> None:
    import stat
    from amde.aim_ultra.contracts import sha256_file

    work_dir = tmp_path / "ro_work"
    cli.run_slice_command(work_dir, rounds=1, seed=13, max_evals=3, slice_kind="unified")

    wal_db = work_dir / "ledger" / "aim_ultra_events.sqlite"
    atlas_db = work_dir / "failure_atlas" / "failures.sqlite"
    assert wal_db.is_file() and atlas_db.is_file()

    # Ensure FailureAtlas has at least one row so _read_atlas_ro exercises row verification
    if FailureAtlas(atlas_db).summary()["total"] == 0:
        from amde.aim_ultra.failure_atlas import FailureCategory, FailureRecord

        FailureAtlas(atlas_db).record(
            FailureRecord(
                failure_id="ro_test_fail",
                category=FailureCategory.FAILED,
                component="ro_test",
                error_type="TEST",
                summary="ro verification seed",
            )
        )

    wal_sha_before = sha256_file(wal_db)
    atlas_sha_before = sha256_file(atlas_db)

    os.chmod(wal_db, stat.S_IREAD)
    os.chmod(atlas_db, stat.S_IREAD)
    try:
        st = cli.project_status(work_dir, verify=True)
        assert st["ledger"]["present"] is True
        assert st["ledger"]["chain_verification"]["valid"] is True
        assert st["failure_atlas"]["present"] is True

        ld = cli.project_ledger(work_dir, limit=10, verify=True)
        assert ld["present"] is True
        assert ld["chain_verification"]["valid"] is True
        assert len(ld["events"]) >= 1

        fl = cli.project_failures(work_dir, limit=10)
        assert fl["present"] is True
        assert fl["summary"]["total"] >= 1
        assert len(fl["records"]) >= 1
    finally:
        os.chmod(wal_db, stat.S_IREAD | stat.S_IWRITE)
        os.chmod(atlas_db, stat.S_IREAD | stat.S_IWRITE)

    assert sha256_file(wal_db) == wal_sha_before
    assert sha256_file(atlas_db) == atlas_sha_before



# ---------------------------------------------------------------------------
# 7. Gate 2 Adversarial Regressions (M4)
# ---------------------------------------------------------------------------


def test_regression_secs_rollback_rejects_non_enum_role_cleanly(tmp_path: Path) -> None:
    hreg = HypothesisRegistry(tmp_path / "hyp_role.sqlite")
    _register_test_hypothesis(hreg, "H-ROLE-01")
    init_cfg = {"default_lr": 0.05, "default_steps": 12}
    ctrl = ControlledSelfEvolutionController(
        init_cfg,
        hypothesis_registry=hreg,
        require_registered_hypothesis=True,
    )
    prop = SelfEvolutionProposal(
        "p_ok",
        "H-ROLE-01",
        ctrl.current_config_hash,
        {"default_lr": 0.02, "default_steps": 16},
        False,
        True,
        0.2,
        0.05,
        0.01,
        "snap_1",
    )
    assert ctrl.evaluate_proposal(prop, role=AuthorityRole.PROMOTION_GATE).accepted is True
    with pytest.raises(ExperimentProtocolError):
        ctrl.rollback(role="verifier", expected_snapshot_id="snap_1")  # type: ignore[arg-type]


def test_regression_mem_snapshot_reload_rebuilds_holdout_guards_and_rejects_untrusted(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "art")
    with WalEventLedger(tmp_path / "wal.sqlite") as wal:
        mem = ContinualKnowledgeStore(ledger=wal, artifact_store=store)
        p_tr = _bind_verified_artifact(wal, store, {"split": "train"})
        p_ho = _bind_verified_artifact(wal, store, {"split": "holdout"})

        e_tr = KnowledgeEntry(
            entry_id="tr_shared",
            kind="trajectory_success",
            key="shared_fam:cand1",
            value={"score": 0.8},
            source_role=AuthorityRole.VERIFIER,
            split_role=SplitRole.TRAIN,
            generator_family="shared_fam",
            verified=True,
            dataset_materialized_sha256="1" * 64,
            evidence_pointer=p_tr,
        )
        e_ho = KnowledgeEntry(
            entry_id="ho_shared",
            kind="verified_fact",
            key="shared_fam:ho",
            value={"score": 0.9},
            source_role=AuthorityRole.HOLDOUT_CUSTODIAN,
            split_role=SplitRole.OOD_GENERATOR_HOLDOUT,
            generator_family="shared_fam",
            verified=True,
            dataset_materialized_sha256="2" * 64,
            evidence_pointer=p_ho,
        )
        assert mem.ingest(e_tr)["status"] == "INGESTED"
        assert mem.ingest(e_ho)["status"] == "INGESTED"
        snap_path = tmp_path / "snap.json"
        mem.save_snapshot_file(snap_path, snapshot_id="s1")

        # 1. Even if holdout_families/holdout_dataset_hashes are cleared in snapshot JSON,
        #    reloading must still block TRAIN entries sharing a family with OOD_GENERATOR_HOLDOUT entries.
        from amde.aim_ultra.contracts import strict_canonical_json

        env = json.loads(snap_path.read_text(encoding="utf-8"))
        st = json.loads(env["state_json"])
        st["holdout_families"] = []
        st["holdout_dataset_hashes"] = []
        env["state_json"] = strict_canonical_json(st)
        env["state_sha256"] = sha256_canonical(st)
        cleared_path = tmp_path / "snap_cleared_ho.json"
        cleared_path.write_text(json.dumps(env), encoding="utf-8")

        reloaded = ContinualKnowledgeStore(ledger=wal, artifact_store=store)
        reloaded.load_snapshot_file(cleared_path)
        assert reloaded.export_training_records() == []

        # 2. Untrusted role or string "false" for `verified` in verified_entries must be rejected
        #    even when loaded without an attached ledger.
        env_bad = json.loads(snap_path.read_text(encoding="utf-8"))
        st_bad = json.loads(env_bad["state_json"])
        st_bad["verified_entries"]["tr_shared"]["verified"] = "false"
        st_bad["verified_entries"]["tr_shared"]["source_role"] = AuthorityRole.PROPOSER.value
        env_bad["state_json"] = strict_canonical_json(st_bad)
        env_bad["state_sha256"] = sha256_canonical(st_bad)
        bad_path = tmp_path / "snap_untrusted.json"
        bad_path.write_text(json.dumps(env_bad), encoding="utf-8")

        with pytest.raises((TamperDetectedError, ContractValidationError)):
            ContinualKnowledgeStore().load_snapshot_file(bad_path)


def test_regression_amf_lifecycle_slot_override_after_manual_deprecation(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "amf_art")
    reg = ModelRegistry(license_policy=LicensePolicy())
    for mid, wsha in (("m1", "a" * 64), ("m2", "b" * 64)):
        reg.discover(
            ModelCard(
                model_id=mid,
                family="qwen",
                architecture="tx",
                version="1.0",
                source_provider="local",
                artifact_ref=f"local://{mid}",
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
                weight_sha256=wsha,
            )
        )
    suite = build_default_amde_benchmark_suite()
    rep1 = suite.evaluate("m1", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)
    rep2 = suite.evaluate("m2", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)

    with WalEventLedger(tmp_path / "lc_wal.sqlite") as wal:
        p1 = _bind_verified_artifact(wal, store, rep1.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        p2 = _bind_verified_artifact(wal, store, rep2.to_dict(), event_type="AMF_BENCHMARK_VERIFIED")
        lc = ModelLifecycleController(reg, ledger=wal, controller_id="lc_slot_reg")
        for mid, rep, ptr in (("m1", rep1, p1), ("m2", rep2, p2)):
            lc.register_discovered(mid)
            lc.transition(mid, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="elig")
            lc.transition(mid, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="eval", benchmark_report=rep)
            lc.transition(mid, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="cand")
            lc.transition(mid, ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="qual", benchmark_report=rep, evidence_pointer=ptr)

        lc.transition("m1", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="act1", evidence_pointer=p1, slot="primary")
        lc.transition("m1", ModelLifecycleState.DEPRECATED, role=AuthorityRole.PROMOTION_GATE, reason="manual_dep")
        lc.transition("m2", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="act2", evidence_pointer=p2, slot="primary")

        illegal = [
            h
            for h in lc.history("m1")
            if h.from_state == ModelLifecycleState.DEPRECATED and h.to_state == ModelLifecycleState.DEPRECATED
        ]
        assert illegal == []


def test_regression_scheduler_long_job_id_custody_and_slot_saturation(tmp_path: Path) -> None:
    import threading
    from amde.aim_ultra.contracts import ResourceBudget

    profile = ResourceProfile(
        profile_id="test_sched_reg",
        max_logical_threads=4,
        max_host_memory_bytes=2 * 1024**3,
        max_swap_bytes=0,
        min_free_ram_gib=0.0,
    )
    budget = ResourceBudget(max_logical_threads=4, max_api_tokens=100, max_cost_usd=1.0)
    rc = ResourceControllerV2(profile, budget=budget, disk_root=tmp_path)

    with WalEventLedger(tmp_path / "sched_long_wal.sqlite") as wal:
        atlas = FailureAtlas(tmp_path / "sched_long_atlas.sqlite", ledger=wal)
        sched = UnifiedJobScheduler(rc, ledger=wal, failure_atlas=atlas, max_concurrent_jobs=2)
        long_id = "j_" + "x" * 118  # 120 chars (allowed by ScheduledJobSpec max_len=128)
        sched.submit(
            ScheduledJobSpec(long_id),
            runner=lambda s: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        res = sched.run_all()
        assert len(res) == 1
        assert res[0].status == JobStatus.FAILED

    sched_sat = UnifiedJobScheduler(rc, max_concurrent_jobs=1)
    started = threading.Event()
    release = threading.Event()

    def slow_job(spec: ScheduledJobSpec) -> str:
        started.set()
        release.wait(timeout=5.0)
        return "done"

    sched_sat.submit(ScheduledJobSpec("j_slow", priority=10), runner=slow_job)
    sched_sat.submit(ScheduledJobSpec("j_queued", priority=1), runner=lambda s: "ran")
    t1 = threading.Thread(target=sched_sat.run_next)
    t1.start()
    started.wait(timeout=5.0)
    release_timer = threading.Timer(0.05, release.set)
    release_timer.start()
    try:
        res_sat = sched_sat.run_all()
    finally:
        release.set()
        release_timer.cancel()
        t1.join(timeout=5.0)
    assert any(r.job_id == "j_queued" and r.status == JobStatus.COMPLETED for r in res_sat)
