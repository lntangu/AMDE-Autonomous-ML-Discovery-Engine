"""Integration tests for canonical AIM <-> V7.5 <-> V8 bridges (Phases 3–6)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.contracts import AuthorityRole
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger
from amde.aim_ultra.resource_v2 import ResourceControllerV2 as AimResourceControllerV2, profile_dev_workstation
from amde_v75.ledger import WalEventLedger as V75WalEventLedger
from amde_v8.aim_integration import (
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    UnifiedScopedExecutor,
    project_aim_wal_to_v8,
    record_advisory_wm_observation,
    sync_failure_atlas_to_frontier,
)
from amde_v8.failure_frontier import FailureFrontierStore
from amde_v8.world_model import WorldModelEngine


def test_aim_integration_lazy_imports() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.aim_integration; "
            "print(any(m in sys.modules for m in ('numpy','scipy','sklearn','torch')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_unified_scoped_executor_single_authority_no_double_reserve() -> None:
    aim_rc = AimResourceControllerV2(profile_dev_workstation())
    exec_bridge = UnifiedScopedExecutor(aim_controller=aim_rc)
    out = exec_bridge.execute(
        [sys.executable, "-c", "print('bridge_ok')"],
        component="test_worker",
        threads=1,
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=False,
    )
    assert out["double_reservation_prevented"] is True
    assert out["enforcement_authority"] == "amde_v75.resources.ResourceControllerV2"
    assert out["accounting_authority"] == "amde.aim_ultra.resource_v2.ResourceControllerV2"
    assert out["scoped_run"]["returncode"] == 0
    assert out["scoped_run"]["stdout"].strip() == "bridge_ok"
    assert out["aim_resource_snapshot"] is not None


def test_cross_ledger_projection_idempotent_resumable_and_tamper_fail_closed(tmp_path: Path) -> None:
    aim_db = tmp_path / "aim_wal.sqlite3"
    v8_db = tmp_path / "v8_wal.sqlite3"
    with AimWalEventLedger(aim_db) as aim_l, V75WalEventLedger(v8_db) as v8_l:
        aim_l.append("TEST_EVENT", {"k": 1}, actor_role=AuthorityRole.VERIFIER, event_id="ev-1")
        aim_l.append("TEST_EVENT", {"k": 2}, actor_role=AuthorityRole.VERIFIER, event_id="ev-2")
        aim_l.append("TEST_EVENT", {"k": 3}, actor_role=AuthorityRole.VERIFIER, event_id="ev-3")

        # Interrupted partial projection (first 2 events), then resume!
        r1 = project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-main", max_events=2)
        assert r1["projected_new"] == 2 and r1["last_projected_seq"] == 2

        # Duplicate replay over events 1..3 skips 1..2 idempotently and projects only 3!
        r2 = project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-main", from_seq=1)
        assert r2["projected_new"] == 1 and r2["skipped_idempotent_duplicates"] == 2

        # Tamper directly inside AIM SQLite -> projection MUST fail closed!
        import sqlite3
        conn = sqlite3.connect(str(aim_db))
        conn.execute("UPDATE events SET payload_json = '{\"k\": 999}' WHERE event_id = 'ev-1'")
        conn.commit()
        conn.close()
        with pytest.raises((RuntimeError, Exception)):
            project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-main")


def test_failure_atlas_frontier_bridge_and_advisory_wm(tmp_path: Path) -> None:
    atlas = FailureAtlas(tmp_path / "fa.sqlite3")
    atlas.record(
        FailureRecord(
            failure_id="f-001",
            category=FailureCategory.DIVERGED,
            component="opt_search",
            error_type="NumericDivergenceError",
            summary="diverged_lr_10",
            task_family="rosenbrock",
            metadata={"lr": 10.0},
        )
    )
    frontier = FailureFrontierStore(tmp_path / "frontier.json")
    rep = sync_failure_atlas_to_frontier(atlas, frontier, conditions_tag="cpu_fp64")
    assert rep["frontier_entries_added"] == 1
    assert rep["negative_evidence_preserved"] is True
    rep2 = sync_failure_atlas_to_frontier(atlas, frontier, conditions_tag="cpu_fp64")
    assert rep2["frontier_entries_added"] == 0 and rep2["skipped_existing"] == 1

    wm = WorldModelEngine(tmp_path / "wm.sqlite3")
    obs = record_advisory_wm_observation(
        wm,
        entity_id="hyp:001",
        predicted_improvement=0.05,
        uncertainty=0.02,
        ood_flag=False,
        evidence_ref="wal://aim-main/seq/1",
    )
    assert obs["validity_state"] == "PROPOSED"
    assert obs["overrides_verifier"] is False


def test_closed_loop_discovery_anti_cycling_and_reconsideration(tmp_path: Path) -> None:
    ctrl = ClosedLoopDomainDiscoveryController(tmp_path / "loop_ws")

    def _eval(c: DiscoveryCandidate) -> DiscoveryEvalResult:
        if c.candidate_id == "bad_lr":
            return DiscoveryEvalResult(c.candidate_id, False, None, 1.0, failure_reason="diverged", failure_state="FAILED_IMPLEMENTATION")
        return DiscoveryEvalResult(c.candidate_id, True, float(c.params["score"]), 2.0, metrics={"acc": c.params["score"]})

    # Round 1: tries bad_lr (fails, recorded in frontier) and good_model (succeeds).
    ad1 = CallableDomainAdapter(
        "tabular_test",
        lambda _h: [
            DiscoveryCandidate("bad_lr", "unclipped aggressive step lr ten diverges on tabular", {"lr": 10.0}),
            DiscoveryCandidate("good_model", "regularized balanced ensemble", {"score": 0.91}),
        ],
        _eval,
        conditions_tag="cond_v1",
    )
    r1 = ctrl.run(ad1, run_id="r1", max_evaluations=4)
    assert r1["failures_recorded"] == 1 and r1["best_score"] == 0.91

    # Round 2 (same condition): bad_lr MUST be skipped by anti-cycling!
    ad2 = CallableDomainAdapter(
        "tabular_test",
        lambda _h: [
            DiscoveryCandidate("bad_lr", "unclipped aggressive step lr ten diverges on tabular", {"lr": 10.0}),
            DiscoveryCandidate("better_model", "calibrated regularized ensemble", {"score": 0.94}),
        ],
        _eval,
        conditions_tag="cond_v1",
    )
    r2 = ctrl.run(ad2, run_id="r2", max_evaluations=4)
    assert r2["redundant_experiments_skipped"] == 1 and r2["best_score"] == 0.94

    # Round 3 (CHANGED condition): bad_lr statement is allowed to be reconsidered!
    ad3 = CallableDomainAdapter(
        "tabular_test",
        lambda _h: [
            DiscoveryCandidate("bad_lr", "unclipped aggressive step lr ten diverges on tabular", {"score": 0.96}),
        ],
        lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.96, 1.0),
        conditions_tag="cond_v2_grad_clipped",
    )
    r3 = ctrl.run(ad3, run_id="r3", max_evaluations=2)
    assert r3["redundant_experiments_skipped"] == 0
    assert r3["reconsidered_on_new_conditions"] == 1
    assert r3["best_score"] == 0.96
