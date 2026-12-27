"""Integration tests for canonical AIM <-> V7.5 <-> V8 bridges (Phases 3–6)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.contracts import AuthorityRole
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger
from amde_v75.ledger import WalEventLedger as V75WalEventLedger
from amde_v8.aim_integration import (
    FAILURE_CATEGORY_TO_FRONTIER_STATE,
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    UnifiedScopedExecutor,
    make_replay_verified_receipt,
    project_aim_wal_to_v8,
    record_advisory_wm_observation,
    record_verified_wm_observation,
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
    # Always verify stdlib single-authority execution (works even in minimal psutil-free installs).
    from contextlib import contextmanager

    lease_events: list[tuple[str, int]] = []

    class _FakeLeaseController:
        @contextmanager
        def reserve(self, component: str, *, threads: int = 1, processes: int = 1):
            lease_events.append((f"enter:{component}", threads))
            try:
                yield
            finally:
                lease_events.append((f"exit:{component}", processes))

        def snapshot(self) -> dict[str, object]:
            return {"active": len([e for e in lease_events if e[0].startswith("enter:")]) - len([e for e in lease_events if e[0].startswith("exit:")])}

    fake_rc = _FakeLeaseController()
    exec_fake = UnifiedScopedExecutor(aim_controller=fake_rc)
    out_fake = exec_fake.execute(
        [sys.executable, "-c", "print('bridge_stdlib_ok')"],
        component="test_worker",
        threads=2,
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=False,
    )
    assert out_fake["double_reservation_prevented"] is True
    assert out_fake["scoped_run"]["stdout"].strip() == "bridge_stdlib_ok"
    assert lease_events == [("enter:test_worker", 2), ("exit:test_worker", 1)]

    # Verify lease is ALWAYS released even when the scoped command exits nonzero or raises!
    lease_events.clear()
    out_nz = exec_fake.execute(
        [sys.executable, "-c", "import sys; sys.exit(9)"],
        component="test_nz",
        threads=1,
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=False,
    )
    assert out_nz["scoped_run"]["returncode"] == 9
    assert lease_events == [("enter:test_nz", 1), ("exit:test_nz", 1)]

    # Also test real AIM ResourceControllerV2 when optional `psutil` is installed.
    pytest.importorskip("psutil")
    from amde.aim_ultra.resource_v2 import ResourceControllerV2 as AimResourceControllerV2, profile_dev_workstation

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

    # Round 1: tries bad_lr (fails, recorded in frontier) and good_model (succeeds with replay receipt).
    ad1 = CallableDomainAdapter(
        "tabular_test",
        lambda _h: [
            DiscoveryCandidate("bad_lr", "unclipped aggressive step lr ten diverges on tabular", {"lr": 10.0}),
            DiscoveryCandidate("good_model", "regularized balanced ensemble", {"score": 0.91}),
        ],
        _eval,
        conditions_tag="cond_v1",
        verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, _eval(c), s),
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
        verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, _eval(c), s),
    )
    r2 = ctrl.run(ad2, run_id="r2", max_evaluations=4)
    assert r2["redundant_experiments_skipped"] == 1 and r2["best_score"] == 0.94

    # Round 3 (CHANGED condition): bad_lr statement is allowed to be reconsidered!
    _eval_v2 = lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.96, 1.0)
    ad3 = CallableDomainAdapter(
        "tabular_test",
        lambda _h: [
            DiscoveryCandidate("bad_lr", "unclipped aggressive step lr ten diverges on tabular", {"score": 0.96}),
        ],
        _eval_v2,
        conditions_tag="cond_v2_grad_clipped",
        verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, _eval_v2(c), s),
    )
    r3 = ctrl.run(ad3, run_id="r3", max_evaluations=2)
    assert r3["redundant_experiments_skipped"] == 0
    assert r3["reconsidered_on_new_conditions"] == 1
    assert r3["best_score"] == 0.96
    ctrl.close()


def test_project_aim_wal_fault_injection_checkpoint_and_concurrency(tmp_path: Path) -> None:
    import json
    import threading
    from amde_v75.core import ValidationError

    aim_db = tmp_path / "aim_wal.sqlite3"
    v8_db = tmp_path / "v8_wal.sqlite3"
    ckpt = tmp_path / "wal_ckpt.json"
    with AimWalEventLedger(aim_db) as aim_l, V75WalEventLedger(v8_db) as v8_l:
        for i in range(1, 5):
            aim_l.append("TEST_EV", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"ev-{i}")

        # Checkpoint-based partial projection -> resume without re-scanning seq 1..2.
        r1 = project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-c", max_events=2, checkpoint_path=ckpt)
        assert r1["projected_new"] == 2 and r1["last_projected_seq"] == 2
        r2 = project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-c", checkpoint_path=ckpt)
        assert r2["effective_from_seq"] == 3 and r2["projected_new"] == 2 and r2["last_projected_seq"] == 4

        # Corrupt / mismatched checkpoint MUST fail closed.
        ckpt.write_text("{bad json", encoding="utf-8")
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-c", checkpoint_path=ckpt)
        ckpt.write_text(json.dumps({"schema": "wrong", "source_ledger_id": "aim-c", "last_projected_seq": 2}), encoding="utf-8")
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(aim_l, v8_l, source_ledger_id="aim-c", checkpoint_path=ckpt)

    # Malformed & out-of-order source iterator MUST fail closed with ValidationError.
    class _FakeSrc:
        def __init__(self, rows: list[dict]) -> None:
            self._rows = rows

        def verify_chain_streaming(self) -> dict:
            return {"valid": True}

        def iter_events(self, **_kw):
            return iter(self._rows)

    with V75WalEventLedger(tmp_path / "v8_bad.sqlite3") as v8_bad:
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(_FakeSrc([{"seq": 1}]), v8_bad, source_ledger_id="fake")
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(
                _FakeSrc(
                    [
                        {"seq": 2, "event_id": "a", "event_sha256": "h1", "event_type": "T", "payload": {}},
                        {"seq": 1, "event_id": "b", "event_sha256": "h2", "event_type": "T", "payload": {}},
                    ]
                ),
                v8_bad,
                source_ledger_id="fake",
            )

    # Concurrent idempotent projections into the same target WAL must preserve chain integrity.
    aim_db2 = tmp_path / "aim_conc.sqlite3"
    v8_db2 = tmp_path / "v8_conc.sqlite3"
    with AimWalEventLedger(aim_db2) as aim_l:
        for i in range(1, 6):
            aim_l.append("CONC_EV", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"c-{i}")
    errs: list[BaseException] = []

    def _worker() -> None:
        try:
            with AimWalEventLedger(aim_db2) as a_w, V75WalEventLedger(v8_db2) as v_w:
                project_aim_wal_to_v8(a_w, v_w, source_ledger_id="aim-conc")
        except BaseException as exc:
            errs.append(exc)

    ts = [threading.Thread(target=_worker) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=15)
    assert not errs
    with V75WalEventLedger(v8_db2) as v8_chk:
        ok, cnt, _ = v8_chk.verify_chain_streaming()
        assert ok and cnt == 5


def test_all_failure_categories_never_promote_and_wm_authority_separation(tmp_path: Path) -> None:
    forbidden = {"VERIFIED", "SUCCESS", "SAFE", "QUALIFIED", "PASSED"}
    for cat in FailureCategory:
        assert cat.value in FAILURE_CATEGORY_TO_FRONTIER_STATE, f"Unmapped FailureCategory: {cat.value}"
        assert FAILURE_CATEGORY_TO_FRONTIER_STATE[cat.value] not in forbidden
    assert FAILURE_CATEGORY_TO_FRONTIER_STATE["SKIPPED"] == "NOT_YET_TESTED"
    assert FAILURE_CATEGORY_TO_FRONTIER_STATE["FAILED"] == "FAILED_IMPLEMENTATION"

    wm = WorldModelEngine(tmp_path / "wm_sep.sqlite3")
    try:
        adv = record_advisory_wm_observation(
            wm, entity_id="hyp:adv", predicted_improvement=0.9, uncertainty=0.5, ood_flag=True, evidence_ref="e1"
        )
        ver = record_verified_wm_observation(
            wm, entity_id="alg:ver", score=0.92, metrics={"acc": 0.92}, evidence_ref="e2"
        )
        assert adv["validity_state"] == "PROPOSED" and adv["overrides_verifier"] is False
        assert ver["validity_state"] == "OBSERVED" and ver["advisory_only"] is False
    finally:
        wm.close()


def test_closed_loop_exception_safety_and_ledger_resume(tmp_path: Path) -> None:
    ws = tmp_path / "resume_ws"
    calls: list[str] = []

    def _eval(c: DiscoveryCandidate) -> DiscoveryEvalResult:
        calls.append(c.candidate_id)
        if c.candidate_id == "boom":
            raise RuntimeError("simulated_oom_crash")
        if c.candidate_id == "bad_verify":
            return DiscoveryEvalResult(c.candidate_id, True, 0.99, 1.0)
        return DiscoveryEvalResult(c.candidate_id, True, 0.88, 1.5)

    def _verify_spec(c: DiscoveryCandidate, r: DiscoveryEvalResult, s) -> object:
        if c.candidate_id == "bad_verify":
            raise ValueError("independent_verifier_rejected")
        return make_replay_verified_receipt(c, r, DiscoveryEvalResult(c.candidate_id, True, 0.88, 1.5), s)

    cands = [
        DiscoveryCandidate("boom", "candidate crashes inside evaluator", {}),
        DiscoveryCandidate("bad_verify", "candidate fails independent verifier", {}),
        DiscoveryCandidate("solid", "stable verified baseline candidate", {}),
    ]
    with ClosedLoopDomainDiscoveryController(ws) as ctrl:
        ad = CallableDomainAdapter("resume_test", lambda _h: cands, _eval, conditions_tag="c1", verify_with_spec_fn=_verify_spec)
        r1 = ctrl.run(ad, run_id="rr1", max_evaluations=3)
        assert r1["failures_recorded"] == 2
        assert r1["best_candidate"]["candidate_id"] == "solid"
        assert r1["best_score"] == 0.88
        assert calls == ["boom", "bad_verify", "solid"]

    # Re-opening with resume_from_ledger=True MUST NOT re-evaluate already completed candidates.
    calls.clear()
    with ClosedLoopDomainDiscoveryController(ws) as ctrl2:
        ad2 = CallableDomainAdapter("resume_test", lambda _h: cands, _eval, conditions_tag="c1", verify_with_spec_fn=_verify_spec)
        r2 = ctrl2.run(ad2, run_id="rr1", max_evaluations=3, resume_from_ledger=True)
        assert calls == []
        assert r2["evals_used"] == 3
        assert r2["best_score"] == 0.88
