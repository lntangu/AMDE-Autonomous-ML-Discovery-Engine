"""Tests for V8-AGENT-EXEC single-writer proposal gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from amde.aim_ultra.agent_exec import (
    ResearchProposal,
    SingleWriterExecutionGate,
    VerifierAttestation,
    plan_disjoint_proposals,
)
from amde.aim_ultra.artifacts import ArtifactStore
from amde.aim_ultra.contracts import (
    AuthorityRole,
    ContractValidationError,
    EvidencePointer,
    QuarantineBlockedError,
    TamperDetectedError,
)
from amde.aim_ultra.ledger_wal import WalEventLedger


def _make_prop(pid: str, paths: tuple[str, ...]) -> ResearchProposal:
    return ResearchProposal(
        proposal_id=pid,
        author_role=AuthorityRole.PROPOSER,
        title=f"Proposal {pid}",
        owned_paths=paths,
        summary="Bounded read-only research patch",
        base_commit_sha="20e04815ea0e75dfd12d5adde213b1773e676d92",
        patch_payload={"delta": pid},
    )


def _issue_attestation(
    ledger: WalEventLedger,
    store: ArtifactStore,
    prop: ResearchProposal,
    *,
    role: AuthorityRole = AuthorityRole.VERIFIER,
    verdict: str = "PASS",
    proposal_sha_override: str | None = None,
    bind_to_prop: ResearchProposal | None = None,
) -> VerifierAttestation:
    bound = bind_to_prop or prop
    art_sha = store.put_bytes(f"audit:{bound.proposal_id}:{verdict}:{bound.proposal_sha256()}".encode("utf-8"))
    ev = ledger.append(
        "PROPOSAL_VERIFIED",
        {
            "artifact_sha256": art_sha,
            "proposal_id": bound.proposal_id,
            "proposal_sha256": bound.proposal_sha256(),
        },
        actor_role=role,
    )
    ptr = EvidencePointer(
        artifact_sha256=art_sha,
        kind="verification_report",
        label=f"audit_{bound.proposal_id}",
        ledger_seq=ev["seq"],
        ledger_event_sha256=ev["event_sha256"],
    )
    return VerifierAttestation(
        proposal_id=prop.proposal_id,
        proposal_sha256=proposal_sha_override or prop.proposal_sha256(),
        verifier_role=role,
        verdict=verdict,
        evidence_pointer=ptr,
    )


def test_disjoint_proposal_planning_and_safe_paths() -> None:
    p1 = _make_prop("p1", ("src/a.py",))
    p2 = _make_prop("p2", ("src/b.py",))
    p3 = _make_prop("p3", ("src/a.py", "src/c.py"))
    p4_case = _make_prop("p4", ("src/A.py",))
    p5_dir = _make_prop("p5", ("src/b.py/sub.py",))
    plan = plan_disjoint_proposals([p1, p2, p3, p1, p4_case, p5_dir])
    assert plan["accepted_ids"] == ["p1", "p2"]
    assert len(plan["conflicts"]) == 4
    assert plan["conflicts"][0]["reason"] == "overlapping_owned_paths"
    assert plan["conflicts"][1]["reason"] == "duplicate_proposal_id"
    assert plan["conflicts"][2]["reason"] == "overlapping_owned_paths"
    assert plan["conflicts"][3]["reason"] == "overlapping_owned_paths"

    assert p1.owned_paths == ("src/a.py",) and isinstance(p1.owned_paths[0], str)
    with pytest.raises(TamperDetectedError):
        _make_prop("bad", ("../escape.py",))
    with pytest.raises(ContractValidationError):
        _make_prop("empty", ())


def test_single_writer_gate_trust_commit_and_rollback(tmp_path: Path) -> None:
    ledger = WalEventLedger(tmp_path / "events.sqlite")
    try:
        store = ArtifactStore(tmp_path / "blobs")
        gate = SingleWriterExecutionGate(ledger=ledger, artifact_store=store)
        prop = _make_prop("p_ok", ("src/mod.py",))

        # Untrusted role rejected
        att_bad_role = _issue_attestation(ledger, store, prop, role=AuthorityRole.PROPOSER)
        with pytest.raises(QuarantineBlockedError):
            gate.execute_verified_proposal(prop, att_bad_role, lambda _: "should_not_run")

        # Non-PASS verdict rejected
        att_fail = _issue_attestation(ledger, store, prop, verdict="FAIL")
        with pytest.raises(QuarantineBlockedError):
            gate.execute_verified_proposal(prop, att_fail, lambda _: "should_not_run")

        # Digest mismatch rejected
        att_tamper = _issue_attestation(ledger, store, prop, proposal_sha_override="0" * 64)
        with pytest.raises(TamperDetectedError):
            gate.execute_verified_proposal(prop, att_tamper, lambda _: "should_not_run")

        # M1: Cross-proposal attestation replay (event bound to other proposal) rejected!
        other = _make_prop("p_other", ("src/other.py",))
        att_replay = _issue_attestation(ledger, store, prop, bind_to_prop=other)
        with pytest.raises(TamperDetectedError, match="not bound to proposal"):
            gate.execute_verified_proposal(prop, att_replay, lambda _: "should_not_run")

        # M2: Long proposal_id (>91 chars) works without event_id overflow
        long_prop = _make_prop("p" * 120, ("src/long.py",))
        att_long = _issue_attestation(ledger, store, long_prop)
        assert gate.execute_verified_proposal(long_prop, att_long, lambda _: "ok")["status"] == "COMMITTED"

        # Valid commit writes PENDING -> COMMITTED
        att_ok = _issue_attestation(ledger, store, prop)
        applied: list[str] = []
        res = gate.execute_verified_proposal(prop, att_ok, lambda p: (applied.append(p.proposal_id), "done")[1])
        assert res["status"] == "COMMITTED" and applied == ["p_ok"]

        # Failure triggers rollback + WAL event + releases lock, AND retry-after-rollback succeeds with fresh PENDING!
        prop_rb = _make_prop("p_rb", ("src/mod.py",))
        att_rb = _issue_attestation(ledger, store, prop_rb)
        rolled_back: list[str] = []

        def _boom(_: ResearchProposal) -> None:
            raise RuntimeError("write failed")

        with pytest.raises(RuntimeError, match="write failed"):
            gate.execute_verified_proposal(
                prop_rb,
                att_rb,
                _boom,
                rollback_fn=lambda p, _e: rolled_back.append(p.proposal_id),
            )
        assert rolled_back == ["p_rb"]
        retry_res = gate.execute_verified_proposal(prop_rb, att_rb, lambda _: "retried_ok")
        assert retry_res["status"] == "COMMITTED"
        ev_types = [e["event_type"] for e in ledger.iter_events()]
        assert ev_types.count("AGENT_EXEC_COMMIT_PENDING") >= 3
        assert "AGENT_EXEC_COMMITTED" in ev_types
        assert "AGENT_EXEC_ROLLED_BACK" in ev_types
        assert not gate._in_flight_paths
    finally:
        ledger.close()
