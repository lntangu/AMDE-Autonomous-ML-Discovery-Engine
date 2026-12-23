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
) -> VerifierAttestation:
    art_sha = store.put_bytes(f"audit:{prop.proposal_id}:{verdict}".encode("utf-8"))
    ev = ledger.append("PROPOSAL_VERIFIED", {"artifact_sha256": art_sha}, actor_role=role)
    ptr = EvidencePointer(
        artifact_sha256=art_sha,
        kind="verification_report",
        label=f"audit_{prop.proposal_id}",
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
    plan = plan_disjoint_proposals([p1, p2, p3, p1])
    assert plan["accepted_ids"] == ["p1", "p2"]
    assert len(plan["conflicts"]) == 2
    assert plan["conflicts"][0]["reason"] == "overlapping_owned_paths"
    assert plan["conflicts"][1]["reason"] == "duplicate_proposal_id"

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

        # Valid commit writes PENDING -> COMMITTED
        att_ok = _issue_attestation(ledger, store, prop)
        applied: list[str] = []
        res = gate.execute_verified_proposal(prop, att_ok, lambda p: (applied.append(p.proposal_id), "done")[1])
        assert res["status"] == "COMMITTED" and applied == ["p_ok"]

        # Failure triggers rollback + WAL event + releases lock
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
        ev_types = [e["event_type"] for e in ledger.iter_events()]
        assert "AGENT_EXEC_COMMIT_PENDING" in ev_types
        assert "AGENT_EXEC_COMMITTED" in ev_types
        assert "AGENT_EXEC_ROLLED_BACK" in ev_types
        # Verify lock released cleanly
        assert not gate._in_flight_paths
    finally:
        ledger.close()
