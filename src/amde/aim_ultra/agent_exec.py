"""V8-AGENT-EXEC: Single-writer execution gate over parallel read-only research proposals.

Enforces strict separation between parallel read-only workers and the single authoritative
writer, reusing `contracts.py`, `ArtifactStore`, and `WalEventLedger`:
- Parallel proposals must declare disjoint `owned_paths` (validated via `validate_safe_relpath`).
- No proposal can mutate state without an independent `AuthorityRole.VERIFIER` attestation
  bound to the exact `proposal_sha256`, an existing `ArtifactStore` blob, and a verified
  `WalEventLedger` event.
- Pre-mutation WAL intent commit (`AGENT_EXEC_COMMIT_PENDING`) runs BEFORE `apply_fn`:
  if the WAL fails, `apply_fn` is never executed.
- On `apply_fn` failure, `rollback_fn` executes and `AGENT_EXEC_ROLLED_BACK` is recorded
  before re-raising.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import threading
import uuid
from typing import Any, Callable, Mapping, Sequence

from .artifacts import ArtifactStore
from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    ContractValidationError,
    EvidencePointer,
    QuarantineBlockedError,
    SCHEMA_VERSION,
    TamperDetectedError,
    UNTRUSTED_ROLES,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    utc_now_iso,
    validate_safe_relpath,
)
from .ledger_wal import WalEventLedger


@dataclass(frozen=True)
class ResearchProposal(CanonicalRecord):
    """Immutable read-only proposal submitted by a research/implementation worker."""

    proposal_id: str
    author_role: AuthorityRole
    title: str
    owned_paths: tuple[str, ...]
    summary: str
    base_commit_sha: str
    patch_payload: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.proposal_id, "proposal_id", max_len=128)
        require_non_empty_str(self.title, "title", max_len=256)
        require_non_empty_str(self.summary, "summary", max_len=2048)
        require_non_empty_str(self.base_commit_sha, "base_commit_sha", max_len=64)
        if not isinstance(self.author_role, AuthorityRole):
            object.__setattr__(self, "author_role", AuthorityRole(self.author_role))
        if not isinstance(self.owned_paths, tuple) or not self.owned_paths:
            raise ContractValidationError("owned_paths must be a non-empty tuple of safe relative paths")
        norm_paths = tuple(sorted({validate_safe_relpath(p).as_posix() for p in self.owned_paths}))
        object.__setattr__(self, "owned_paths", norm_paths)
        if not isinstance(self.patch_payload, Mapping):
            raise TypeError(f"patch_payload must be Mapping, got {type(self.patch_payload).__name__}")
        object.__setattr__(self, "patch_payload", copy.deepcopy(dict(self.patch_payload)))

    def proposal_sha256(self) -> str:
        return sha256_canonical(
            {
                "proposal_id": self.proposal_id,
                "author_role": self.author_role.value,
                "title": self.title,
                "owned_paths": list(self.owned_paths),
                "summary": self.summary,
                "base_commit_sha": self.base_commit_sha,
                "patch_payload": dict(self.patch_payload),
            }
        )


@dataclass(frozen=True)
class VerifierAttestation(CanonicalRecord):
    """Independent `VERIFIER`-issued attestation bound to one exact proposal digest."""

    proposal_id: str
    proposal_sha256: str
    verifier_role: AuthorityRole
    verdict: str  # PASS | CONDITIONAL_PASS | FAIL
    evidence_pointer: EvidencePointer
    issued_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.proposal_id, "proposal_id", max_len=128)
        require_sha256(self.proposal_sha256, "proposal_sha256")
        if not isinstance(self.verifier_role, AuthorityRole):
            object.__setattr__(self, "verifier_role", AuthorityRole(self.verifier_role))
        if self.verdict not in ("PASS", "CONDITIONAL_PASS", "FAIL"):
            raise ValueError(f"Unsupported verdict: {self.verdict!r}")


def _paths_conflict(path_a: str, path_b: str) -> bool:
    """Detect exact, Windows case-insensitive, and parent/child directory prefix collisions."""
    a = path_a.lower().rstrip("/")
    b = path_b.lower().rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def plan_disjoint_proposals(proposals: Sequence[ResearchProposal]) -> dict[str, Any]:
    """Partition parallel read-only proposals into conflict-free disjoint owners vs conflicts."""
    claimed: list[tuple[str, str]] = []  # (path, proposal_id)
    accepted: list[str] = []
    conflicts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for prop in proposals:
        if prop.proposal_id in seen_ids:
            conflicts.append({"proposal_id": prop.proposal_id, "reason": "duplicate_proposal_id", "paths": list(prop.owned_paths)})
            continue
        seen_ids.add(prop.proposal_id)
        overlap_paths: set[str] = set()
        conflict_owners: set[str] = set()
        for p in prop.owned_paths:
            for cp, owner in claimed:
                if _paths_conflict(p, cp):
                    overlap_paths.add(p)
                    conflict_owners.add(owner)
        if overlap_paths:
            conflicts.append(
                {
                    "proposal_id": prop.proposal_id,
                    "reason": "overlapping_owned_paths",
                    "paths": sorted(overlap_paths),
                    "conflicts_with": sorted(conflict_owners),
                }
            )
            continue
        for p in prop.owned_paths:
            claimed.append((p, prop.proposal_id))
        accepted.append(prop.proposal_id)
    return {
        "accepted_ids": accepted,
        "conflicts": conflicts,
        "claimed_path_count": len(claimed),
    }


class SingleWriterExecutionGate:
    """Authoritative single-writer gate enforcing `VER-001` + pre-mutation WAL commit."""

    def __init__(
        self,
        *,
        ledger: WalEventLedger,
        artifact_store: ArtifactStore,
        gate_id: str = "default_single_writer_gate",
    ) -> None:
        self.gate_id = require_non_empty_str(gate_id, "gate_id", max_len=128)
        self.ledger = ledger
        self.artifact_store = artifact_store
        self._lock = threading.Lock()
        self._in_flight_paths: set[str] = set()

    def _verify_attestation(self, proposal: ResearchProposal, attestation: VerifierAttestation) -> None:
        if attestation.verifier_role in UNTRUSTED_ROLES or attestation.verifier_role != AuthorityRole.VERIFIER:
            raise QuarantineBlockedError(
                f"Attestation role {attestation.verifier_role.value!r} cannot authorize writes"
            )
        if attestation.verdict != "PASS":
            raise QuarantineBlockedError(
                f"Proposal {proposal.proposal_id!r} verdict is {attestation.verdict!r}, not 'PASS'"
            )
        expected_sha = proposal.proposal_sha256()
        if attestation.proposal_id != proposal.proposal_id or attestation.proposal_sha256 != expected_sha:
            raise TamperDetectedError(
                f"Attestation does not match proposal {proposal.proposal_id!r} digest {expected_sha}"
            )
        ptr = attestation.evidence_pointer
        # Verify full SHA-256 blob bytes (not merely .exists(), G-04).
        if hasattr(self.artifact_store, "get_bytes"):
            try:
                _ = self.artifact_store.get_bytes(ptr.artifact_sha256)
            except (FileNotFoundError, KeyError) as exc:
                raise TamperDetectedError(f"Attestation artifact blob missing: {ptr.artifact_sha256}") from exc
        elif not self.artifact_store.has_blob(ptr.artifact_sha256):
            raise TamperDetectedError(f"Attestation artifact blob missing: {ptr.artifact_sha256}")
        if ptr.ledger_seq is None or ptr.ledger_event_sha256 is None:
            raise QuarantineBlockedError("Attestation evidence_pointer missing ledger seq/event_sha256")
        ev = self.ledger.get_verified_event(ptr.ledger_seq, ptr.ledger_event_sha256)
        if ev is None:
            raise TamperDetectedError(f"Attestation ledger event missing or tampered (seq={ptr.ledger_seq})")
        if ev.get("actor_role") != AuthorityRole.VERIFIER.value:
            raise TamperDetectedError(
                f"Attestation ledger event actor_role={ev.get('actor_role')!r} is not VERIFIER"
            )
        payload = ev.get("payload", {})
        if not isinstance(payload, Mapping) or ptr.artifact_sha256 not in {
            payload.get("artifact_sha256"),
            payload.get("report_sha256"),
            payload.get("sha256"),
        }:
            raise TamperDetectedError("Attestation artifact_sha256 is not bound to verified ledger event")
        if "verdict" in payload and str(payload.get("verdict")) != "PASS":
            raise QuarantineBlockedError(
                f"Attestation ledger event verdict={payload.get('verdict')!r} is not 'PASS'"
            )
        if "base_commit_sha" in payload and payload.get("base_commit_sha") != proposal.base_commit_sha:
            raise TamperDetectedError("Attestation ledger event base_commit_sha mismatch")
        if "owned_paths" in payload and tuple(payload.get("owned_paths") or ()) != tuple(proposal.owned_paths):
            raise TamperDetectedError("Attestation ledger event owned_paths mismatch")
        # M1: Bind the verified ledger event directly to THIS proposal_id and proposal_sha256 (anti-replay).
        if payload.get("proposal_id") != proposal.proposal_id or payload.get("proposal_sha256") != expected_sha:
            raise TamperDetectedError(
                f"Attestation ledger event seq={ptr.ledger_seq} is not bound to proposal "
                f"{proposal.proposal_id!r} ({expected_sha})"
            )

    def execute_verified_proposal(
        self,
        proposal: ResearchProposal,
        attestation: VerifierAttestation,
        apply_fn: Callable[[ResearchProposal], Any],
        rollback_fn: Callable[[ResearchProposal, BaseException], Any] | None = None,
    ) -> dict[str, Any]:
        import copy
        from dataclasses import replace

        # Snapshot proposal payload before verification so caller mutation cannot cause TOCTOU (G-04).
        frozen_proposal = replace(
            proposal,
            owned_paths=tuple(proposal.owned_paths),
            patch_payload=copy.deepcopy(proposal.patch_payload),
        )
        self._verify_attestation(frozen_proposal, attestation)
        p_sha = frozen_proposal.proposal_sha256()

        with self._lock:
            busy = sorted(
                p for p in frozen_proposal.owned_paths if any(_paths_conflict(p, active) for active in self._in_flight_paths)
            )
            if busy:
                raise ContractValidationError(f"Owned paths currently locked by active writer: {busy}")
            self._in_flight_paths.update(frozen_proposal.owned_paths)

        attempt_id = uuid.uuid4().hex[:16]
        pending_eid = f"agent_exec_pending:{sha256_canonical({'pid': frozen_proposal.proposal_id, 'psha': p_sha, 'attempt': attempt_id})[:32]}"
        # Deterministic committed_eid blocks infinite replay of an already-COMMITTED proposal while still allowing retry after rollback!
        committed_eid = f"agent_exec_committed:{sha256_canonical({'pid': frozen_proposal.proposal_id, 'psha': p_sha})[:32]}"

        try:
            if hasattr(self.ledger, "iter_events"):
                for ev in self.ledger.iter_events(event_type="AGENT_EXEC_COMMITTED"):
                    ep = ev.get("payload", {})
                    if isinstance(ep, Mapping) and ep.get("proposal_id") == frozen_proposal.proposal_id and ep.get("proposal_sha256") == p_sha:
                        raise TamperDetectedError(
                            f"Proposal {frozen_proposal.proposal_id!r} ({p_sha[:12]}) was already committed and cannot be replayed"
                        )
            # Pre-mutation WAL intent commit BEFORE executing apply_fn.
            pending_ev = self.ledger.append(
                "AGENT_EXEC_COMMIT_PENDING",
                {
                    "gate_id": self.gate_id,
                    "proposal_id": frozen_proposal.proposal_id,
                    "proposal_sha256": p_sha,
                    "attempt_id": attempt_id,
                    "owned_paths": list(frozen_proposal.owned_paths),
                    "verifier_seq": attestation.evidence_pointer.ledger_seq,
                },
                actor_role=AuthorityRole.PROMOTION_GATE,
                event_id=pending_eid,
            )
            try:
                result = apply_fn(frozen_proposal)
            except BaseException as exc:
                rollback_ok = False
                rollback_err: str | None = None
                if rollback_fn is not None:
                    try:
                        rollback_fn(frozen_proposal, exc)
                        rollback_ok = True
                    except Exception as rb_exc:
                        rollback_err = type(rb_exc).__name__
                try:
                    self.ledger.append(
                        "AGENT_EXEC_ROLLED_BACK",
                        {
                            "gate_id": self.gate_id,
                            "proposal_id": frozen_proposal.proposal_id,
                            "proposal_sha256": p_sha,
                            "attempt_id": attempt_id,
                            "pending_seq": pending_ev["seq"],
                            "rollback_executed": rollback_ok,
                            "rollback_error": rollback_err,
                            "error_type": type(exc).__name__,
                        },
                        actor_role=AuthorityRole.PROMOTION_GATE,
                    )
                except Exception as wal_exc:
                    exc.add_note(f"Failed to append AGENT_EXEC_ROLLED_BACK to WAL: {type(wal_exc).__name__}: {wal_exc}")
                raise
            committed_ev = self.ledger.append(
                "AGENT_EXEC_COMMITTED",
                {
                    "gate_id": self.gate_id,
                    "proposal_id": frozen_proposal.proposal_id,
                    "proposal_sha256": p_sha,
                    "attempt_id": attempt_id,
                    "pending_seq": pending_ev["seq"],
                    "owned_paths": list(frozen_proposal.owned_paths),
                },
                actor_role=AuthorityRole.PROMOTION_GATE,
                event_id=committed_eid,
            )
            return {
                "status": "COMMITTED",
                "proposal_id": frozen_proposal.proposal_id,
                "proposal_sha256": p_sha,
                "pending_seq": pending_ev["seq"],
                "committed_seq": committed_ev["seq"],
                "apply_result": result,
            }
        finally:
            with self._lock:
                self._in_flight_paths.difference_update(frozen_proposal.owned_paths)


__all__ = [
    "ResearchProposal",
    "SingleWriterExecutionGate",
    "VerifierAttestation",
    "plan_disjoint_proposals",
]
