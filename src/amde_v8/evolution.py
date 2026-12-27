"""V8 Slice 4.4 — Controlled Self-Evolution (proposal-only, protected-boundary gated).

Hard invariants:
- Never auto-modifies protected core, sandbox, ledger, resources, CI workflows, security boundaries, or frozen tags.
- Never self-approves or deletes regression tests.
- All proposals are persisted in CAS + `WalEventLedger` with rollback plan & approval gate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry
from amde_v75.ledger import WalEventLedger

PROTECTED_PATH_PREFIXES = (
    "src/amde_v75/core.py",
    "src/amde_v75/sandbox.py",
    "src/amde_v75/ledger.py",
    "src/amde_v75/resources.py",
    "rust/amde_v75_core/",
    ".github/workflows/",
    "foundation_manifest.json",
    "vendor/",
)


@dataclass(frozen=True)
class EvolutionProposal:
    proposal_id: str
    bottleneck_summary: str
    improvement_hypothesis: str
    target_paths: list[str]
    baseline_metric: dict[str, Any]
    candidate_metric: dict[str, Any]
    rollback_plan: str
    touches_protected_boundary: bool
    requires_human_approval: bool
    independent_verification_passed: bool
    approval_status: str  # "PENDING_HUMAN_APPROVAL" | "PENDING_INDEPENDENT_VERIFICATION" | "READY_FOR_REVIEW" | "REJECTED"
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_protected_path(rel_path: str) -> bool:
    import posixpath
    import re

    raw = rel_path.replace("\\", "/")
    if raw.startswith("/") or "\x00" in raw or re.match(r"^[A-Za-z]:", raw):
        return True
    norm = posixpath.normpath(raw)
    if norm == ".." or norm.startswith("../"):
        return True
    if norm.startswith("./"):
        norm = norm[2:]
    return any(norm == p or norm.startswith(p) for p in PROTECTED_PATH_PREFIXES)


class ControlledSelfEvolution:
    """Generates, records, and gates self-improvement proposals without unbounded self-modification."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.registry = ArtifactRegistry(self.workspace_dir / "cas")

    def propose(
        self,
        *,
        proposal_id: str,
        bottleneck_summary: str,
        improvement_hypothesis: str,
        target_paths: Sequence[str],
        baseline_metric: Mapping[str, Any],
        candidate_metric: Mapping[str, Any],
        rollback_plan: str,
        independent_verification_passed: bool = False,
        regression_detected: bool = False,
    ) -> tuple[EvolutionProposal, str]:
        if not proposal_id or not target_paths or not rollback_plan.strip():
            raise ValidationError("proposal_id, target_paths, and rollback_plan are required")
        protected = any(is_protected_path(p) for p in target_paths)
        human_req = protected or ("security" in bottleneck_summary.lower())
        if regression_detected:
            status = "REJECTED"
        elif not independent_verification_passed:
            status = "PENDING_INDEPENDENT_VERIFICATION"
        elif human_req:
            status = "PENDING_HUMAN_APPROVAL"
        else:
            status = "READY_FOR_REVIEW"
        prop = EvolutionProposal(
            proposal_id=proposal_id,
            bottleneck_summary=bottleneck_summary,
            improvement_hypothesis=improvement_hypothesis,
            target_paths=list(target_paths),
            baseline_metric=dict(baseline_metric),
            candidate_metric=dict(candidate_metric),
            rollback_plan=rollback_plan,
            touches_protected_boundary=protected,
            requires_human_approval=human_req,
            independent_verification_passed=independent_verification_passed,
            approval_status=status,
            created_at=utc_now_iso(),
        )
        digest = self.registry.put_bytes(strict_json_dumps(prop.to_dict()).encode("utf-8"))
        with WalEventLedger(self.workspace_dir / "ledger.sqlite3") as led:
            led.append(f"evo:{proposal_id}", "EVOLUTION_PROPOSED", {"proposal_sha256": digest, "status": status, "protected": protected}, actor="amde_v8.evolution")
        return prop, digest

    def check_apply_allowed(self, proposal: EvolutionProposal, *, human_approved: bool = False) -> None:
        """Fail-closed guard preventing unauthorized self-modification of protected boundaries or unverified patches."""
        if proposal.approval_status == "REJECTED":
            raise SecurityBoundaryError(f"Proposal {proposal.proposal_id} was rejected due to regression")
        if not proposal.independent_verification_passed:
            raise SecurityBoundaryError(f"Proposal {proposal.proposal_id} lacks independent verification")
        if proposal.approval_status not in ("READY_FOR_REVIEW", "PENDING_HUMAN_APPROVAL"):
            raise SecurityBoundaryError(f"Proposal {proposal.proposal_id} approval_status={proposal.approval_status!r} does not permit apply")
        # Recompute protected-boundary flag from normalized target_paths instead of trusting deserialized flags (F-02).
        touches_protected = proposal.touches_protected_boundary or any(is_protected_path(p) for p in proposal.target_paths)
        requires_human = proposal.requires_human_approval or touches_protected or ("security" in proposal.bottleneck_summary.lower())
        if requires_human and not human_approved:
            raise SecurityBoundaryError(f"Proposal {proposal.proposal_id} touches protected boundary and requires human approval")
