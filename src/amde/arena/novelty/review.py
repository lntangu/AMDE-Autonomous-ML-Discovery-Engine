"""Layer 4: Human-review dossier & signoff gate (never auto-certifies novel status)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from ..artifacts.hashing import canonical_json_sha256


@dataclass(frozen=True)
class HumanReviewRecord:
    reviewer: str
    decision: str  # approved_novel | incremental | rejected | pending
    reviewed_utc: str
    independent_replication_sha256: str
    notes: str = ""

    @property
    def is_valid_novel_signoff(self) -> bool:
        return (
            bool(self.reviewer.strip())
            and self.decision == "approved_novel"
            and bool(self.reviewed_utc.strip())
            and len(self.independent_replication_sha256.strip()) == 64
        )


def parse_human_review_record(raw: Optional[Mapping[str, Any]]) -> Optional[HumanReviewRecord]:
    if not raw or not isinstance(raw, Mapping):
        return None
    return HumanReviewRecord(
        reviewer=str(raw.get("reviewer", "")).strip(),
        decision=str(raw.get("decision", "pending")).strip(),
        reviewed_utc=str(raw.get("reviewed_utc", "")).strip(),
        independent_replication_sha256=str(raw.get("independent_replication_sha256", "")).strip(),
        notes=str(raw.get("notes", "")).strip(),
    )


def build_human_review_checklist(
    *,
    algorithm_id: str,
    canonical_hash: str,
    nearest_prior_art: str,
    combined_similarity: float,
    ood_gain_summary: Mapping[str, Any],
    existing_review: Optional[HumanReviewRecord] = None,
) -> dict[str, Any]:
    """Produces an auditable Layer 4 review checklist required before any novel badge."""
    checklist = {
        "algorithm_id": algorithm_id,
        "canonical_structural_hash": canonical_hash,
        "nearest_prior_art": nearest_prior_art,
        "combined_similarity": round(float(combined_similarity), 6),
        "checks_required": [
            "Confirm candidate update rule cannot be algebraically simplified to a known optimizer in prior-art checklist.",
            "Confirm semantic difference is non-trivial across small, anisotropic, oscillatory, and real neural net trajectories.",
            "Confirm OOD gain holds across multiple seeds and at least one independent training framework (PyTorch/NumPy isolation).",
            "Attach signed reviewer identity and 64-char SHA-256 of independent replication report.",
        ],
        "ood_gain_summary": dict(ood_gain_summary),
        "human_signoff_present": bool(existing_review and existing_review.is_valid_novel_signoff),
        "human_review_record": (
            {
                "reviewer": existing_review.reviewer,
                "decision": existing_review.decision,
                "reviewed_utc": existing_review.reviewed_utc,
                "independent_replication_sha256": existing_review.independent_replication_sha256,
                "notes": existing_review.notes,
            }
            if existing_review
            else None
        ),
    }
    checklist["checklist_sha256"] = canonical_json_sha256(checklist)
    return checklist
