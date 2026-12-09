"""Combines Layers 1-4 into strict, honest NoveltyClass classifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from amde.v6.ir import AlgIRProgram
from ..protocol import NoveltyClass
from .canonicalization import CanonicalStructureReport
from .prior_art import PriorArtMatch, PriorArtRegistry, build_default_prior_art_registry
from .review import HumanReviewRecord, build_human_review_checklist, parse_human_review_record
from .semantic_fingerprints import BehavioralFingerprint


@dataclass(frozen=True)
class NoveltyAssessment:
    algorithm_id: str
    novelty_class: NoveltyClass
    rationale: str
    structure: CanonicalStructureReport
    fingerprint: BehavioralFingerprint
    nearest_match: PriorArtMatch
    top_matches: tuple[PriorArtMatch, ...]
    human_review_checklist: dict[str, Any]
    independent_replication_verified: bool
    deterministic_repeat_verified: bool = False
    multi_seed_reproduced: bool = False
    subprocess_reproduction_attempted: bool = False
    independent_process_reproduced: bool = False
    independent_runner_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "novelty_class": self.novelty_class.value,
            "rationale": self.rationale,
            "raw_structural_hash": self.structure.raw_structural_hash,
            "canonical_structural_hash": self.structure.canonical_structural_hash,
            "canonical_pretty": self.structure.canonical_pretty,
            "behavioral_hash": self.fingerprint.behavioral_hash,
            "behavioral_valid": self.fingerprint.valid,
            "behavioral_failure_reason": self.fingerprint.failure_reason,
            "nearest_match": {
                "reference_id": self.nearest_match.reference_id,
                "family_name": self.nearest_match.family_name,
                "exact_canonical_hash_match": self.nearest_match.exact_canonical_hash_match,
                "exact_behavioral_hash_match": self.nearest_match.exact_behavioral_hash_match,
                "ast_exact_similarity": self.nearest_match.ast_exact_similarity,
                "ast_skeleton_similarity": self.nearest_match.ast_skeleton_similarity,
                "behavioral_similarity": self.nearest_match.behavioral_similarity,
                "combined_similarity": self.nearest_match.combined_similarity,
            },
            "deterministic_repeat_verified": self.deterministic_repeat_verified,
            "multi_seed_reproduced": self.multi_seed_reproduced,
            "subprocess_reproduction_attempted": self.subprocess_reproduction_attempted,
            "independent_process_reproduced": self.independent_process_reproduced,
            "independent_runner_verified": self.independent_runner_verified,
            "independent_replication_verified": self.independent_replication_verified,
            "human_review_checklist": self.human_review_checklist,
        }


def assess_algorithm_novelty(
    *,
    algorithm_id: str,
    program: AlgIRProgram,
    prior_art_registry: Optional[PriorArtRegistry] = None,
    deterministic_repeat_verified: bool = False,
    multi_seed_reproduced: bool = False,
    subprocess_reproduction_attempted: bool = False,
    independent_process_reproduced: bool = False,
    independent_runner_verified: bool = False,
    independent_replication_verified: Optional[bool] = None,
    ood_gain_summary: Optional[Mapping[str, Any]] = None,
    human_review: Optional[Mapping[str, Any] | HumanReviewRecord] = None,
) -> NoveltyAssessment:
    """Runs the 4-layer novelty pipeline; never auto-awards INDEPENDENTLY_VALIDATED_NOVEL.

    `independent_replication_verified` strictly requires `independent_runner_verified=True` and is
    never inferred from deterministic repeatability, multi-seed checks, or same-host subprocess runs.
    """
    if independent_replication_verified is True and not independent_runner_verified:
        raise ValueError(
            "independent_replication_verified=True requires independent_runner_verified=True; "
            "deterministic repeat, multi-seed checks, and same-host subprocess reproduction are distinct."
        )
    eff_independent_replication = bool(independent_runner_verified)

    reg = prior_art_registry or build_default_prior_art_registry()
    struct, fp, matches = reg.match_program(program)
    nearest = matches[0]

    review_obj = (
        human_review
        if isinstance(human_review, HumanReviewRecord)
        else parse_human_review_record(human_review)
    )

    checklist = build_human_review_checklist(
        algorithm_id=algorithm_id,
        canonical_hash=struct.canonical_structural_hash,
        nearest_prior_art=nearest.reference_id,
        combined_similarity=nearest.combined_similarity,
        ood_gain_summary=ood_gain_summary or {},
        existing_review=review_obj,
    )

    # Layer 1-3 classification hierarchy
    if nearest.exact_canonical_hash_match or nearest.exact_behavioral_hash_match or nearest.combined_similarity >= 0.98:
        n_class = NoveltyClass.REDISCOVERY
        rationale = (
            f"Matches prior art {nearest.reference_id!r} via canonical AST or behavioral identity "
            f"(combined_similarity={nearest.combined_similarity:.3f})."
        )
    elif nearest.ast_skeleton_similarity >= 0.92 or (
        nearest.ast_skeleton_similarity >= 0.85 and nearest.behavioral_similarity >= 0.92
    ):
        n_class = NoveltyClass.PARAMETER_VARIANT
        rationale = (
            f"Shares operator skeleton with {nearest.reference_id!r} "
            f"(skeleton_sim={nearest.ast_skeleton_similarity:.3f}, behavioral_sim={nearest.behavioral_similarity:.3f})."
        )
    elif nearest.combined_similarity >= 0.65 or nearest.ast_skeleton_similarity >= 0.65:
        n_class = (
            NoveltyClass.FUNCTIONAL_VARIANT
            if nearest.behavioral_similarity < 0.70
            else NoveltyClass.STRUCTURAL_VARIANT
        )
        rationale = (
            f"Substantially overlaps known prior-art motifs in {nearest.reference_id!r} "
            f"(combined_similarity={nearest.combined_similarity:.3f})."
        )
    elif (
        eff_independent_replication
        and review_obj is not None
        and review_obj.is_valid_novel_signoff
    ):
        n_class = NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL
        rationale = (
            f"Passed structural/behavioral/prior-art screening (max_similarity={nearest.combined_similarity:.3f} vs "
            f"{nearest.reference_id!r}), passed independent runner replication, and holds signed human review by {review_obj.reviewer!r}."
        )
    else:
        n_class = NoveltyClass.CANDIDATE_NOVEL
        rationale = (
            f"Passed automated structural & behavioral screening (nearest={nearest.reference_id!r}, "
            f"combined_similarity={nearest.combined_similarity:.3f}); awaits independent runner verification "
            "and mandatory Layer 4 human signoff before INDEPENDENTLY_VALIDATED_NOVEL status can be granted."
        )

    return NoveltyAssessment(
        algorithm_id=algorithm_id,
        novelty_class=n_class,
        rationale=rationale,
        structure=struct,
        fingerprint=fp,
        nearest_match=nearest,
        top_matches=tuple(matches[:5]),
        human_review_checklist=checklist,
        independent_replication_verified=eff_independent_replication,
        deterministic_repeat_verified=bool(deterministic_repeat_verified),
        multi_seed_reproduced=bool(multi_seed_reproduced),
        subprocess_reproduction_attempted=bool(subprocess_reproduction_attempted),
        independent_process_reproduced=bool(independent_process_reproduced),
        independent_runner_verified=bool(independent_runner_verified),
    )
