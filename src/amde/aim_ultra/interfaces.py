"""Versioned contracts and smallest-useful MVI interfaces for future AIM ULTRA research subsystems."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Protocol, Sequence

from amde.research.hypotheses import HypothesisRegistry

from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    ExperimentProtocolError,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# 1. VCFE — Verified Capability Frontier Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilityGapCertificate(CanonicalRecord):
    certificate_id: str
    task_family: str
    suspected_cause: str  # search_policy | representation | operator_expressivity | resource_budget | unknown
    minimal_remedy: str
    intervention_cost: float
    evidence_pointer: EvidencePointer
    confidence: float
    verified_on_heldout: bool = False
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.certificate_id, "certificate_id")
        require_non_empty_str(self.task_family, "task_family")
        allowed_causes = {"search_policy", "representation", "operator_expressivity", "resource_budget", "unknown"}
        if self.suspected_cause not in allowed_causes:
            raise ValueError(f"Unknown VCFE cause: {self.suspected_cause!r}")
        require_finite_float(self.intervention_cost, "intervention_cost", min_value=0.0)
        require_finite_float(self.confidence, "confidence", min_value=0.0, max_value=1.0)


def compute_vcfe_confusion_matrix(
    true_causes: Sequence[str],
    predicted_causes: Sequence[str],
    labels: Sequence[str] = ("search_policy", "representation", "operator_expressivity", "resource_budget"),
) -> dict[str, Any]:
    """Minimal diagnostic helper for blinded planted-cause VCFE benchmarks."""
    if len(true_causes) != len(predicted_causes) or not true_causes:
        raise ValueError("true_causes and predicted_causes must be non-empty and same length")
    matrix = {t: {p: 0 for p in labels} for t in labels}
    wrong = 0
    for t, p in zip(true_causes, predicted_causes):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
        if t != p:
            wrong += 1
    return {
        "matrix": matrix,
        "n": len(true_causes),
        "accuracy": round((len(true_causes) - wrong) / len(true_causes), 6),
        "false_remedy_rate": round(wrong / len(true_causes), 6),
    }


# ---------------------------------------------------------------------------
# 2. DSE — Discovery Space Evolution (strict Type 1..5 expressivity rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DseChangeProposal(CanonicalRecord):
    proposal_id: str
    change_type: DseChangeType
    description: str
    claims_new_expressive_power: bool
    old_space_sha256: str
    new_space_sha256: str
    vcfe_certificate_id: str | None = None
    independent_verification_ref: EvidencePointer | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.proposal_id, "proposal_id")
        if not isinstance(self.change_type, DseChangeType):
            object.__setattr__(self, "change_type", DseChangeType(self.change_type))
        require_sha256(self.old_space_sha256, "old_space_sha256")
        require_sha256(self.new_space_sha256, "new_space_sha256")


def validate_dse_change(proposal: DseChangeProposal) -> dict[str, Any]:
    """Enforce rule: Type 1 (macro) / Type 2 (compression) MUST NEVER claim new expressive power."""
    if proposal.old_space_sha256 == proposal.new_space_sha256:
        raise DseClassificationError("DSE proposal must change discovery space (old_space_sha256 == new_space_sha256)")
    non_expressive = {DseChangeType.TYPE_1_MACRO, DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION}
    if proposal.change_type in non_expressive and proposal.claims_new_expressive_power:
        raise DseClassificationError(
            f"{proposal.change_type.value} cannot claim new expressive power (efficiency/compression gain only)"
        )
    if proposal.change_type not in non_expressive:
        if proposal.vcfe_certificate_id is None:
            raise DseClassificationError(
                f"{proposal.change_type.value} requires a VCFE CapabilityGapCertificate proving old space insufficiency"
            )
        if proposal.independent_verification_ref is None:
            raise DseClassificationError(
                f"{proposal.change_type.value} requires independent_verification_ref against the old space"
            )
    return {
        "accepted_contract": True,
        "proposal_id": proposal.proposal_id,
        "change_type": proposal.change_type.value,
        "expressive_power_expanded": bool(proposal.claims_new_expressive_power),
    }


# ---------------------------------------------------------------------------
# 3..11. Versioned research subsystem contracts (Protocols + Canonical specs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChallengerTaskSpec(CanonicalRecord):
    task_id: str
    generator_family: str
    solvable_by_reference: bool
    diversity_score: float
    stepping_stone_parent_id: str | None = None
    schema_version: str = SCHEMA_VERSION


class ChallengerEnvironmentContract(Protocol):
    def propose_task_family(self, frontier_summary: Mapping[str, Any], *, seed: int) -> ChallengerTaskSpec: ...


@dataclass(frozen=True)
class ResearchTrackContract(CanonicalRecord):
    track_id: str  # SG-NNE | CE-OCE | WS-CPS | META-SEARCH | TTA
    hypothesis: str
    baseline_arm: str
    required_ablation_components: tuple[str, ...]
    status: str = "PROPOSED"
    schema_version: str = SCHEMA_VERSION


class SgNneContract(Protocol):
    def step(self, state: Mapping[str, Any], *, seed: int) -> dict[str, Any]: ...


class CeOceContract(Protocol):
    def propose_open_ended(self, archive_summary: Mapping[str, Any], *, seed: int) -> dict[str, Any]: ...


class WsCpsContract(Protocol):
    """Wake-Sleep Compositional Program Synthesis & Warm-Start Synthesis contract."""

    def warm_start(self, target_task_fp: str, memory_summary: Mapping[str, Any]) -> list[dict[str, Any]]: ...

    def sleep_compress(self, trajectories: Sequence[Mapping[str, Any]], *, max_motifs: int = 24) -> dict[str, Any]: ...

    def wake_sleep_cycle(
        self,
        target_task_fp: str,
        memory_summary: Mapping[str, Any],
        trajectories: Sequence[Mapping[str, Any]] = (),
        *,
        seed: int = 0,
    ) -> dict[str, Any]: ...


class MetaSearchEvolutionContract(Protocol):
    def evolve_policy(self, experience_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]: ...


class TestTimeAdaptationContract(Protocol):
    def adapt(self, task_observations: Sequence[Mapping[str, Any]], *, max_steps: int) -> dict[str, Any]: ...


@dataclass(frozen=True)
class WorldModelPrediction(CanonicalRecord):
    predicted_score: float
    predicted_cost_s: float
    uncertainty_std: float
    predicted_info_gain: float
    model_version: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_finite_float(self.predicted_score, "predicted_score")
        require_finite_float(self.predicted_cost_s, "predicted_cost_s", min_value=0.0)
        require_finite_float(self.uncertainty_std, "uncertainty_std", min_value=0.0)
        require_finite_float(self.predicted_info_gain, "predicted_info_gain", min_value=0.0)


class DiscoveryWorldModelContract(Protocol):
    def predict(self, candidate_hash: str, task_fingerprint: str) -> WorldModelPrediction: ...


@dataclass(frozen=True)
class PolicyValueEstimate(CanonicalRecord):
    action_id: str
    policy_prior: float
    value_estimate: float
    epistemic_uncertainty: float
    hard_budget_allowed: bool
    schema_version: str = SCHEMA_VERSION


class PolicyValueContract(Protocol):
    def evaluate(self, state_summary: Mapping[str, Any], candidates: Sequence[str]) -> list[PolicyValueEstimate]: ...


class StrategicReasonerContract(Protocol):
    """Optional strategic LLM / multi-agent adapter. Consensus is NOT proof."""

    def propose(self, context: Mapping[str, Any], *, allowed_roles: Sequence[str], max_tokens: int) -> dict[str, Any]: ...


class NoOpStrategicAdapter:
    """Zero-cost, offline, deterministic default strategic reasoner."""

    def propose(self, context: Mapping[str, Any], *, allowed_roles: Sequence[str], max_tokens: int = 0) -> dict[str, Any]:
        return {
            "mode": "noop_deterministic",
            "proposals": [],
            "tokens_used": 0,
            "cost_usd": 0.0,
            "consensus_is_proof": False,
        }


# ---------------------------------------------------------------------------
# 12. Controlled Self-Evolution & Rollback (closes AIM V3 RR-10 / AUD-S5-001)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelfEvolutionProposal(CanonicalRecord):
    proposal_id: str
    hypothesis_id: str
    base_config_sha256: str
    new_config: dict[str, Any]
    touches_source_tree: bool
    resource_compliant: bool
    heldout_improvement: float
    ci_low: float
    adjusted_p_value: float
    rollback_snapshot_id: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.proposal_id, "proposal_id")
        require_non_empty_str(self.hypothesis_id, "hypothesis_id")
        require_sha256(self.base_config_sha256, "base_config_sha256")
        require_finite_float(self.heldout_improvement, "heldout_improvement")
        require_finite_float(self.ci_low, "ci_low")
        require_finite_float(self.adjusted_p_value, "adjusted_p_value", min_value=0.0, max_value=1.0)
        require_non_empty_str(self.rollback_snapshot_id, "rollback_snapshot_id")
        if not isinstance(self.new_config, Mapping):
            raise ExperimentProtocolError("new_config must be a mapping")
        object.__setattr__(self, "new_config", copy.deepcopy(dict(self.new_config)))


@dataclass(frozen=True)
class SelfEvolutionDecision(CanonicalRecord):
    proposal_id: str
    accepted: bool
    reason: str
    applied_config_sha256: str | None
    recorded_at: str = field(default_factory=utc_now_iso)


class ControlledSelfEvolutionController:
    """Bounded config-only self-evolution reusing V7.1.1 HypothesisRegistry."""

    def __init__(
        self,
        initial_config: Mapping[str, Any],
        *,
        hypothesis_registry: HypothesisRegistry | None = None,
        require_registered_hypothesis: bool = True,
        alpha: float = 0.05,
    ) -> None:
        from .contracts import strict_canonical_json

        require_finite_float(alpha, "alpha", min_value=1e-6, max_value=0.25)
        cfg_copy = copy.deepcopy(dict(initial_config))
        strict_canonical_json(cfg_copy)  # Validates finiteness & forbidden keys before storing.
        self._config = cfg_copy
        self._config_history: list[tuple[str, dict[str, Any]]] = []
        self._decisions: list[SelfEvolutionDecision] = []
        self._registry = hypothesis_registry
        self.require_registered_hypothesis = require_registered_hypothesis
        self.alpha = alpha

    @property
    def current_config(self) -> dict[str, Any]:
        return copy.deepcopy(self._config)

    @property
    def current_config_hash(self) -> str:
        return sha256_canonical(self._config)

    def decisions(self) -> tuple[SelfEvolutionDecision, ...]:
        return tuple(self._decisions)

    def evaluate_proposal(self, prop: SelfEvolutionProposal, *, role: AuthorityRole) -> SelfEvolutionDecision:
        from .contracts import strict_canonical_json

        if role not in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER):
            dec = SelfEvolutionDecision(prop.proposal_id, False, f"unauthorized_role:{role.value}", None)
            self._decisions.append(dec)
            return dec
        if prop.touches_source_tree:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "source_tree_edits_forbidden", None)
            self._decisions.append(dec)
            return dec
        if prop.base_config_sha256 != self.current_config_hash:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "stale_base_config_hash", None)
            self._decisions.append(dec)
            return dec
        if not prop.resource_compliant:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "resource_non_compliant", None)
            self._decisions.append(dec)
            return dec
        if self.require_registered_hypothesis:
            if self._registry is None or self._registry.get(prop.hypothesis_id) is None:
                dec = SelfEvolutionDecision(prop.proposal_id, False, f"unregistered_hypothesis:{prop.hypothesis_id}", None)
                self._decisions.append(dec)
                return dec
        # Validate candidate config serialization + forbidden keys BEFORE mutating live state!
        try:
            candidate_cfg = copy.deepcopy(dict(prop.new_config))
            strict_canonical_json(candidate_cfg)
            new_hash = sha256_canonical(candidate_cfg)
        except Exception as exc:
            dec = SelfEvolutionDecision(prop.proposal_id, False, f"invalid_new_config:{type(exc).__name__}", None)
            self._decisions.append(dec)
            return dec
        if (
            not math.isfinite(prop.heldout_improvement)
            or not math.isfinite(prop.ci_low)
            or not math.isfinite(prop.adjusted_p_value)
            or prop.heldout_improvement <= 0.0
            or prop.ci_low <= 0.0
            or prop.adjusted_p_value > self.alpha
        ):
            dec = SelfEvolutionDecision(prop.proposal_id, False, "insufficient_statistical_evidence", None)
            self._decisions.append(dec)
            return dec

        self._config_history.append((prop.rollback_snapshot_id, copy.deepcopy(self._config)))
        self._config = candidate_cfg
        dec = SelfEvolutionDecision(prop.proposal_id, True, "accepted_bounded_config_evolution", new_hash)
        self._decisions.append(dec)
        return dec

    def rollback(self, *, role: AuthorityRole = AuthorityRole.PROMOTION_GATE, expected_snapshot_id: str | None = None) -> dict[str, Any]:
        if role not in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER):
            raise ExperimentProtocolError(f"Role {role.value} not authorized to roll back controller config")
        if not self._config_history:
            raise ExperimentProtocolError("No prior config snapshot available for rollback")
        snap_id, prev_cfg = self._config_history[-1]
        if expected_snapshot_id is not None and snap_id != expected_snapshot_id:
            raise ExperimentProtocolError(f"Rollback snapshot mismatch: expected {expected_snapshot_id!r}, top={snap_id!r}")
        self._config_history.pop()
        self._config = prev_cfg
        self._decisions.append(
            SelfEvolutionDecision(f"rollback:{snap_id}", True, f"rolled_back_to:{snap_id}", self.current_config_hash)
        )
        return self.current_config


def default_research_tracks() -> tuple[ResearchTrackContract, ...]:
    return (
        ResearchTrackContract("SG-NNE", "Surrogate-guided novelty navigation beats unguided mutation on unseen families", "random_search", ("surrogate", "novelty_archive")),
        ResearchTrackContract("CE-OCE", "Counterexample-driven open-ended evolution expands verified frontier coverage", "uniform_curriculum", ("counterexample_gen", "frontier_filter")),
        ResearchTrackContract("WS-CPS", "Wake-sleep compositional synthesis and warm-start motif transfer beat cold-start on new generator families", "cold_start", ("motif_retrieval", "sleep_compression", "type_filter")),
        ResearchTrackContract("META-SEARCH", "Meta-search evolution improves matched-budget verified target-reaching rate", "fixed_policy", ("experience_ledger", "rollback_gate")),
        ResearchTrackContract("TTA", "Bounded test-time adaptation improves shifted tasks within fixed budget", "static_eval", ("adaptation_cap", "divergence_guard")),
    )
