"""Versioned contracts and smallest-useful MVI interfaces for future AIM ULTRA research subsystems."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import inspect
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
    SplitRole,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    strict_canonical_json,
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
        ledger: Any | None = None,
        controller_id: str = "default",
        auto_reload: bool = True,
    ) -> None:
        require_finite_float(alpha, "alpha", min_value=1e-6, max_value=0.25)
        cid = require_non_empty_str(controller_id, "controller_id", max_len=128)
        cfg_copy = copy.deepcopy(dict(initial_config))
        strict_canonical_json(cfg_copy)  # Validates finiteness & forbidden keys before storing.
        self._initial_config = copy.deepcopy(cfg_copy)
        self._config = cfg_copy
        self._config_history: list[tuple[str, dict[str, Any]]] = []
        self._decisions: list[SelfEvolutionDecision] = []
        self._registry = hypothesis_registry
        self.require_registered_hypothesis = require_registered_hypothesis
        self.alpha = alpha
        self.ledger = ledger
        self.controller_id = cid
        self.auto_reload = bool(auto_reload)
        if self.ledger is not None and self.auto_reload:
            self.reload_from_ledger()

    @property
    def current_config(self) -> dict[str, Any]:
        return copy.deepcopy(self._config)

    @property
    def current_config_hash(self) -> str:
        return sha256_canonical(self._config)

    def decisions(self) -> tuple[SelfEvolutionDecision, ...]:
        return tuple(self._decisions)

    def _append_ledger(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        actor_role: AuthorityRole,
        event_id: str,
    ) -> dict[str, Any] | None:
        if self.ledger is None:
            return None
        accepts_event_id = False
        try:
            params = inspect.signature(self.ledger.append).parameters
            accepts_event_id = (
                "event_id" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_event_id = False
        if accepts_event_id:
            return self.ledger.append(event_type, dict(payload), actor_role=actor_role, event_id=event_id)
        return self.ledger.append(event_type, dict(payload), actor_role=actor_role)

    def reload_from_ledger(self) -> int:
        """Verify ledger chain and deterministically reconstruct controller state for `self.controller_id`."""
        if self.ledger is None:
            return 0
        if hasattr(self.ledger, "verify_chain"):
            try:
                params = inspect.signature(self.ledger.verify_chain).parameters
                if "require_anchor" in params:
                    self.ledger.verify_chain(require_anchor=False)
                else:
                    self.ledger.verify_chain()
            except (TypeError, ValueError):
                self.ledger.verify_chain()

        if hasattr(self.ledger, "iter_events"):
            raw_events = self.ledger.iter_events()
        elif hasattr(self.ledger, "read_all"):
            raw_events = self.ledger.read_all()
        else:
            raise ExperimentProtocolError("Attached ledger does not support iter_events() or read_all()")

        cfg = copy.deepcopy(self._initial_config)
        history: list[tuple[str, dict[str, Any]]] = []
        decisions: list[SelfEvolutionDecision] = []
        replayed = 0

        for ev in raw_events:
            if not isinstance(ev, Mapping):
                continue
            etype = ev.get("event_type")
            if etype not in ("SELF_EVOLUTION_DECISION", "SELF_EVOLUTION_ROLLBACK"):
                continue
            payload = ev.get("payload")
            if not isinstance(payload, Mapping):
                raise TamperDetectedError(f"Invalid payload in {etype} ledger event")
            ev_cid = payload.get("controller_id")
            if ev_cid is None:
                if self.controller_id != "default":
                    continue
            elif ev_cid != self.controller_id:
                continue

            if etype == "SELF_EVOLUTION_DECISION":
                proposal_id = require_non_empty_str(payload.get("proposal_id"), "proposal_id")
                raw_accepted = payload.get("accepted")
                if not isinstance(raw_accepted, bool):
                    raise TamperDetectedError(f"SELF_EVOLUTION_DECISION {proposal_id!r} accepted must be bool")
                accepted = raw_accepted
                reason = require_non_empty_str(payload.get("reason"), "reason")
                applied_hash = payload.get("applied_config_sha256")
                if applied_hash is not None:
                    require_sha256(applied_hash, "applied_config_sha256")
                recorded_at = str(payload.get("recorded_at") or ev.get("ts") or utc_now_iso())

                if accepted:
                    new_cfg_raw = payload.get("new_config")
                    if not isinstance(new_cfg_raw, Mapping):
                        raise TamperDetectedError(
                            f"Accepted SELF_EVOLUTION_DECISION {proposal_id!r} missing new_config"
                        )
                    new_cfg = copy.deepcopy(dict(new_cfg_raw))
                    strict_canonical_json(new_cfg)
                    new_hash = sha256_canonical(new_cfg)
                    if applied_hash is not None and new_hash != applied_hash:
                        raise TamperDetectedError(
                            f"SELF_EVOLUTION_DECISION {proposal_id!r} applied_config_sha256 mismatch"
                        )
                    base_hash = payload.get("base_config_sha256")
                    if base_hash is not None and base_hash != sha256_canonical(cfg):
                        raise TamperDetectedError(
                            f"SELF_EVOLUTION_DECISION {proposal_id!r} base_config_sha256 mismatch"
                        )
                    prev_cfg_raw = payload.get("previous_config")
                    if prev_cfg_raw is not None:
                        if not isinstance(prev_cfg_raw, Mapping):
                            raise TamperDetectedError(
                                f"SELF_EVOLUTION_DECISION {proposal_id!r} invalid previous_config"
                            )
                        prev_cfg = copy.deepcopy(dict(prev_cfg_raw))
                        strict_canonical_json(prev_cfg)
                        if sha256_canonical(prev_cfg) != sha256_canonical(cfg):
                            raise TamperDetectedError(
                                f"SELF_EVOLUTION_DECISION {proposal_id!r} previous_config mismatch"
                            )
                    else:
                        prev_cfg = copy.deepcopy(cfg)
                    snap_id = str(payload.get("rollback_snapshot_id") or f"snap:{proposal_id}")
                    history.append((snap_id, prev_cfg))
                    cfg = new_cfg

                decisions.append(
                    SelfEvolutionDecision(
                        proposal_id=proposal_id,
                        accepted=accepted,
                        reason=reason,
                        applied_config_sha256=applied_hash,
                        recorded_at=recorded_at,
                    )
                )
                replayed += 1

            elif etype == "SELF_EVOLUTION_ROLLBACK":
                if not history:
                    raise TamperDetectedError("SELF_EVOLUTION_ROLLBACK event encountered with empty config history")
                snap_id, prev_cfg = history.pop()
                expected_snap = payload.get("expected_snapshot_id")
                if expected_snap is not None and expected_snap != snap_id:
                    raise TamperDetectedError(
                        f"SELF_EVOLUTION_ROLLBACK snapshot mismatch: {expected_snap!r} != {snap_id!r}"
                    )
                restored_raw = payload.get("restored_config")
                if restored_raw is not None:
                    if not isinstance(restored_raw, Mapping):
                        raise TamperDetectedError("SELF_EVOLUTION_ROLLBACK invalid restored_config")
                    restored_cfg = copy.deepcopy(dict(restored_raw))
                    strict_canonical_json(restored_cfg)
                    if sha256_canonical(restored_cfg) != sha256_canonical(prev_cfg):
                        raise TamperDetectedError("SELF_EVOLUTION_ROLLBACK restored_config != history snapshot")
                else:
                    restored_cfg = copy.deepcopy(prev_cfg)
                    strict_canonical_json(restored_cfg)
                restored_hash = sha256_canonical(restored_cfg)
                rec_hash = payload.get("restored_config_sha256")
                if rec_hash is not None and rec_hash != restored_hash:
                    raise TamperDetectedError("SELF_EVOLUTION_ROLLBACK restored_config_sha256 mismatch")

                cfg = restored_cfg
                recorded_at = str(payload.get("recorded_at") or ev.get("ts") or utc_now_iso())
                reason = str(payload.get("reason") or f"rolled_back_to:{snap_id}")
                proposal_id = str(payload.get("proposal_id") or f"rollback:{snap_id}")
                decisions.append(
                    SelfEvolutionDecision(
                        proposal_id=proposal_id,
                        accepted=True,
                        reason=reason,
                        applied_config_sha256=restored_hash,
                        recorded_at=recorded_at,
                    )
                )
                replayed += 1

        strict_canonical_json(cfg)
        self._config = cfg
        self._config_history = history
        self._decisions = decisions
        return replayed

    def _persist_decision(
        self,
        dec: SelfEvolutionDecision,
        prop: SelfEvolutionProposal,
        *,
        role: AuthorityRole,
        accepted_cfg: dict[str, Any] | None = None,
    ) -> SelfEvolutionDecision:
        if self.ledger is not None:
            decision_idx = len(self._decisions)
            req_role = role.value if isinstance(role, AuthorityRole) else str(role)
            payload: dict[str, Any] = {
                "controller_id": self.controller_id,
                "decision_index": decision_idx,
                "proposal_id": dec.proposal_id,
                "accepted": dec.accepted,
                "reason": dec.reason,
                "applied_config_sha256": dec.applied_config_sha256,
                "recorded_at": dec.recorded_at,
                "base_config_sha256": prop.base_config_sha256,
                "rollback_snapshot_id": prop.rollback_snapshot_id,
                "requested_role": req_role,
            }
            if dec.accepted and accepted_cfg is not None:
                payload["previous_config"] = copy.deepcopy(self._config)
                payload["new_config"] = copy.deepcopy(accepted_cfg)

            ev_digest = sha256_canonical(
                {
                    "controller_id": self.controller_id,
                    "decision_index": decision_idx,
                    "proposal_id": dec.proposal_id,
                    "accepted": dec.accepted,
                    "reason": dec.reason,
                    "applied_config_sha256": dec.applied_config_sha256,
                    "base_config_sha256": prop.base_config_sha256,
                    "rollback_snapshot_id": prop.rollback_snapshot_id,
                    "requested_role": req_role,
                }
            )[:16]
            event_id = f"secs:{self.controller_id[:24]}:dec:{decision_idx}:{ev_digest}"
            ledger_role = (
                role if role in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER) else AuthorityRole.VERIFIER
            )
            self._append_ledger("SELF_EVOLUTION_DECISION", payload, actor_role=ledger_role, event_id=event_id)

        if dec.accepted and accepted_cfg is not None:
            self._config_history.append((prop.rollback_snapshot_id, copy.deepcopy(self._config)))
            self._config = accepted_cfg
        self._decisions.append(dec)
        return dec

    def evaluate_proposal(self, prop: SelfEvolutionProposal, *, role: AuthorityRole) -> SelfEvolutionDecision:
        if not isinstance(role, AuthorityRole) or role not in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER):
            role_label = role.value if isinstance(role, AuthorityRole) else repr(role)
            dec = SelfEvolutionDecision(prop.proposal_id, False, f"unauthorized_role:{role_label}", None)
            return self._persist_decision(dec, prop, role=role)
        if prop.touches_source_tree:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "source_tree_edits_forbidden", None)
            return self._persist_decision(dec, prop, role=role)
        if prop.base_config_sha256 != self.current_config_hash:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "stale_base_config_hash", None)
            return self._persist_decision(dec, prop, role=role)
        if not prop.resource_compliant:
            dec = SelfEvolutionDecision(prop.proposal_id, False, "resource_non_compliant", None)
            return self._persist_decision(dec, prop, role=role)
        if self.require_registered_hypothesis:
            if self._registry is None or self._registry.get(prop.hypothesis_id) is None:
                dec = SelfEvolutionDecision(prop.proposal_id, False, f"unregistered_hypothesis:{prop.hypothesis_id}", None)
                return self._persist_decision(dec, prop, role=role)
        # Validate candidate config serialization + forbidden keys BEFORE mutating live state!
        try:
            candidate_cfg = copy.deepcopy(dict(prop.new_config))
            strict_canonical_json(candidate_cfg)
            new_hash = sha256_canonical(candidate_cfg)
        except Exception as exc:
            dec = SelfEvolutionDecision(prop.proposal_id, False, f"invalid_new_config:{type(exc).__name__}", None)
            return self._persist_decision(dec, prop, role=role)
        if (
            not math.isfinite(prop.heldout_improvement)
            or not math.isfinite(prop.ci_low)
            or not math.isfinite(prop.adjusted_p_value)
            or prop.heldout_improvement <= 0.0
            or prop.ci_low <= 0.0
            or prop.adjusted_p_value > self.alpha
        ):
            dec = SelfEvolutionDecision(prop.proposal_id, False, "insufficient_statistical_evidence", None)
            return self._persist_decision(dec, prop, role=role)

        dec = SelfEvolutionDecision(prop.proposal_id, True, "accepted_bounded_config_evolution", new_hash)
        return self._persist_decision(dec, prop, role=role, accepted_cfg=candidate_cfg)

    def rollback(self, *, role: AuthorityRole = AuthorityRole.PROMOTION_GATE, expected_snapshot_id: str | None = None) -> dict[str, Any]:
        if not isinstance(role, AuthorityRole) or role not in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER):
            role_label = role.value if isinstance(role, AuthorityRole) else repr(role)
            raise ExperimentProtocolError(f"Role {role_label} not authorized to roll back controller config")
        if not self._config_history:
            raise ExperimentProtocolError("No prior config snapshot available for rollback")
        snap_id, prev_cfg = self._config_history[-1]
        if expected_snapshot_id is not None and snap_id != expected_snapshot_id:
            raise ExperimentProtocolError(f"Rollback snapshot mismatch: expected {expected_snapshot_id!r}, top={snap_id!r}")

        restored_cfg = copy.deepcopy(prev_cfg)
        strict_canonical_json(restored_cfg)
        restored_hash = sha256_canonical(restored_cfg)
        dec = SelfEvolutionDecision(f"rollback:{snap_id}", True, f"rolled_back_to:{snap_id}", restored_hash)

        if self.ledger is not None:
            decision_idx = len(self._decisions)
            payload = {
                "controller_id": self.controller_id,
                "decision_index": decision_idx,
                "proposal_id": dec.proposal_id,
                "accepted": True,
                "reason": dec.reason,
                "applied_config_sha256": restored_hash,
                "recorded_at": dec.recorded_at,
                "rollback_snapshot_id": snap_id,
                "expected_snapshot_id": expected_snapshot_id,
                "restored_config": restored_cfg,
                "restored_config_sha256": restored_hash,
                "requested_role": role.value,
            }
            rb_digest = sha256_canonical(
                {
                    "controller_id": self.controller_id,
                    "decision_index": decision_idx,
                    "snapshot_id": snap_id,
                    "expected_snapshot_id": expected_snapshot_id,
                    "restored_config_sha256": restored_hash,
                    "requested_role": role.value,
                }
            )[:16]
            event_id = f"secs:{self.controller_id[:24]}:rb:{decision_idx}:{rb_digest}"
            self._append_ledger("SELF_EVOLUTION_ROLLBACK", payload, actor_role=role, event_id=event_id)

        self._config_history.pop()
        self._config = restored_cfg
        self._decisions.append(dec)
        return self.current_config


def default_research_tracks() -> tuple[ResearchTrackContract, ...]:
    return (
        ResearchTrackContract("SG-NNE", "Surrogate-guided novelty navigation beats unguided mutation on unseen families", "random_search", ("surrogate", "novelty_archive")),
        ResearchTrackContract("CE-OCE", "Counterexample-driven open-ended evolution expands verified frontier coverage", "uniform_curriculum", ("counterexample_gen", "frontier_filter")),
        ResearchTrackContract("WS-CPS", "Wake-sleep compositional synthesis and warm-start motif transfer beat cold-start on new generator families", "cold_start", ("motif_retrieval", "sleep_compression", "type_filter")),
        ResearchTrackContract("META-SEARCH", "Meta-search evolution improves matched-budget verified target-reaching rate", "fixed_policy", ("experience_ledger", "rollback_gate")),
        ResearchTrackContract("TTA", "Bounded test-time adaptation improves shifted tasks within fixed budget", "static_eval", ("adaptation_cap", "divergence_guard")),
    )


# ---------------------------------------------------------------------------
# 12. C7 — Unified ArchiveContract (V7.5 -> V8 QD/Pareto Memory Interface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchiveEntry(CanonicalRecord):
    """Immutable, provenance-bearing entry for unified QD/Pareto archives."""

    entry_id: str
    niche_key: tuple[int, ...]
    descriptor: tuple[float, ...]
    fitness: float
    complexity: float
    payload: Mapping[str, Any]
    generator_family: str
    split_role: str
    source_role: AuthorityRole
    verified: bool = False
    dataset_materialized_sha256: str | None = None
    evidence_pointer: EvidencePointer | None = None
    parent_entry_id: str | None = None
    generation: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.entry_id, "entry_id", max_len=128)
        require_non_empty_str(self.generator_family, "generator_family", max_len=128)
        split_val = self.split_role.value if isinstance(self.split_role, SplitRole) else require_non_empty_str(self.split_role, "split_role", max_len=64)
        SplitRole(split_val)  # Fail closed on unknown split_role strings at construction time.
        object.__setattr__(self, "split_role", split_val)
        if not isinstance(self.payload, Mapping):
            raise TypeError(f"payload must be a Mapping, got {type(self.payload).__name__}")
        object.__setattr__(self, "payload", copy.deepcopy(dict(self.payload)))
        if not isinstance(self.source_role, AuthorityRole):
            object.__setattr__(self, "source_role", AuthorityRole(self.source_role))
        if not isinstance(self.niche_key, tuple) or not self.niche_key or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in self.niche_key
        ):
            raise ValueError(f"niche_key must be a non-empty tuple of non-negative ints, got {self.niche_key!r}")
        if not isinstance(self.descriptor, tuple) or len(self.descriptor) != len(self.niche_key):
            raise ValueError("descriptor must be a tuple matching niche_key length")
        for idx, dval in enumerate(self.descriptor):
            require_finite_float(dval, f"descriptor[{idx}]")
        require_finite_float(self.fitness, "fitness")
        require_finite_float(self.complexity, "complexity", min_value=0.0)
        require_int_not_bool(self.generation, "generation", min_value=0)
        if self.dataset_materialized_sha256 is not None:
            require_sha256(self.dataset_materialized_sha256, "dataset_materialized_sha256")


class ArchiveContract(Protocol):
    """Canonical V7.5/V8 protocol over QD/Pareto discovery archives."""

    def insert(self, entry: ArchiveEntry) -> tuple[bool, bool]: ...
    def sample_elites(self, k: int) -> tuple[ArchiveEntry, ...]: ...
    def best(self) -> ArchiveEntry | None: ...
    def stats(self) -> dict[str, Any]: ...
