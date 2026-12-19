"""AMF Model Lifecycle Controller — strict DISCOVERED -> ... -> ARCHIVED FSM with promotion guards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataLeakageError,
    EvidencePointer,
    LicenseViolationError,
    LifecycleTransitionError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ModelRegressionError,
    ProvenanceError,
    SCHEMA_VERSION,
    assert_authority,
    require_finite_float,
    utc_now_iso,
)
from typing import Mapping
from ..evidence import AppendOnlyEventLedger
from .benchmark import ModelBenchmarkReport
from .registry import ModelRegistry

_ALLOWED_TRANSITIONS: dict[ModelLifecycleState, frozenset[ModelLifecycleState]] = {
    ModelLifecycleState.DISCOVERED: frozenset({ModelLifecycleState.ELIGIBLE, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.ELIGIBLE: frozenset({ModelLifecycleState.EVALUATED, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.EVALUATED: frozenset({ModelLifecycleState.CANDIDATE, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.CANDIDATE: frozenset({ModelLifecycleState.QUALIFIED, ModelLifecycleState.DEPRECATED, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.QUALIFIED: frozenset({ModelLifecycleState.ACTIVE, ModelLifecycleState.DEPRECATED, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.ACTIVE: frozenset({ModelLifecycleState.DEPRECATED, ModelLifecycleState.QUALIFIED}),
    ModelLifecycleState.DEPRECATED: frozenset({ModelLifecycleState.ARCHIVED, ModelLifecycleState.QUALIFIED}),
    ModelLifecycleState.ARCHIVED: frozenset(),
}


@dataclass(frozen=True)
class ModelLifecycleRecord(CanonicalRecord):
    model_id: str
    from_state: ModelLifecycleState | None
    to_state: ModelLifecycleState
    actor_role: AuthorityRole
    reason: str
    evidence_pointer: EvidencePointer | None = None
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


class ModelLifecycleController:
    """Enforces reproducible evidence, license, provenance, leakage, and regression gates on model promotion."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        ledger: AppendOnlyEventLedger | None = None,
        max_invalid_output_rate: float = 0.25,
        min_heldout_accuracy: float = 0.0,
        require_heldout_score: bool = True,
    ) -> None:
        self.registry = registry
        self.ledger = ledger
        self.max_invalid_output_rate = require_finite_float(max_invalid_output_rate, "max_invalid_output_rate", min_value=0.0, max_value=1.0)
        self.min_heldout_accuracy = require_finite_float(min_heldout_accuracy, "min_heldout_accuracy", min_value=0.0, max_value=1.0)
        self.require_heldout_score = require_heldout_score
        self._states: dict[str, ModelLifecycleState] = {}
        self._history: list[ModelLifecycleRecord] = []
        self._active_by_slot: dict[str, str] = {}
        self._previous_active_by_slot: dict[str, list[str]] = {}

    def state_of(self, model_id: str) -> ModelLifecycleState:
        self.registry.get(model_id)
        return self._states.get(model_id, ModelLifecycleState.DISCOVERED)

    def history(self, model_id: str | None = None) -> list[ModelLifecycleRecord]:
        if model_id is None:
            return list(self._history)
        return [h for h in self._history if h.model_id == model_id]

    def active_model(self, slot: str) -> str | None:
        return self._active_by_slot.get(slot)

    def _record_transition(
        self,
        model_id: str,
        old_state: ModelLifecycleState | None,
        new_state: ModelLifecycleState,
        role: AuthorityRole,
        reason: str,
        evidence_pointer: EvidencePointer | None = None,
    ) -> ModelLifecycleRecord:
        rec = ModelLifecycleRecord(
            model_id=model_id,
            from_state=old_state,
            to_state=new_state,
            actor_role=role,
            reason=reason,
            evidence_pointer=evidence_pointer,
        )
        # Write ledger BEFORE mutating in-memory state so ledger failure leaves state consistent.
        if self.ledger is not None:
            self.ledger.append("AMF_LIFECYCLE_TRANSITION", rec.to_dict(), actor_role=role)
        self._states[model_id] = new_state
        self._history.append(rec)
        return rec

    def _verify_pointer_in_ledger(self, evidence_pointer: EvidencePointer | None, model_id: str) -> None:
        if evidence_pointer is None:
            raise ProvenanceError(f"Model {model_id!r} missing reproducible evidence_pointer")
        if self.ledger is not None:
            if evidence_pointer.ledger_seq is None or evidence_pointer.ledger_event_sha256 is None:
                raise ProvenanceError(f"Model {model_id!r} evidence_pointer missing ledger seq/event_sha256")
            ev = self.ledger.get_verified_event(evidence_pointer.ledger_seq, evidence_pointer.ledger_event_sha256)
            if ev is None:
                raise ProvenanceError(f"Model {model_id!r} evidence_pointer failed ledger chain verification")
            if ev.get("actor_role") not in (
                AuthorityRole.VERIFIER.value,
                AuthorityRole.PROMOTION_GATE.value,
                AuthorityRole.HOLDOUT_CUSTODIAN.value,
            ):
                raise ProvenanceError(f"Model {model_id!r} evidence_pointer references untrusted ledger actor")
            payload = ev.get("payload", {})
            if isinstance(payload, Mapping):
                bound = {payload.get("artifact_sha256"), payload.get("report_sha256"), payload.get("sha256")}
                if evidence_pointer.artifact_sha256 not in bound:
                    # Also allow direct lifecycle pointer references created by rollback/transition events.
                    nested = payload.get("evidence_pointer")
                    if not (isinstance(nested, Mapping) and nested.get("artifact_sha256") == evidence_pointer.artifact_sha256):
                        raise ProvenanceError(f"Model {model_id!r} evidence_pointer artifact_sha256 not bound in ledger event")

    def register_discovered(self, model_id: str, *, role: AuthorityRole = AuthorityRole.PROMOTION_GATE) -> ModelLifecycleRecord:
        assert_authority(role, (AuthorityRole.VERIFIER, AuthorityRole.PROMOTION_GATE), "register_discovered")
        self.registry.get(model_id)
        if model_id in self._states:
            raise LifecycleTransitionError(f"Model {model_id!r} already entered lifecycle ({self._states[model_id].value})")
        return self._record_transition(model_id, None, ModelLifecycleState.DISCOVERED, role, "registered_in_catalog")

    def transition(
        self,
        model_id: str,
        target: ModelLifecycleState,
        *,
        role: AuthorityRole,
        reason: str,
        benchmark_report: ModelBenchmarkReport | None = None,
        reference_report: ModelBenchmarkReport | None = None,
        evidence_pointer: EvidencePointer | None = None,
        benchmark_leakage_detected: bool = False,
        max_regression_drop: float = 0.05,
        slot: str | None = None,
        allow_fixture_promotion: bool = False,
    ) -> ModelLifecycleRecord:
        # Enforce authority on ALL lifecycle transitions (untrusted roles cannot promote OR sabotage via ARCHIVED).
        assert_authority(role, (AuthorityRole.VERIFIER, AuthorityRole.PROMOTION_GATE), f"model_transition:{target.value}")

        cur = self.state_of(model_id)
        if target not in _ALLOWED_TRANSITIONS[cur]:
            raise LifecycleTransitionError(f"Illegal lifecycle transition for {model_id!r}: {cur.value} -> {target.value}")

        card = self.registry.get(model_id)
        is_fixture = card.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED

        if target == ModelLifecycleState.ELIGIBLE:
            elig = self.registry.check_eligibility(model_id, raise_on_failure=True)
            if not elig.eligible:
                raise LicenseViolationError(f"Model {model_id!r} ineligible")

        if target == ModelLifecycleState.EVALUATED:
            if benchmark_report is None or benchmark_report.model_id != model_id:
                raise ProvenanceError(f"Transition to EVALUATED requires matching benchmark_report for {model_id!r}")

        if target == ModelLifecycleState.QUALIFIED:
            elig = self.registry.eligibility_report(model_id)
            if elig is None or not elig.eligible:
                raise LicenseViolationError(f"Model {model_id!r} lacks passing eligibility check")
            if elig.policy_hash != self.registry.license_policy.content_hash():
                raise LicenseViolationError(f"Model {model_id!r} eligibility report was checked against a stale/different policy")
            if card.weight_sha256 is None:
                raise ProvenanceError(f"Model {model_id!r} missing weight_sha256 provenance")
            if benchmark_leakage_detected:
                raise DataLeakageError(f"Model {model_id!r} blocked due to benchmark leakage")
            if benchmark_report is None or benchmark_report.model_id != model_id:
                raise ProvenanceError(f"Model {model_id!r} missing benchmark_report for qualification")
            if (is_fixture or benchmark_report.is_fixture_simulated) and not allow_fixture_promotion:
                raise ProvenanceError(
                    f"Model {model_id!r} is FIXTURE_SIMULATED; cannot qualify without explicit allow_fixture_promotion=True"
                )
            if benchmark_report.invalid_output_rate > self.max_invalid_output_rate:
                raise ModelRegressionError(
                    f"Model {model_id!r} invalid_output_rate {benchmark_report.invalid_output_rate} > {self.max_invalid_output_rate}"
                )
            if self.require_heldout_score and benchmark_report.heldout_accuracy is None:
                raise ModelRegressionError(f"Model {model_id!r} missing heldout_accuracy for qualification")
            if benchmark_report.heldout_accuracy is not None and benchmark_report.heldout_accuracy < self.min_heldout_accuracy:
                raise ModelRegressionError(
                    f"Model {model_id!r} heldout_accuracy {benchmark_report.heldout_accuracy} < {self.min_heldout_accuracy}"
                )
            if reference_report is not None:
                require_finite_float(max_regression_drop, "max_regression_drop", min_value=0.0, max_value=1.0)
                if reference_report.suite_sha256 != benchmark_report.suite_sha256:
                    raise ProvenanceError("reference_report and benchmark_report used different benchmark suites")
                drop = reference_report.overall_accuracy - benchmark_report.overall_accuracy
                if drop > max_regression_drop:
                    raise ModelRegressionError(
                        f"Model {model_id!r} regressed {drop:.4f} vs {reference_report.model_id} (max={max_regression_drop})"
                    )
            self._verify_pointer_in_ledger(evidence_pointer, model_id)

        if target == ModelLifecycleState.ACTIVE:
            elig_act = self.registry.eligibility_report(model_id)
            if elig_act is None or not elig_act.eligible or elig_act.policy_hash != self.registry.license_policy.content_hash():
                raise LicenseViolationError(f"Model {model_id!r} lacks current-policy eligibility check for activation")
            if is_fixture and not allow_fixture_promotion:
                raise ProvenanceError(
                    f"Model {model_id!r} is FIXTURE_SIMULATED; cannot activate without explicit allow_fixture_promotion=True"
                )
            if benchmark_leakage_detected:
                raise DataLeakageError(f"Cannot activate {model_id!r}: benchmark leakage detected")
            self._verify_pointer_in_ledger(evidence_pointer, model_id)
            rec = self._record_transition(model_id, cur, target, role, reason, evidence_pointer=evidence_pointer)
            if slot is not None:
                prev_active = self._active_by_slot.get(slot)
                if prev_active is not None and prev_active != model_id:
                    self._previous_active_by_slot.setdefault(slot, []).append(prev_active)
                    self._record_transition(
                        prev_active,
                        self._states[prev_active],
                        ModelLifecycleState.DEPRECATED,
                        role,
                        f"superseded_by:{model_id}",
                        evidence_pointer=evidence_pointer,
                    )
                self._active_by_slot[slot] = model_id
            return rec

        return self._record_transition(model_id, cur, target, role, reason, evidence_pointer=evidence_pointer)

    def rollback_slot(
        self,
        slot: str,
        *,
        role: AuthorityRole,
        reason: str,
        evidence_pointer: EvidencePointer,
    ) -> str:
        """Roll back an active slot to its previously qualified model (never resurrects ARCHIVED)."""
        assert_authority(role, (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER), "model_rollback")
        self._verify_pointer_in_ledger(evidence_pointer, f"slot:{slot}")
        stack = self._previous_active_by_slot.get(slot, [])
        if not stack:
            raise LifecycleTransitionError(f"No previous active model to restore for slot {slot!r}")
        restore_id = stack[-1]
        restore_state = self._states[restore_id]
        if restore_state == ModelLifecycleState.ARCHIVED:
            raise LifecycleTransitionError(f"Cannot resurrect ARCHIVED model {restore_id!r} via rollback_slot")
        elig = self.registry.eligibility_report(restore_id)
        if elig is None or not elig.eligible or elig.policy_hash != self.registry.license_policy.content_hash():
            raise LicenseViolationError(f"Rollback target {restore_id!r} is no longer eligible under active policy")
        stack.pop()
        cur_active = self._active_by_slot.get(slot)
        if cur_active is not None and cur_active != restore_id:
            self._record_transition(
                cur_active,
                self._states[cur_active],
                ModelLifecycleState.DEPRECATED,
                role,
                f"rolled_back:{reason}",
                evidence_pointer=evidence_pointer,
            )
        if restore_state == ModelLifecycleState.DEPRECATED:
            self._record_transition(
                restore_id, restore_state, ModelLifecycleState.QUALIFIED, role, f"requalified_for_rollback:{reason}", evidence_pointer
            )
        self._record_transition(
            restore_id,
            self._states[restore_id],
            ModelLifecycleState.ACTIVE,
            role,
            f"restored_by_rollback:{reason}",
            evidence_pointer,
        )
        self._active_by_slot[slot] = restore_id
        return restore_id
