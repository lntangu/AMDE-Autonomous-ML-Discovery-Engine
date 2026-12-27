"""AMF Model Lifecycle Controller — strict DISCOVERED -> ... -> ARCHIVED FSM with promotion guards."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import TYPE_CHECKING, Any, Mapping, Sequence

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
    TamperDetectedError,
    assert_authority,
    require_finite_float,
    require_non_empty_str,
    sha256_canonical,
    utc_now_iso,
)
from .benchmark import ModelBenchmarkReport
from .registry import ModelRegistry

if TYPE_CHECKING:
    from ..evidence import AppendOnlyEventLedger
    from ..ledger_wal import WalEventLedger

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
        ledger: AppendOnlyEventLedger | WalEventLedger | None = None,
        max_invalid_output_rate: float = 0.25,
        min_heldout_accuracy: float = 0.0,
        require_heldout_score: bool = True,
        controller_id: str = "default",
        auto_reload: bool = True,
    ) -> None:
        self.registry = registry
        self.ledger = ledger
        self.max_invalid_output_rate = require_finite_float(max_invalid_output_rate, "max_invalid_output_rate", min_value=0.0, max_value=1.0)
        self.min_heldout_accuracy = require_finite_float(min_heldout_accuracy, "min_heldout_accuracy", min_value=0.0, max_value=1.0)
        self.require_heldout_score = require_heldout_score
        self.controller_id = require_non_empty_str(controller_id, "controller_id", max_len=128)
        self.auto_reload = bool(auto_reload)
        self._states: dict[str, ModelLifecycleState] = {}
        self._history: list[ModelLifecycleRecord] = []
        self._active_by_slot: dict[str, str] = {}
        self._previous_active_by_slot: dict[str, list[str]] = {}
        if self.ledger is not None and self.auto_reload:
            self.reload_from_ledger()

    def state_of(self, model_id: str) -> ModelLifecycleState:
        self.registry.get(model_id)
        return self._states.get(model_id, ModelLifecycleState.DISCOVERED)

    def history(self, model_id: str | None = None) -> list[ModelLifecycleRecord]:
        if model_id is None:
            return list(self._history)
        return [h for h in self._history if h.model_id == model_id]

    def active_model(self, slot: str) -> str | None:
        return self._active_by_slot.get(slot)

    def _append_to_ledger(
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

    @staticmethod
    def _record_from_dict(raw: Mapping[str, Any], *, fallback_ts: str | None = None) -> ModelLifecycleRecord:
        model_id = require_non_empty_str(raw.get("model_id"), "model_id")
        raw_from = raw.get("from_state")
        from_state = None if raw_from is None else ModelLifecycleState(raw_from)
        to_state = ModelLifecycleState(raw["to_state"])
        actor_role = AuthorityRole(raw["actor_role"])
        reason = str(raw["reason"])
        ep_raw = raw.get("evidence_pointer")
        ep_obj = None if ep_raw is None else EvidencePointer(**ep_raw)
        recorded_at = str(raw.get("recorded_at") or fallback_ts or utc_now_iso())
        sv = str(raw.get("schema_version") or SCHEMA_VERSION)
        return ModelLifecycleRecord(
            model_id=model_id,
            from_state=from_state,
            to_state=to_state,
            actor_role=actor_role,
            reason=reason,
            evidence_pointer=ep_obj,
            recorded_at=recorded_at,
            schema_version=sv,
        )

    def reload_from_ledger(self) -> int:
        """Verify ledger chain and reconstruct lifecycle states, history, and slots."""
        if self.ledger is None:
            return 0
        if hasattr(self.ledger, "verify_chain"):
            try:
                params = inspect.signature(self.ledger.verify_chain).parameters
                if "require_anchor" in params:
                    has_anc = bool(
                        hasattr(self.ledger, "anchor_path")
                        and (self.ledger.anchor_path.exists() or self.ledger.anchor_path.is_symlink())
                    )
                    self.ledger.verify_chain(require_anchor=has_anc)
                else:
                    self.ledger.verify_chain()
            except (TypeError, ValueError):
                self.ledger.verify_chain()

        if hasattr(self.ledger, "iter_events"):
            events = self.ledger.iter_events(event_type="AMF_LIFECYCLE_TRANSITION")
        elif hasattr(self.ledger, "read_all"):
            events = [e for e in self.ledger.read_all() if e.get("event_type") == "AMF_LIFECYCLE_TRANSITION"]
        else:
            raise ProvenanceError("Attached ledger does not support iter_events() or read_all()")

        states: dict[str, ModelLifecycleState] = {}
        history: list[ModelLifecycleRecord] = []
        active_by_slot: dict[str, str] = {}
        previous_active_by_slot: dict[str, list[str]] = {}
        replayed = 0

        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            ev_role = str(ev.get("actor_role") or "")
            if ev_role not in (AuthorityRole.VERIFIER.value, AuthorityRole.PROMOTION_GATE.value):
                raise TamperDetectedError(f"Untrusted actor_role={ev_role!r} in AMF_LIFECYCLE_TRANSITION event")
            payload = ev.get("payload")
            if not isinstance(payload, Mapping):
                raise TamperDetectedError("Invalid AMF_LIFECYCLE_TRANSITION payload in ledger")
            ev_cid = payload.get("controller_id")
            if ev_cid is None:
                if self.controller_id != "default":
                    continue
            elif ev_cid != self.controller_id:
                continue

            fallback_ts = str(ev.get("ts") or utc_now_iso())
            raw_atomic = payload.get("atomic_transitions")
            if raw_atomic is not None:
                if not isinstance(raw_atomic, Sequence) or isinstance(raw_atomic, (str, bytes)) or not raw_atomic:
                    raise TamperDetectedError("Invalid atomic_transitions in AMF_LIFECYCLE_TRANSITION payload")
                step_records = [self._record_from_dict(r, fallback_ts=fallback_ts) for r in raw_atomic]
            else:
                step_records = [self._record_from_dict(payload, fallback_ts=fallback_ts)]

            activated_mids: set[str] = set()
            for rec in step_records:
                if rec.actor_role.value != ev_role:
                    raise TamperDetectedError(
                        f"Forged payload actor_role={rec.actor_role.value!r} != event actor_role={ev_role!r}"
                    )
                if rec.from_state is None:
                    if rec.to_state != ModelLifecycleState.DISCOVERED:
                        raise LifecycleTransitionError(
                            f"Illegal initial ledger transition for {rec.model_id!r}: None -> {rec.to_state.value}"
                        )
                else:
                    expected_cur = states.get(rec.model_id, ModelLifecycleState.DISCOVERED)
                    if rec.from_state != expected_cur:
                        raise LifecycleTransitionError(
                            f"Ledger lifecycle discontinuity for {rec.model_id!r}: from_state={rec.from_state.value} != current={expected_cur.value}"
                        )
                    if rec.to_state not in _ALLOWED_TRANSITIONS[rec.from_state]:
                        raise LifecycleTransitionError(
                            f"Illegal ledger transition for {rec.model_id!r}: {rec.from_state.value} -> {rec.to_state.value}"
                        )
                states[rec.model_id] = rec.to_state
                history.append(rec)
                if rec.to_state == ModelLifecycleState.ACTIVE:
                    activated_mids.add(rec.model_id)
                if rec.to_state in (
                    ModelLifecycleState.DEPRECATED,
                    ModelLifecycleState.ARCHIVED,
                    ModelLifecycleState.QUALIFIED,
                ):
                    for s_key in [k for k, v in active_by_slot.items() if v == rec.model_id]:
                        del active_by_slot[s_key]
                replayed += 1

            has_explicit_slot_ops = any(
                k in payload
                for k in ("slot_updates", "cleared_slots", "push_previous_active", "pop_previous_active_slot")
            )
            if has_explicit_slot_ops:
                for cs in payload.get("cleared_slots", ()):
                    active_by_slot.pop(str(cs), None)
                push_prev = payload.get("push_previous_active")
                if isinstance(push_prev, Mapping):
                    previous_active_by_slot.setdefault(str(push_prev["slot"]), []).append(str(push_prev["model_id"]))
                pop_slot = payload.get("pop_previous_active_slot")
                if isinstance(pop_slot, str) and pop_slot:
                    stack = previous_active_by_slot.get(pop_slot, [])
                    if stack:
                        stack.pop()
                slot_updates = payload.get("slot_updates")
                if isinstance(slot_updates, Mapping):
                    for s_key, s_mid in slot_updates.items():
                        smid_s = str(s_mid)
                        if smid_s not in activated_mids or states.get(smid_s) != ModelLifecycleState.ACTIVE:
                            raise TamperDetectedError(
                                f"Unbacked slot_updates entry {s_key!r} -> {smid_s!r} without ACTIVE transition"
                            )
                        active_by_slot[str(s_key)] = smid_s
            else:
                primary_rec = step_records[0]
                slot_val = payload.get("slot")
                rb_slot = payload.get("rollback_slot")
                if primary_rec.to_state == ModelLifecycleState.ACTIVE:
                    if isinstance(slot_val, str) and slot_val:
                        prev_active = active_by_slot.get(slot_val)
                        if prev_active is not None and prev_active != primary_rec.model_id:
                            previous_active_by_slot.setdefault(slot_val, []).append(prev_active)
                        active_by_slot[slot_val] = primary_rec.model_id
                    elif isinstance(rb_slot, str) and rb_slot:
                        stack = previous_active_by_slot.get(rb_slot, [])
                        if stack and stack[-1] == primary_rec.model_id:
                            stack.pop()
                        active_by_slot[rb_slot] = primary_rec.model_id

        self._states = states
        self._history = history
        self._active_by_slot = active_by_slot
        self._previous_active_by_slot = previous_active_by_slot
        return replayed

    def _commit_atomic_transitions(
        self,
        records: Sequence[ModelLifecycleRecord],
        *,
        primary_record: ModelLifecycleRecord,
        role: AuthorityRole,
        slot: str | None = None,
        rollback_slot: str | None = None,
        slot_updates: Mapping[str, str] | None = None,
        cleared_slots: Sequence[str] = (),
        push_previous_active: tuple[str, str] | None = None,
        pop_previous_active_slot: str | None = None,
    ) -> ModelLifecycleRecord:
        if not records:
            raise ValueError("records must be non-empty")

        # Write ONE single atomic ledger event BEFORE mutating any in-memory state.
        if self.ledger is not None:
            payload = primary_record.to_dict()
            payload["controller_id"] = self.controller_id
            if len(records) > 1:
                payload["atomic_transitions"] = [r.to_dict() for r in records]
            if slot is not None:
                payload["slot"] = slot
            if rollback_slot is not None:
                payload["rollback_slot"] = rollback_slot
            if slot_updates:
                payload["slot_updates"] = {str(k): str(v) for k, v in slot_updates.items()}
            if cleared_slots:
                payload["cleared_slots"] = [str(s) for s in cleared_slots]
            if push_previous_active is not None:
                payload["push_previous_active"] = {
                    "slot": push_previous_active[0],
                    "model_id": push_previous_active[1],
                }
            if pop_previous_active_slot is not None:
                payload["pop_previous_active_slot"] = pop_previous_active_slot

            transition_idx = len(self._history)
            ev_digest = sha256_canonical(
                {
                    "controller_id": self.controller_id,
                    "idx": transition_idx,
                    "records": [
                        {
                            "model_id": r.model_id,
                            "from_state": r.from_state.value if r.from_state is not None else None,
                            "to_state": r.to_state.value,
                            "actor_role": r.actor_role.value,
                            "reason": r.reason,
                        }
                        for r in records
                    ],
                    "slot": slot,
                    "rollback_slot": rollback_slot,
                    "slot_updates": dict(slot_updates or {}),
                    "cleared_slots": list(cleared_slots),
                }
            )[:16]
            event_id = f"amf_lc:{self.controller_id[:20]}:{transition_idx}:{ev_digest}"
            self._append_to_ledger("AMF_LIFECYCLE_TRANSITION", payload, actor_role=role, event_id=event_id)

        for rec in records:
            self._states[rec.model_id] = rec.to_state
            self._history.append(rec)
            if rec.to_state in (
                ModelLifecycleState.DEPRECATED,
                ModelLifecycleState.ARCHIVED,
                ModelLifecycleState.QUALIFIED,
            ):
                for s_key in [k for k, v in self._active_by_slot.items() if v == rec.model_id]:
                    del self._active_by_slot[s_key]
        for cs in cleared_slots:
            self._active_by_slot.pop(cs, None)
        if push_previous_active is not None:
            self._previous_active_by_slot.setdefault(push_previous_active[0], []).append(push_previous_active[1])
        if pop_previous_active_slot is not None:
            stack = self._previous_active_by_slot.get(pop_previous_active_slot, [])
            if stack:
                stack.pop()
        if slot_updates:
            for s_key, s_mid in slot_updates.items():
                self._active_by_slot[s_key] = s_mid
        return primary_record

    def _record_transition(
        self,
        model_id: str,
        old_state: ModelLifecycleState | None,
        new_state: ModelLifecycleState,
        role: AuthorityRole,
        reason: str,
        evidence_pointer: EvidencePointer | None = None,
        *,
        slot: str | None = None,
        rollback_slot: str | None = None,
    ) -> ModelLifecycleRecord:
        rec = ModelLifecycleRecord(
            model_id=model_id,
            from_state=old_state,
            to_state=new_state,
            actor_role=role,
            reason=reason,
            evidence_pointer=evidence_pointer,
        )
        cleared: list[str] = []
        if new_state in (
            ModelLifecycleState.DEPRECATED,
            ModelLifecycleState.ARCHIVED,
            ModelLifecycleState.QUALIFIED,
        ):
            cleared = [s_key for s_key, active_mid in self._active_by_slot.items() if active_mid == model_id]
        return self._commit_atomic_transitions(
            (rec,),
            primary_record=rec,
            role=role,
            slot=slot,
            rollback_slot=rollback_slot,
            cleared_slots=cleared,
        )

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
                ev_mid = payload.get("model_id")
                if ev_mid is not None and str(ev_mid) != model_id:
                    raise ProvenanceError(f"Model {model_id!r} evidence_pointer bound to different model_id {ev_mid!r}")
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
                if reference_report.is_fixture_simulated and not allow_fixture_promotion:
                    raise ProvenanceError("reference_report is FIXTURE_SIMULATED; cannot use for non-fixture qualification")
                if reference_report.suite_sha256 != benchmark_report.suite_sha256:
                    raise ProvenanceError("reference_report and benchmark_report used different benchmark suites")
                drop = reference_report.overall_accuracy - benchmark_report.overall_accuracy
                if drop > max_regression_drop:
                    raise ModelRegressionError(
                        f"Model {model_id!r} regressed {drop:.4f} vs {reference_report.model_id} (max={max_regression_drop})"
                    )
                if reference_report.heldout_accuracy is not None and benchmark_report.heldout_accuracy is not None:
                    ho_drop = reference_report.heldout_accuracy - benchmark_report.heldout_accuracy
                    if ho_drop > max_regression_drop:
                        raise ModelRegressionError(
                            f"Model {model_id!r} heldout_accuracy regressed {ho_drop:.4f} vs {reference_report.model_id} (max={max_regression_drop})"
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
            rec_primary = ModelLifecycleRecord(
                model_id=model_id,
                from_state=cur,
                to_state=target,
                actor_role=role,
                reason=reason,
                evidence_pointer=evidence_pointer,
            )
            records: list[ModelLifecycleRecord] = []
            slot_updates: dict[str, str] = {}
            cleared_slots: list[str] = []
            push_prev: tuple[str, str] | None = None
            if slot is not None:
                prev_active = self._active_by_slot.get(slot)
                if (
                    prev_active is not None
                    and prev_active != model_id
                    and self._states.get(prev_active) == ModelLifecycleState.ACTIVE
                ):
                    records.append(
                        ModelLifecycleRecord(
                            model_id=prev_active,
                            from_state=ModelLifecycleState.ACTIVE,
                            to_state=ModelLifecycleState.DEPRECATED,
                            actor_role=role,
                            reason=f"superseded_by:{model_id}",
                            evidence_pointer=evidence_pointer,
                        )
                    )
                    cleared_slots = [
                        s_key
                        for s_key, active_mid in self._active_by_slot.items()
                        if active_mid == prev_active and s_key != slot
                    ]
                    push_prev = (slot, prev_active)
                slot_updates[slot] = model_id
            records.append(rec_primary)
            return self._commit_atomic_transitions(
                records,
                primary_record=rec_primary,
                role=role,
                slot=slot,
                slot_updates=slot_updates,
                cleared_slots=cleared_slots,
                push_previous_active=push_prev,
            )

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
        stack = self._previous_active_by_slot.get(slot, [])
        if not stack:
            raise LifecycleTransitionError(f"No previous active model to restore for slot {slot!r}")
        restore_id = stack[-1]
        self._verify_pointer_in_ledger(evidence_pointer, restore_id)
        restore_state = self._states[restore_id]
        if restore_state == ModelLifecycleState.ARCHIVED:
            raise LifecycleTransitionError(f"Cannot resurrect ARCHIVED model {restore_id!r} via rollback_slot")
        elig = self.registry.eligibility_report(restore_id)
        if elig is None or not elig.eligible or elig.policy_hash != self.registry.license_policy.content_hash():
            raise LicenseViolationError(f"Rollback target {restore_id!r} is no longer eligible under active policy")

        records: list[ModelLifecycleRecord] = []
        cleared_slots: list[str] = []
        cur_active = self._active_by_slot.get(slot)
        if (
            cur_active is not None
            and cur_active != restore_id
            and self._states.get(cur_active) == ModelLifecycleState.ACTIVE
        ):
            records.append(
                ModelLifecycleRecord(
                    model_id=cur_active,
                    from_state=ModelLifecycleState.ACTIVE,
                    to_state=ModelLifecycleState.DEPRECATED,
                    actor_role=role,
                    reason=f"rolled_back:{reason}",
                    evidence_pointer=evidence_pointer,
                )
            )
            cleared_slots = [
                s_key
                for s_key, active_mid in self._active_by_slot.items()
                if active_mid == cur_active and s_key != slot
            ]

        next_restore_state = restore_state
        if restore_state == ModelLifecycleState.DEPRECATED:
            records.append(
                ModelLifecycleRecord(
                    model_id=restore_id,
                    from_state=restore_state,
                    to_state=ModelLifecycleState.QUALIFIED,
                    actor_role=role,
                    reason=f"requalified_for_rollback:{reason}",
                    evidence_pointer=evidence_pointer,
                )
            )
            next_restore_state = ModelLifecycleState.QUALIFIED
        if ModelLifecycleState.ACTIVE not in _ALLOWED_TRANSITIONS[next_restore_state]:
            raise LifecycleTransitionError(
                f"Illegal rollback transition for {restore_id!r}: {next_restore_state.value} -> ACTIVE"
            )
        rec_activate = ModelLifecycleRecord(
            model_id=restore_id,
            from_state=next_restore_state,
            to_state=ModelLifecycleState.ACTIVE,
            actor_role=role,
            reason=f"restored_by_rollback:{reason}",
            evidence_pointer=evidence_pointer,
        )
        records.append(rec_activate)
        self._commit_atomic_transitions(
            records,
            primary_record=rec_activate,
            role=role,
            rollback_slot=slot,
            slot_updates={slot: restore_id},
            cleared_slots=cleared_slots,
            pop_previous_active_slot=slot,
        )
        return restore_id
