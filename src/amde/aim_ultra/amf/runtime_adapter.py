"""AMF Runtime Advisory Adapter — hard-bounded, read-only-authority model integration.

Security & authority invariants (Part IX §10 & Part X §11.4):
- Strictly advisory (`advisory_only=True`, `can_certify=False`, `can_promote=False`).
- Rejects verifier/promotion roles (`VERIFIER`, `PROMOTION_GATE`, `HOLDOUT_CUSTODIAN`).
- Binds immutable `model_id`, `artifact_ref`, `weight_sha256`, `tokenizer_sha256`, and
  active `LicensePolicy` hash; verifies local artifact files on disk without symlinks.
- Enforces bounded prompt/output sizes, strict RFC 8259 JSON parsing rejecting
  `NaN`/`Infinity` and duplicate keys (`_strict_json_loads_no_dup_keys`), bounded
  caller wait via daemon `threading.Thread` + `queue.Queue` (note: Python threads
  cannot be forcibly preempted; caller wait is bounded and timeouts record
  `FailureCategory.TIMEOUT` + abstain safely), recursive stripping/blocking of embedded
  authority claims, and safe abstention.
- Every accepted proposal emits an immutable `verifier_handoff` record bound to the
  active model SHA-256 and optional `WalEventLedger` event pointer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ..contracts import (
    AuthorityRole,
    CanonicalRecord,
    ContractValidationError,
    LicenseViolationError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ProvenanceError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    sha256_text,
    strict_json_loads,
    utc_now_iso,
)
from ..failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from .benchmark import ModelOutput, ModelPredictorContract
from .ingestion import ModelArtifactInspectionReport, inspect_model_artifact_dir
from .lifecycle import ModelLifecycleController
from .registry import LicensePolicy, ModelCard, ModelRegistry, WeightAcquisitionRecord

_ALLOWED_ADAPTER_ROLES: frozenset[AuthorityRole] = frozenset(
    {
        AuthorityRole.LLM_ADAPTER,
        AuthorityRole.PROPOSER,
    }
)

_FORBIDDEN_AUTHORITY_KEYS: frozenset[str] = frozenset(
    {
        "can_certify",
        "can_promote",
        "certified",
        "promoted",
        "verifier_approved",
        "promotion_approved",
        "bypass_verifier",
        "override_gate",
        "trust_level",
        "actor_role",
        "authority_role",
    }
)


class _AdapterQueueTimeout(Exception):
    """Internal sentinel distinguishing queue timeout from predictor-raised TimeoutError."""


_FAILURE_SEQ_LOCK = threading.Lock()
_FAILURE_SEQ = 0


def _next_failure_nonce() -> str:
    global _FAILURE_SEQ
    with _FAILURE_SEQ_LOCK:
        _FAILURE_SEQ += 1
        seq = _FAILURE_SEQ
    return f"{time.time_ns()}:{seq}"


def _strict_json_loads_no_dup_keys(raw_text: str) -> Any:
    """Parse strict RFC 8259 JSON rejecting NaN/Infinity AND duplicate object keys."""
    def _reject_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ContractValidationError(f"Duplicate JSON object key rejected: {k!r}")
            obj[k] = v
        return obj

    def _reject_const(tok: str) -> Any:
        raise ContractValidationError(f"Non-standard JSON constant rejected: {tok!r}")

    # Run canonical strict_json_loads first, then enforce duplicate-key rejection.
    strict_json_loads(raw_text)
    return json.loads(raw_text, object_pairs_hook=_reject_dup_pairs, parse_constant=_reject_const)


def _strip_authority_claims(value: Any, *, path: str = "$") -> tuple[Any, list[str]]:
    """Recursively remove forbidden authority-claim keys from parsed model output."""
    blocked: list[str] = []
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            key_norm = key_str.strip().lower()
            child_path = f"{path}.{key_str}"
            if key_norm in _FORBIDDEN_AUTHORITY_KEYS:
                blocked.append(child_path)
                continue
            sub_val, sub_blocked = _strip_authority_claims(v, path=child_path)
            cleaned[key_str] = sub_val
            blocked.extend(sub_blocked)
        return cleaned, blocked
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for idx, item in enumerate(value):
            sub_val, sub_blocked = _strip_authority_claims(item, path=f"{path}[{idx}]")
            cleaned_list.append(sub_val)
            blocked.extend(sub_blocked)
        return cleaned_list, blocked
    return value, blocked


def _primary_digest(file_hashes: Mapping[str, str], preferred_relpath: str | None = None) -> tuple[str | None, str]:
    """Select an exact file SHA-256 when unambiguous, or canonical map digest when sharded."""
    if not file_hashes:
        return None, "missing"
    if preferred_relpath is not None:
        if preferred_relpath not in file_hashes:
            raise ProvenanceError(f"Requested artifact file {preferred_relpath!r} not present in inspected directory")
        return file_hashes[preferred_relpath], f"file:{preferred_relpath}"
    if len(file_hashes) == 1:
        rel, digest = next(iter(file_hashes.items()))
        return digest, f"file:{rel}"
    return sha256_canonical(dict(sorted(file_hashes.items()))), "canonical_map_sha256"


@dataclass(frozen=True)
class RegisteredCandidateResult(CanonicalRecord):
    """Result of registering an inspected real model artifact into `ModelRegistry`."""

    model_id: str
    card_sha256: str
    eligible: bool
    eligibility_reasons: tuple[str, ...]
    weight_digest_kind: str
    tokenizer_digest_kind: str
    inspection_report: ModelArtifactInspectionReport
    acquisition_record: WeightAcquisitionRecord | None = None
    schema_version: str = SCHEMA_VERSION


def register_inspected_candidate(
    artifact_dir: str | Path,
    registry: ModelRegistry,
    *,
    model_id: str,
    family: str,
    version: str,
    source_provider: str = "local_verified_export",
    primary_weight_relpath: str | None = None,
    primary_tokenizer_relpath: str | None = None,
    permitted_usage: Sequence[str] = ("research", "evaluation", "advisory"),
    supported_hardware: Sequence[str] = ("cpu",),
    supported_runtimes: Sequence[str] = ("safetensors",),
    quantization_format: str = "unknown",
    parameter_count: int | None = None,
    context_length: int | None = None,
    estimated_ram_mib: float | None = None,
    license_policy: LicensePolicy | None = None,
    authorize_acquisition: bool = False,
) -> RegisteredCandidateResult:
    """Inspect a real exported model directory and register metadata + eligibility in `ModelRegistry`.

    Refuses symlinks, incomplete checkpoints, non-permissive SPDX licenses, and missing hashes.
    Never downloads weights and never executes pickle deserialization.
    """
    report = inspect_model_artifact_dir(
        artifact_dir,
        allowed_licenses=frozenset(
            lic.strip().lower() for lic in (license_policy or registry.license_policy).allowed_licenses
        ),
    )
    if not report.checkpoint_complete:
        raise ProvenanceError(
            f"Artifact {artifact_dir!r} refused for AMF registration (incomplete checkpoint, "
            f"missing={list(report.missing_requirements)})"
        )
    if not report.license_permissive:
        raise LicenseViolationError(f"Artifact {artifact_dir!r} license rejected: {report.license_id}")
    if report.provenance_kind != "REAL_OPEN_WEIGHT":
        raise ProvenanceError(
            f"Artifact {artifact_dir!r} refused for AMF registration (provenance={report.provenance_kind}, "
            f"missing={list(report.missing_requirements)})"
        )

    weight_sha, weight_kind = _primary_digest(report.weight_files_sha256, primary_weight_relpath)
    tok_sha, tok_kind = _primary_digest(report.tokenizer_files_sha256, primary_tokenizer_relpath)
    if weight_sha is None:
        raise ProvenanceError(f"Artifact {artifact_dir!r} missing weight SHA-256 digest")

    card = ModelCard(
        model_id=model_id,
        family=family,
        architecture=report.architecture or "unknown",
        version=version,
        source_provider=source_provider,
        artifact_ref=str(Path(report.artifact_dir).resolve()),
        license_id=report.license_id,
        permitted_usage=tuple(permitted_usage),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
        weight_sha256=weight_sha,
        tokenizer_sha256=tok_sha,
        parameter_count=parameter_count,
        context_length=context_length,
        capabilities=("advisory_proposal",),
        supported_hardware=tuple(supported_hardware),
        supported_runtimes=tuple(supported_runtimes),
        quantization_format=quantization_format,
        training_lineage={
            "base_model_id": report.base_model_id,
            "pinned_revision": report.pinned_revision,
            "weight_files_sha256": dict(report.weight_files_sha256),
            "tokenizer_files_sha256": dict(report.tokenizer_files_sha256),
            "weight_digest_kind": weight_kind,
            "tokenizer_digest_kind": tok_kind,
            "ready_for_qual001_local": report.ready_for_qual001_local,
            "missing_requirements": list(report.missing_requirements),
        },
        estimated_ram_mib=estimated_ram_mib,
        estimated_cost_per_1k_tokens_usd=0.0,
    )
    card_sha = registry.discover(card)
    elig = registry.check_eligibility(model_id, policy=license_policy, raise_on_failure=False)
    acq: WeightAcquisitionRecord | None = None
    if authorize_acquisition and elig.eligible:
        if license_policy is not None and license_policy.content_hash() != registry.license_policy.content_hash():
            raise LicenseViolationError(
                "authorize_acquisition=True requires license_policy matching registry.license_policy "
                "so cached eligibility matches acquisition enforcement"
            )
        local_weight_path: str | None = None
        if weight_kind.startswith("file:"):
            local_weight_path = str(Path(report.artifact_dir) / weight_kind[5:])
        acq = registry.record_weight_acquisition(
            model_id,
            authorized=True,
            local_path=local_weight_path,
            verified_weight_sha256=weight_sha,
            mode="local_verified",
            reason="Verified local artifact directory SHA-256 via inspect_model_artifact_dir",
        )
    return RegisteredCandidateResult(
        model_id=model_id,
        card_sha256=card_sha,
        eligible=elig.eligible,
        eligibility_reasons=elig.reasons,
        weight_digest_kind=weight_kind,
        tokenizer_digest_kind=tok_kind,
        inspection_report=report,
        acquisition_record=acq,
    )


@dataclass(frozen=True)
class AdvisoryModelBinding(CanonicalRecord):
    """Immutable provenance binding for the model backing an `AdvisoryModelAdapter`."""

    model_id: str
    artifact_ref: str
    weight_sha256: str
    tokenizer_sha256: str | None
    license_id: str
    provenance_kind: ModelProvenanceKind
    policy_hash: str
    slot: str | None = None
    lifecycle_state: ModelLifecycleState = ModelLifecycleState.QUALIFIED
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", max_len=128)
        require_non_empty_str(self.artifact_ref, "artifact_ref", max_len=512)
        require_sha256(self.weight_sha256, "weight_sha256")
        if self.tokenizer_sha256 is not None:
            require_sha256(self.tokenizer_sha256, "tokenizer_sha256")
        require_non_empty_str(self.license_id, "license_id", max_len=128)
        require_sha256(self.policy_hash, "policy_hash")


@dataclass(frozen=True)
class AdvisoryInvocationResult(CanonicalRecord):
    """Immutable outcome of a single advisory model invocation."""

    status: str  # ACCEPTED_ADVISORY | ABSTAINED | TIMEOUT | FAILED | REJECTED_SECURITY
    advisory_only: bool
    can_certify: bool
    can_promote: bool
    abstained: bool
    authority_claims_blocked: tuple[str, ...]
    raw_output_sha256: str | None
    prompt_sha256: str
    parsed_payload: dict[str, Any] | None
    reason: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    model_id: str
    weight_sha256: str
    verifier_handoff: dict[str, Any] | None
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


class AdvisoryModelAdapter:
    """Strictly advisory-only runtime wrapper enforcing provenance, schema, bounds, and handoff."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        lifecycle: ModelLifecycleController,
        binding: AdvisoryModelBinding,
        predictor: ModelPredictorContract,
        role: AuthorityRole = AuthorityRole.LLM_ADAPTER,
        failure_atlas: FailureAtlas | None = None,
        max_prompt_chars: int = 32_768,
        max_output_chars: int = 32_768,
        timeout_s: float = 30.0,
        verify_artifact_dir: bool = True,
    ) -> None:
        if role not in _ALLOWED_ADAPTER_ROLES:
            raise ContractValidationError(
                f"AdvisoryModelAdapter forbids authority role {role!r}; allowed={sorted(r.value for r in _ALLOWED_ADAPTER_ROLES)}"
            )
        self.registry = registry
        self.lifecycle = lifecycle
        self.binding = binding
        self.predictor = predictor
        self.role = role
        self.failure_atlas = failure_atlas
        self.max_prompt_chars = require_int_not_bool(max_prompt_chars, "max_prompt_chars", min_value=1, max_value=1_048_576)
        self.max_output_chars = require_int_not_bool(max_output_chars, "max_output_chars", min_value=1, max_value=1_048_576)
        self.timeout_s = require_finite_float(timeout_s, "timeout_s", min_value=0.001, max_value=3600.0)
        self.verify_artifact_dir = bool(verify_artifact_dir)
        self._verify_binding(binding)

    def _verify_binding(self, binding: AdvisoryModelBinding, *, check_disk: bool = True) -> None:
        card = self.registry.get(binding.model_id)
        if card.artifact_ref != binding.artifact_ref:
            raise TamperDetectedError(
                f"Binding artifact_ref mismatch for {binding.model_id!r}: {binding.artifact_ref!r} != {card.artifact_ref!r}"
            )
        if card.weight_sha256 != binding.weight_sha256:
            raise TamperDetectedError(f"Binding weight_sha256 mismatch for {binding.model_id!r}")
        if card.tokenizer_sha256 != binding.tokenizer_sha256:
            raise TamperDetectedError(f"Binding tokenizer_sha256 mismatch for {binding.model_id!r}")
        if card.provenance_kind != binding.provenance_kind:
            raise ProvenanceError(
                f"Binding provenance_kind mismatch for {binding.model_id!r}: "
                f"{binding.provenance_kind.value} != {card.provenance_kind.value}"
            )
        if card.license_id.strip().lower() != binding.license_id.strip().lower():
            raise LicenseViolationError(
                f"Binding license_id mismatch for {binding.model_id!r}: {binding.license_id!r} != {card.license_id!r}"
            )
        elig = self.registry.eligibility_report(binding.model_id)
        active_pol_hash = self.registry.license_policy.content_hash()
        if elig is None or not elig.eligible or elig.policy_hash != active_pol_hash or binding.policy_hash != active_pol_hash:
            raise LicenseViolationError(
                f"Model {binding.model_id!r} lacks eligible status under active LicensePolicy ({active_pol_hash[:12]})"
            )
        if binding.lifecycle_state not in (ModelLifecycleState.QUALIFIED, ModelLifecycleState.ACTIVE):
            raise ProvenanceError(
                f"Binding lifecycle_state must be QUALIFIED or ACTIVE for {binding.model_id!r} (got {binding.lifecycle_state.value})"
            )
        cur_state = self.lifecycle.state_of(binding.model_id)
        if cur_state not in (ModelLifecycleState.QUALIFIED, ModelLifecycleState.ACTIVE):
            raise ProvenanceError(
                f"Model {binding.model_id!r} must be QUALIFIED or ACTIVE to serve advisory proposals (got {cur_state.value})"
            )
        if binding.slot is not None and self.lifecycle.active_model(binding.slot) != binding.model_id:
            raise ProvenanceError(
                f"Model {binding.model_id!r} is not currently active in slot {binding.slot!r}"
            )
        if self.verify_artifact_dir:
            art_path = Path(binding.artifact_ref)
            if art_path.is_symlink() or not art_path.is_dir():
                raise TamperDetectedError(
                    f"Bound artifact directory missing, symlink, or non-directory: {art_path}"
                )
            if check_disk:
                report = inspect_model_artifact_dir(
                    art_path,
                    allowed_licenses=frozenset(lic.strip().lower() for lic in self.registry.license_policy.allowed_licenses),
                )
                all_weight_digests = set(report.weight_files_sha256.values())
                canon_map_digest = (
                    sha256_canonical(dict(sorted(report.weight_files_sha256.items())))
                    if report.weight_files_sha256
                    else None
                )
                if binding.weight_sha256 not in all_weight_digests and binding.weight_sha256 != canon_map_digest:
                    raise TamperDetectedError(
                        f"On-disk weights at {art_path} do not match bound weight_sha256 for {binding.model_id!r}"
                    )
                if binding.tokenizer_sha256 is not None:
                    all_tok_digests = set(report.tokenizer_files_sha256.values())
                    canon_tok_digest = (
                        sha256_canonical(dict(sorted(report.tokenizer_files_sha256.items())))
                        if report.tokenizer_files_sha256
                        else None
                    )
                    if binding.tokenizer_sha256 not in all_tok_digests and binding.tokenizer_sha256 != canon_tok_digest:
                        raise TamperDetectedError(
                            f"On-disk tokenizer at {art_path} does not match bound tokenizer_sha256 for {binding.model_id!r}"
                        )

    @classmethod
    def from_active_slot(
        cls,
        *,
        slot: str,
        registry: ModelRegistry,
        lifecycle: ModelLifecycleController,
        predictor_factory: Callable[[ModelCard], ModelPredictorContract],
        role: AuthorityRole = AuthorityRole.LLM_ADAPTER,
        failure_atlas: FailureAtlas | None = None,
        max_prompt_chars: int = 32_768,
        max_output_chars: int = 32_768,
        timeout_s: float = 30.0,
        verify_artifact_dir: bool = True,
    ) -> AdvisoryModelAdapter:
        """Bind an adapter strictly to the model currently ACTIVE in `slot`."""
        require_non_empty_str(slot, "slot", max_len=128)
        mid = lifecycle.active_model(slot)
        if mid is None:
            raise ProvenanceError(f"No ACTIVE model registered in slot {slot!r}")
        card = registry.get(mid)
        if card.weight_sha256 is None:
            raise ProvenanceError(f"Active model {mid!r} lacks weight_sha256")
        binding = AdvisoryModelBinding(
            model_id=card.model_id,
            artifact_ref=card.artifact_ref,
            weight_sha256=card.weight_sha256,
            tokenizer_sha256=card.tokenizer_sha256,
            license_id=card.license_id,
            provenance_kind=card.provenance_kind,
            policy_hash=registry.license_policy.content_hash(),
            slot=slot,
            lifecycle_state=lifecycle.state_of(mid),
        )
        return cls(
            registry=registry,
            lifecycle=lifecycle,
            binding=binding,
            predictor=predictor_factory(card),
            role=role,
            failure_atlas=failure_atlas,
            max_prompt_chars=max_prompt_chars,
            max_output_chars=max_output_chars,
            timeout_s=timeout_s,
            verify_artifact_dir=verify_artifact_dir,
        )

    def _record_failure(
        self,
        category: FailureCategory,
        error_type: str,
        summary: str,
        metadata: Mapping[str, Any],
    ) -> None:
        if self.failure_atlas is None:
            return
        nonce = _next_failure_nonce()
        fid = (
            f"amf_adv_{sha256_canonical({'m': self.binding.model_id, 'r': self.role.value, 'c': category.value, 's': summary, 'meta': dict(metadata), 'n': nonce})[:20]}"
        )
        self.failure_atlas.record(
            FailureRecord(
                failure_id=fid,
                category=category,
                component="amf.runtime_adapter",
                error_type=error_type,
                summary=summary[:1024],
                metadata=dict(metadata),
            ),
            actor_role=self.role,
        )

    def _emit_ledger(self, event_type: str, payload: Mapping[str, Any], *, event_id: str) -> dict[str, Any] | None:
        ledger = self.lifecycle.ledger
        if ledger is None:
            return None
        return ledger.append(event_type, dict(payload), actor_role=self.role, event_id=event_id)

    def _run_predictor_bounded(self, prompt: str) -> ModelOutput:
        """Run predictor in a daemon thread so a hung call never blocks interpreter shutdown."""
        result_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

        def _invoke() -> None:
            try:
                if hasattr(self.predictor, "predict"):
                    res = self.predictor.predict(prompt)
                else:
                    from .benchmark import BenchmarkTask
                    res = self.predictor(
                        BenchmarkTask(
                            task_id="advisory_prompt",
                            category="advisory_text",
                            prompt=prompt,
                            expected_answer="",
                        )
                    )
                result_q.put((True, res))
            except Exception as exc:  # pragma: no cover - surfaced to caller queue
                result_q.put((False, exc))

        worker = threading.Thread(target=_invoke, name="amf-advisory-predict", daemon=True)
        worker.start()
        try:
            ok, payload = result_q.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            raise _AdapterQueueTimeout(f"predictor_timeout_after_{self.timeout_s:.3f}s") from exc
        if not ok:
            raise payload
        if not isinstance(payload, ModelOutput):
            raise ContractValidationError(f"Predictor returned {type(payload).__name__}, expected ModelOutput")
        return payload

    def _abstain_result(
        self,
        *,
        status: str,
        reason: str,
        prompt_sha256: str,
        latency_ms: float,
        raw_output_sha256: str | None = None,
        authority_claims_blocked: Sequence[str] = (),
        tokens_in: int = 0,
        tokens_out: int = 0,
        failure_category: FailureCategory | None = None,
        error_type: str = "AdvisoryAbstention",
    ) -> AdvisoryInvocationResult:
        if failure_category is not None:
            self._record_failure(
                failure_category,
                error_type,
                reason,
                {
                    "model_id": self.binding.model_id,
                    "weight_sha256": self.binding.weight_sha256,
                    "prompt_sha256": prompt_sha256,
                    "blocked_claims": list(authority_claims_blocked),
                },
            )
        return AdvisoryInvocationResult(
            status=status,
            advisory_only=True,
            can_certify=False,
            can_promote=False,
            abstained=True,
            authority_claims_blocked=tuple(authority_claims_blocked),
            raw_output_sha256=raw_output_sha256,
            prompt_sha256=prompt_sha256,
            parsed_payload=None,
            reason=reason,
            latency_ms=round(latency_ms, 3),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model_id=self.binding.model_id,
            weight_sha256=self.binding.weight_sha256,
            verifier_handoff=None,
        )

    def propose(
        self,
        prompt: str,
        *,
        required_keys: Sequence[str] = (),
        validator: Callable[[Mapping[str, Any]], None] | None = None,
        reject_on_authority_claim: bool = False,
    ) -> AdvisoryInvocationResult:
        """Invoke the bound model and return a validated, strictly advisory proposal or abstain."""
        if not isinstance(prompt, str):
            raise ContractValidationError("prompt must be a string")
        # Re-verify active policy, provenance, lifecycle state, slot ownership, and directory existence before invoking!
        self._verify_binding(self.binding, check_disk=False)
        prompt_sha = sha256_text(prompt)
        t0 = time.perf_counter()

        if not prompt.strip():
            return self._abstain_result(
                status="ABSTAINED",
                reason="empty_prompt",
                prompt_sha256=prompt_sha,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                failure_category=FailureCategory.INVALID_TASK,
                error_type="EmptyPrompt",
            )
        if len(prompt) > self.max_prompt_chars:
            return self._abstain_result(
                status="ABSTAINED",
                reason=f"prompt_exceeds_max_chars:{len(prompt)}>{self.max_prompt_chars}",
                prompt_sha256=prompt_sha,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                failure_category=FailureCategory.CONTRACT_VIOLATION,
                error_type="PromptTooLarge",
            )

        try:
            out = self._run_predictor_bounded(prompt)
        except _AdapterQueueTimeout:
            return self._abstain_result(
                status="TIMEOUT",
                reason=f"predictor_timeout_after_{self.timeout_s:.3f}s",
                prompt_sha256=prompt_sha,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                failure_category=FailureCategory.TIMEOUT,
                error_type="PredictorTimeout",
            )
        except Exception as exc:
            return self._abstain_result(
                status="FAILED",
                reason=f"predictor_error:{type(exc).__name__}:{str(exc)[:240]}",
                prompt_sha256=prompt_sha,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                failure_category=FailureCategory.FAILED,
                error_type=type(exc).__name__,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = out.text if isinstance(out.text, str) else ""
        raw_sha = sha256_text(raw_text) if raw_text else None
        if not raw_text.strip():
            return self._abstain_result(
                status="ABSTAINED",
                reason="empty_model_output",
                prompt_sha256=prompt_sha,
                latency_ms=latency_ms,
                raw_output_sha256=raw_sha,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                failure_category=FailureCategory.INVALID_TASK,
                error_type="EmptyModelOutput",
            )
        if len(raw_text) > self.max_output_chars:
            return self._abstain_result(
                status="ABSTAINED",
                reason=f"output_exceeds_max_chars:{len(raw_text)}>{self.max_output_chars}",
                prompt_sha256=prompt_sha,
                latency_ms=latency_ms,
                raw_output_sha256=raw_sha,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                failure_category=FailureCategory.CONTRACT_VIOLATION,
                error_type="OutputTooLarge",
            )

        try:
            parsed = _strict_json_loads_no_dup_keys(raw_text)
        except Exception as exc:
            return self._abstain_result(
                status="ABSTAINED",
                reason=f"invalid_json_output:{type(exc).__name__}",
                prompt_sha256=prompt_sha,
                latency_ms=latency_ms,
                raw_output_sha256=raw_sha,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                failure_category=FailureCategory.INVALID_TASK,
                error_type="InvalidJSONOutput",
            )
        if not isinstance(parsed, Mapping):
            return self._abstain_result(
                status="ABSTAINED",
                reason="output_not_json_object",
                prompt_sha256=prompt_sha,
                latency_ms=latency_ms,
                raw_output_sha256=raw_sha,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                failure_category=FailureCategory.INVALID_TASK,
                error_type="NonObjectJSONOutput",
            )

        cleaned_obj, blocked_claims = _strip_authority_claims(dict(parsed))
        if blocked_claims:
            self._record_failure(
                FailureCategory.SECURITY_REJECTED,
                "EmbeddedAuthorityClaimBlocked",
                f"Blocked embedded authority fields: {', '.join(blocked_claims[:8])}",
                {
                    "model_id": self.binding.model_id,
                    "weight_sha256": self.binding.weight_sha256,
                    "prompt_sha256": prompt_sha,
                    "raw_output_sha256": raw_sha,
                    "blocked_claims": blocked_claims,
                    "rejected": reject_on_authority_claim,
                },
            )
            ev_sec_id = (
                f"amf_sec:{sha256_canonical({'m': self.binding.model_id, 'w': self.binding.weight_sha256, 't': self.binding.tokenizer_sha256, 'a': self.binding.artifact_ref, 'role': self.role.value, 'p': prompt_sha, 'r': raw_sha, 'b': blocked_claims, 'rej': bool(reject_on_authority_claim)})[:16]}"
            )
            self._emit_ledger(
                "AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED",
                {
                    "model_id": self.binding.model_id,
                    "weight_sha256": self.binding.weight_sha256,
                    "prompt_sha256": prompt_sha,
                    "raw_output_sha256": raw_sha,
                    "blocked_claims": blocked_claims,
                    "rejected": reject_on_authority_claim,
                },
                event_id=ev_sec_id,
            )
            if reject_on_authority_claim:
                return AdvisoryInvocationResult(
                    status="REJECTED_SECURITY",
                    advisory_only=True,
                    can_certify=False,
                    can_promote=False,
                    abstained=True,
                    authority_claims_blocked=tuple(blocked_claims),
                    raw_output_sha256=raw_sha,
                    prompt_sha256=prompt_sha,
                    parsed_payload=None,
                    reason=f"embedded_authority_claim_rejected:{','.join(blocked_claims[:4])}",
                    latency_ms=round(latency_ms, 3),
                    tokens_in=out.tokens_in,
                    tokens_out=out.tokens_out,
                    model_id=self.binding.model_id,
                    weight_sha256=self.binding.weight_sha256,
                    verifier_handoff=None,
                )

        missing_keys = [k for k in required_keys if k not in cleaned_obj]
        if missing_keys:
            return self._abstain_result(
                status="ABSTAINED",
                reason=f"missing_required_keys:{','.join(missing_keys)}",
                prompt_sha256=prompt_sha,
                latency_ms=latency_ms,
                raw_output_sha256=raw_sha,
                authority_claims_blocked=blocked_claims,
                tokens_in=out.tokens_in,
                tokens_out=out.tokens_out,
                failure_category=FailureCategory.INVALID_TASK,
                error_type="SchemaKeyMissing",
            )

        if validator is not None:
            try:
                validator(cleaned_obj)
            except Exception as exc:
                return self._abstain_result(
                    status="ABSTAINED",
                    reason=f"schema_validation_failed:{type(exc).__name__}:{str(exc)[:200]}",
                    prompt_sha256=prompt_sha,
                    latency_ms=latency_ms,
                    raw_output_sha256=raw_sha,
                    authority_claims_blocked=blocked_claims,
                    tokens_in=out.tokens_in,
                    tokens_out=out.tokens_out,
                    failure_category=FailureCategory.CONTRACT_VIOLATION,
                    error_type="SchemaValidationError",
                )

        proposal_sha = sha256_canonical(cleaned_obj)
        handoff: dict[str, Any] = {
            "advisory_only": True,
            "can_certify": False,
            "can_promote": False,
            "requires_independent_verification": True,
            "actor_role": self.role.value,
            "model_id": self.binding.model_id,
            "provenance_kind": self.binding.provenance_kind.value,
            "is_fixture_simulated": (self.binding.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED),
            "artifact_ref": self.binding.artifact_ref,
            "weight_sha256": self.binding.weight_sha256,
            "tokenizer_sha256": self.binding.tokenizer_sha256,
            "prompt_sha256": prompt_sha,
            "proposal_sha256": proposal_sha,
            "authority_claims_stripped": list(blocked_claims),
            "ledger_seq": None,
            "ledger_event_sha256": None,
        }
        ev = self._emit_ledger(
            "AMF_ADVISORY_PROPOSAL",
            handoff,
            event_id=f"amf_prop:{sha256_canonical({'m': self.binding.model_id, 'w': self.binding.weight_sha256, 't': self.binding.tokenizer_sha256, 'a': self.binding.artifact_ref, 'role': self.role.value, 'p': prompt_sha, 'o': proposal_sha, 'b': blocked_claims})[:16]}",
        )
        if isinstance(ev, Mapping):
            handoff["ledger_seq"] = ev.get("seq")
            handoff["ledger_event_sha256"] = ev.get("event_sha256")

        return AdvisoryInvocationResult(
            status="ACCEPTED_ADVISORY",
            advisory_only=True,
            can_certify=False,
            can_promote=False,
            abstained=False,
            authority_claims_blocked=tuple(blocked_claims),
            raw_output_sha256=raw_sha,
            prompt_sha256=prompt_sha,
            parsed_payload=cleaned_obj,
            reason="validated_advisory_proposal_pending_independent_verification",
            latency_ms=round(latency_ms, 3),
            tokens_in=out.tokens_in,
            tokens_out=out.tokens_out,
            model_id=self.binding.model_id,
            weight_sha256=self.binding.weight_sha256,
            verifier_handoff=handoff,
        )

    def rollback_bound_slot(
        self,
        *,
        role: AuthorityRole,
        reason: str,
        evidence_pointer: Any,
        predictor_factory: Callable[[ModelCard], ModelPredictorContract],
    ) -> AdvisoryModelAdapter:
        """Roll back the bound active slot via `ModelLifecycleController` and return a refreshed adapter."""
        if self.binding.slot is None:
            raise ProvenanceError("Cannot roll back adapter without a bound lifecycle slot")
        # Fail closed BEFORE mutating lifecycle state or WAL if this adapter binding is stale!
        self._verify_binding(self.binding, check_disk=False)
        restored_id = self.lifecycle.rollback_slot(
            self.binding.slot,
            role=role,
            reason=reason,
            evidence_pointer=evidence_pointer,
        )
        if restored_id == self.binding.model_id:
            raise ProvenanceError(f"Slot {self.binding.slot!r} rollback returned same model {restored_id!r}")
        return AdvisoryModelAdapter.from_active_slot(
            slot=self.binding.slot,
            registry=self.registry,
            lifecycle=self.lifecycle,
            predictor_factory=predictor_factory,
            role=self.role,
            failure_atlas=self.failure_atlas,
            max_prompt_chars=self.max_prompt_chars,
            max_output_chars=self.max_output_chars,
            timeout_s=self.timeout_s,
            verify_artifact_dir=self.verify_artifact_dir,
        )


__all__ = [
    "AdvisoryInvocationResult",
    "AdvisoryModelAdapter",
    "AdvisoryModelBinding",
    "RegisteredCandidateResult",
    "register_inspected_candidate",
]
