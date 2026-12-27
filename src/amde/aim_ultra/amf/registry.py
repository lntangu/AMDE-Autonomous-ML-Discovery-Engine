"""AMF Model Discovery & Registry — strictly separating discovery, eligibility, and weight acquisition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..contracts import (
    CanonicalRecord,
    EvidencePointer,
    LicenseViolationError,
    ModelProvenanceKind,
    ProvenanceError,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_optional_finite_float,
    require_sha256,
    sha256_file,
    utc_now_iso,
)
from pathlib import Path

DEFAULT_ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc-by-4.0",
        "isc",
        "unlicense",
        "internal-synthetic-fixture",
    }
)


@dataclass(frozen=True)
class ModelCard(CanonicalRecord):
    """Replaceable catalog entry spanning diverse model families, sizes, and architectures."""

    model_id: str
    family: str
    architecture: str
    version: str
    source_provider: str
    artifact_ref: str
    license_id: str
    permitted_usage: tuple[str, ...]
    provenance_kind: ModelProvenanceKind
    weight_sha256: str | None = None
    tokenizer_sha256: str | None = None
    parameter_count: int | None = None
    context_length: int | None = None
    capabilities: tuple[str, ...] = ()
    supported_hardware: tuple[str, ...] = ("cpu",)
    supported_runtimes: tuple[str, ...] = ("numpy",)
    quantization_format: str = "fp32"
    parent_model_id: str | None = None
    training_lineage: dict[str, Any] = field(default_factory=dict)
    known_limitations: tuple[str, ...] = ()
    evidence_pointers: tuple[EvidencePointer, ...] = ()
    estimated_ram_mib: float | None = None
    estimated_cost_per_1k_tokens_usd: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", max_len=128)
        require_non_empty_str(self.family, "family", max_len=128)
        require_non_empty_str(self.architecture, "architecture", max_len=128)
        require_non_empty_str(self.version, "version", max_len=64)
        require_non_empty_str(self.source_provider, "source_provider", max_len=128)
        require_non_empty_str(self.artifact_ref, "artifact_ref", max_len=512)
        require_non_empty_str(self.license_id, "license_id", max_len=128)
        if not isinstance(self.provenance_kind, ModelProvenanceKind):
            object.__setattr__(self, "provenance_kind", ModelProvenanceKind(self.provenance_kind))
        if self.weight_sha256 is not None:
            require_sha256(self.weight_sha256, "weight_sha256")
        if self.tokenizer_sha256 is not None:
            require_sha256(self.tokenizer_sha256, "tokenizer_sha256")
        if self.parameter_count is not None:
            require_int_not_bool(self.parameter_count, "parameter_count", min_value=1)
        if self.context_length is not None:
            require_int_not_bool(self.context_length, "context_length", min_value=1)
        require_optional_finite_float(self.estimated_ram_mib, "estimated_ram_mib", min_value=0.0)
        require_finite_float(self.estimated_cost_per_1k_tokens_usd, "estimated_cost_per_1k_tokens_usd", min_value=0.0)
        object.__setattr__(self, "training_lineage", dict(self.training_lineage))


@dataclass(frozen=True)
class LicensePolicy(CanonicalRecord):
    allowed_licenses: tuple[str, ...] = tuple(sorted(DEFAULT_ALLOWED_LICENSES))
    require_weight_fingerprint: bool = True
    require_tokenizer_fingerprint: bool = False
    allow_remote_paid_api: bool = False
    max_estimated_ram_mib: float = 2048.0
    required_hardware: str = "cpu"
    required_usage_tags: tuple[str, ...] = ("research", "evaluation")


@dataclass(frozen=True)
class EligibilityReport(CanonicalRecord):
    model_id: str
    eligible: bool
    reasons: tuple[str, ...]
    license_ok: bool
    provenance_ok: bool
    hardware_ok: bool
    cost_ok: bool
    policy_hash: str
    checked_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class WeightAcquisitionRecord(CanonicalRecord):
    """Explicit record separating metadata discovery from actual weight download/materialization."""

    model_id: str
    acquired: bool
    local_path: str | None
    verified_weight_sha256: str | None
    mode: str  # fixture_materialized | local_verified | skipped_unauthorized | blocked_budget
    reason: str
    recorded_at: str = field(default_factory=utc_now_iso)


class ModelRegistry:
    """Catalog supporting independent discovery, eligibility filtering, and explicit acquisition."""

    def __init__(self, *, license_policy: LicensePolicy | None = None) -> None:
        self.license_policy = license_policy or LicensePolicy()
        self._models: dict[str, ModelCard] = {}
        self._eligibility: dict[str, EligibilityReport] = {}
        self._acquisitions: dict[str, WeightAcquisitionRecord] = {}

    def discover(self, card: ModelCard) -> str:
        """Register metadata ONLY — NEVER downloads model weights."""
        if card.model_id in self._models:
            existing = self._models[card.model_id]
            if existing.content_hash() != card.content_hash():
                raise ProvenanceError(f"Model ID {card.model_id!r} already registered with different metadata")
            return existing.content_hash()
        self._models[card.model_id] = card
        return card.content_hash()

    def get(self, model_id: str) -> ModelCard:
        if model_id not in self._models:
            raise ProvenanceError(f"Model {model_id!r} not registered")
        return self._models[model_id]

    def list_models(self, *, family: str | None = None, only_eligible: bool = False) -> list[ModelCard]:
        items = list(self._models.values())
        if family is not None:
            items = [m for m in items if m.family == family]
        if only_eligible:
            items = [m for m in items if self._eligibility.get(m.model_id) and self._eligibility[m.model_id].eligible]
        return sorted(items, key=lambda m: m.model_id)

    def check_eligibility(
        self,
        model_id: str,
        *,
        policy: LicensePolicy | None = None,
        raise_on_failure: bool = False,
    ) -> EligibilityReport:
        card = self.get(model_id)
        pol = policy or self.license_policy
        reasons: list[str] = []

        lic_norm = card.license_id.strip().lower()
        allowed_norm = {x.strip().lower() for x in pol.allowed_licenses}
        lic_ok = lic_norm in allowed_norm
        if not lic_ok:
            reasons.append(f"license_denied:{card.license_id}")
        if lic_norm == "internal-synthetic-fixture" and card.provenance_kind != ModelProvenanceKind.FIXTURE_SIMULATED:
            lic_ok = False
            reasons.append("fixture_license_not_allowed_for_real_model")
        missing_usage = [u for u in pol.required_usage_tags if u not in card.permitted_usage]
        if missing_usage:
            lic_ok = False
            reasons.append(f"missing_permitted_usage:{missing_usage}")

        prov_ok = True
        if pol.require_weight_fingerprint and card.weight_sha256 is None:
            prov_ok = False
            reasons.append("missing_weight_sha256")
        if pol.require_tokenizer_fingerprint and card.tokenizer_sha256 is None:
            prov_ok = False
            reasons.append("missing_tokenizer_sha256")

        hw_ok = pol.required_hardware in card.supported_hardware
        if not hw_ok:
            reasons.append(f"unsupported_hardware:{pol.required_hardware}")
        if card.estimated_ram_mib is not None and card.estimated_ram_mib > pol.max_estimated_ram_mib:
            hw_ok = False
            reasons.append(f"estimated_ram_exceeded:{card.estimated_ram_mib}>{pol.max_estimated_ram_mib}")

        cost_ok = True
        if card.provenance_kind == ModelProvenanceKind.REAL_MODEL_REMOTE and not pol.allow_remote_paid_api:
            cost_ok = False
            reasons.append("remote_paid_api_not_authorized")

        eligible = lic_ok and prov_ok and hw_ok and cost_ok
        report = EligibilityReport(
            model_id=model_id,
            eligible=eligible,
            reasons=tuple(reasons),
            license_ok=lic_ok,
            provenance_ok=prov_ok,
            hardware_ok=hw_ok,
            cost_ok=cost_ok,
            policy_hash=pol.content_hash(),
        )
        # Only cache under default registry policy so custom-policy probes cannot poison promotion checks.
        if policy is None or pol.content_hash() == self.license_policy.content_hash():
            self._eligibility[model_id] = report
        if raise_on_failure and not eligible:
            raise LicenseViolationError(f"Model {model_id!r} ineligible: {'; '.join(reasons)}")
        return report

    def record_weight_acquisition(
        self,
        model_id: str,
        *,
        authorized: bool = False,
        local_path: str | None = None,
        verified_weight_sha256: str | None = None,
        mode: str = "skipped_unauthorized",
        reason: str = "Explicit authorization required before weight acquisition",
    ) -> WeightAcquisitionRecord:
        """Separate acquisition operation: never auto-downloads weights during discovery."""
        card = self.get(model_id)
        elig = self._eligibility.get(model_id)
        if authorized and (elig is None or not elig.eligible):
            raise LicenseViolationError(f"Cannot acquire weights for ineligible model {model_id!r}")
        if authorized:
            if verified_weight_sha256 is not None:
                require_sha256(verified_weight_sha256, "verified_weight_sha256")
            if card.weight_sha256 is None or verified_weight_sha256 is None:
                raise ProvenanceError(f"Authorized acquisition for {model_id!r} requires expected and verified weight_sha256")
            if card.weight_sha256 != verified_weight_sha256:
                raise ProvenanceError(f"Acquired weight SHA-256 mismatch for {model_id!r}")
            if local_path is not None and not (mode == "fixture_materialized" and local_path == "in-memory-fixture"):
                lp = Path(local_path)
                if lp.is_symlink():
                    raise ProvenanceError(f"Symlink rejected for local weight path: {local_path}")
                if not lp.is_file():
                    raise ProvenanceError(f"Local weight file missing or non-regular: {local_path}")
                actual_file_sha = sha256_file(lp)
                if actual_file_sha != verified_weight_sha256:
                    raise ProvenanceError(f"Local weight file SHA-256 mismatch for {model_id!r}: {actual_file_sha}")
        rec = WeightAcquisitionRecord(
            model_id=model_id,
            acquired=bool(authorized and verified_weight_sha256 is not None),
            local_path=local_path,
            verified_weight_sha256=verified_weight_sha256,
            mode=mode,
            reason=reason,
        )
        self._acquisitions[model_id] = rec
        return rec

    def eligibility_report(self, model_id: str) -> EligibilityReport | None:
        return self._eligibility.get(model_id)

    def acquisition_record(self, model_id: str) -> WeightAcquisitionRecord | None:
        return self._acquisitions.get(model_id)
