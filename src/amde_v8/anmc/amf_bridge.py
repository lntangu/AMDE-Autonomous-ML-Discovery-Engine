"""Lazy `AIM`/`FULL`-only bridge between ANMC contracts and `amde.aim_ultra.amf`.

NEVER imported by `CLASSIC` or `amde_v8.anmc` core modules. Raises
`ValidationError` if invoked under `profile="classic"`.
"""

from __future__ import annotations

from typing import Any

from amde_v75.core import ValidationError
from amde_v8.anmc.contracts import (
    EvidencePointer,
    LicensePolicy,
    ModelCard,
    ModelProvenanceKind,
    OwnershipClass,
    RuntimeBackend,
    SpecialistCard,
)


def _require_aim_or_full(active_profile: str) -> None:
    if active_profile not in ("aim", "full"):
        raise ValidationError(
            f"AMF bridge is forbidden under profile={active_profile!r}; permitted only in ('aim', 'full')"
        )


def specialist_card_to_amf(
    spec: SpecialistCard,
    *,
    active_profile: str,
    include_anmc_lineage: bool = False,
) -> Any:
    """Convert an ANMC `SpecialistCard` to an AMF `ModelCard` lazily."""
    _require_aim_or_full(active_profile)
    from amde.aim_ultra.contracts import (  # type: ignore[import-not-found]
        EvidencePointer as AmfEvidencePointer,
        ModelProvenanceKind as AmfProvenanceKind,
    )
    from amde.aim_ultra.amf.registry import ModelCard as AmfModelCard  # type: ignore[import-not-found]

    c = spec.card
    ptrs = tuple(
        AmfEvidencePointer(
            artifact_sha256=p.artifact_sha256,
            kind=p.kind,
            label=p.label,
            ledger_seq=p.ledger_seq,
            ledger_event_sha256=p.ledger_event_sha256,
        )
        for p in c.evidence_pointers
    )
    lineage = dict(c.training_lineage)
    if include_anmc_lineage:
        lineage["anmc_ownership_class"] = spec.ownership_class.value
        lineage["anmc_runtime_backend"] = spec.runtime_backend.value
        if spec.embedding_space_id is not None:
            lineage["anmc_embedding_space_id"] = spec.embedding_space_id
    return AmfModelCard(
        model_id=c.model_id,
        family=c.family,
        architecture=c.architecture,
        version=c.version,
        source_provider=c.source_provider,
        artifact_ref=c.artifact_ref,
        license_id=c.license_id,
        permitted_usage=c.permitted_usage,
        provenance_kind=AmfProvenanceKind(c.provenance_kind.value),
        weight_sha256=c.weight_sha256,
        tokenizer_sha256=c.tokenizer_sha256,
        parameter_count=c.parameter_count,
        context_length=c.context_length,
        capabilities=c.capabilities,
        supported_hardware=c.supported_hardware,
        supported_runtimes=c.supported_runtimes,
        quantization_format=c.quantization_format,
        parent_model_id=c.parent_model_id,
        training_lineage=lineage,
        known_limitations=c.known_limitations,
        evidence_pointers=ptrs,
        estimated_ram_mib=c.estimated_ram_mib,
        estimated_cost_per_1k_tokens_usd=c.estimated_cost_per_1k_tokens_usd,
    )


def amf_to_specialist_card(
    amf_card: Any,
    *,
    active_profile: str,
    ownership_class: OwnershipClass = OwnershipClass.OWN_3_EXTERNAL_FOUNDATION,
    required_profile: str = "aim",
    runtime_backend: RuntimeBackend = RuntimeBackend.ONNX_CPU,
) -> SpecialistCard:
    """Convert an AMF `ModelCard` back into an ANMC `SpecialistCard` lazily."""
    _require_aim_or_full(active_profile)
    ptrs = tuple(
        EvidencePointer(
            artifact_sha256=p.artifact_sha256,
            kind=p.kind,
            label=p.label,
            ledger_seq=p.ledger_seq,
            ledger_event_sha256=p.ledger_event_sha256,
        )
        for p in amf_card.evidence_pointers
    )
    lineage = dict(amf_card.training_lineage)
    card = ModelCard(
        model_id=amf_card.model_id,
        family=amf_card.family,
        architecture=amf_card.architecture,
        version=amf_card.version,
        source_provider=amf_card.source_provider,
        artifact_ref=amf_card.artifact_ref,
        license_id=amf_card.license_id,
        permitted_usage=amf_card.permitted_usage,
        provenance_kind=ModelProvenanceKind(amf_card.provenance_kind.value),
        weight_sha256=amf_card.weight_sha256,
        tokenizer_sha256=amf_card.tokenizer_sha256,
        parameter_count=amf_card.parameter_count,
        context_length=amf_card.context_length,
        capabilities=amf_card.capabilities,
        supported_hardware=amf_card.supported_hardware,
        supported_runtimes=amf_card.supported_runtimes,
        quantization_format=amf_card.quantization_format,
        parent_model_id=amf_card.parent_model_id,
        training_lineage=lineage,
        known_limitations=amf_card.known_limitations,
        evidence_pointers=ptrs,
        estimated_ram_mib=amf_card.estimated_ram_mib,
        estimated_cost_per_1k_tokens_usd=amf_card.estimated_cost_per_1k_tokens_usd,
    )
    return SpecialistCard(
        card=card,
        ownership_class=ownership_class,
        required_profile=required_profile,
        runtime_backend=runtime_backend,
        embedding_space_id=lineage.get("anmc_embedding_space_id"),
    )


def license_policy_to_amf(policy: LicensePolicy, *, active_profile: str) -> Any:
    _require_aim_or_full(active_profile)
    from amde.aim_ultra.amf.registry import LicensePolicy as AmfLicensePolicy  # type: ignore[import-not-found]

    return AmfLicensePolicy(
        allowed_licenses=policy.allowed_licenses,
        require_weight_fingerprint=policy.require_weight_fingerprint,
        require_tokenizer_fingerprint=policy.require_tokenizer_fingerprint,
        allow_remote_paid_api=policy.allow_remote_paid_api,
        max_estimated_ram_mib=policy.max_estimated_ram_mib,
        required_hardware=policy.required_hardware,
        required_usage_tags=policy.required_usage_tags,
    )
