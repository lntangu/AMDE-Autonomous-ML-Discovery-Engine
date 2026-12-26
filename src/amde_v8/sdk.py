"""Phase AM: Stable Algorithm, Modality & Domain Pack Provider SDK.

Allows external developers to register new algorithms, modality encoders/pipelines,
and domain packs into `CapabilityRegistry` without editing core AMDE engines.
Stdlib-only (`PR-010`).
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from amde_v75.core import ValidationError
from amde_v8.capability_registry import CapabilityManifest, CapabilityRegistry


@runtime_checkable
class AlgorithmProvider(Protocol):
    manifest: CapabilityManifest

    def fit_and_score(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        *,
        seed: int = 42,
    ) -> dict[str, Any]: ...


@runtime_checkable
class ModalityProvider(Protocol):
    manifest: CapabilityManifest

    def run(self, data: Any, *, task: str, config: Mapping[str, Any] | None = None) -> dict[str, Any]: ...


@runtime_checkable
class DomainPackProvider(Protocol):
    domain_id: str
    schema_version: str

    def describe(self) -> dict[str, Any]: ...
    def validate_manifest(self) -> dict[str, Any]: ...


@runtime_checkable
class ModelProvider(Protocol):
    """Typed protocol for pluggable pretrained or trainable model backends."""

    manifest: CapabilityManifest

    def load(self, *, device: str = "cpu") -> None: ...
    def predict(self, inputs: Any) -> Any: ...


@runtime_checkable
class ExecutionBackend(Protocol):
    """Typed protocol for CPU, optional GPU, or distributed execution backends."""

    manifest: CapabilityManifest

    def is_available(self) -> bool: ...
    def execute(self, fn: Any, *args: Any, **kwargs: Any) -> Any: ...


def validate_sdk_manifest(data: Mapping[str, Any]) -> CapabilityManifest:
    """Validate a raw dict plugin descriptor and return a typed `CapabilityManifest`."""
    required = ("capability_id", "version", "subsystem", "entrypoint_module", "supported_tasks", "supported_modalities")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValidationError(f"SDK manifest missing required fields: {missing}")
    def _str_tuple(raw: Any, field: str) -> tuple[str, ...]:
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set)):
            raise ValidationError(f"SDK manifest field {field!r} must be a sequence of strings")
        return tuple(str(x) for x in raw)

    raw_gpu = data.get("requires_gpu", False)
    if not isinstance(raw_gpu, bool):
        raise ValidationError("SDK manifest field 'requires_gpu' must be a boolean")
    raw_mem = data.get("estimated_memory_mb", 64.0)
    if isinstance(raw_mem, bool):
        raise ValidationError("SDK manifest field 'estimated_memory_mb' must be numeric")
    manifest = CapabilityManifest(
        capability_id=str(data["capability_id"]),
        version=str(data["version"]),
        subsystem=str(data["subsystem"]),
        entrypoint_module=str(data["entrypoint_module"]),
        supported_tasks=_str_tuple(data["supported_tasks"], "supported_tasks"),
        supported_modalities=_str_tuple(data["supported_modalities"], "supported_modalities"),
        required_profile=str(data.get("required_profile", "full")),
        required_deps=_str_tuple(data.get("required_deps", ()), "required_deps"),
        optional_deps=_str_tuple(data.get("optional_deps", ()), "optional_deps"),
        requires_gpu=raw_gpu,
        estimated_memory_mb=float(raw_mem),
        runtime_class=str(data.get("runtime_class", "fast_cpu")),
        supported_regimes=_str_tuple(data.get("supported_regimes", ()), "supported_regimes"),
        supported_metrics=_str_tuple(data.get("supported_metrics", ()), "supported_metrics"),
        constraints=_str_tuple(data.get("constraints", ()), "constraints"),
        known_failure_modes=_str_tuple(data.get("known_failure_modes", ()), "known_failure_modes"),
        fallback_id=data.get("fallback_id"),
        verification_status=str(data.get("verification_status", "UNVERIFIED")),
        qualification_status=str(data.get("qualification_status", "EXPERIMENTAL")),
        evidence_refs=_str_tuple(data.get("evidence_refs", ()), "evidence_refs"),
        license_name=str(data.get("license_name", "UNKNOWN")),
        provenance=str(data.get("provenance", "external_plugin")),
    )
    manifest.validate()
    return manifest


def register_algorithm_provider(registry: CapabilityRegistry, provider: AlgorithmProvider) -> dict[str, Any]:
    if not isinstance(provider, AlgorithmProvider):
        raise ValidationError("Provider does not satisfy AlgorithmProvider protocol")
    registry.register(provider.manifest)
    return {"registered": provider.manifest.capability_id, "kind": "algorithm_provider"}


def register_modality_provider(registry: CapabilityRegistry, provider: ModalityProvider) -> dict[str, Any]:
    if not isinstance(provider, ModalityProvider):
        raise ValidationError("Provider does not satisfy ModalityProvider protocol")
    registry.register(provider.manifest)
    return {"registered": provider.manifest.capability_id, "kind": "modality_provider"}


def register_model_provider(registry: CapabilityRegistry, provider: ModelProvider) -> dict[str, Any]:
    if not isinstance(provider, ModelProvider):
        raise ValidationError("Provider does not satisfy ModelProvider protocol")
    registry.register(provider.manifest)
    return {"registered": provider.manifest.capability_id, "kind": "model_provider"}


def register_execution_backend(registry: CapabilityRegistry, backend: ExecutionBackend) -> dict[str, Any]:
    if not isinstance(backend, ExecutionBackend):
        raise ValidationError("Backend does not satisfy ExecutionBackend protocol")
    registry.register(backend.manifest)
    return {"registered": backend.manifest.capability_id, "kind": "execution_backend"}


__all__ = [
    "AlgorithmProvider",
    "DomainPackProvider",
    "ExecutionBackend",
    "ModalityProvider",
    "ModelProvider",
    "register_algorithm_provider",
    "register_execution_backend",
    "register_modality_provider",
    "register_model_provider",
    "validate_sdk_manifest",
]
