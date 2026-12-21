"""Provider-neutral external execution & dataset governance contracts (zero hard cloud deps)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from ..contracts import (
    AimUltraError,
    CanonicalRecord,
    ContractValidationError,
    SCHEMA_VERSION,
    require_non_empty_str,
    require_sha256,
    utc_now_iso,
)


class ProviderError(AimUltraError):
    """Base error for optional external provider adapters."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)


class ProviderAuthError(ProviderError):
    """Missing or rejected provider authentication (never includes secret values)."""


class ProviderQuotaError(ProviderError):
    """Provider quota, rate limit, or account restriction reached."""


class ProviderApprovalRequiredError(ProviderError):
    """Mutating, quota-consuming, or irreversible provider action lacked explicit authorization."""


class ProviderUnavailableError(ProviderError):
    """Optional provider CLI/SDK dependency is not installed or unreachable."""


class ExecutionBackendId(str, Enum):
    LOCAL_CPU = "local_cpu"
    LOCAL_GPU = "local_gpu"
    KAGGLE_CLOUD_CPU = "kaggle_cloud_cpu"
    KAGGLE_CLOUD_GPU = "kaggle_cloud_gpu"
    EXTERNAL_OTHER = "external_other"


@dataclass(frozen=True)
class ProviderAuthStatus(CanonicalRecord):
    """Secret-free authentication status (presence booleans only, NEVER secret contents)."""

    provider: str
    configured: bool
    methods_detected: tuple[str, ...]
    cli_available: bool
    sdk_available: bool
    detail: str = ""
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class DatasetGovernanceRecord(CanonicalRecord):
    """Mandatory license, version, and materialized SHA-256 lineage for external datasets."""

    provider: str
    resource_id: str
    version: str
    license_id: str
    permitted_usage: tuple[str, ...]
    file_manifest_sha256: dict[str, str]
    materialized_sha256: str | None = None
    competition_rules_accepted: bool | None = None
    attribution: str = ""
    downloaded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.provider, "provider", max_len=64)
        require_non_empty_str(self.resource_id, "resource_id", max_len=256)
        require_non_empty_str(self.version, "version", max_len=64)
        require_non_empty_str(self.license_id, "license_id", max_len=128)
        for rel, dig in self.file_manifest_sha256.items():
            require_non_empty_str(rel, "manifest_path", max_len=512)
            require_sha256(dig, f"manifest_sha256[{rel}]")
        if self.materialized_sha256 is not None:
            require_sha256(self.materialized_sha256, "materialized_sha256")
        object.__setattr__(self, "file_manifest_sha256", dict(sorted(self.file_manifest_sha256.items())))


@dataclass(frozen=True)
class ExecutionEnvironmentSpec(CanonicalRecord):
    """Common local/cloud runtime description preventing CPU-vs-GPU mislabeling."""

    backend_id: ExecutionBackendId
    host_os: str
    python_version: str
    accelerator_requested: str = "none"
    accelerator_verified: bool = False
    gpu_devices: tuple[dict[str, Any], ...] = ()
    cgroup_v2_enforced: bool = False
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class ProviderJobSpec(CanonicalRecord):
    job_id: str
    provider: str
    bundle_sha256: str
    target_ref: str
    backend_id: ExecutionBackendId
    dataset_sources: tuple[str, ...] = ()
    accelerator_id: str | None = None
    enable_internet: bool = False
    is_private: bool = True
    timeout_s: float = 3600.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.job_id, "job_id", max_len=128)
        require_non_empty_str(self.provider, "provider", max_len=64)
        require_sha256(self.bundle_sha256, "bundle_sha256")
        require_non_empty_str(self.target_ref, "target_ref", max_len=256)
        if not isinstance(self.backend_id, ExecutionBackendId):
            raise ContractValidationError(f"backend_id must be ExecutionBackendId, got {self.backend_id!r}")


@dataclass(frozen=True)
class ProviderJobStatus(CanonicalRecord):
    provider: str
    target_ref: str
    state: str  # queued | running | complete | error | cancel_acknowledged | unknown
    raw_status: str
    checked_at: str = field(default_factory=utc_now_iso)
    failure_reason: str = ""
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class ArtifactDownloadRecord(CanonicalRecord):
    provider: str
    target_ref: str
    local_dir: str
    files_sha256: dict[str, str]
    verified_against_expected: bool
    downloaded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


class ExternalProviderAdapter(Protocol):
    """Provider-neutral contract for optional external cloud/dataset/model connectors."""

    provider_name: str

    def inspect_auth_status(self) -> ProviderAuthStatus: ...

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]: ...

    def get_job_status(self, target_ref: str) -> ProviderJobStatus: ...

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord: ...


class ExecutionBackendContract(Protocol):
    """Unified local/cloud execution contract preserving identical evidence lineage."""

    def describe_environment(self) -> ExecutionEnvironmentSpec: ...

    def submit_job(self, spec: ProviderJobSpec, *, allow_mutation: bool = False) -> dict[str, Any]: ...

    def fetch_status(self, target_ref: str) -> ProviderJobStatus: ...

    def fetch_artifacts(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord: ...
