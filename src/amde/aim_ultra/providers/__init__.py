"""Optional external provider adapters (zero mandatory cloud deps or network calls on import)."""

from .base import (
    ArtifactDownloadRecord,
    DatasetGovernanceRecord,
    ExecutionBackendContract,
    ExecutionBackendId,
    ExecutionEnvironmentSpec,
    ExternalProviderAdapter,
    ProviderApprovalRequiredError,
    ProviderAuthError,
    ProviderAuthStatus,
    ProviderError,
    ProviderJobSpec,
    ProviderJobStatus,
    ProviderQuotaError,
    ProviderUnavailableError,
)
from .kaggle import (
    KaggleGpuProbeReport,
    KaggleKernelBundle,
    KaggleProviderAdapter,
    inspect_gpu_environment_snippet,
    parse_gpu_probe_output,
)

__all__ = [
    "ArtifactDownloadRecord",
    "DatasetGovernanceRecord",
    "ExecutionBackendContract",
    "ExecutionBackendId",
    "ExecutionEnvironmentSpec",
    "ExternalProviderAdapter",
    "KaggleGpuProbeReport",
    "KaggleKernelBundle",
    "KaggleProviderAdapter",
    "ProviderApprovalRequiredError",
    "ProviderAuthError",
    "ProviderAuthStatus",
    "ProviderError",
    "ProviderJobSpec",
    "ProviderJobStatus",
    "ProviderQuotaError",
    "ProviderUnavailableError",
    "inspect_gpu_environment_snippet",
    "parse_gpu_probe_output",
]
