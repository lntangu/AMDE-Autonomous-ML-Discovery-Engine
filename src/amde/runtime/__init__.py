"""Runtime concerns: hardware detection, locks, heartbeats, process supervision, and provenance."""

from amde.runtime.supervisor import ExecutionResult, ProcessEvent, ProcessStatus, ProcessSupervisor
from amde.runtime.provenance import (
    TestIsolationError,
    capture_environment_fingerprint,
    compute_array_sha256,
    compute_sha256_file,
    generate_provenance_manifest,
    verify_test_isolation,
)

__all__ = [
    "ExecutionResult",
    "ProcessEvent",
    "ProcessStatus",
    "ProcessSupervisor",
    "TestIsolationError",
    "capture_environment_fingerprint",
    "compute_array_sha256",
    "compute_sha256_file",
    "generate_provenance_manifest",
    "verify_test_isolation",
]
