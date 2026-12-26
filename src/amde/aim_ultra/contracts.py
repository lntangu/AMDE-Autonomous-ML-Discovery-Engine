"""Versioned contracts, strict RFC 8259 canonicalization, enums, and error taxonomy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

# Keep contracts.py strictly stdlib-only! Importing amde.arena.artifacts.hashing triggers
# amde/arena/__init__.py, which eagerly pulls sklearn, lightgbm, scipy, and pandas into workers.
def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant rejected: {token}")


def sanitize_rfc8259(obj: Any) -> Any:
    """Recursively convert non-finite floats into explicit RFC 8259 strings."""
    if isinstance(obj, float) and not math.isfinite(obj):
        if math.isnan(obj):
            return "NaN"
        return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {str(k): sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_rfc8259(v) for v in obj]
    return obj


def safe_json_dumps(obj: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    return json.dumps(sanitize_rfc8259(obj), indent=indent, sort_keys=sort_keys, allow_nan=False)


def safe_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_nonfinite)


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(sanitize_rfc8259(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

SCHEMA_VERSION = "4.0.0"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "__proto__",
        "__class__",
        "__globals__",
        "__builtins__",
        "__subclasses__",
        "__import__",
        "__reduce__",
        "__reduce_ex__",
        "constructor",
        "prototype",
        "eval",
        "exec",
        "pickle",
        "raw_python_code",
        "shell_command",
        "api_key",
        "access_token",
        "secret_key",
        "private_key",
        "password",
    }
)


# ---------------------------------------------------------------------------
# Error taxonomy (explicit, fail-closed — no silent swallows)
# ---------------------------------------------------------------------------


class AimUltraError(Exception):
    """Base error for all AIM ULTRA foundation failures."""


class ContractValidationError(AimUltraError, ValueError):
    """Raised when a contract violates schema, type, finiteness, or key safety."""


class InvalidCandidateError(AimUltraError, ValueError):
    """Raised when a candidate AlgIR program violates grammar, types, or bounds."""


class StaticCostLimitError(InvalidCandidateError):
    """Raised when a candidate exceeds static complexity or cost limits."""


class CandidateDivergenceError(AimUltraError, RuntimeError):
    """Raised when candidate execution produces non-finite or exploding outputs."""


class DataLeakageError(AimUltraError, RuntimeError):
    """Raised when split/duplicate/group/family leakage is detected."""


class HoldoutAccessError(AimUltraError, PermissionError):
    """Raised when sealed holdout access is unauthorized or exceeds quota."""


class ProvenanceError(AimUltraError, ValueError):
    """Raised when lineage, dataset, backend, or model provenance is missing/invalid."""


class TamperDetectedError(AimUltraError, RuntimeError):
    """Raised when stored artifact bytes or manifests fail integrity checks."""


class BrokenChainError(TamperDetectedError):
    """Raised when an append-only ledger hash chain or sequence is broken."""


class VerificationRejectedError(AimUltraError, RuntimeError):
    """Raised when independent verification fails or rejects a candidate."""


class AuthorityViolationError(AimUltraError, PermissionError):
    """Raised when a non-authority role tries to alter policy, thresholds, or holdouts."""


class ResourceLimitError(AimUltraError, RuntimeError):
    """Raised when a resource cap or host free-RAM guard blocks execution."""


class IsolationError(AimUltraError, RuntimeError):
    """Raised when sandbox/worker setup, containment, or cleanup fails."""


class IpcValidationError(AimUltraError, ValueError):
    """Raised when bounded JSON IPC framing or schema validation fails."""


class ExperimentProtocolError(AimUltraError, ValueError):
    """Raised when preregistration, matched-budget, or reporting rules are violated."""


class QuarantineBlockedError(AimUltraError, RuntimeError):
    """Raised when unverified/quarantined/sealed items are fed into continual memory."""


class LicenseViolationError(AimUltraError, PermissionError):
    """Raised when a model license fails eligibility policy."""


class LifecycleTransitionError(AimUltraError, ValueError):
    """Raised when a model lifecycle transition violates the AMF state machine."""


class ModelRegressionError(AimUltraError, RuntimeError):
    """Raised when a candidate/optimized model regresses beyond allowed thresholds."""


class DseClassificationError(AimUltraError, ValueError):
    """Raised when a DSE change mislabels macros/compressions as new expressivity."""


# ---------------------------------------------------------------------------
# Strict validators & RFC 8259 canonical JSON helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def require_non_empty_str(value: Any, field_name: str, *, max_len: int = 512) -> str:
    if not isinstance(value, str):
        raise ContractValidationError(f"{field_name} must be str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ContractValidationError(f"{field_name} must be non-empty")
    if len(value) > max_len:
        raise ContractValidationError(f"{field_name} exceeds max length {max_len}")
    return value


def require_int_not_bool(
    value: Any,
    field_name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{field_name} must be int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ContractValidationError(f"{field_name}={value} < min {min_value}")
    if max_value is not None and value > max_value:
        raise ContractValidationError(f"{field_name}={value} > max {max_value}")
    return value


def require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{field_name} must be numeric (not bool), got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ContractValidationError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ContractValidationError(f"{field_name}={fval} < min {min_value}")
    if max_value is not None and fval > max_value:
        raise ContractValidationError(f"{field_name}={fval} > max {max_value}")
    return fval


def require_optional_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return require_finite_float(value, field_name, min_value=min_value, max_value=max_value)


def require_sha256(value: Any, field_name: str) -> str:
    text = require_non_empty_str(value, field_name, max_len=64)
    if not _HEX64_RE.match(text):
        raise ContractValidationError(f"{field_name} must be 64 lowercase hex chars, got {text!r}")
    return text


def scan_forbidden_keys(obj: Any, *, path: str = "$", forbidden: frozenset[str] = FORBIDDEN_PAYLOAD_KEYS) -> None:
    """Recursively reject prototype-pollution, code-execution, and secret-bearing keys."""
    t = type(obj)
    if t is dict or isinstance(obj, Mapping):
        for k, v in obj.items():
            if type(k) is not str:
                raise ContractValidationError(f"Non-plain-string JSON key at {path}: {type(k).__name__}")
            low = str.lower(k)
            if low in forbidden:
                raise ContractValidationError(f"Forbidden key {k!r} at {path}")
            scan_forbidden_keys(v, path=f"{path}.{k}", forbidden=forbidden)
    elif t is list or t is tuple or isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            scan_forbidden_keys(item, path=f"{path}[{idx}]", forbidden=forbidden)


_MAX_CANONICAL_JSON_DEPTH = 64


def _normalize_strict_json_value(obj: Any, *, path: str = "$", _depth: int = 0) -> Any:
    if _depth > _MAX_CANONICAL_JSON_DEPTH:
        raise ContractValidationError(f"JSON nesting depth exceeded {_MAX_CANONICAL_JSON_DEPTH} at {path}")
    t = type(obj)
    if t is str or t is int or t is bool or obj is None:
        return obj
    if t is float:
        if not math.isfinite(obj):
            raise ContractValidationError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if t is dict:
        out: dict[str, Any] = {}
        for k, v in obj.items():
            sk = k if type(k) is str else str(k)
            if sk in out:
                raise ContractValidationError(f"Normalized JSON key collision for {sk!r} at {path}")
            out[sk] = _normalize_strict_json_value(v, path=f"{path}.{sk}", _depth=_depth + 1)
        return out
    if t is list:
        return [_normalize_strict_json_value(v, path=f"{path}[{i}]", _depth=_depth + 1) for i, v in enumerate(obj)]
    if isinstance(obj, Enum):
        return _normalize_strict_json_value(obj.value, path=path, _depth=_depth + 1)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ContractValidationError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, Mapping):
        out_m: dict[str, Any] = {}
        for k, v in obj.items():
            sk = str(k)
            if sk in out_m:
                raise ContractValidationError(f"Normalized JSON key collision for {sk!r} at {path}")
            out_m[sk] = _normalize_strict_json_value(v, path=f"{path}.{sk}", _depth=_depth + 1)
        return out_m
    if isinstance(obj, (list, tuple)):
        return [_normalize_strict_json_value(v, path=f"{path}[{i}]", _depth=_depth + 1) for i, v in enumerate(obj)]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _normalize_strict_json_value(obj.to_dict(), path=path, _depth=_depth + 1)
    raise ContractValidationError(f"Unsupported type for strict canonical JSON at {path}: {type(obj).__name__}")


def strict_canonical_json(obj: Any, *, check_forbidden_keys: bool = True) -> str:
    """Serialize to compact sorted-key RFC 8259 JSON, rejecting NaN/Inf and forbidden keys."""
    normalized = _normalize_strict_json_value(obj)
    if check_forbidden_keys:
        scan_forbidden_keys(normalized)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def _reject_nonfinite_float_strict(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ContractValidationError(f"Non-finite float overflow in strict JSON: {token}")
    return val


def _reject_nonfinite_const_strict(token: str) -> Any:
    raise ContractValidationError(f"Non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys_strict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ContractValidationError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str, *, max_bytes: int = 4 * 1024 * 1024, check_forbidden_keys: bool = True) -> Any:
    """Parse strict RFC 8259 JSON with byte cap, non-finite/overflow/dup-key rejection, and key safety scan."""
    if not isinstance(text, str):
        raise ContractValidationError(f"Expected JSON str, got {type(text).__name__}")
    raw_bytes = len(text.encode("utf-8"))
    if raw_bytes > max_bytes:
        raise ContractValidationError(f"JSON payload size {raw_bytes} exceeds max_bytes={max_bytes}")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonfinite_const_strict,
            parse_float=_reject_nonfinite_float_strict,
            object_pairs_hook=_reject_duplicate_keys_strict,
        )
    except (ValueError, RecursionError) as exc:
        raise ContractValidationError(f"Invalid strict JSON: {exc}") from exc
    if check_forbidden_keys:
        scan_forbidden_keys(parsed)
    return parsed


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_canonical(obj: Any, *, check_forbidden_keys: bool = True) -> str:
    """Compute strict SHA-256 over canonical RFC 8259 JSON (rejects NaN/Inf)."""
    return sha256_text(strict_canonical_json(obj, check_forbidden_keys=check_forbidden_keys))


__all_reexports__ = (canonical_json_sha256, safe_json_dumps, safe_json_loads, sha256_file)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class QualificationStatus(str, Enum):
    DISCOVERED = "DISCOVERED"
    EXPERIMENTAL = "EXPERIMENTAL"
    PILOT_INCONCLUSIVE = "PILOT_INCONCLUSIVE"
    PROVISIONAL = "PROVISIONAL"
    QUALIFIED = "QUALIFIED"
    REJECTED = "REJECTED"
    DEPRECATED = "DEPRECATED"
    ARCHIVED = "ARCHIVED"


class TestOutcome(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    BLOCKED_PLATFORM = "BLOCKED_PLATFORM"
    BLOCKED_RESOURCE = "BLOCKED_RESOURCE"
    TIMEOUT = "TIMEOUT"
    INCOMPLETE = "INCOMPLETE"
    NOT_RUN = "NOT_RUN"


class ReplayOutcome(str, Enum):
    VERIFIED_MATCH = "VERIFIED_MATCH"
    DIGEST_MISMATCH = "DIGEST_MISMATCH"
    VALUE_MISMATCH = "VALUE_MISMATCH"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


class MetricStatus(str, Enum):
    MEASURED = "MEASURED"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ESTIMATED = "ESTIMATED"


class SplitRole(str, Enum):
    DEVELOPMENT = "DEVELOPMENT"
    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    SEALED_HOLDOUT = "SEALED_HOLDOUT"
    OOD_GENERATOR_HOLDOUT = "OOD_GENERATOR_HOLDOUT"


class BackendKind(str, Enum):
    REFERENCE_SCALAR = "reference_scalar"
    COMPILED_NUMPY = "compiled_numpy"
    V6_REFERENCE_AST = "v6_reference_ast"
    V6_PURE_PYTHON = "v6_pure_python"
    NATIVE_C = "native_c"
    RUST_NATIVE = "rust_native"
    TORCH_CPU = "torch_cpu"
    TORCH_GPU = "torch_gpu"
    FIXTURE_SIMULATED = "fixture_simulated"
    REAL_MODEL = "real_model"


class ModelProvenanceKind(str, Enum):
    FIXTURE_SIMULATED = "FIXTURE_SIMULATED"
    REAL_MODEL_LOCAL = "REAL_MODEL_LOCAL"
    REAL_MODEL_REMOTE = "REAL_MODEL_REMOTE"


class ModelLifecycleState(str, Enum):
    DISCOVERED = "DISCOVERED"
    ELIGIBLE = "ELIGIBLE"
    EVALUATED = "EVALUATED"
    CANDIDATE = "CANDIDATE"
    QUALIFIED = "QUALIFIED"
    ACTIVE = "ACTIVE"
    DEPRECATED = "DEPRECATED"
    ARCHIVED = "ARCHIVED"


class DseChangeType(str, Enum):
    TYPE_1_MACRO = "TYPE_1_MACRO"
    TYPE_2_COMPRESSIVE_ABSTRACTION = "TYPE_2_COMPRESSIVE_ABSTRACTION"
    TYPE_3_NEW_SEMANTICS = "TYPE_3_NEW_SEMANTICS"
    TYPE_4_REPRESENTATION_CHANGE = "TYPE_4_REPRESENTATION_CHANGE"
    TYPE_5_META_SPACE_CHANGE = "TYPE_5_META_SPACE_CHANGE"


class VerificationDecision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    BLOCKED = "BLOCKED"


class AuthorityRole(str, Enum):
    PROPOSER = "PROPOSER"
    LLM_ADAPTER = "LLM_ADAPTER"
    MODEL_TRAINER = "MODEL_TRAINER"
    CANDIDATE_RUNNER = "CANDIDATE_RUNNER"
    VERIFIER = "VERIFIER"
    HOLDOUT_CUSTODIAN = "HOLDOUT_CUSTODIAN"
    PROMOTION_GATE = "PROMOTION_GATE"


UNTRUSTED_ROLES: frozenset[AuthorityRole] = frozenset(
    {
        AuthorityRole.PROPOSER,
        AuthorityRole.LLM_ADAPTER,
        AuthorityRole.MODEL_TRAINER,
        AuthorityRole.CANDIDATE_RUNNER,
    }
)


# ---------------------------------------------------------------------------
# Base canonical record mixin & core shared contracts
# ---------------------------------------------------------------------------


class CanonicalRecord:
    """Mixin giving frozen dataclasses deterministic RFC 8259 JSON and SHA-256."""

    def to_dict(self) -> dict[str, Any]:
        return _normalize_strict_json_value(asdict(self))  # type: ignore[arg-type]

    def canonical_json(self) -> str:
        return strict_canonical_json(self.to_dict())

    def content_hash(self) -> str:
        return sha256_text(self.canonical_json())


@dataclass(frozen=True)
class BackendRecord(CanonicalRecord):
    """Explicit execution backend identity and fallback provenance."""

    backend_id: str
    backend_kind: BackendKind
    requested_backend: str
    fallback_from: str | None = None
    fallback_reason: str | None = None
    conformance_verified: bool = False
    version: str = "1.0.0"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.backend_id, "backend_id")
        require_non_empty_str(self.requested_backend, "requested_backend")
        if not isinstance(self.backend_kind, BackendKind):
            object.__setattr__(self, "backend_kind", BackendKind(self.backend_kind))
        if not isinstance(self.conformance_verified, bool):
            raise ContractValidationError("conformance_verified must be bool")
        if self.fallback_from is not None and not self.fallback_reason:
            raise ContractValidationError("fallback_reason required when fallback_from is set")


@dataclass(frozen=True)
class ResourceBudget(CanonicalRecord):
    """Shared global resource budget across all AIM ULTRA components."""

    max_logical_threads: int = 4
    worker_threads: int = 1
    max_rss_mib: float = 2048.0
    max_commit_mib: float = 2048.0
    min_free_ram_gib: float = 6.0
    max_disk_mib: float = 512.0
    max_wall_seconds: float = 60.0
    max_cpu_seconds: float = 60.0
    max_processes: int = 4
    max_ipc_bytes: int = 2 * 1024 * 1024
    allow_gpu: bool = False
    max_vram_mib: float = 0.0
    allow_network: bool = False
    max_api_tokens: int = 0
    max_cost_usd: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_int_not_bool(self.max_logical_threads, "max_logical_threads", min_value=1, max_value=4)
        require_int_not_bool(self.worker_threads, "worker_threads", min_value=1, max_value=self.max_logical_threads)
        require_finite_float(self.max_rss_mib, "max_rss_mib", min_value=32.0)
        require_finite_float(self.max_commit_mib, "max_commit_mib", min_value=32.0)
        require_finite_float(self.min_free_ram_gib, "min_free_ram_gib", min_value=0.5)
        require_finite_float(self.max_disk_mib, "max_disk_mib", min_value=1.0)
        require_finite_float(self.max_wall_seconds, "max_wall_seconds", min_value=0.1)
        require_finite_float(self.max_cpu_seconds, "max_cpu_seconds", min_value=0.1)
        require_int_not_bool(self.max_processes, "max_processes", min_value=1, max_value=64)
        require_int_not_bool(self.max_ipc_bytes, "max_ipc_bytes", min_value=1024, max_value=64 * 1024 * 1024)
        if not isinstance(self.allow_gpu, bool):
            raise ContractValidationError("allow_gpu must be bool")
        if not isinstance(self.allow_network, bool):
            raise ContractValidationError("allow_network must be bool")
        require_finite_float(self.max_vram_mib, "max_vram_mib", min_value=0.0)
        if not self.allow_gpu and self.max_vram_mib > 0.0:
            raise ContractValidationError("max_vram_mib must be 0 when allow_gpu=False")
        require_int_not_bool(self.max_api_tokens, "max_api_tokens", min_value=0)
        require_finite_float(self.max_cost_usd, "max_cost_usd", min_value=0.0)


@dataclass(frozen=True)
class ResourceSnapshot(CanonicalRecord):
    """Honest measured resource usage. Missing metrics stay None, never invented."""

    wall_seconds: float | None = None
    cpu_seconds: float | None = None
    peak_rss_mib: float | None = None
    peak_commit_mib: float | None = None
    disk_written_mib: float | None = None
    free_ram_gib_before: float | None = None
    free_ram_gib_after: float | None = None
    peak_process_count: int | None = None
    gpu_vram_mib: float | None = None
    api_tokens_used: int = 0
    cost_usd: float = 0.0
    executed_steps: int | None = None
    job_object_assigned: bool | None = None
    metric_status: dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for fname in (
            "wall_seconds",
            "cpu_seconds",
            "peak_rss_mib",
            "peak_commit_mib",
            "disk_written_mib",
            "free_ram_gib_before",
            "free_ram_gib_after",
            "gpu_vram_mib",
        ):
            require_optional_finite_float(getattr(self, fname), fname, min_value=0.0)
        if self.peak_process_count is not None:
            require_int_not_bool(self.peak_process_count, "peak_process_count", min_value=0)
        require_int_not_bool(self.api_tokens_used, "api_tokens_used", min_value=0)
        require_finite_float(self.cost_usd, "cost_usd", min_value=0.0)
        if self.executed_steps is not None:
            require_int_not_bool(self.executed_steps, "executed_steps", min_value=0)
        status = dict(self.metric_status)
        if not status:
            status = {
                "wall_seconds": MetricStatus.MEASURED.value if self.wall_seconds is not None else MetricStatus.UNAVAILABLE.value,
                "cpu_seconds": MetricStatus.MEASURED.value if self.cpu_seconds is not None else MetricStatus.UNAVAILABLE.value,
                "peak_rss_mib": MetricStatus.MEASURED.value if self.peak_rss_mib is not None else MetricStatus.UNAVAILABLE.value,
                "peak_commit_mib": MetricStatus.MEASURED.value if self.peak_commit_mib is not None else MetricStatus.UNAVAILABLE.value,
                "gpu_vram_mib": MetricStatus.MEASURED.value if self.gpu_vram_mib is not None else MetricStatus.NOT_APPLICABLE.value,
                "executed_steps": MetricStatus.MEASURED.value if self.executed_steps is not None else MetricStatus.UNAVAILABLE.value,
            }
        object.__setattr__(self, "metric_status", status)


@dataclass(frozen=True)
class StaticCostReport(CanonicalRecord):
    """Static complexity and cost bounds check for an AlgIR candidate."""

    total_nodes: int
    max_expr_nodes: int
    max_depth: int
    estimated_flops_per_elem: int
    reduction_count: int
    transcendental_count: int
    register_reads: tuple[str, ...]
    op_counts: dict[str, int]
    within_limits: bool
    violations: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class DataFingerprintSummary(CanonicalRecord):
    """Compact linkable summary referencing a materialized dataset fingerprint."""

    dataset_id: str
    generator_family: str
    split_role: SplitRole
    materialized_sha256: str
    schema_sha256: str
    ordering_sha256: str
    n_rows: int
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.dataset_id, "dataset_id")
        require_non_empty_str(self.generator_family, "generator_family")
        if not isinstance(self.split_role, SplitRole):
            object.__setattr__(self, "split_role", SplitRole(self.split_role))
        require_sha256(self.materialized_sha256, "materialized_sha256")
        require_sha256(self.schema_sha256, "schema_sha256")
        require_sha256(self.ordering_sha256, "ordering_sha256")
        require_int_not_bool(self.n_rows, "n_rows", min_value=0)


@dataclass(frozen=True)
class VerificationPolicy(CanonicalRecord):
    """Immutable verifier policy controlled exclusively by VERIFIER/PROMOTION_GATE."""

    policy_id: str = "aim-ultra-default-verifier-v1"
    abs_tol: float = 1e-9
    rel_tol: float = 1e-7
    max_value_bound: float = 1e12
    property_test_trials: int = 16
    property_test_seed: int = 20261219
    require_independent_reference: bool = True
    require_determinism_check: bool = True
    require_differential_check: bool = True
    require_metamorphic_check: bool = True
    require_replay_check: bool = True
    require_formal_bounds: bool = True
    require_job_object_on_windows: bool = True
    min_improvement_over_baseline: float = 0.0
    max_regression_tolerance: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.policy_id, "policy_id")
        require_finite_float(self.abs_tol, "abs_tol", min_value=0.0, max_value=1e-2)
        require_finite_float(self.rel_tol, "rel_tol", min_value=0.0, max_value=1e-2)
        require_finite_float(self.max_value_bound, "max_value_bound", min_value=1.0)
        require_int_not_bool(self.property_test_trials, "property_test_trials", min_value=1, max_value=1000)
        require_int_not_bool(self.property_test_seed, "property_test_seed", min_value=0)
        require_finite_float(self.min_improvement_over_baseline, "min_improvement_over_baseline")
        require_finite_float(self.max_regression_tolerance, "max_regression_tolerance", min_value=0.0)


@dataclass(frozen=True)
class EvidencePointer(CanonicalRecord):
    """Immutable reference linking a record to a content-addressed artifact or ledger seq."""

    artifact_sha256: str
    kind: str
    label: str
    ledger_seq: int | None = None
    ledger_event_sha256: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_sha256(self.artifact_sha256, "artifact_sha256")
        require_non_empty_str(self.kind, "kind")
        require_non_empty_str(self.label, "label")
        if self.ledger_seq is not None:
            require_int_not_bool(self.ledger_seq, "ledger_seq", min_value=1)
        if self.ledger_event_sha256 is not None:
            require_sha256(self.ledger_event_sha256, "ledger_event_sha256")


def assert_authority(role: AuthorityRole, allowed: Sequence[AuthorityRole], action: str) -> None:
    """Enforce trust-boundary separation: untrusted roles cannot alter policy/holdouts/thresholds."""
    if not isinstance(role, AuthorityRole):
        raise AuthorityViolationError(f"Unknown authority role {role!r} for action {action}")
    if role not in allowed:
        raise AuthorityViolationError(
            f"Role {role.value} is not authorized to perform {action}; allowed={[r.value for r in allowed]}"
        )


def dataclass_field_names(cls: type[Any]) -> tuple[str, ...]:
    return tuple(f.name for f in fields(cls))


GENESIS_HASH: str = "0" * 64

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def validate_safe_relpath(rel_path: str) -> Path:
    """Validate a relative artifact/bundle path against traversal, ADS, control chars, and Windows device names."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise TamperDetectedError("Artifact relative path must be non-empty string")
    if any(ord(ch) < 32 for ch in rel_path):
        raise TamperDetectedError(f"Control character rejected in path: {rel_path!r}")
    if rel_path.startswith(("/", "\\")) or ":" in rel_path:
        raise TamperDetectedError(f"Absolute path or Windows ADS rejected: {rel_path!r}")
    parts = rel_path.replace("\\", "/").split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise TamperDetectedError(f"Traversal segment rejected in path: {rel_path!r}")
        if part.endswith(".") or part.endswith(" "):
            raise TamperDetectedError(f"Trailing dot/space rejected in path segment: {rel_path!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in WINDOWS_RESERVED_NAMES:
            raise TamperDetectedError(f"Reserved Windows device name rejected in path: {rel_path!r}")
    return Path(*parts)
