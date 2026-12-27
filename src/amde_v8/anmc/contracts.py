"""Stdlib-only ANMC specialist contracts mirroring AMF `4.0.0` canonical JSON schema.

Zero `amde.aim_ultra.*` imports and zero eager heavy-ML imports so `CLASSIC`
stays completely isolated. Bidirectional conversion to AMF dataclasses lives in
the lazy `AIM`/`FULL`-only module `amde_v8.anmc.amf_bridge`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from amde_v75.core import ValidationError

SCHEMA_VERSION = "4.0.0"
ANMC_SCHEMA_VERSION = "amde.v8.anmc/1.0"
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

FORBIDDEN_AUTHORITY_KEYS: frozenset[str] = frozenset(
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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def require_non_empty_str(value: Any, name: str, *, max_len: int = 512) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be str, got {type(value).__name__}")
    if value.strip() == "":
        raise ValidationError(f"{name} must be non-empty")
    if len(value) > max_len:
        raise ValidationError(f"{name} length {len(value)} exceeds max_len={max_len}")
    return value


def require_int_not_bool(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValidationError(f"{name}={value} < min_value={min_value}")
    if max_value is not None and value > max_value:
        raise ValidationError(f"{name}={value} > max_value={max_value}")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be finite real, got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    if min_value is not None and fv < min_value:
        raise ValidationError(f"{name}={fv} < min_value={min_value}")
    if max_value is not None and fv > max_value:
        raise ValidationError(f"{name}={fv} > max_value={max_value}")
    return fv


def require_optional_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return require_finite_float(value, name, min_value=min_value, max_value=max_value)


def require_sha256(value: Any, name: str) -> str:
    s = require_non_empty_str(value, name, max_len=64)
    if not _HEX64_RE.match(s):
        raise ValidationError(f"{name} must be 64 lowercase hex characters")
    return s


def _normalize_strict_json_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 64:
        raise ValidationError("JSON nesting depth exceeds 64")
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"Non-finite float rejected in canonical JSON: {value!r}")
        return value
    if isinstance(value, Enum):
        return _normalize_strict_json_value(value.value, depth=depth + 1)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return [_normalize_strict_json_value(item, depth=depth + 1) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k)
            if sk in out:
                raise ValidationError(f"Canonical JSON key collision on {sk!r}")
            out[sk] = _normalize_strict_json_value(v, depth=depth + 1)
        return out
    raise ValidationError(f"Unsupported type in canonical JSON: {type(value).__name__}")


def scan_forbidden_keys(value: Any, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            kn = str(k).strip().lower()
            if kn in FORBIDDEN_PAYLOAD_KEYS:
                raise ValidationError(f"Forbidden payload key {k!r} at {path}")
            scan_forbidden_keys(v, path=f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            scan_forbidden_keys(item, path=f"{path}[{i}]")


def strip_authority_claims(value: Any, *, path: str = "$") -> tuple[Any, list[str]]:
    """Recursively remove forbidden authority-claim keys from untrusted model outputs."""
    blocked: list[str] = []
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if ks.strip().lower() in FORBIDDEN_AUTHORITY_KEYS:
                blocked.append(f"{path}.{ks}")
                continue
            cv, child_blocked = strip_authority_claims(v, path=f"{path}.{ks}")
            cleaned[ks] = cv
            blocked.extend(child_blocked)
        return cleaned, blocked
    if isinstance(value, list):
        out: list[Any] = []
        for i, item in enumerate(value):
            cv, child_blocked = strip_authority_claims(item, path=f"{path}[{i}]")
            out.append(cv)
            blocked.extend(child_blocked)
        return out, blocked
    return value, blocked


def sha256_canonical(value: Any) -> str:
    norm = _normalize_strict_json_value(value)
    scan_forbidden_keys(norm)
    raw = json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CanonicalRecord:
    """Base record matching AMF `4.0.0` RFC-8259 canonical JSON hashing."""

    def to_dict(self) -> dict[str, Any]:
        return _normalize_strict_json_value(asdict(self))

    def canonical_json(self) -> str:
        norm = self.to_dict()
        scan_forbidden_keys(norm)
        return json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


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


class AuthorityRole(str, Enum):
    PROPOSER = "PROPOSER"
    LLM_ADAPTER = "LLM_ADAPTER"
    MODEL_TRAINER = "MODEL_TRAINER"
    CANDIDATE_RUNNER = "CANDIDATE_RUNNER"
    VERIFIER = "VERIFIER"
    HOLDOUT_CUSTODIAN = "HOLDOUT_CUSTODIAN"
    PROMOTION_GATE = "PROMOTION_GATE"


ALLOWED_LIFECYCLE_TRANSITIONS: Mapping[ModelLifecycleState, frozenset[ModelLifecycleState]] = {
    ModelLifecycleState.DISCOVERED: frozenset({ModelLifecycleState.ELIGIBLE, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.ELIGIBLE: frozenset({ModelLifecycleState.EVALUATED, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.EVALUATED: frozenset({ModelLifecycleState.CANDIDATE, ModelLifecycleState.ARCHIVED}),
    ModelLifecycleState.CANDIDATE: frozenset(
        {ModelLifecycleState.QUALIFIED, ModelLifecycleState.DEPRECATED, ModelLifecycleState.ARCHIVED}
    ),
    ModelLifecycleState.QUALIFIED: frozenset(
        {ModelLifecycleState.ACTIVE, ModelLifecycleState.DEPRECATED, ModelLifecycleState.ARCHIVED}
    ),
    ModelLifecycleState.ACTIVE: frozenset({ModelLifecycleState.DEPRECATED, ModelLifecycleState.QUALIFIED}),
    ModelLifecycleState.DEPRECATED: frozenset({ModelLifecycleState.ARCHIVED, ModelLifecycleState.QUALIFIED}),
    ModelLifecycleState.ARCHIVED: frozenset(),
}


class OwnershipClass(str, Enum):
    """Locked 7-class AMDE V8 model ownership taxonomy."""

    OWN_1_AMDE_FOUNDATION = "OWN-1"
    OWN_2_AMDE_META_MODEL = "OWN-2"
    OWN_3_EXTERNAL_FOUNDATION = "OWN-3"
    OWN_4_ADAPTED_OR_PERTASK = "OWN-4"
    OWN_5_DISTILLED = "OWN-5"
    OWN_6_DETERMINISTIC_NATIVE = "OWN-6"
    OWN_7_COMPOSITE_SYSTEM = "OWN-7"


class RuntimeBackend(str, Enum):
    RUST_JSON_TREE = "rust_json_tree"
    NUMPY_JSON = "numpy_json"
    ONNX_CPU = "onnx_cpu"
    TORCH_CPU_ISOLATED = "torch_cpu_isolated"
    PYTHON_FALLBACK = "python_fallback"


@dataclass(frozen=True)
class EvidencePointer(CanonicalRecord):
    artifact_sha256: str
    kind: str
    label: str
    ledger_seq: int | None = None
    ledger_event_sha256: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_sha256(self.artifact_sha256, "artifact_sha256")
        require_non_empty_str(self.kind, "kind", max_len=512)
        require_non_empty_str(self.label, "label", max_len=512)
        if self.ledger_seq is not None:
            require_int_not_bool(self.ledger_seq, "ledger_seq", min_value=1)
        if self.ledger_event_sha256 is not None:
            require_sha256(self.ledger_event_sha256, "ledger_event_sha256")


@dataclass(frozen=True)
class ModelCard(CanonicalRecord):
    """Exact mirror of `amde.aim_ultra.amf.registry.ModelCard` (schema `4.0.0`)."""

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
class SpecialistCard(CanonicalRecord):
    """ANMC specialist descriptor wrapping an AMF-compatible `ModelCard`."""

    card: ModelCard
    ownership_class: OwnershipClass
    required_profile: str  # "classic" | "aim" | "full"
    runtime_backend: RuntimeBackend
    embedding_space_id: str | None = None
    allow_trusted_pytorch_ckpt: bool = False
    fallback_id: str = "deterministic_native"
    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False
    anmc_schema_version: str = ANMC_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.ownership_class, OwnershipClass):
            object.__setattr__(self, "ownership_class", OwnershipClass(self.ownership_class))
        if not isinstance(self.runtime_backend, RuntimeBackend):
            object.__setattr__(self, "runtime_backend", RuntimeBackend(self.runtime_backend))
        if self.required_profile not in ("classic", "aim", "full"):
            raise ValidationError(f"Invalid required_profile: {self.required_profile!r}")
        if not self.advisory_only or self.can_certify or self.can_promote:
            raise ValidationError("ANMC specialists MUST remain advisory_only=True, can_certify=False, can_promote=False")
        if self.embedding_space_id is not None:
            require_non_empty_str(self.embedding_space_id, "embedding_space_id", max_len=256)
        require_non_empty_str(self.fallback_id, "fallback_id", max_len=128)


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
    model_id: str
    acquired: bool
    local_path: str | None
    verified_weight_sha256: str | None
    mode: str
    reason: str
    recorded_at: str = field(default_factory=utc_now_iso)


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


@dataclass(frozen=True)
class DatasetEmbedding(CanonicalRecord):
    """Train-only dataset fingerprint & embedding produced by `SPEC-M1`."""

    fingerprint_64: tuple[float, ...]
    embedding_64: tuple[float, ...]
    ood_mahalanobis: float
    embedding_space_id: str
    source_model_id: str
    source_version: str
    train_only: bool = True

    def __post_init__(self) -> None:
        if not self.train_only:
            raise ValidationError("DatasetEmbedding must be computed strictly on train-only splits")
        if len(self.fingerprint_64) != 64 or len(self.embedding_64) != 64:
            raise ValidationError("DatasetEmbedding requires 64-D fingerprint and 64-D embedding")
        for x in self.fingerprint_64:
            require_finite_float(x, "fingerprint_64")
        for x in self.embedding_64:
            require_finite_float(x, "embedding_64")
        require_finite_float(self.ood_mahalanobis, "ood_mahalanobis", min_value=0.0)
        require_non_empty_str(self.embedding_space_id, "embedding_space_id", max_len=256)


@dataclass(frozen=True)
class ResourceForecast(CanonicalRecord):
    candidate_id: str
    wall_ms_p50: float
    wall_ms_p90: float
    rss_mib_p50: float
    rss_mib_p90: float
    rss_mib_p95: float
    vram_mib_p95: float = 0.0
    recommended_batch_size: int = 1
    recommended_threads: int = 2
    oom_risk_prob: float = 0.0
    source: str = "heuristic_fallback"

    def __post_init__(self) -> None:
        require_non_empty_str(self.candidate_id, "candidate_id", max_len=128)
        for name in ("wall_ms_p50", "wall_ms_p90", "rss_mib_p50", "rss_mib_p90", "rss_mib_p95", "vram_mib_p95"):
            require_finite_float(getattr(self, name), name, min_value=0.0)
        require_int_not_bool(self.recommended_batch_size, "recommended_batch_size", min_value=1)
        require_int_not_bool(self.recommended_threads, "recommended_threads", min_value=1)
        require_finite_float(self.oom_risk_prob, "oom_risk_prob", min_value=0.0, max_value=1.0)


@dataclass(frozen=True)
class SpecialistRequest:
    request_id: str
    model_id: str
    task: str
    payload: Mapping[str, Any]
    budget_ms: float = 5000.0
    embedding_space_id: str | None = None
    allow_auto_download: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.request_id, "request_id", max_len=128)
        require_non_empty_str(self.model_id, "model_id", max_len=128)
        require_non_empty_str(self.task, "task", max_len=128)
        require_finite_float(self.budget_ms, "budget_ms", min_value=0.0)
        if self.allow_auto_download:
            raise ValidationError("ANMC runtime forbids allow_auto_download=True; fetch weights via explicit prep CLI")


@dataclass(frozen=True)
class SpecialistResponse:
    request_id: str
    model_id: str
    model_version: str
    status: str  # "OK" | "FALLBACK" | "ABSTAINED" | "TIMEOUT" | "ERROR"
    outputs: dict[str, Any]
    elapsed_ms: float
    used_fallback: bool = False
    fallback_reason: str | None = None
    embedding_space_id: str | None = None
    blocked_authority_keys: tuple[str, ...] = ()
    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False

    def __post_init__(self) -> None:
        if self.status not in ("OK", "FALLBACK", "ABSTAINED", "TIMEOUT", "ERROR"):
            raise ValidationError(f"Invalid SpecialistResponse status: {self.status!r}")
        require_finite_float(self.elapsed_ms, "elapsed_ms", min_value=0.0)
        if not self.advisory_only or self.can_certify or self.can_promote:
            raise ValidationError("SpecialistResponse cannot hold certification or promotion authority")


def assert_compatible_embedding_spaces(space_a: str | None, space_b: str | None) -> None:
    """Reject cosine/similarity operations across unaligned or unknown embedding spaces."""
    if not space_a or not space_b:
        raise ValidationError("Cross-embedding comparison requires explicit non-empty embedding_space_id on both tensors")
    if space_a != space_b:
        raise ValidationError(
            f"Incompatible embedding spaces rejected: {space_a!r} != {space_b!r}; "
            "use supervised projection (SPEC-FUSION) instead of unaligned similarity"
        )
