"""AMF Model Specialization (`MM-002`), Compression (`MM-003`), & Phase F Readiness Gate.

Hard architectural & honesty invariants:
1. Lazy ML framework imports ONLY: `torch`, `safetensors`, `transformers`, `peft`, and
   `bitsandbytes` are NEVER imported at module import time.
2. Hardware honesty: Pascal `sm_61` (Quadro P2000) and Turing `sm_75` (NVIDIA T4) MUST
   enforce `allow_bf16=False`. FP16/FP32/INT8/INT4 only; never pool dual-T4 VRAM.
3. Provenance honesty: Open-weight catalog candidates NEVER fabricate `weight_sha256` or
   `tokenizer_sha256` (remain `None` until locally verified on disk). Offline smoke runs
   use `MicroCausalLM` strictly labeled `ModelProvenanceKind.FIXTURE_SIMULATED`.
4. Zero pickle deserialization: checkpoints use `safetensors` + `checkpoint_manifest.json`
   with symlink-checked atomic writes (`mkstemp` + `fsync` + `os.replace`) and pre-load
   SHA-256 + `safe_open` structural verification raising `TamperDetectedError` on mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import struct
import tempfile
import time
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

import numpy as np

from ..contracts import (
    AuthorityRole,
    CandidateDivergenceError,
    CanonicalRecord,
    ContractValidationError,
    EvidencePointer,
    ModelLifecycleState,
    ModelProvenanceKind,
    ProvenanceError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
if TYPE_CHECKING:
    from ..corpus import CorpusManifest, CorpusRecord
from ..artifacts import ArtifactStore
from ..ir import (
    canonicalize_program,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
)
from ..ledger_wal import WalEventLedger
from ..resource_v2 import (
    GpuDeviceBudget,
    MemoryReport,
    ResourceControllerV2,
    ResourceProfile,
    collect_memory_report,
    profile_dev_workstation,
)
from .benchmark import (
    AMDEBenchmarkSuite,
    BenchmarkTask,
    ModelBenchmarkReport,
    ModelOutput,
    build_default_amde_benchmark_suite,
    build_expanded_amde_benchmark_suite,
    resolve_cuda_dtype_policy,
    validate_local_model_path,
)
from .lifecycle import ModelLifecycleController
from .optimization import (
    OptimizationExperimentConfig,
    OptimizationExperimentRecord,
    OptimizationLab,
    OptimizationMethod,
    WeightTransformMetrics,
    evaluate_interaction_risks,
    prune_weights_numpy,
    quantize_weights_numpy,
)
from .registry import LicensePolicy, ModelCard, ModelRegistry

_SAFETENSORS_HEADER_LIMIT = 64 * 1024 * 1024
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_UNSAFE_PICKLE_EXTS: frozenset[str] = frozenset({".pt", ".pth", ".pkl", ".pickle", ".joblib", ".bin", ".ckpt"})
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


# ---------------------------------------------------------------------------
# Path safety & atomic file primitives
# ---------------------------------------------------------------------------


def _validate_safe_path(path: str | Path, *, allow_existing_dir: bool = True) -> Path:
    """Validate path against control chars, traversal, Windows device names, and ancestor/leaf symlinks."""
    raw = str(path)
    if not raw.strip():
        raise ContractValidationError("Path must be non-empty")
    if "\x00" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ContractValidationError(f"Control character rejected in path: {raw!r}")
    if raw.startswith("-"):
        raise ContractValidationError(f"Leading dash rejected in path: {raw!r}")

    target = Path(path)
    parts = target.parts[1:] if target.is_absolute() and target.anchor else target.parts
    if target.is_absolute() and target.anchor:
        anchor_p = Path(target.anchor)
        if anchor_p.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at root anchor: {anchor_p}")
    for part in parts:
        if part in ("", ".", ".."):
            raise ContractValidationError(f"Traversal segment rejected in path: {raw!r}")
        if part.endswith(".") or part.endswith(" "):
            raise ContractValidationError(f"Trailing dot or space rejected in path: {raw!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise ContractValidationError(f"Reserved Windows device name rejected in path: {raw!r}")

    cur = target
    while True:
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at path: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent

    if not allow_existing_dir and target.is_dir():
        raise ContractValidationError(f"Expected file path, got directory: {target}")
    return target


def _atomic_write_bytes(target_path: str | Path, data: bytes) -> str:
    """Symlink-checked atomic file write via mkstemp + fsync + os.replace returning SHA-256."""
    target = _validate_safe_path(target_path, allow_existing_dir=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_amf_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_file(target)


def _atomic_write_text(target_path: str | Path, text: str) -> str:
    return _atomic_write_bytes(target_path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Open-weight base model catalog (zero fabricated SHA-256 hashes!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaseModelCandidate(CanonicalRecord):
    """Permissive open-weight base model catalog entry with honest unverified hashes."""

    model_id: str
    family: str
    architecture: str
    version: str
    source_provider: str
    artifact_ref: str
    license_id: str
    parameter_count: int
    context_length: int
    estimated_fp16_vram_mib: float
    estimated_int4_vram_mib: float
    estimated_ram_mib: float
    target_profiles: tuple[str, ...]
    permitted_usage: tuple[str, ...] = ("research", "evaluation")
    supported_hardware: tuple[str, ...] = ("cpu", "cuda_sm61", "cuda_sm75")
    supported_runtimes: tuple[str, ...] = ("transformers", "pytorch")
    allow_bf16_on_t4: bool = False
    weight_sha256: str | None = None
    tokenizer_sha256: str | None = None
    notes: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", max_len=128)
        require_non_empty_str(self.family, "family", max_len=128)
        require_non_empty_str(self.architecture, "architecture", max_len=128)
        require_non_empty_str(self.license_id, "license_id", max_len=64)
        require_int_not_bool(self.parameter_count, "parameter_count", min_value=1)
        require_int_not_bool(self.context_length, "context_length", min_value=1)
        require_finite_float(self.estimated_fp16_vram_mib, "estimated_fp16_vram_mib", min_value=1.0)
        require_finite_float(self.estimated_int4_vram_mib, "estimated_int4_vram_mib", min_value=1.0)
        require_finite_float(self.estimated_ram_mib, "estimated_ram_mib", min_value=1.0)
        if self.weight_sha256 is not None:
            require_sha256(self.weight_sha256, "weight_sha256")
        if self.tokenizer_sha256 is not None:
            require_sha256(self.tokenizer_sha256, "tokenizer_sha256")

    def to_model_card(
        self,
        *,
        weight_sha256: str | None = None,
        tokenizer_sha256: str | None = None,
        artifact_ref: str | None = None,
        quantization_format: str = "fp16",
    ) -> ModelCard:
        return ModelCard(
            model_id=self.model_id,
            family=self.family,
            architecture=self.architecture,
            version=self.version,
            source_provider=self.source_provider,
            artifact_ref=artifact_ref or self.artifact_ref,
            license_id=self.license_id,
            permitted_usage=self.permitted_usage,
            provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
            weight_sha256=weight_sha256 if weight_sha256 is not None else self.weight_sha256,
            tokenizer_sha256=tokenizer_sha256 if tokenizer_sha256 is not None else self.tokenizer_sha256,
            parameter_count=self.parameter_count,
            context_length=self.context_length,
            capabilities=(
                "typed_algir_proposal",
                "algorithm_reasoning",
                "structured_output_validity",
                "tool_calling_orchestration",
            ),
            supported_hardware=self.supported_hardware,
            supported_runtimes=self.supported_runtimes,
            quantization_format=quantization_format,
            estimated_ram_mib=self.estimated_ram_mib,
            known_limitations=(
                "Requires local disk weight_sha256 and tokenizer_sha256 verification before Phase F training",
                "allow_bf16=False on sm_61 (P2000) and sm_75 (T4)",
            ),
        )


BASE_MODEL_CANDIDATES: tuple[BaseModelCandidate, ...] = (
    BaseModelCandidate(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        family="smollm2",
        architecture="llama_causal_lm",
        version="1.0.0",
        source_provider="huggingface_open_weight",
        artifact_ref="hf://HuggingFaceTB/SmolLM2-360M-Instruct",
        license_id="apache-2.0",
        parameter_count=360_000_000,
        context_length=8192,
        estimated_fp16_vram_mib=960.0,
        estimated_int4_vram_mib=420.0,
        estimated_ram_mib=1100.0,
        target_profiles=("dev_p2000_smoke", "kaggle_t4"),
        notes="Fits 4 GiB P2000 sm_61 FP16 smoke and 16 GiB T4 sm_75 fast iteration; allow_bf16=False.",
    ),
    BaseModelCandidate(
        model_id="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        family="qwen2.5_coder",
        architecture="qwen2_causal_lm",
        version="2.5.0",
        source_provider="huggingface_open_weight",
        artifact_ref="hf://Qwen/Qwen2.5-Coder-0.5B-Instruct",
        license_id="apache-2.0",
        parameter_count=494_000_000,
        context_length=32768,
        estimated_fp16_vram_mib=1350.0,
        estimated_int4_vram_mib=620.0,
        estimated_ram_mib=1536.0,
        target_profiles=("dev_p2000_smoke", "kaggle_t4"),
        notes="Code/JSON-oriented 0.5B Apache-2.0 candidate for P2000 smoke & T4 baselines; allow_bf16=False.",
    ),
    BaseModelCandidate(
        model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        family="qwen2.5_coder",
        architecture="qwen2_causal_lm",
        version="2.5.0",
        source_provider="huggingface_open_weight",
        artifact_ref="hf://Qwen/Qwen2.5-Coder-1.5B-Instruct",
        license_id="apache-2.0",
        parameter_count=1_540_000_000,
        context_length=32768,
        estimated_fp16_vram_mib=3600.0,
        estimated_int4_vram_mib=1550.0,
        estimated_ram_mib=3840.0,
        target_profiles=("kaggle_t4",),
        notes="Primary single-T4 (16 GiB sm_75, <=14 GiB budget) LoRA/QLoRA candidate; allow_bf16=False.",
    ),
    BaseModelCandidate(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        family="smollm2",
        architecture="llama_causal_lm",
        version="1.0.0",
        source_provider="huggingface_open_weight",
        artifact_ref="hf://HuggingFaceTB/SmolLM2-1.7B-Instruct",
        license_id="apache-2.0",
        parameter_count=1_710_000_000,
        context_length=8192,
        estimated_fp16_vram_mib=3900.0,
        estimated_int4_vram_mib=1700.0,
        estimated_ram_mib=4096.0,
        target_profiles=("kaggle_t4",),
        notes="Compact 1.7B Apache-2.0 candidate for single-T4 sm_75 FP16/QLoRA; allow_bf16=False.",
    ),
)


def recommend_base_models(
    *,
    target_profile: str = "kaggle_t4",
    max_vram_mib: float | None = None,
    license_policy: LicensePolicy | None = None,
    include_quantized_fit: bool = True,
) -> list[BaseModelCandidate]:
    """Filter open-weight candidates by permissive license and single-GPU VRAM budget."""
    pol = license_policy or LicensePolicy()
    allowed_lic = {lic.strip().lower() for lic in pol.allowed_licenses}
    if max_vram_mib is None:
        vram_cap = 3584.0 if target_profile == "dev_p2000_smoke" else 14336.0
    else:
        vram_cap = require_finite_float(max_vram_mib, "max_vram_mib", min_value=64.0)

    matches: list[BaseModelCandidate] = []
    for cand in BASE_MODEL_CANDIDATES:
        if cand.license_id.strip().lower() not in allowed_lic:
            continue
        if any(tag not in cand.permitted_usage for tag in pol.required_usage_tags):
            continue
        if target_profile and target_profile not in cand.target_profiles:
            continue
        needed_vram = cand.estimated_int4_vram_mib if include_quantized_fit else cand.estimated_fp16_vram_mib
        if needed_vram <= vram_cap:
            matches.append(cand)
    return sorted(matches, key=lambda c: (c.estimated_fp16_vram_mib, c.model_id))


# ---------------------------------------------------------------------------
# Phase F Readiness Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseFReadinessReport(CanonicalRecord):
    """Mandatory pre-training readiness verdict across license, provenance, corpus, hardware, and rollback."""

    ready: bool
    gate_status: str
    model_id: str
    provenance_kind: ModelProvenanceKind
    license_ok: bool
    provenance_ok: bool
    corpus_ok: bool
    hardware_ok: bool
    eval_harness_ok: bool
    rollback_slot_ok: bool
    allow_bf16: bool
    resolved_dtype: str
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    checked_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


def check_phase_f_readiness(
    registry: ModelRegistry,
    model_id: str,
    *,
    corpus_manifest: CorpusManifest | None,
    eval_suite: AMDEBenchmarkSuite | None,
    lifecycle: ModelLifecycleController | None,
    rollback_slot: str | None = "algir_proposer",
    license_policy: LicensePolicy | None = None,
    resource_profile: ResourceProfile | None = None,
    device_type: str = "cpu",
    compute_capability: tuple[int, int] | None = None,
    requested_dtype: str = "auto",
    allow_bf16: bool | None = None,
    allow_fixture_for_smoke: bool = False,
) -> PhaseFReadinessReport:
    """Verify all 5 Phase F prerequisites before executing model specialization."""
    pol = license_policy or registry.license_policy
    card = registry.get(model_id)
    is_fixture = card.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED
    reasons: list[str] = []
    warnings: list[str] = []

    # 1. LicensePolicy & cost check (with optional relaxed hardware/RAM probe handled below)
    elig = registry.check_eligibility(model_id, policy=pol, raise_on_failure=False)
    license_ok = elig.license_ok and elig.cost_ok
    if not elig.license_ok:
        reasons.extend(r for r in elig.reasons if "license" in r or "usage" in r)
    if not elig.cost_ok:
        reasons.extend(r for r in elig.reasons if "remote" in r or "cost" in r)

    # 2. Provenance: pinned weight_sha256 & tokenizer_sha256 (or explicit fixture smoke override)
    provenance_ok = True
    if is_fixture:
        if not allow_fixture_for_smoke:
            provenance_ok = False
            reasons.append("fixture_model_requires_allow_fixture_for_smoke=True")
        elif card.weight_sha256 is None:
            warnings.append("fixture_smoke_without_pinned_weight_sha256")
    else:
        if card.weight_sha256 is None:
            provenance_ok = False
            reasons.append("missing_pinned_weight_sha256")
        if card.tokenizer_sha256 is None:
            provenance_ok = False
            reasons.append("missing_pinned_tokenizer_sha256")

    # 3. DATA-002 CorpusManifest check
    from ..corpus import CorpusManifest

    corpus_ok = True
    if corpus_manifest is None or not isinstance(corpus_manifest, CorpusManifest):
        corpus_ok = False
        reasons.append("missing_corpus_manifest")
    else:
        integrity_fn = getattr(corpus_manifest, "verify_integrity", None)
        if callable(integrity_fn):
            try:
                if not integrity_fn():
                    corpus_ok = False
                    reasons.append("corpus_manifest_sha256_mismatch")
            except Exception as exc:
                corpus_ok = False
                reasons.append(f"corpus_manifest_integrity_error:{exc}")
        if not corpus_manifest.leakage_audit_passed:
            corpus_ok = False
            reasons.append("corpus_leakage_audit_failed")
        if corpus_manifest.overlap_count != 0:
            corpus_ok = False
            reasons.append(f"corpus_eval_overlap_nonzero:{corpus_manifest.overlap_count}")
        if int(corpus_manifest.split_counts.get("train", 0)) <= 0:
            corpus_ok = False
            reasons.append("corpus_empty_train_split")
        if int(corpus_manifest.split_counts.get("validation", 0)) <= 0:
            corpus_ok = False
            reasons.append("corpus_empty_validation_split")
        if int(corpus_manifest.split_counts.get("heldout_test", 0)) <= 0:
            corpus_ok = False
            reasons.append("corpus_empty_heldout_split")

    # 4. Hardware / dtype feasibility (allow_bf16=False on sm_61 / sm_75, RAM/VRAM check)
    hardware_ok = True
    resolved_dtype = "float32"
    eff_allow_bf16 = False
    try:
        resolved_dtype, eff_allow_bf16 = resolve_cuda_dtype_policy(
            requested_dtype,
            device_type=device_type,
            compute_capability=compute_capability,
            allow_bf16=allow_bf16,
        )
    except ContractValidationError as exc:
        hardware_ok = False
        reasons.append(f"dtype_policy_rejected:{exc}")

    if compute_capability is not None:
        sm = int(compute_capability[0]) * 10 + int(compute_capability[1])
        if sm in (61, 75) and eff_allow_bf16:
            hardware_ok = False
            reasons.append(f"bf16_forbidden_on_sm_{sm}")
        if sm == 61 and not is_fixture:
            warnings.append("pascal_sm61_dev_smoke_only_not_t4_qualified")

    if resource_profile is not None:
        if resource_profile.gpu_devices:
            for gdev in resource_profile.gpu_devices:
                if gdev.allow_bf16 and compute_capability is not None and (int(compute_capability[0]) * 10 + int(compute_capability[1])) in (61, 75):
                    hardware_ok = False
                    reasons.append(f"gpu_device_{gdev.device_index}_allow_bf16_must_be_false")
            max_single_gpu_usable = max(g.usable_vram_mib for g in resource_profile.gpu_devices)
            if max_single_gpu_usable <= 0.0:
                hardware_ok = False
                reasons.append("zero_usable_gpu_vram")
            elif card.estimated_ram_mib is not None and card.estimated_ram_mib > max_single_gpu_usable:
                # Check if single GPU usable <= 14 GiB constraint is exceeded by estimated footprint
                hardware_ok = False
                reasons.append(
                    f"model_footprint_exceeds_single_gpu_usable_vram:{card.estimated_ram_mib}>{max_single_gpu_usable}"
                )
        else:
            host_mib = float(resource_profile.max_host_memory_bytes) / (1024.0 * 1024.0)
            if card.estimated_ram_mib is not None and card.estimated_ram_mib > host_mib:
                hardware_ok = False
                reasons.append(f"model_ram_exceeds_host_profile:{card.estimated_ram_mib}>{host_mib:.1f}")
    elif not elig.hardware_ok:
        hardware_ok = False
        reasons.extend(r for r in elig.reasons if "hardware" in r or "ram" in r)

    # 5. Separate eval harness + rollback slot
    eval_harness_ok = True
    if eval_suite is None or not isinstance(eval_suite, AMDEBenchmarkSuite):
        eval_harness_ok = False
        reasons.append("missing_eval_suite")
    elif not any(t.is_heldout for t in eval_suite.tasks):
        eval_harness_ok = False
        reasons.append("eval_suite_missing_heldout_split")

    rollback_slot_ok = True
    if lifecycle is None or not isinstance(lifecycle, ModelLifecycleController):
        rollback_slot_ok = False
        reasons.append("missing_lifecycle_controller")
    elif not isinstance(rollback_slot, str) or not rollback_slot.strip():
        rollback_slot_ok = False
        reasons.append("missing_rollback_slot")
    else:
        active_id = lifecycle.active_model(rollback_slot)
        if active_id is not None:
            try:
                if lifecycle.state_of(active_id) == ModelLifecycleState.ARCHIVED:
                    rollback_slot_ok = False
                    reasons.append(f"rollback_slot_active_model_archived:{active_id}")
                rb_elig = registry.check_eligibility(active_id, policy=pol, raise_on_failure=False)
                if not rb_elig.eligible:
                    rollback_slot_ok = False
                    reasons.append(f"rollback_slot_model_ineligible:{active_id}")
            except Exception as exc:
                rollback_slot_ok = False
                reasons.append(f"rollback_slot_invalid:{exc}")

    ready = license_ok and provenance_ok and corpus_ok and hardware_ok and eval_harness_ok and rollback_slot_ok
    return PhaseFReadinessReport(
        ready=ready,
        gate_status="GO" if ready else "BLOCKED",
        model_id=model_id,
        provenance_kind=card.provenance_kind,
        license_ok=license_ok,
        provenance_ok=provenance_ok,
        corpus_ok=corpus_ok,
        hardware_ok=hardware_ok,
        eval_harness_ok=eval_harness_ok,
        rollback_slot_ok=rollback_slot_ok,
        allow_bf16=eff_allow_bf16,
        resolved_dtype=resolved_dtype,
        blocking_reasons=tuple(dict.fromkeys(reasons)),
        warnings=tuple(dict.fromkeys(warnings)),
    )


# ---------------------------------------------------------------------------
# SafeTensors checkpointing & tamper-resistant resume (zero pickle!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointManifest(CanonicalRecord):
    """Tamper-evident manifest sidecar for atomic `safetensors` checkpoints."""

    model_id: str
    weights_filename: str
    weights_sha256: str
    config_sha256: str
    step: int
    loss: float
    seed: int
    provenance_kind: ModelProvenanceKind
    tensor_count: int
    tensor_names: tuple[str, ...]
    checkpoint_sha256: str
    extra_metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", max_len=128)
        require_non_empty_str(self.weights_filename, "weights_filename", max_len=128)
        require_sha256(self.weights_sha256, "weights_sha256")
        require_sha256(self.config_sha256, "config_sha256")
        require_int_not_bool(self.step, "step", min_value=0)
        require_finite_float(self.loss, "loss")
        require_int_not_bool(self.seed, "seed", min_value=0)
        if not isinstance(self.provenance_kind, ModelProvenanceKind):
            object.__setattr__(self, "provenance_kind", ModelProvenanceKind(self.provenance_kind))
        require_int_not_bool(self.tensor_count, "tensor_count", min_value=0)
        require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        object.__setattr__(self, "extra_metadata", dict(self.extra_metadata))

    @staticmethod
    def compute_digest(body: Mapping[str, Any]) -> str:
        return sha256_canonical(dict(body))


def _inspect_safetensors_binary(path: Path) -> dict[str, Any]:
    """Validate safetensors binary header, bounds, dtypes, and non-overlapping offsets (zero pickle)."""
    size = path.stat().st_size
    if size < 8:
        raise TamperDetectedError(f"Truncated safetensors file ({size} bytes): {path}")
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _SAFETENSORS_HEADER_LIMIT or 8 + header_len > size:
            raise TamperDetectedError(
                f"Invalid safetensors header_len={header_len} for size={size} in {path}"
            )
        header_bytes = fh.read(header_len)

    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
        header = strict_json_loads(header_text, max_bytes=_SAFETENSORS_HEADER_LIMIT, check_forbidden_keys=False)
    except Exception as exc:
        raise TamperDetectedError(f"Corrupt safetensors header JSON in {path}: {exc}") from exc
    if not isinstance(header, Mapping):
        raise TamperDetectedError(f"Safetensors header is not a JSON object in {path}")

    data_len = size - 8 - header_len
    ranges: list[tuple[int, int, str]] = []
    dtypes: dict[str, int] = {}
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    for name, info in sorted(tensors.items()):
        if not isinstance(name, str) or not name.strip() or not isinstance(info, Mapping):
            raise TamperDetectedError(f"Invalid tensor entry {name!r} in {path}")
        dt = info.get("dtype")
        if not isinstance(dt, str) or dt not in _SAFETENSORS_DTYPE_BYTES:
            raise TamperDetectedError(f"Unsupported tensor dtype {dt!r} for {name!r} in {path}")
        shape = info.get("shape")
        if not isinstance(shape, list):
            raise TamperDetectedError(f"Invalid shape for {name!r} in {path}")
        elem_count = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise TamperDetectedError(f"Invalid dimension {dim!r} for {name!r} in {path}")
            elem_count *= dim
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offsets)
        ):
            raise TamperDetectedError(f"Invalid data_offsets for {name!r} in {path}")
        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > data_len:
            raise TamperDetectedError(f"Out-of-bounds data_offsets [{start}, {end}] > {data_len} for {name!r}")
        expected_bytes = elem_count * _SAFETENSORS_DTYPE_BYTES[dt]
        if (end - start) != expected_bytes:
            raise TamperDetectedError(
                f"Byte length mismatch for {name!r}: expected={expected_bytes}, actual={end - start}"
            )
        dtypes[dt] = dtypes.get(dt, 0) + 1
        ranges.append((start, end, name))

    ranges.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(ranges)):
        if ranges[idx][0] < ranges[idx - 1][1]:
            raise TamperDetectedError(
                f"Overlapping safetensors offsets: {ranges[idx - 1][2]} / {ranges[idx][2]}"
            )
    return {
        "tensor_count": len(tensors),
        "tensor_names": tuple(sorted(tensors.keys())),
        "dtypes": dtypes,
        "size_bytes": size,
    }


def verify_safetensors_artifact(
    artifact_path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify `.safetensors` file safety, SHA-256 digest, binary header, and `safe_open` integrity."""
    path = _validate_safe_path(artifact_path, allow_existing_dir=False)
    if path.suffix.lower() in _UNSAFE_PICKLE_EXTS:
        raise TamperDetectedError(f"Unsafe pickle checkpoint extension rejected: {path.name}")
    if path.suffix.lower() != ".safetensors":
        raise TamperDetectedError(f"Only .safetensors checkpoints are permitted, got {path.name!r}")
    if not path.is_file():
        raise TamperDetectedError(f"Safetensors file does not exist: {path}")

    actual_sha = sha256_file(path)
    if expected_sha256 is not None:
        exp = require_sha256(expected_sha256, "expected_sha256")
        if actual_sha != exp:
            raise TamperDetectedError(
                f"Safetensors SHA-256 mismatch for {path}: expected={exp} != actual={actual_sha}"
            )

    header_info = _inspect_safetensors_binary(path)

    from safetensors import safe_open  # Lazy import ONLY!

    opened_keys: list[str] = []
    try:
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            opened_keys = sorted(fh.keys())
            for k in opened_keys:
                _ = fh.get_slice(k).get_shape()
    except Exception as exc:
        raise TamperDetectedError(f"safetensors.safe_open structural check failed for {path}: {exc}") from exc

    if tuple(opened_keys) != header_info["tensor_names"]:
        raise TamperDetectedError(f"safetensors key list mismatch in {path}")

    return {
        "ok": True,
        "path": str(path),
        "sha256": actual_sha,
        "tensor_count": len(opened_keys),
        "tensor_names": opened_keys,
        "dtypes": header_info["dtypes"],
        "size_bytes": header_info["size_bytes"],
        "unsafe_pickle": False,
    }


def _model_state_dict_cpu_cloned(model: Any) -> dict[str, Any]:
    """Detach, move to CPU, make contiguous, and clone to prevent safetensors shared-storage errors."""
    raw = model.state_dict()
    return {str(k): v.detach().cpu().contiguous().clone() for k, v in sorted(raw.items())}


def _compute_state_dict_safetensors_sha256(model: Any) -> str:
    """Compute deterministic safetensors byte SHA-256 without pickle."""
    from safetensors.torch import save as st_save  # Lazy import ONLY!

    tensors = _model_state_dict_cpu_cloned(model)
    raw_bytes = st_save(tensors, metadata={"format": "pt"})
    return sha256_bytes(raw_bytes)


def save_safetensors_checkpoint(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    model_id: str = "amde-model",
    step: int = 0,
    loss: float = 0.0,
    seed: int = 42,
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED,
    config_dict: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> CheckpointManifest:
    """Atomically write `model.safetensors` + `checkpoint_manifest.json` with SHA-256 digests."""
    from safetensors.torch import save as st_save  # Lazy import ONLY!

    ckpt_dir = _validate_safe_path(checkpoint_dir, allow_existing_dir=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    require_non_empty_str(model_id, "model_id", max_len=128)
    require_int_not_bool(step, "step", min_value=0)
    require_finite_float(loss, "loss")
    require_int_not_bool(seed, "seed", min_value=0)

    tensors = _model_state_dict_cpu_cloned(model)
    weights_path = _validate_safe_path(ckpt_dir / "model.safetensors", allow_existing_dir=False)
    raw_bytes = st_save(tensors, metadata={"format": "pt", "model_id": model_id})
    weights_sha = _atomic_write_bytes(weights_path, raw_bytes)
    cfg_sha = sha256_canonical(dict(config_dict or {}))
    created_at = utc_now_iso()
    tensor_names = tuple(sorted(tensors.keys()))
    extra = dict(extra_metadata or {})
    raw_lineage = tuple(getattr(model, "_amde_optimization_lineage", ()))
    if raw_lineage and "optimization_lineage" not in extra:
        extra["optimization_lineage"] = [
            m.value if isinstance(m, OptimizationMethod) else str(OptimizationMethod(m).value)
            for m in raw_lineage
        ]
    manifest_body = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "weights_filename": "model.safetensors",
        "weights_sha256": weights_sha,
        "config_sha256": cfg_sha,
        "step": int(step),
        "loss": float(loss),
        "seed": int(seed),
        "provenance_kind": provenance_kind.value,
        "tensor_count": len(tensor_names),
        "tensor_names": list(tensor_names),
        "extra_metadata": extra,
        "created_at": created_at,
    }
    ckpt_sha = CheckpointManifest.compute_digest(manifest_body)
    manifest = CheckpointManifest(
        model_id=model_id,
        weights_filename="model.safetensors",
        weights_sha256=weights_sha,
        config_sha256=cfg_sha,
        step=int(step),
        loss=float(loss),
        seed=int(seed),
        provenance_kind=provenance_kind,
        tensor_count=len(tensor_names),
        tensor_names=tensor_names,
        checkpoint_sha256=ckpt_sha,
        extra_metadata=extra,
        created_at=created_at,
    )
    _atomic_write_text(ckpt_dir / "checkpoint_manifest.json", strict_canonical_json(manifest.to_dict()) + "\n")
    return manifest


def load_and_verify_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model: Any | None = None,
    expected_weights_sha256: str | None = None,
    expected_config_sha256: str | None = None,
    strict: bool = True,
) -> tuple[CheckpointManifest, dict[str, Any]]:
    """Verify manifest + safetensors SHA-256 + `safe_open` integrity BEFORE loading weights."""
    ckpt_dir = _validate_safe_path(checkpoint_dir, allow_existing_dir=True)
    if not ckpt_dir.is_dir():
        raise TamperDetectedError(f"Checkpoint directory not found: {ckpt_dir}")

    manifest_path = _validate_safe_path(ckpt_dir / "checkpoint_manifest.json", allow_existing_dir=False)
    if not manifest_path.is_file():
        raise TamperDetectedError(f"Missing checkpoint_manifest.json in {ckpt_dir}")

    try:
        raw_manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TamperDetectedError(f"Corrupt checkpoint_manifest.json in {ckpt_dir}: {exc}") from exc
    if not isinstance(raw_manifest, Mapping):
        raise TamperDetectedError("checkpoint_manifest.json must be a JSON object")

    recorded_ckpt_sha = raw_manifest.get("checkpoint_sha256")
    if not isinstance(recorded_ckpt_sha, str):
        raise TamperDetectedError("checkpoint_manifest.json missing checkpoint_sha256")

    body_to_hash = {k: v for k, v in raw_manifest.items() if k != "checkpoint_sha256"}
    recomputed_ckpt_sha = CheckpointManifest.compute_digest(body_to_hash)
    if recorded_ckpt_sha != recomputed_ckpt_sha:
        raise TamperDetectedError(
            f"Checkpoint manifest tampered: recorded={recorded_ckpt_sha} != recomputed={recomputed_ckpt_sha}"
        )

    try:
        manifest = CheckpointManifest(
            model_id=str(raw_manifest["model_id"]),
            weights_filename=str(raw_manifest["weights_filename"]),
            weights_sha256=str(raw_manifest["weights_sha256"]),
            config_sha256=str(raw_manifest["config_sha256"]),
            step=int(raw_manifest["step"]),
            loss=float(raw_manifest["loss"]),
            seed=int(raw_manifest["seed"]),
            provenance_kind=ModelProvenanceKind(str(raw_manifest["provenance_kind"])),
            tensor_count=int(raw_manifest["tensor_count"]),
            tensor_names=tuple(str(x) for x in raw_manifest["tensor_names"]),
            checkpoint_sha256=recorded_ckpt_sha,
            extra_metadata=dict(raw_manifest.get("extra_metadata") or {}),
            created_at=str(raw_manifest["created_at"]),
            schema_version=str(raw_manifest.get("schema_version") or SCHEMA_VERSION),
        )
    except Exception as exc:
        raise TamperDetectedError(f"Invalid CheckpointManifest fields: {exc}") from exc

    if expected_weights_sha256 is not None and manifest.weights_sha256 != expected_weights_sha256:
        raise TamperDetectedError(
            f"Expected weights_sha256={expected_weights_sha256} != manifest={manifest.weights_sha256}"
        )
    if expected_config_sha256 is not None and manifest.config_sha256 != expected_config_sha256:
        raise TamperDetectedError(
            f"Expected config_sha256={expected_config_sha256} != manifest={manifest.config_sha256}"
        )

    if "/" in manifest.weights_filename or "\\" in manifest.weights_filename or ".." in manifest.weights_filename:
        raise TamperDetectedError(f"Unsafe weights_filename in manifest: {manifest.weights_filename!r}")
    weights_path = ckpt_dir / manifest.weights_filename
    ver = verify_safetensors_artifact(weights_path, expected_sha256=manifest.weights_sha256)
    if tuple(ver["tensor_names"]) != tuple(sorted(manifest.tensor_names)):
        raise TamperDetectedError("Manifest tensor_names mismatch against safetensors file")

    from safetensors import safe_open  # Lazy import ONLY!

    state_dict: dict[str, Any] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as fh:
        for name in fh.keys():
            state_dict[name] = fh.get_tensor(name)

    if model is not None:
        model.load_state_dict(state_dict, strict=strict)
        raw_lin = manifest.extra_metadata.get("optimization_lineage")
        if isinstance(raw_lin, (list, tuple)) and raw_lin:
            try:
                restored_lineage = tuple(OptimizationMethod(str(item)) for item in raw_lin)
            except Exception as exc:
                raise TamperDetectedError(f"Invalid optimization_lineage in checkpoint manifest: {exc}") from exc
            setattr(model, "_amde_optimization_lineage", restored_lineage)
    return manifest, state_dict


# ---------------------------------------------------------------------------
# Lazy PyTorch classes: LoRALinear & MicroCausalLM (zero top-level torch import!)
# ---------------------------------------------------------------------------


class _LazyTorchClassMeta(type):
    """Allows `isinstance(obj, LoRALinear)` & `LoRALinear(...)` with lazy `torch` import."""

    def __instancecheck__(cls, instance: Any) -> bool:
        real_cls = cls._resolve_real_cls(create_if_needed=False)
        return real_cls is not None and isinstance(instance, real_cls)


_REAL_LORA_LINEAR_CLS: type[Any] | None = None
_REAL_MICRO_CAUSAL_LM_CLS: type[Any] | None = None


def _get_real_lora_linear_cls() -> type[Any]:
    global _REAL_LORA_LINEAR_CLS
    if _REAL_LORA_LINEAR_CLS is not None:
        return _REAL_LORA_LINEAR_CLS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _LoRALinearImpl(nn.Module):
        """Pure-PyTorch LoRA wrapper around `nn.Linear` with zero-initialized B matrix."""

        def __init__(
            self,
            base_layer: nn.Linear | None = None,
            *,
            in_features: int | None = None,
            out_features: int | None = None,
            bias: bool = True,
            rank: int = 4,
            alpha: float = 8.0,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if base_layer is None:
                if in_features is None or out_features is None:
                    raise ContractValidationError("Provide base_layer or (in_features, out_features)")
                base_layer = nn.Linear(int(in_features), int(out_features), bias=bias)
            if not isinstance(base_layer, nn.Linear):
                raise ContractValidationError(f"base_layer must be nn.Linear, got {type(base_layer).__name__}")
            rank_i = require_int_not_bool(rank, "rank", min_value=1, max_value=256)
            alpha_f = require_finite_float(alpha, "alpha", min_value=1e-6)
            drop_f = require_finite_float(dropout, "dropout", min_value=0.0, max_value=0.9)

            self.base_layer = base_layer
            for p in self.base_layer.parameters():
                p.requires_grad_(False)
            self.in_features = int(base_layer.in_features)
            self.out_features = int(base_layer.out_features)
            self.rank = rank_i
            self.alpha = alpha_f
            self.scaling = alpha_f / float(rank_i)
            self.dropout = nn.Dropout(p=drop_f) if drop_f > 0.0 else nn.Identity()

            dev = base_layer.weight.device
            dt = base_layer.weight.dtype
            self.lora_A = nn.Parameter(torch.empty((rank_i, self.in_features), device=dev, dtype=dt))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank_i), device=dev, dtype=dt))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        def forward(self, x: Any) -> Any:
            base_out = self.base_layer(x)
            a_w = self.lora_A.to(dtype=x.dtype)
            b_w = self.lora_B.to(dtype=x.dtype)
            delta = F.linear(F.linear(self.dropout(x), a_w), b_w) * self.scaling
            return base_out + delta.to(dtype=base_out.dtype)

        def merge_and_unload(self) -> nn.Linear:
            merged = nn.Linear(
                self.in_features,
                self.out_features,
                bias=(self.base_layer.bias is not None),
                device=self.base_layer.weight.device,
                dtype=self.base_layer.weight.dtype,
            )
            with torch.no_grad():
                delta_w = (self.lora_B.detach() @ self.lora_A.detach()).to(dtype=self.base_layer.weight.dtype)
                merged.weight.copy_(self.base_layer.weight.detach() + delta_w * self.scaling)
                if self.base_layer.bias is not None and merged.bias is not None:
                    merged.bias.copy_(self.base_layer.bias.detach())
            return merged

    _LoRALinearImpl.__name__ = "LoRALinear"
    _REAL_LORA_LINEAR_CLS = _LoRALinearImpl
    return _REAL_LORA_LINEAR_CLS


class LoRALinear(metaclass=_LazyTorchClassMeta):
    """Lazy proxy constructing a genuine `torch.nn.Module` LoRALinear layer without eager `torch` import."""

    @staticmethod
    def _resolve_real_cls(*, create_if_needed: bool = True) -> type[Any] | None:
        if create_if_needed:
            return _get_real_lora_linear_cls()
        return _REAL_LORA_LINEAR_CLS

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        real_cls = _get_real_lora_linear_cls()
        return real_cls(*args, **kwargs)


class DeterministicByteTokenizer:
    """Zero-network deterministic UTF-8 byte tokenizer (`PAD=0, BOS=1, EOS=2, UNK=3, bytes=4..259`)."""

    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    vocab_size: int = 260

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False, max_length: int | None = None) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        ids = [4 + b for b in raw]
        if add_bos:
            ids = [self.bos_token_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_token_id]
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in token_ids:
            val = int(tid)
            if skip_special_tokens and val in (self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id):
                continue
            if val == self.eos_token_id:
                break
            if 4 <= val <= 259:
                buf.append(val - 4)
        return buf.decode("utf-8", errors="replace")


def _get_real_micro_causal_lm_cls() -> type[Any]:
    global _REAL_MICRO_CAUSAL_LM_CLS
    if _REAL_MICRO_CAUSAL_LM_CLS is not None:
        return _REAL_MICRO_CAUSAL_LM_CLS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _CausalBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.ln1 = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)

        def forward(self, x: Any, causal_mask: Any) -> Any:
            bsz, seq_len, d_model = x.shape
            h = self.ln1(x)
            q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
            att = att.masked_fill(causal_mask[:seq_len, :seq_len] == 0, torch.finfo(att.dtype).min)
            probs = F.softmax(att, dim=-1)
            ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            x = x + self.o_proj(ctx)
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x

    class _MicroCausalLMImpl(nn.Module):
        """Tiny deterministic causal transformer for offline CI/smoke (strictly FIXTURE_SIMULATED)."""

        def __init__(
            self,
            *,
            vocab_size: int = 260,
            d_model: int = 64,
            n_heads: int = 4,
            n_layers: int = 2,
            d_ff: int = 128,
            max_seq_len: int = 256,
            seed: int = 42,
        ) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ContractValidationError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
            self.vocab_size = int(vocab_size)
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.n_layers = int(n_layers)
            self.d_ff = int(d_ff)
            self.max_seq_len = int(max_seq_len)
            self.seed = int(seed)

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
                self.pos_emb = nn.Embedding(self.max_seq_len, self.d_model)
                with torch.no_grad():
                    self.token_emb.weight.normal_(mean=0.0, std=0.02)
                    self.pos_emb.weight.normal_(mean=0.0, std=0.02)
                self.blocks = nn.ModuleList(
                    [_CausalBlock(self.d_model, self.n_heads, self.d_ff) for _ in range(self.n_layers)]
                )
                self.ln_f = nn.LayerNorm(self.d_model)
                self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
            mask = torch.tril(torch.ones((self.max_seq_len, self.max_seq_len), dtype=torch.uint8))
            self.register_buffer("causal_mask", mask, persistent=False)

        def config_dict(self) -> dict[str, Any]:
            return {
                "architecture": "MicroCausalLM",
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "d_ff": self.d_ff,
                "max_seq_len": self.max_seq_len,
                "seed": self.seed,
            }

        def forward(self, input_ids: Any) -> Any:
            _, seq_len = input_ids.shape
            if seq_len > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len :]
                seq_len = self.max_seq_len
            pos = torch.arange(0, seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            x = self.token_emb(input_ids) + self.pos_emb(pos)
            mask = self.causal_mask
            for blk in self.blocks:
                x = blk(x, mask)
            x = self.ln_f(x)
            return self.lm_head(x)

        @torch.inference_mode()
        def generate(self, input_ids: Any, *, max_new_tokens: int = 48, eos_token_id: int = 2) -> Any:
            cur = input_ids
            for _ in range(int(max_new_tokens)):
                window = cur[:, -self.max_seq_len :]
                logits = self.forward(window)[:, -1, :]
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=-1)
                if cur.shape[0] == 1 and int(next_tok[0, 0].item()) == eos_token_id:
                    break
            return cur

    _MicroCausalLMImpl.__name__ = "MicroCausalLM"
    _REAL_MICRO_CAUSAL_LM_CLS = _MicroCausalLMImpl
    return _REAL_MICRO_CAUSAL_LM_CLS


class MicroCausalLM(metaclass=_LazyTorchClassMeta):
    """Lazy proxy constructing a tiny deterministic PyTorch `MicroCausalLM` without eager `torch` import."""

    @staticmethod
    def _resolve_real_cls(*, create_if_needed: bool = True) -> type[Any] | None:
        if create_if_needed:
            return _get_real_micro_causal_lm_cls()
        return _REAL_MICRO_CAUSAL_LM_CLS

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        real_cls = _get_real_micro_causal_lm_cls()
        return real_cls(*args, **kwargs)


# ---------------------------------------------------------------------------
# LoRA injection / merging & PyTorch MicroPredictor
# ---------------------------------------------------------------------------


def _count_params(model: Any) -> tuple[int, int]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return trainable, total


def inject_lora_adapters(
    model: Any,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    target_modules: Sequence[str] | None = None,
    use_peft_if_available: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Inject pure-PyTorch `LoRALinear` (or PEFT when installed & requested) onto linear modules."""
    import torch.nn as nn  # Lazy import ONLY!

    if use_peft_if_available and importlib.util.find_spec("peft") is not None:
        from peft import LoraConfig, TaskType, get_peft_model  # Lazy import ONLY!

        targets = list(target_modules or ("q_proj", "k_proj", "v_proj", "o_proj"))
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(rank),
            lora_alpha=int(round(alpha)),
            lora_dropout=float(dropout),
            target_modules=targets,
        )
        peft_model = get_peft_model(model, peft_cfg)
        tr_p, tot_p = _count_params(peft_model)
        return peft_model, {
            "adapter_backend": "peft_qlora" if importlib.util.find_spec("bitsandbytes") else "peft_lora",
            "replaced_modules": targets,
            "trainable_params": tr_p,
            "total_params": tot_p,
        }

    # Freeze all existing base parameters before wrapping target linear layers.
    for pname, p in model.named_parameters():
        if pname.endswith(".lora_A") or pname.endswith(".lora_B") or pname in ("lora_A", "lora_B"):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    lora_cls = _get_real_lora_linear_cls()
    target_set = set(target_modules) if target_modules is not None else None
    replaced: list[str] = []

    def _recurse(module: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(module.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, lora_cls):
                child.lora_A.requires_grad_(True)
                child.lora_B.requires_grad_(True)
                replaced.append(full_name)
                continue
            if isinstance(child, nn.Linear):
                should_wrap = (
                    (child_name in target_set or full_name in target_set)
                    if target_set is not None
                    else (child_name != "lm_head")
                )
                if should_wrap:
                    wrapped = lora_cls(child, rank=rank, alpha=alpha, dropout=dropout)
                    setattr(module, child_name, wrapped)
                    replaced.append(full_name)
                    continue
            _recurse(child, full_name)

    _recurse(model)
    if not replaced:
        # Fallback: wrap any top-level nn.Linear (including lm_head if model has no hidden linears).
        for child_name, child in list(model.named_children()):
            if isinstance(child, nn.Linear):
                setattr(model, child_name, lora_cls(child, rank=rank, alpha=alpha, dropout=dropout))
                replaced.append(child_name)

    tr_p, tot_p = _count_params(model)
    return model, {
        "adapter_backend": "pytorch_lora_fallback",
        "replaced_modules": replaced,
        "trainable_params": tr_p,
        "total_params": tot_p,
    }


def merge_lora_adapters(model: Any) -> Any:
    """Merge all `LoRALinear` (or PEFT) adapters back into plain `nn.Linear` layers."""
    if hasattr(model, "merge_and_unload") and callable(model.merge_and_unload):
        return model.merge_and_unload()

    lora_cls = _get_real_lora_linear_cls()

    def _recurse(module: Any) -> None:
        for child_name, child in list(module.named_children()):
            if isinstance(child, lora_cls):
                setattr(module, child_name, child.merge_and_unload())
            else:
                _recurse(child)

    _recurse(model)
    return model


def _build_grammar_candidates_from_prompt(task: BenchmarkTask) -> list[str]:
    """Build structurally valid candidate strings purely from task category & prompt (NEVER reads task.expected)."""
    cat = task.category
    if cat == "typed_algir_proposal":
        progs = [
            canonicalize_program(make_sgd_program(), use_egraph=False).canonical_program,
            canonicalize_program(make_momentum_program(0.9), use_egraph=False).canonical_program,
            canonicalize_program(make_adam_like_program(0.9, 0.999), use_egraph=False).canonical_program,
            canonicalize_program(make_sign_momentum_program(0.9), use_egraph=False).canonical_program,
        ]
        return [strict_canonical_json(p.to_dict(include_metadata=False)) for p in progs]

    if cat == "structured_output_validity":
        keys = ["status", "policy_hash", "evidence_sha256"]
        low = task.prompt
        if "containing keys" in low:
            tail = low.split("containing keys", 1)[1].strip().rstrip(".")
            cleaned = tail.replace(", and ", ", ").replace(" and ", ", ")
            parsed_keys = [k.strip(" ,.") for k in cleaned.split(",") if k.strip(" ,.")]
            if parsed_keys:
                keys = parsed_keys
        obj_a = {k: ("PASS" if "decision" in k else ("0" * 64 if "sha256" in k or "hash" in k else "ok")) for k in keys}
        obj_b = {k: ("verified" if idx == 0 else idx) for idx, k in enumerate(keys)}
        return [strict_canonical_json(obj_a), strict_canonical_json(obj_b)]

    if cat == "tool_calling_orchestration":
        words = task.prompt.strip().rstrip(".").split()
        tool_name = words[1] if len(words) >= 2 and words[0].lower() == "call" else "verify_candidate"
        args: dict[str, Any] = {}
        for tok in words:
            if "=" in tok:
                k, v = tok.split("=", 1)
                v_clean = v.rstrip(",.")
                if v_clean.lower() == "true":
                    args[k] = True
                elif v_clean.lower() == "false":
                    args[k] = False
                elif v_clean.isdigit():
                    args[k] = int(v_clean)
                else:
                    args[k] = v_clean
        return [
            strict_canonical_json({"tool": tool_name, "args": args}),
            strict_canonical_json({"tool": "unknown_tool", "args": {}}),
        ]

    # Reasoning / planning / diagnosis / long_context: generic AMDE domain answer candidates
    generic_answers = (
        "yes",
        "no",
        "type_1_macro",
        "type_3_new_semantics",
        "holm_bonferroni",
        "backend_confound",
        "differential_check",
        "cluster_bootstrap",
        "sealed_holdout",
        "pruning",
        "bf16_unsupported_on_sm75",
        "oom_killed",
        "wal",
        "false",
    )
    return [strict_canonical_json({"answer": a}) for a in generic_answers]


class PyTorchMicroPredictor:
    """Real PyTorch forward-pass predictor over `MicroCausalLM` (strictly `FIXTURE_SIMULATED`)."""

    def __init__(
        self,
        model: Any,
        *,
        tokenizer: DeterministicByteTokenizer | None = None,
        device: str = "cpu",
        max_new_tokens: int = 48,
        decode_mode: str = "json_guided",
    ) -> None:
        if decode_mode not in ("greedy", "json_guided"):
            raise ContractValidationError(f"Unsupported decode_mode: {decode_mode!r}")
        self.model = model
        self.tokenizer = tokenizer or DeterministicByteTokenizer()
        self.device = device
        self.max_new_tokens = require_int_not_bool(max_new_tokens, "max_new_tokens", min_value=1, max_value=512)
        self.decode_mode = decode_mode

    def __call__(self, task: BenchmarkTask) -> ModelOutput:
        import torch
        import torch.nn.functional as F

        self.model.eval()
        prompt_ids = self.tokenizer.encode(task.prompt, add_bos=True, add_eos=False, max_length=192)
        tokens_in = len(prompt_ids)
        input_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        is_cuda = self.device.startswith("cuda") and bool(torch.cuda.is_available())
        dev_idx = int(self.device.split(":", 1)[1]) if (is_cuda and ":" in self.device) else 0
        if is_cuda:
            try:
                torch.cuda.reset_peak_memory_stats(dev_idx)
            except Exception:
                pass

        with torch.inference_mode():
            if self.decode_mode == "greedy":
                out_ids = self.model.generate(input_t, max_new_tokens=self.max_new_tokens, eos_token_id=self.tokenizer.eos_token_id)
                logits = self.model.forward(input_t)[:, -1, :]
                probs = F.softmax(logits.float(), dim=-1)
                conf = float(torch.max(probs).item())
                gen_slice = out_ids[0, tokens_in:].tolist()
                text = self.tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                tokens_out = len(gen_slice)
            else:
                # Score structurally valid candidates using real MicroCausalLM token log-likelihoods!
                candidates = _build_grammar_candidates_from_prompt(task)
                scores: list[float] = []
                cand_token_lens: list[int] = []
                max_seq = int(getattr(self.model, "max_seq_len", 256))
                for cand in candidates:
                    c_ids = self.tokenizer.encode(cand, add_bos=False, add_eos=True)
                    cand_token_lens.append(len(c_ids))
                    # Reserve prompt tail + candidate tokens within model context window
                    keep_p = max(8, max_seq - len(c_ids))
                    full = prompt_ids[-keep_p:] + c_ids
                    full = full[:max_seq]
                    p_len = max(1, len(full) - len(c_ids))
                    seq_t = torch.tensor([full], dtype=torch.long, device=self.device)
                    logits = self.model.forward(seq_t)[0]
                    # Compute average log-prob over completion positions
                    target_slice = seq_t[0, p_len:]
                    pred_logits = logits[p_len - 1 : len(full) - 1].float()
                    if pred_logits.shape[0] > 0 and pred_logits.shape[0] == target_slice.shape[0]:
                        logp = F.log_softmax(pred_logits, dim=-1)
                        tok_lp = logp.gather(1, target_slice.unsqueeze(1)).squeeze(1)
                        scores.append(float(tok_lp.mean().item()))
                    else:
                        scores.append(-10.0)
                score_t = torch.tensor(scores, dtype=torch.float32)
                cand_probs = F.softmax(score_t, dim=0)
                best_idx = int(torch.argmax(cand_probs).item())
                conf = round(float(cand_probs[best_idx].item()), 6)
                text = candidates[best_idx]
                tokens_out = cand_token_lens[best_idx]

        gpu_vram_mib: float | None = None
        if is_cuda:
            try:
                torch.cuda.synchronize(dev_idx)
                gpu_vram_mib = round(float(torch.cuda.max_memory_allocated(dev_idx)) / (1024.0 * 1024.0), 3)
            except Exception:
                gpu_vram_mib = None

        return ModelOutput(
            text=text,
            confidence=min(1.0, max(0.0, conf)),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            gpu_vram_mib=gpu_vram_mib,
        )


def build_micro_lm_predictor(
    model: Any,
    *,
    tokenizer: DeterministicByteTokenizer | None = None,
    device: str = "cpu",
    max_new_tokens: int = 48,
    decode_mode: str = "json_guided",
) -> PyTorchMicroPredictor:
    return PyTorchMicroPredictor(
        model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_new_tokens,
        decode_mode=decode_mode,
    )


# ---------------------------------------------------------------------------
# Training & Distillation (MM-002)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingConfig(CanonicalRecord):
    seed: int = 42
    max_steps: int = 12
    batch_size: int = 4
    learning_rate: float = 5e-4
    max_seq_len: int = 160
    max_grad_norm: float = 1.0
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    requested_dtype: str = "auto"
    allow_bf16: bool | None = None
    device: str = "cpu"
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_int_not_bool(self.seed, "seed", min_value=0)
        require_int_not_bool(self.max_steps, "max_steps", min_value=1, max_value=100_000)
        require_int_not_bool(self.batch_size, "batch_size", min_value=1, max_value=512)
        require_finite_float(self.learning_rate, "learning_rate", min_value=1e-8, max_value=1.0)
        require_int_not_bool(self.max_seq_len, "max_seq_len", min_value=16, max_value=32768)
        require_finite_float(self.max_grad_norm, "max_grad_norm", min_value=1e-4, max_value=1000.0)
        require_int_not_bool(self.lora_rank, "lora_rank", min_value=1, max_value=256)
        require_finite_float(self.lora_alpha, "lora_alpha", min_value=1e-4)
        require_finite_float(self.lora_dropout, "lora_dropout", min_value=0.0, max_value=0.9)
        if not isinstance(self.provenance_kind, ModelProvenanceKind):
            object.__setattr__(self, "provenance_kind", ModelProvenanceKind(self.provenance_kind))


@dataclass(frozen=True)
class TrainingRunResult(CanonicalRecord):
    model_id: str
    adapter_backend: str
    provenance_kind: ModelProvenanceKind
    is_fixture_simulated: bool
    steps_completed: int
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]
    max_grad_norm_observed: float
    all_losses_finite: bool
    device: str
    resolved_dtype: str
    allow_bf16: bool
    trainable_params: int
    total_params: int
    checkpoint_dir: str | None
    checkpoint_weights_sha256: str | None
    checkpoint_manifest_sha256: str | None
    resumed_from_step: int | None
    memory_report: MemoryReport | None
    elapsed_seconds: float
    schema_version: str = SCHEMA_VERSION


def _seed_everything(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _resolve_training_device_and_dtype(cfg: TrainingConfig, torch_mod: Any) -> tuple[str, str, bool]:
    req_dev = cfg.device.strip().lower()
    if req_dev == "auto":
        use_cuda = bool(torch_mod.cuda.is_available())
        device_str = "cuda:0" if use_cuda else "cpu"
    else:
        device_str = req_dev
        use_cuda = device_str.startswith("cuda")
        if use_cuda and not torch_mod.cuda.is_available():
            raise ContractValidationError("CUDA requested for training but torch.cuda.is_available() is False")

    cap: tuple[int, int] | None = None
    if use_cuda:
        dev_idx = int(device_str.split(":", 1)[1]) if ":" in device_str else 0
        cap = tuple(int(x) for x in torch_mod.cuda.get_device_capability(dev_idx))

    resolved_dtype, eff_allow_bf16 = resolve_cuda_dtype_policy(
        cfg.requested_dtype,
        device_type=("cuda" if use_cuda else "cpu"),
        compute_capability=cap,
        allow_bf16=cfg.allow_bf16,
    )
    return device_str, resolved_dtype, eff_allow_bf16


def _extract_prompt_completion_pairs(records: Sequence[Any]) -> list[tuple[str, str]]:
    from ..corpus import CorpusRecord

    pairs: list[tuple[str, str]] = []
    for rec in records:
        if isinstance(rec, CorpusRecord):
            pairs.append((rec.prompt, rec.completion))
        elif isinstance(rec, Mapping):
            p = str(rec.get("prompt", "")).strip()
            c = str(rec.get("completion", "")).strip()
            if p and c:
                pairs.append((p, c))
        else:
            raise ContractValidationError(f"Unsupported training record type: {type(rec).__name__}")
    if not pairs:
        raise ContractValidationError("Training requires at least one non-empty (prompt, completion) record")
    return pairs


def _encode_sft_batch(
    pairs: Sequence[tuple[str, str]],
    tokenizer: Any,
    max_seq_len: int,
    torch_mod: Any,
    device: str,
) -> tuple[Any, Any]:
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", 2) or 2)
    encoded_seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []

    for prompt, completion in pairs:
        if isinstance(tokenizer, DeterministicByteTokenizer):
            p_ids = tokenizer.encode(prompt + "\n", add_bos=True, add_eos=False)
            c_ids = tokenizer.encode(completion, add_bos=False, add_eos=True)
        else:
            p_ids = list(tokenizer.encode(prompt + "\n", add_special_tokens=True))
            c_ids = list(tokenizer.encode(completion, add_special_tokens=False)) + [eos_id]
        full = (p_ids + c_ids)[:max_seq_len]
        p_keep = min(len(p_ids), len(full))
        labels = ([-100] * p_keep) + full[p_keep:]
        if all(lbl == -100 for lbl in labels) and len(full) >= 2:
            # Ensure at least final target token contributes loss on very long prompts.
            labels[-1] = full[-1]
        encoded_seqs.append(full)
        label_seqs.append(labels)

    max_len = max(len(s) for s in encoded_seqs)
    input_batch = torch_mod.full((len(encoded_seqs), max_len), pad_id, dtype=torch_mod.long, device=device)
    label_batch = torch_mod.full((len(encoded_seqs), max_len), -100, dtype=torch_mod.long, device=device)
    for row_idx, (seq, lbl) in enumerate(zip(encoded_seqs, label_seqs)):
        input_batch[row_idx, : len(seq)] = torch_mod.tensor(seq, dtype=torch_mod.long, device=device)
        label_batch[row_idx, : len(lbl)] = torch_mod.tensor(lbl, dtype=torch_mod.long, device=device)
    return input_batch, label_batch


def _extract_logits(outputs: Any) -> Any:
    return outputs.logits if hasattr(outputs, "logits") else outputs


def _resolve_effective_max_seq_len(cfg_max_seq_len: int, *models: Any) -> int:
    """Cap effective sequence length to the minimum context window across config and all models."""
    eff = int(cfg_max_seq_len)
    for m in models:
        if m is None:
            continue
        candidates: list[Any] = [
            getattr(m, "max_seq_len", None),
            getattr(getattr(m, "base_model", None), "max_seq_len", None),
            getattr(getattr(m, "config", None), "max_position_embeddings", None),
        ]
        for val in candidates:
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                eff = min(eff, val)
    if eff < 2:
        raise ContractValidationError(f"Effective max_seq_len must be >= 2 for causal LM shift loss, got {eff}")
    return eff


def train_lora_sft(
    model: Any,
    records: Sequence[CorpusRecord | Mapping[str, Any]],
    *,
    config: TrainingConfig | None = None,
    tokenizer: Any | None = None,
    model_id: str = "amde-lora-sft",
    inject_lora: bool = True,
    target_modules: Sequence[str] | None = None,
    use_peft_if_available: bool = False,
    merge_adapters: bool = False,
    output_checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> tuple[Any, TrainingRunResult]:
    """Bounded deterministic LoRA SFT trainer with finite guards and verified safetensors checkpointing."""
    import torch
    import torch.nn.functional as F

    cfg = config or TrainingConfig()
    tok = tokenizer or DeterministicByteTokenizer()
    pairs = _extract_prompt_completion_pairs(records)
    _seed_everything(cfg.seed, torch)
    device_str, resolved_dtype, eff_allow_bf16 = _resolve_training_device_and_dtype(cfg, torch)

    adapter_backend = "full_ft"
    if inject_lora:
        model, adapter_info = inject_lora_adapters(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
            target_modules=target_modules,
            use_peft_if_available=use_peft_if_available,
        )
        adapter_backend = str(adapter_info["adapter_backend"])

    resumed_from_step: int | None = None
    if resume_from is not None:
        ckpt_manifest, _ = load_and_verify_checkpoint(resume_from, model=model, strict=True)
        resumed_from_step = int(ckpt_manifest.step)

    use_cuda_amp = device_str.startswith("cuda") and resolved_dtype == "float16"
    if use_cuda_amp:
        model = model.to(device=device_str)
        for p in model.parameters():
            if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()
    else:
        target_dt = getattr(torch, resolved_dtype)
        model = model.to(device=device_str, dtype=target_dt)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ContractValidationError("No trainable parameters found for train_lora_sft")
    tr_count, tot_count = _count_params(model)

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None
    t0 = time.perf_counter()
    losses: list[float] = []
    max_grad_obs = 0.0
    start_step = 0 if resumed_from_step is None else resumed_from_step
    eff_max_seq_len = _resolve_effective_max_seq_len(cfg.max_seq_len, model)

    for step_offset in range(cfg.max_steps):
        batch_start = ((start_step + step_offset) * cfg.batch_size) % len(pairs)
        batch_pairs = [pairs[(batch_start + i) % len(pairs)] for i in range(min(cfg.batch_size, len(pairs)))]
        input_ids, labels = _encode_sft_batch(batch_pairs, tok, eff_max_seq_len, torch, device_str)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda_amp):
            logits = _extract_logits(model(input_ids))
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise CandidateDivergenceError(f"Non-finite training loss at step {start_step + step_offset + 1}: {loss_val}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            grad_norm = float(grad_norm_t.detach().item()) if hasattr(grad_norm_t, "detach") else float(grad_norm_t)
            if math.isfinite(grad_norm):
                max_grad_obs = max(max_grad_obs, grad_norm)
            elif scaler.get_scale() <= 1.0:
                raise CandidateDivergenceError(f"Non-finite gradient norm at step {start_step + step_offset + 1}: {grad_norm}")
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            grad_norm = float(grad_norm_t.detach().item()) if hasattr(grad_norm_t, "detach") else float(grad_norm_t)
            if not math.isfinite(grad_norm):
                raise CandidateDivergenceError(f"Non-finite gradient norm at step {start_step + step_offset + 1}: {grad_norm}")
            max_grad_obs = max(max_grad_obs, grad_norm)
            optimizer.step()
        losses.append(round(loss_val, 6))

    if merge_adapters:
        model = merge_lora_adapters(model)

    ckpt_dir_str: str | None = None
    ckpt_w_sha: str | None = None
    ckpt_m_sha: str | None = None
    total_step = start_step + len(losses)
    if output_checkpoint_dir is not None:
        m_cfg = model.config_dict() if hasattr(model, "config_dict") else {"model_id": model_id}
        manifest = save_safetensors_checkpoint(
            model,
            output_checkpoint_dir,
            model_id=model_id,
            step=total_step,
            loss=losses[-1],
            seed=cfg.seed,
            provenance_kind=cfg.provenance_kind,
            config_dict={**m_cfg, **cfg.to_dict(), "adapter_backend": adapter_backend},
        )
        ckpt_dir_str = str(Path(output_checkpoint_dir))
        ckpt_w_sha = manifest.weights_sha256
        ckpt_m_sha = manifest.checkpoint_sha256

    elapsed = round(max(1e-6, time.perf_counter() - t0), 6)
    mem_rep = collect_memory_report(probe_gpu=device_str.startswith("cuda"))

    return model, TrainingRunResult(
        model_id=model_id,
        adapter_backend=adapter_backend,
        provenance_kind=cfg.provenance_kind,
        is_fixture_simulated=(cfg.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED),
        steps_completed=len(losses),
        initial_loss=losses[0],
        final_loss=losses[-1],
        loss_history=tuple(losses),
        max_grad_norm_observed=round(max_grad_obs, 6),
        all_losses_finite=all(math.isfinite(x) for x in losses),
        device=device_str,
        resolved_dtype=resolved_dtype,
        allow_bf16=eff_allow_bf16,
        trainable_params=tr_count,
        total_params=tot_count,
        checkpoint_dir=ckpt_dir_str,
        checkpoint_weights_sha256=ckpt_w_sha,
        checkpoint_manifest_sha256=ckpt_m_sha,
        resumed_from_step=resumed_from_step,
        memory_report=mem_rep,
        elapsed_seconds=elapsed,
    )


def distill_student_model(
    student_model: Any,
    teacher_models: Sequence[Any],
    records: Sequence[CorpusRecord | Mapping[str, Any]],
    *,
    config: TrainingConfig | None = None,
    tokenizer: Any | None = None,
    model_id: str = "amde-distilled-student",
    alpha_kl: float = 0.5,
    temperature: float = 2.0,
    output_checkpoint_dir: str | Path | None = None,
) -> tuple[Any, TrainingRunResult]:
    """Single- or multi-teacher logit distillation with finite loss/grad guards and atomic checkpointing."""
    import torch
    import torch.nn.functional as F

    if not teacher_models:
        raise ProvenanceError("distill_student_model requires at least one teacher model")
    require_finite_float(alpha_kl, "alpha_kl", min_value=0.0, max_value=1.0)
    require_finite_float(temperature, "temperature", min_value=0.1, max_value=20.0)

    cfg = config or TrainingConfig()
    tok = tokenizer or DeterministicByteTokenizer()
    pairs = _extract_prompt_completion_pairs(records)
    _seed_everything(cfg.seed, torch)
    device_str, resolved_dtype, eff_allow_bf16 = _resolve_training_device_and_dtype(cfg, torch)
    use_cuda_amp = device_str.startswith("cuda") and resolved_dtype == "float16"
    if use_cuda_amp:
        student = student_model.to(device=device_str)
        for p in student.parameters():
            p.requires_grad_(True)
            if p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()
        teachers = [t.to(device=device_str).eval() for t in teacher_models]
    else:
        target_dt = getattr(torch, resolved_dtype)
        student = student_model.to(device=device_str, dtype=target_dt)
        for p in student.parameters():
            p.requires_grad_(True)
        teachers = [t.to(device=device_str, dtype=target_dt).eval() for t in teacher_models]
    student.train()

    tr_count, tot_count = _count_params(student)
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None

    t0 = time.perf_counter()
    losses: list[float] = []
    max_grad_obs = 0.0
    mode_tag = "multi_teacher_distill" if len(teachers) >= 2 else "single_teacher_distill"
    eff_max_seq_len = _resolve_effective_max_seq_len(cfg.max_seq_len, student, *teachers)

    for step_idx in range(cfg.max_steps):
        batch_start = (step_idx * cfg.batch_size) % len(pairs)
        batch_pairs = [pairs[(batch_start + i) % len(pairs)] for i in range(min(cfg.batch_size, len(pairs)))]
        input_ids, labels = _encode_sft_batch(batch_pairs, tok, eff_max_seq_len, torch, device_str)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda_amp):
            teacher_probs_sum = None
            for tm in teachers:
                t_logits = _extract_logits(tm(input_ids))[:, :-1, :].float()
                t_probs = F.softmax(t_logits / temperature, dim=-1)
                teacher_probs_sum = t_probs if teacher_probs_sum is None else (teacher_probs_sum + t_probs)
            teacher_probs = teacher_probs_sum / float(len(teachers))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda_amp):
            s_logits = _extract_logits(student(input_ids))[:, :-1, :].float()
            s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
            kd_loss = F.kl_div(s_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)
            ce_loss = F.cross_entropy(
                s_logits.contiguous().view(-1, s_logits.shape[-1]),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
            loss = (alpha_kl * kd_loss) + ((1.0 - alpha_kl) * ce_loss)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise CandidateDivergenceError(f"Non-finite distillation loss at step {step_idx + 1}: {loss_val}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
            grad_norm = float(grad_norm_t.detach().item()) if hasattr(grad_norm_t, "detach") else float(grad_norm_t)
            if math.isfinite(grad_norm):
                max_grad_obs = max(max_grad_obs, grad_norm)
            elif scaler.get_scale() <= 1.0:
                raise CandidateDivergenceError(f"Non-finite gradient norm during distillation at step {step_idx + 1}")
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
            grad_norm = float(grad_norm_t.detach().item()) if hasattr(grad_norm_t, "detach") else float(grad_norm_t)
            if not math.isfinite(grad_norm):
                raise CandidateDivergenceError(f"Non-finite gradient norm during distillation at step {step_idx + 1}")
            max_grad_obs = max(max_grad_obs, grad_norm)
            optimizer.step()
        losses.append(round(loss_val, 6))

    ckpt_dir_str: str | None = None
    ckpt_w_sha: str | None = None
    ckpt_m_sha: str | None = None
    if output_checkpoint_dir is not None:
        m_cfg = student.config_dict() if hasattr(student, "config_dict") else {"model_id": model_id}
        manifest = save_safetensors_checkpoint(
            student,
            output_checkpoint_dir,
            model_id=model_id,
            step=len(losses),
            loss=losses[-1],
            seed=cfg.seed,
            provenance_kind=cfg.provenance_kind,
            config_dict={**m_cfg, **cfg.to_dict(), "distill_mode": mode_tag, "teacher_count": len(teachers)},
        )
        ckpt_dir_str = str(Path(output_checkpoint_dir))
        ckpt_w_sha = manifest.weights_sha256
        ckpt_m_sha = manifest.checkpoint_sha256

    elapsed = round(max(1e-6, time.perf_counter() - t0), 6)
    mem_rep = collect_memory_report(probe_gpu=device_str.startswith("cuda"))
    return student, TrainingRunResult(
        model_id=model_id,
        adapter_backend=mode_tag,
        provenance_kind=cfg.provenance_kind,
        is_fixture_simulated=(cfg.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED),
        steps_completed=len(losses),
        initial_loss=losses[0],
        final_loss=losses[-1],
        loss_history=tuple(losses),
        max_grad_norm_observed=round(max_grad_obs, 6),
        all_losses_finite=all(math.isfinite(x) for x in losses),
        device=device_str,
        resolved_dtype=resolved_dtype,
        allow_bf16=eff_allow_bf16,
        trainable_params=tr_count,
        total_params=tot_count,
        checkpoint_dir=ckpt_dir_str,
        checkpoint_weights_sha256=ckpt_w_sha,
        checkpoint_manifest_sha256=ckpt_m_sha,
        resumed_from_step=None,
        memory_report=mem_rep,
        elapsed_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Compression & Quantization (`MM-003`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TorchModelTransformResult:
    """Result of layer-wise PyTorch weight compression (supports both attributes and 3-tuple unpacking)."""

    model: Any
    weight_metrics: WeightTransformMetrics
    safetensors_sha256: str
    interaction_warnings: tuple[str, ...] = ()
    transformed_layers: tuple[str, ...] = ()
    checkpoint_dir: str | None = None

    def __iter__(self) -> Iterator[Any]:
        yield self.model
        yield self.weight_metrics
        yield self.safetensors_sha256

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> Any:
        return (self.model, self.weight_metrics, self.safetensors_sha256)[idx]


def _clone_torch_model(model: Any) -> Any:
    import copy

    cloned = copy.deepcopy(model)
    return cloned


def _apply_layerwise_weight_transform(
    model: Any,
    *,
    method: OptimizationMethod,
    mode: str,
    sparsity: float | None = None,
    prior_methods: Sequence[OptimizationMethod] = (),
    allow_risky_order: bool = False,
    clone_model: bool = True,
    checkpoint_dir: str | Path | None = None,
    model_id: str = "compressed-model",
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED,
) -> TorchModelTransformResult:
    import torch
    import torch.nn as nn

    existing_lineage = tuple(getattr(model, "_amde_optimization_lineage", ()))
    full_lineage = (*prior_methods, *existing_lineage, method)
    warnings = evaluate_interaction_risks(full_lineage)
    if warnings and not allow_risky_order:
        raise ProvenanceError(f"Blocked unsafe optimization ordering: {'; '.join(warnings)}")

    target_model = _clone_torch_model(model) if clone_model else model
    target_model.eval()

    parent_layer_hashes: dict[str, str] = {}
    child_layer_hashes: dict[str, str] = {}
    transformed_layers: list[str] = []
    total_parent_bytes = 0
    total_child_packed = 0
    total_elems = 0
    total_zeros = 0
    total_sq_err = 0.0
    total_sig_pow = 0.0
    max_abs_err = 0.0

    with torch.no_grad():
        for name, mod in sorted(target_model.named_modules(), key=lambda kv: kv[0]):
            if not isinstance(mod, (nn.Linear, nn.Embedding)):
                continue
            w_tensor = mod.weight.detach()
            orig_dtype = w_tensor.dtype
            orig_device = w_tensor.device
            w_np = w_tensor.cpu().to(dtype=torch.float32).numpy().copy()

            if method == OptimizationMethod.PRUNING:
                assert sparsity is not None
                w_out_np, layer_m = prune_weights_numpy(w_np, sparsity=sparsity, mode=mode)
            else:
                w_out_np, layer_m = quantize_weights_numpy(w_np, mode=mode)

            target_dtype = orig_dtype
            if method == OptimizationMethod.QUANTIZATION and mode.strip().lower() == "fp16" and orig_device.type == "cuda":
                target_dtype = torch.float16

            new_t = torch.from_numpy(w_out_np).to(device=orig_device, dtype=target_dtype)
            mod.weight.copy_(new_t)

            lname = name or "root"
            transformed_layers.append(lname)
            parent_layer_hashes[lname] = layer_m.parent_weight_sha256
            child_layer_hashes[lname] = layer_m.child_weight_sha256
            total_parent_bytes += int(layer_m.parent_nbytes)
            total_child_packed += int(layer_m.child_nbytes_packed_est)
            n_el = int(w_np.size)
            total_elems += n_el
            total_zeros += int(np.sum(w_out_np == 0.0))
            diff = w_np.astype(np.float64) - w_out_np.astype(np.float64)
            total_sq_err += float(np.sum(diff * diff))
            total_sig_pow += float(np.sum(w_np.astype(np.float64) ** 2))
            if layer_m.max_abs_error > max_abs_err:
                max_abs_err = float(layer_m.max_abs_error)

    if not transformed_layers:
        raise ContractValidationError("No Linear/Embedding weight layers found to transform")

    agg_mse = (total_sq_err / float(total_elems)) if total_elems > 0 else 0.0
    agg_sig = (total_sig_pow / float(total_elems)) if total_elems > 0 else 0.0
    agg_sparsity = (float(total_zeros) / float(total_elems)) if total_elems > 0 else 0.0
    agg_snr = round(float(10.0 * math.log10(agg_sig / agg_mse)), 4) if (agg_mse > 0.0 and agg_sig > 0.0) else None

    agg_metrics = WeightTransformMetrics(
        parent_weight_sha256=sha256_canonical(parent_layer_hashes),
        child_weight_sha256=sha256_canonical(child_layer_hashes),
        parent_nbytes=total_parent_bytes,
        child_nbytes_packed_est=total_child_packed,
        sparsity_fraction=round(agg_sparsity, 6),
        max_abs_error=round(max_abs_err, 8),
        mse=round(agg_mse, 10),
        snr_db=agg_snr,
    )

    setattr(target_model, "_amde_optimization_lineage", (*existing_lineage, method))

    ckpt_dir_str: str | None = None
    if checkpoint_dir is not None:
        m_cfg = target_model.config_dict() if hasattr(target_model, "config_dict") else {"model_id": model_id}
        ckpt_manifest = save_safetensors_checkpoint(
            target_model,
            checkpoint_dir,
            model_id=model_id,
            step=0,
            loss=0.0,
            seed=0,
            provenance_kind=provenance_kind,
            config_dict={**m_cfg, "transform_method": method.value, "transform_mode": mode},
            extra_metadata={"weight_metrics": agg_metrics.to_dict()},
        )
        st_sha = ckpt_manifest.weights_sha256
        ckpt_dir_str = str(Path(checkpoint_dir))
    else:
        st_sha = _compute_state_dict_safetensors_sha256(target_model)

    return TorchModelTransformResult(
        model=target_model,
        weight_metrics=agg_metrics,
        safetensors_sha256=st_sha,
        interaction_warnings=tuple(warnings),
        transformed_layers=tuple(transformed_layers),
        checkpoint_dir=ckpt_dir_str,
    )


def prune_torch_model_weights(
    model: Any,
    *,
    sparsity: float = 0.25,
    mode: str = "structured",
    prior_methods: Sequence[OptimizationMethod] = (),
    allow_risky_order: bool = False,
    clone_model: bool = True,
    checkpoint_dir: str | Path | None = None,
    model_id: str = "pruned-model",
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED,
) -> TorchModelTransformResult:
    """Apply layer-wise magnitude pruning (`structured` or `unstructured`) via `prune_weights_numpy`."""
    mode_l = mode.strip().lower()
    if mode_l not in ("structured", "unstructured"):
        raise ValueError(f"Unsupported pruning mode: {mode!r}")
    require_finite_float(sparsity, "sparsity", min_value=0.0, max_value=0.99)
    return _apply_layerwise_weight_transform(
        model,
        method=OptimizationMethod.PRUNING,
        mode=mode_l,
        sparsity=sparsity,
        prior_methods=prior_methods,
        allow_risky_order=allow_risky_order,
        clone_model=clone_model,
        checkpoint_dir=checkpoint_dir,
        model_id=model_id,
        provenance_kind=provenance_kind,
    )


def quantize_torch_model_weights(
    model: Any,
    *,
    mode: str = "int8",
    prior_methods: Sequence[OptimizationMethod] = (),
    allow_risky_order: bool = False,
    clone_model: bool = True,
    checkpoint_dir: str | Path | None = None,
    model_id: str = "quantized-model",
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED,
) -> TorchModelTransformResult:
    """Apply layer-wise PyTorch weight quantization (`int8`, `fp16`, `int4`, `fp32`) enforcing prune->quantize order."""
    mode_l = mode.strip().lower()
    if mode_l not in ("int8", "fp16", "int4", "fp32", "bf16"):
        raise ValueError(f"Unsupported quantization mode: {mode!r}")
    if mode_l == "bf16":
        raise ContractValidationError("bf16 quantization is disallowed for T4/P2000 target safety; use fp16 or int8")
    return _apply_layerwise_weight_transform(
        model,
        method=OptimizationMethod.QUANTIZATION,
        mode=mode_l,
        prior_methods=prior_methods,
        allow_risky_order=allow_risky_order,
        clone_model=clone_model,
        checkpoint_dir=checkpoint_dir,
        model_id=model_id,
        provenance_kind=provenance_kind,
    )


# ---------------------------------------------------------------------------
# End-to-End Before/After Specialization, Compression & Qualification Pipeline
# ---------------------------------------------------------------------------


def _record_eval_in_store_and_ledger(
    *,
    store: ArtifactStore,
    ledger: WalEventLedger,
    report: ModelBenchmarkReport,
    label: str,
) -> EvidencePointer:
    art_sha = store.put_json(report.to_dict(), kind="amf_benchmark_report")
    ev = ledger.append(
        "AMF_BENCHMARK",
        {"model_id": report.model_id, "sha256": art_sha, "suite_sha256": report.suite_sha256},
        actor_role=AuthorityRole.VERIFIER,
    )
    return EvidencePointer(
        artifact_sha256=art_sha,
        kind="amf_benchmark_report",
        label=label,
        ledger_seq=int(ev["seq"]),
        ledger_event_sha256=str(ev["event_sha256"]),
    )


def _record_opt_in_store_and_ledger(
    *,
    store: ArtifactStore,
    ledger: WalEventLedger,
    opt_rec: OptimizationExperimentRecord,
    label: str,
) -> EvidencePointer:
    art_sha = store.put_json(opt_rec.to_dict(), kind="amf_optimization_record")
    ev = ledger.append(
        "AMF_OPTIMIZATION",
        {"experiment_id": opt_rec.experiment_id, "sha256": art_sha, "child_model_id": opt_rec.child_model_id},
        actor_role=AuthorityRole.VERIFIER,
    )
    return EvidencePointer(
        artifact_sha256=art_sha,
        kind="amf_optimization_record",
        label=label,
        ledger_seq=int(ev["seq"]),
        ledger_event_sha256=str(ev["event_sha256"]),
    )


def run_local_specialization_and_compression(
    work_dir: str | Path,
    *,
    seed: int = 42,
    sft_steps: int = 8,
    prune_sparsity: float = 0.25,
    eval_suite: AMDEBenchmarkSuite | None = None,
    corpus_manifest: CorpusManifest | None = None,
    corpus_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run complete offline Phase F -> SFT -> Checkpoint/Resume -> Prune -> Quantize -> Lifecycle/Rollback flow.

    Strictly labeled `ModelProvenanceKind.FIXTURE_SIMULATED` (`real_open_weight_qualified=False`).
    """
    from ..corpus import CorpusRecord, build_amde_corpus_from_sources
    import torch

    _seed_everything(seed, torch)
    root = _validate_safe_path(work_dir, allow_existing_dir=True)
    root.mkdir(parents=True, exist_ok=True)
    suite = eval_suite or build_expanded_amde_benchmark_suite()

    # 1. Materialize DATA-002 corpus if not supplied
    c_dir = Path(corpus_dir) if corpus_dir is not None else (root / "corpus")
    if corpus_manifest is None:
        corpus_manifest = build_amde_corpus_from_sources(c_dir, corpus_id="amde-smoke-corpus-v1", seed=seed)

    train_records: list[CorpusRecord] = []
    for line in (c_dir / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = strict_json_loads(line)
        train_records.append(
            CorpusRecord(
                record_id=obj["record_id"],
                source_id=obj["source_id"],
                license_spdx=obj["license_spdx"],
                split_role=obj["split_role"],
                task_category=obj["task_category"],
                generator_family=obj["generator_family"],
                prompt=obj["prompt"],
                completion=obj["completion"],
                prompt_sha256=obj["prompt_sha256"],
                record_sha256=obj["record_sha256"],
                duplicate_group_id=obj.get("duplicate_group_id"),
                metadata=obj.get("metadata") or {},
            )
        )

    store = ArtifactStore(root / "artifacts")
    ctrl = ResourceControllerV2(profile_dev_workstation(), disk_root=root)
    slot_name = "algir_proposer"

    with WalEventLedger(root / "ledger" / "aim_ultra_events.sqlite") as ledger:
        registry = ModelRegistry(license_policy=LicensePolicy())
        lifecycle = ModelLifecycleController(
            registry,
            ledger=ledger,
            max_invalid_output_rate=0.5,
            min_heldout_accuracy=0.0,
            require_heldout_score=True,
        )
        lab = OptimizationLab()

        # 2. Construct baseline & parent tiny deterministic MicroCausalLM models
        baseline_lm = MicroCausalLM(d_model=48, n_heads=4, n_layers=1, d_ff=96, max_seq_len=256, seed=seed)
        parent_lm = MicroCausalLM(d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=256, seed=seed + 1)
        base_sha = _compute_state_dict_safetensors_sha256(baseline_lm)
        parent_sha = _compute_state_dict_safetensors_sha256(parent_lm)
        tok_sha = sha256_bytes(b"DeterministicByteTokenizer:v1:260")

        base_card = ModelCard(
            model_id="micro-lm-baseline",
            family="micro_causal_lm",
            architecture="micro_transformer",
            version="1.0.0",
            source_provider="aim_ultra_local_fixture",
            artifact_ref="fixture://micro-lm-baseline",
            license_id="internal-synthetic-fixture",
            permitted_usage=("research", "evaluation"),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
            weight_sha256=base_sha,
            tokenizer_sha256=tok_sha,
            parameter_count=sum(int(p.numel()) for p in baseline_lm.parameters()),
            context_length=256,
            estimated_ram_mib=16.0,
        )
        parent_card = ModelCard(
            model_id="micro-lm-parent",
            family="micro_causal_lm",
            architecture="micro_transformer",
            version="1.0.0",
            source_provider="aim_ultra_local_fixture",
            artifact_ref="fixture://micro-lm-parent",
            license_id="internal-synthetic-fixture",
            permitted_usage=("research", "evaluation"),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
            weight_sha256=parent_sha,
            tokenizer_sha256=tok_sha,
            parameter_count=sum(int(p.numel()) for p in parent_lm.parameters()),
            context_length=256,
            estimated_ram_mib=24.0,
        )
        for c in (base_card, parent_card):
            registry.discover(c)
            lifecycle.register_discovered(c.model_id)
            registry.check_eligibility(c.model_id, raise_on_failure=True)
            lifecycle.transition(c.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")

        # 3. Phase F Readiness Gate
        phase_f = check_phase_f_readiness(
            registry,
            parent_card.model_id,
            corpus_manifest=corpus_manifest,
            eval_suite=suite,
            lifecycle=lifecycle,
            rollback_slot=slot_name,
            resource_profile=ctrl.profile,
            device_type="cpu",
            allow_fixture_for_smoke=True,
        )
        if not phase_f.ready:
            raise ProvenanceError(f"Phase F readiness gate failed: {phase_f.blocking_reasons}")

        # 4. Evaluate baseline & parent on AMDEBenchmarkSuite and activate parent in rollback slot
        base_rep = suite.evaluate(
            base_card.model_id,
            build_micro_lm_predictor(baseline_lm),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        parent_rep = suite.evaluate(
            parent_card.model_id,
            build_micro_lm_predictor(parent_lm),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        base_ptr = _record_eval_in_store_and_ledger(store=store, ledger=ledger, report=base_rep, label="baseline_eval")
        parent_ptr = _record_eval_in_store_and_ledger(store=store, ledger=ledger, report=parent_rep, label="parent_eval")

        lifecycle.transition(
            base_card.model_id,
            ModelLifecycleState.EVALUATED,
            role=AuthorityRole.VERIFIER,
            reason="baseline_evaluated",
            benchmark_report=base_rep,
        )
        lifecycle.transition(
            parent_card.model_id,
            ModelLifecycleState.EVALUATED,
            role=AuthorityRole.VERIFIER,
            reason="parent_evaluated",
            benchmark_report=parent_rep,
        )
        lifecycle.transition(
            parent_card.model_id,
            ModelLifecycleState.CANDIDATE,
            role=AuthorityRole.VERIFIER,
            reason="parent_candidate",
        )
        lifecycle.transition(
            parent_card.model_id,
            ModelLifecycleState.QUALIFIED,
            role=AuthorityRole.PROMOTION_GATE,
            reason="parent_qualified_fixture",
            benchmark_report=parent_rep,
            evidence_pointer=parent_ptr,
            allow_fixture_promotion=True,
        )
        lifecycle.transition(
            parent_card.model_id,
            ModelLifecycleState.ACTIVE,
            role=AuthorityRole.PROMOTION_GATE,
            reason="parent_active_slot",
            evidence_pointer=parent_ptr,
            slot=slot_name,
            allow_fixture_promotion=True,
        )

        # 5. Specialization (LoRA SFT) + atomic safetensors checkpoint + verified resume
        sft_cfg = TrainingConfig(
            seed=seed,
            max_steps=max(2, int(sft_steps)),
            batch_size=4,
            learning_rate=5e-4,
            lora_rank=4,
            lora_alpha=8.0,
            device="cpu",
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        ckpt_step1_dir = root / "checkpoints" / "lora_step1"
        ckpt_resumed_dir = root / "checkpoints" / "lora_resumed"

        lora_model = _clone_torch_model(parent_lm)
        lora_model, sft_res1 = train_lora_sft(
            lora_model,
            train_records,
            config=replace(sft_cfg, max_steps=max(1, sft_steps // 2)),
            model_id="micro-lm-lora-sft",
            inject_lora=True,
            merge_adapters=False,
            output_checkpoint_dir=ckpt_step1_dir,
        )

        # Verified resume from ckpt_step1_dir into a fresh LoRA-injected model
        fresh_lora_model, _ = inject_lora_adapters(
            _clone_torch_model(parent_lm),
            rank=sft_cfg.lora_rank,
            alpha=sft_cfg.lora_alpha,
            dropout=sft_cfg.lora_dropout,
        )
        resumed_model, sft_res2 = train_lora_sft(
            fresh_lora_model,
            train_records,
            config=replace(sft_cfg, max_steps=max(1, sft_steps - sft_res1.steps_completed)),
            model_id="micro-lm-lora-sft",
            inject_lora=False,
            merge_adapters=True,
            output_checkpoint_dir=ckpt_resumed_dir,
            resume_from=ckpt_step1_dir,
        )

        lora_w_sha = sft_res2.checkpoint_weights_sha256 or _compute_state_dict_safetensors_sha256(resumed_model)
        lora_wm = WeightTransformMetrics(
            parent_weight_sha256=parent_sha,
            child_weight_sha256=lora_w_sha,
            parent_nbytes=sum(int(p.numel()) * 4 for p in parent_lm.parameters()),
            child_nbytes_packed_est=sum(int(p.numel()) * 4 for p in resumed_model.parameters()),
            sparsity_fraction=0.0,
            max_abs_error=0.0,
            mse=0.0,
            snr_db=None,
        )
        lora_cfg = OptimizationExperimentConfig(
            experiment_id="opt_lora_sft_001",
            method=OptimizationMethod.FINE_TUNING,
            mode="lora",
            parent_model_ids=(parent_card.model_id,),
            child_model_id="micro-lm-lora-sft",
            hyperparams={"rank": sft_cfg.lora_rank, "steps": sft_res1.steps_completed + sft_res2.steps_completed},
            max_allowed_accuracy_drop=0.25,
            max_allowed_latency_regression_ratio=5.0,
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        lora_card = OptimizationLab.build_child_model_card(parent_card, lora_cfg, weight_metrics=lora_wm)
        registry.discover(lora_card)
        lifecycle.register_discovered(lora_card.model_id)
        registry.check_eligibility(lora_card.model_id, raise_on_failure=True)
        lora_rep = suite.evaluate(
            lora_card.model_id,
            build_micro_lm_predictor(resumed_model),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        lora_opt_rec = lab.compare_and_record(
            lora_cfg,
            parent_report=parent_rep,
            baseline_report=base_rep,
            child_report=lora_rep,
            weight_metrics=lora_wm,
        )
        lora_ptr = _record_opt_in_store_and_ledger(store=store, ledger=ledger, opt_rec=lora_opt_rec, label="lora_opt")
        lifecycle.transition(lora_card.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")
        lifecycle.transition(lora_card.model_id, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="evaluated", benchmark_report=lora_rep)
        lifecycle.transition(lora_card.model_id, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="candidate")
        if lora_opt_rec.passed_quality_gate:
            lifecycle.transition(
                lora_card.model_id,
                ModelLifecycleState.QUALIFIED,
                role=AuthorityRole.PROMOTION_GATE,
                reason="lora_qualified",
                benchmark_report=lora_rep,
                reference_report=parent_rep,
                max_regression_drop=0.25,
                evidence_pointer=lora_ptr,
                allow_fixture_promotion=True,
            )
            lifecycle.transition(
                lora_card.model_id,
                ModelLifecycleState.ACTIVE,
                role=AuthorityRole.PROMOTION_GATE,
                reason="lora_active",
                evidence_pointer=lora_ptr,
                slot=slot_name,
                allow_fixture_promotion=True,
            )

        # 6. Compression (Prune -> Quantize INT8)
        prune_res = prune_torch_model_weights(
            resumed_model,
            sparsity=prune_sparsity,
            mode="structured",
            prior_methods=(OptimizationMethod.FINE_TUNING,),
            checkpoint_dir=root / "checkpoints" / "pruned_structured",
            model_id="micro-lm-pruned",
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        quant_res = quantize_torch_model_weights(
            prune_res.model,
            mode="int8",
            prior_methods=(OptimizationMethod.FINE_TUNING,),
            checkpoint_dir=root / "checkpoints" / "compressed_int8",
            model_id="micro-lm-compressed-int8",
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        comp_cfg = OptimizationExperimentConfig(
            experiment_id="opt_prune_int8_002",
            method=OptimizationMethod.QUANTIZATION,
            mode="int8",
            parent_model_ids=(lora_card.model_id,),
            child_model_id="micro-lm-compressed-int8",
            prior_methods_in_lineage=(OptimizationMethod.FINE_TUNING, OptimizationMethod.PRUNING),
            max_allowed_accuracy_drop=0.25,
            max_allowed_latency_regression_ratio=5.0,
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        comp_card = OptimizationLab.build_child_model_card(
            lora_card,
            comp_cfg,
            weight_metrics=replace(quant_res.weight_metrics, child_weight_sha256=quant_res.safetensors_sha256),
        )
        registry.discover(comp_card)
        lifecycle.register_discovered(comp_card.model_id)
        registry.check_eligibility(comp_card.model_id, raise_on_failure=True)
        comp_rep = suite.evaluate(
            comp_card.model_id,
            build_micro_lm_predictor(quant_res.model),
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        )
        comp_opt_rec = lab.compare_and_record(
            comp_cfg,
            parent_report=lora_rep,
            baseline_report=base_rep,
            child_report=comp_rep,
            weight_metrics=quant_res.weight_metrics,
        )
        comp_ptr = _record_opt_in_store_and_ledger(store=store, ledger=ledger, opt_rec=comp_opt_rec, label="comp_opt")
        lifecycle.transition(comp_card.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")
        lifecycle.transition(comp_card.model_id, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="evaluated", benchmark_report=comp_rep)
        lifecycle.transition(comp_card.model_id, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="candidate")

        rolled_back_to: str | None = None
        if comp_opt_rec.passed_quality_gate:
            lifecycle.transition(
                comp_card.model_id,
                ModelLifecycleState.QUALIFIED,
                role=AuthorityRole.PROMOTION_GATE,
                reason="compressed_qualified",
                benchmark_report=comp_rep,
                reference_report=lora_rep,
                max_regression_drop=0.25,
                evidence_pointer=comp_ptr,
                allow_fixture_promotion=True,
            )
            lifecycle.transition(
                comp_card.model_id,
                ModelLifecycleState.ACTIVE,
                role=AuthorityRole.PROMOTION_GATE,
                reason="compressed_active",
                evidence_pointer=comp_ptr,
                slot=slot_name,
                allow_fixture_promotion=True,
            )
            # Prove rollback slot works deterministically back to the previously active model.
            rolled_back_to = lifecycle.rollback_slot(
                slot_name,
                role=AuthorityRole.PROMOTION_GATE,
                reason="verify_rollback_slot_integrity",
                evidence_pointer=lora_ptr if lora_opt_rec.passed_quality_gate else parent_ptr,
            )

        chain_status = ledger.verify_chain(require_anchor=False)
        store_ok, store_bad = store.verify_all()
        final_mem = collect_memory_report(probe_gpu=False)

    return {
        "passed": bool(
            phase_f.ready
            and sft_res1.all_losses_finite
            and sft_res2.all_losses_finite
            and sft_res2.resumed_from_step == sft_res1.steps_completed
            and comp_opt_rec.passed_quality_gate
            and chain_status["valid"]
            and store_ok
        ),
        "provenance_kind": ModelProvenanceKind.FIXTURE_SIMULATED.value,
        "is_fixture_simulated": True,
        "real_open_weight_qualified": False,
        "phase_f_readiness": phase_f.to_dict(),
        "corpus_manifest": corpus_manifest.to_dict(),
        "baseline_report": {
            "model_id": base_rep.model_id,
            "overall_accuracy": base_rep.overall_accuracy,
            "heldout_accuracy": base_rep.heldout_accuracy,
            "invalid_output_rate": base_rep.invalid_output_rate,
            "latency_median_ms": base_rep.latency_median_ms,
            "latency_p95_ms": base_rep.latency_p95_ms,
            "peak_rss_mib": base_rep.peak_rss_mib,
        },
        "parent_report": {
            "model_id": parent_rep.model_id,
            "overall_accuracy": parent_rep.overall_accuracy,
            "heldout_accuracy": parent_rep.heldout_accuracy,
            "invalid_output_rate": parent_rep.invalid_output_rate,
            "latency_median_ms": parent_rep.latency_median_ms,
            "latency_p95_ms": parent_rep.latency_p95_ms,
            "peak_rss_mib": parent_rep.peak_rss_mib,
        },
        "lora_training_initial": sft_res1.to_dict(),
        "lora_training_resumed": sft_res2.to_dict(),
        "lora_report": {
            "model_id": lora_rep.model_id,
            "overall_accuracy": lora_rep.overall_accuracy,
            "heldout_accuracy": lora_rep.heldout_accuracy,
            "invalid_output_rate": lora_rep.invalid_output_rate,
            "latency_median_ms": lora_rep.latency_median_ms,
            "latency_p95_ms": lora_rep.latency_p95_ms,
            "peak_rss_mib": lora_rep.peak_rss_mib,
        },
        "prune_metrics": prune_res.weight_metrics.to_dict(),
        "prune_safetensors_sha256": prune_res.safetensors_sha256,
        "quantize_metrics": quant_res.weight_metrics.to_dict(),
        "quantize_safetensors_sha256": quant_res.safetensors_sha256,
        "compressed_report": {
            "model_id": comp_rep.model_id,
            "overall_accuracy": comp_rep.overall_accuracy,
            "heldout_accuracy": comp_rep.heldout_accuracy,
            "invalid_output_rate": comp_rep.invalid_output_rate,
            "latency_median_ms": comp_rep.latency_median_ms,
            "latency_p95_ms": comp_rep.latency_p95_ms,
            "peak_rss_mib": comp_rep.peak_rss_mib,
        },
        "optimization_records": [r.to_dict() for r in lab.records()],
        "lifecycle_active_in_slot": lifecycle.active_model(slot_name),
        "rolled_back_to": rolled_back_to,
        "ledger_chain": chain_status,
        "artifact_store_ok": store_ok,
        "artifact_store_bad": store_bad,
        "memory_report": final_mem.to_dict(),
        "note": f"Evaluated using {base_ptr.label}, {parent_ptr.label}, {lora_ptr.label}, {comp_ptr.label}",
    }
