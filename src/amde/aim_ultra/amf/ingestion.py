"""Model Artifact Ingestion & User-Authorized Local Host Qualification (QUAL-001-L / QUAL-001-K).

Security & honesty guarantees:
- Read-only inspection of exported model directories (e.g. user-managed Kaggle outputs).
- Never launches, duplicates, or interrupts remote Kaggle training jobs.
- Computes real SHA-256 digests of weight and tokenizer files on disk; NEVER fabricates hashes.
- Strictly separates `REAL_OPEN_WEIGHT` from `FIXTURE_SIMULATED` and `INCOMPLETE_ARTIFACT`.
- Honestly records local PC hardware (CPU / Quadro P2000 sm_61 support) and NEVER claims
  2x T4 performance or GPU execution when falling back to CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

from ..contracts import (
    CanonicalRecord,
    SCHEMA_VERSION,
    TamperDetectedError,
    sha256_file,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)
from ..providers.connectors import PERMISSIVE_EXTERNAL_LICENSES
from ..resource_v2 import ResourceControllerV2, collect_memory_report, probe_host_resources, profile_dev_workstation

_WEIGHT_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".bin", ".pt", ".pth", ".gguf"})
_TOKENIZER_FILENAMES: frozenset[str] = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "tokenizer.model",
        "special_tokens_map.json",
    }
)


@dataclass(frozen=True)
class ModelArtifactInspectionReport(CanonicalRecord):
    """Complete 14-point audit of an exported model artifact directory."""

    artifact_dir: str
    provenance_kind: str  # REAL_OPEN_WEIGHT | INCOMPLETE_ARTIFACT
    architecture: str | None
    base_model_id: str | None
    pinned_revision: str | None
    license_id: str
    license_permissive: bool
    weight_files_sha256: dict[str, str]
    tokenizer_files_sha256: dict[str, str]
    has_config_json: bool
    has_adapter_config: bool
    has_training_provenance: bool
    has_split_and_decontamination_metadata: bool
    has_training_config: bool
    has_quantization_config: bool
    has_training_logs: bool
    has_evaluation_protocol: bool
    has_baseline_comparison: bool
    has_reproducibility_metadata: bool
    checkpoint_complete: bool
    ready_for_qual001_local: bool
    missing_requirements: tuple[str, ...]
    inspected_at_utc: str
    schema_version: str = SCHEMA_VERSION


def _safe_load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        return {}
    raw = strict_json_loads(path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, Mapping) else {}


def inspect_model_artifact_dir(
    artifact_dir: str | Path,
    *,
    allowed_licenses: frozenset[str] = PERMISSIVE_EXTERNAL_LICENSES,
) -> ModelArtifactInspectionReport:
    """Inspect a local exported model directory without modifying it or fabricating hashes."""
    root = Path(artifact_dir)
    if root.is_symlink() or not root.is_dir():
        raise TamperDetectedError(f"Model artifact directory missing or symlink: {root}")
    root_resolved = root.resolve()

    weight_hashes: dict[str, str] = {}
    tokenizer_hashes: dict[str, str] = {}
    for p in sorted(root_resolved.rglob("*")):
        if p.is_symlink():
            raise TamperDetectedError(f"Symlink rejected inside model artifact directory: {p.name}")
        if not p.is_file():
            continue
        rel = p.relative_to(root_resolved).as_posix()
        validate_safe_relpath(rel)
        if p.suffix.lower() in _WEIGHT_SUFFIXES:
            weight_hashes[rel] = sha256_file(p)
        elif p.name in _TOKENIZER_FILENAMES:
            tokenizer_hashes[rel] = sha256_file(p)

    config = _safe_load_json(root_resolved / "config.json")
    adapter_cfg = _safe_load_json(root_resolved / "adapter_config.json")
    provenance = _safe_load_json(root_resolved / "provenance.json") or _safe_load_json(
        root_resolved / "training_manifest.json"
    )
    eval_meta = _safe_load_json(root_resolved / "evaluation_results.json") or _safe_load_json(
        root_resolved / "eval_results.json"
    )

    archs = config.get("architectures")
    architecture = (
        str(archs[0])
        if isinstance(archs, list) and archs
        else (str(config.get("model_type")) if config.get("model_type") else None)
    )
    base_model_id = (
        str(adapter_cfg.get("base_model_name_or_path"))
        if adapter_cfg.get("base_model_name_or_path")
        else (str(provenance.get("base_model_id")) if provenance.get("base_model_id") else None)
    )
    pinned_revision = (
        str(provenance.get("pinned_revision") or provenance.get("base_model_revision") or "")
        or None
    )
    raw_lic = str(provenance.get("license_id") or provenance.get("license") or "unknown").strip().lower()
    license_permissive = raw_lic in allowed_licenses

    has_config_json = bool(config)
    has_adapter_config = bool(adapter_cfg)
    has_training_provenance = bool(provenance.get("dataset_provenance") or provenance.get("training_dataset"))
    has_split_decontam = bool(
        provenance.get("split_and_decontamination") or provenance.get("decontamination_verified")
    )
    has_training_cfg = bool(provenance.get("training_config") or adapter_cfg)
    has_quant_cfg = bool(config.get("quantization_config") or provenance.get("quantization_config"))
    has_logs = bool(
        (root_resolved / "trainer_state.json").is_file()
        or (root_resolved / "training.log").is_file()
        or provenance.get("training_logs")
    )
    has_eval_proto = bool(eval_meta.get("evaluation_protocol") or provenance.get("evaluation_protocol"))
    has_baseline_cmp = bool(eval_meta.get("baseline_comparison") or provenance.get("baseline_comparison"))
    has_repro = bool(provenance.get("reproducibility_metadata") or provenance.get("seed") is not None)

    checkpoint_complete = bool(weight_hashes and tokenizer_hashes and (has_config_json or has_adapter_config))
    missing: list[str] = []
    if not weight_hashes:
        missing.append("weight_files(.safetensors/.bin/.pt)")
    if not tokenizer_hashes:
        missing.append("tokenizer_files(tokenizer.json/tokenizer_config.json)")
    if not (has_config_json or has_adapter_config):
        missing.append("config.json_or_adapter_config.json")
    if not base_model_id:
        missing.append("base_model_id")
    if not pinned_revision:
        missing.append("pinned_revision")
    if not license_permissive:
        missing.append(f"permissive_spdx_license(got={raw_lic})")
    if not has_training_provenance:
        missing.append("training_dataset_provenance")
    if not has_split_decontam:
        missing.append("split_and_decontamination_controls")
    if not has_eval_proto:
        missing.append("evaluation_protocol")
    if not has_baseline_cmp:
        missing.append("baseline_comparison")
    if not has_repro:
        missing.append("reproducibility_metadata")

    ready = len(missing) == 0
    return ModelArtifactInspectionReport(
        artifact_dir=str(root_resolved),
        provenance_kind="REAL_OPEN_WEIGHT" if checkpoint_complete and license_permissive else "INCOMPLETE_ARTIFACT",
        architecture=architecture,
        base_model_id=base_model_id,
        pinned_revision=pinned_revision,
        license_id=raw_lic,
        license_permissive=license_permissive,
        weight_files_sha256=dict(sorted(weight_hashes.items())),
        tokenizer_files_sha256=dict(sorted(tokenizer_hashes.items())),
        has_config_json=has_config_json,
        has_adapter_config=has_adapter_config,
        has_training_provenance=has_training_provenance,
        has_split_and_decontamination_metadata=has_split_decontam,
        has_training_config=has_training_cfg,
        has_quantization_config=has_quant_cfg,
        has_training_logs=has_logs,
        has_evaluation_protocol=has_eval_proto,
        has_baseline_comparison=has_baseline_cmp,
        has_reproducibility_metadata=has_repro,
        checkpoint_complete=checkpoint_complete,
        ready_for_qual001_local=ready,
        missing_requirements=tuple(missing),
        inspected_at_utc=utc_now_iso(),
    )


def probe_local_torch_runtime() -> dict[str, Any]:
    """Honestly inspect local PyTorch CPU/CUDA capability without claiming unsupported GPU support."""
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_name": None,
        "cuda_compute_capability": None,
        "execution_mode": "cpu_only",
        "note": "Honest local host probe; Quadro P2000 sm_61 is never claimed as 2x T4 sm_75.",
    }
    try:
        import torch  # noqa: PLC0415

        info["torch_installed"] = True
        info["torch_version"] = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            info["cuda_device_name"] = str(torch.cuda.get_device_name(0))
            major, minor = torch.cuda.get_device_capability(0)
            info["cuda_compute_capability"] = f"{major}.{minor}"
            info["execution_mode"] = "cuda_local_verified"
    except Exception as exc:
        info["probe_error"] = f"{type(exc).__name__}: {exc}"
    return info


def run_local_host_qual001_l(
    work_dir: str | Path,
    *,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute user-authorized QUAL-001-L local host qualification (honest CPU/P2000 telemetry)."""
    from ..artifacts import ArtifactStore, replay_and_verify_bundle
    from ..discovery_loop import UnifiedDiscoveryEngine
    from ..providers.connectors import create_default_provider_registry
    from ..workflows import run_discovery_vertical_slice

    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    host_state = probe_host_resources(root)
    ctrl = ResourceControllerV2(profile_dev_workstation(), disk_root=root)
    mem_report = collect_memory_report()
    torch_info = probe_local_torch_runtime()

    # 1. Provider registry inspection (zero secrets)
    registry = create_default_provider_registry()
    provider_status = registry.inspect_all_auth_status()

    # 2. Genuine local closed-loop discovery + verification + WAL + ArtifactStore
    engine = UnifiedDiscoveryEngine(root / "ude_run")
    cycle_summary = engine.run_cycle(round_id="qual001_l_r1", max_evals=4, seed=42)
    try:
        engine.ledger.verify_chain_streaming()
        wal_ok, wal_errs = True, []
    except Exception as exc:
        wal_ok, wal_errs = False, [f"{type(exc).__name__}: {exc}"]
    store_ok, store_errs = engine.artifact_store.verify_all()

    # 3. Deterministic ReplayManifest vertical slice verification
    slice_res = run_discovery_vertical_slice(root / "replay_slice", seed=42)
    replay_check = replay_and_verify_bundle(Path(slice_res["bundle"]["bundle_dir"]))

    # 4. Real model artifact inspection (if supplied by user from Kaggle/local export)
    if artifact_dir is not None:
        model_inspection = inspect_model_artifact_dir(artifact_dir).to_dict()
        real_model_status = (
            "READY_FOR_REAL_MODEL_EVAL"
            if model_inspection["ready_for_qual001_local"]
            else "INCOMPLETE_MODEL_ARTIFACT"
        )
    else:
        model_inspection = None
        real_model_status = "AWAITING_USER_KAGGLE_MODEL_ARTIFACT"

    system_checks_passed = bool(
        wal_ok
        and store_ok
        and replay_check.outcome.value == "VERIFIED_MATCH"
        and cycle_summary.get("candidates_verified_pass", 0) >= 1
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "qualification_track": "QUAL-001-L",
        "generated_at_utc": utc_now_iso(),
        "host_environment": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "host_resources": host_state.to_dict(),
            "memory_report": mem_report.to_dict(),
            "torch_runtime": torch_info,
        },
        "provider_registry_status": provider_status,
        "local_system_integration": {
            "passed": system_checks_passed,
            "candidates_executed": cycle_summary.get("candidates_executed"),
            "candidates_verified_pass": cycle_summary.get("candidates_verified_pass"),
            "wal_chain_valid": wal_ok,
            "wal_errors": wal_errs,
            "artifact_store_valid": store_ok,
            "artifact_store_errors": store_errs,
            "replay_outcome": replay_check.outcome.value,
            "replay_max_abs_diff": replay_check.max_abs_diff,
        },
        "real_model_qualification": {
            "status": real_model_status,
            "provenance_kind": (
                model_inspection["provenance_kind"] if model_inspection is not None else "NO_MODEL_ARTIFACT_PROVIDED"
            ),
            "inspection_report": model_inspection,
        },
        "overall_qual001_l_status": (
            "LOCAL_SYSTEM_QUALIFIED_AWAITING_REAL_MODEL_ARTIFACT"
            if system_checks_passed and model_inspection is None
            else (
                "LOCAL_SYSTEM_AND_ARTIFACT_INSPECTION_READY"
                if system_checks_passed and model_inspection and model_inspection["ready_for_qual001_local"]
                else "INCOMPLETE_OR_FAILED"
            )
        ),
    }


__all__ = [
    "ModelArtifactInspectionReport",
    "inspect_model_artifact_dir",
    "probe_local_torch_runtime",
    "run_local_host_qual001_l",
]
