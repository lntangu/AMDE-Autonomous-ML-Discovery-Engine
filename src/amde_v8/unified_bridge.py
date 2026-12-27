"""Unified architectural bridge across AMDE `7.1.1`, AIM ULTRA GA, V7.5, and V8.

Guarantees:
- Stdlib-only module import with zero eager heavy-ML (`numpy`, `sklearn`, `torch`,
  `lightgbm`) or `psutil` imports (`PR-010`).
- Uses `importlib.util.find_spec` for cross-layer detection so `classic` installs
  and lean CLI invocations stay decoupled from optional packages.
- Preserves existing public APIs across `src/amde/`, `src/amde_v75/`, and `src/amde_v8/`
  while exposing one canonical contract view for resources, verification authority,
  profile orchestration, AGKTI pinning, and AIM ULTRA GA read-only integration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from amde_v75 import (
    AIM_ULTRA_GA_COMMIT,
    AIM_ULTRA_GA_TAG,
    IR_SCHEMA_VERSION,
    NUMERIC_CONTRACT_VERSION,
)
from amde_v75 import __version__ as V75_VERSION
from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter
from amde_v75.core import AmdeV75Error
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.resources import ResourceControllerV2
from amde_v8 import V75_BASE_TAG, V8_SLICE_STATUS, __version__ as V8_VERSION
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.failure_frontier import seed_default_v8_frontier
from amde_v8.profiles import ALL_PROFILES, PROFILE_SPECS

UNIFIED_STATUS_SCHEMA = "amde-unified-status/1.0.0"
DEFAULT_VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"
DEFAULT_AGKTI_DIR = DEFAULT_VENDOR_DIR / "agkti_eng_pkg_v1.1.0"
DEFAULT_AGKTI_PIN_FILE = DEFAULT_VENDOR_DIR / "AGKTI_PIN.json"
_HEAVY_ML_MODULES = ("numpy", "sklearn", "torch", "lightgbm")

_TRACKED_LAYER_SPECS: tuple[str, ...] = (
    "amde",
    "amde.aim_ultra",
    "amde.runtime.resources",
    "amde.ledger.event_ledger",
    "amde.aim_ultra.resource_v2",
    "amde.aim_ultra.ledger_wal",
    "amde.aim_ultra.verification",
    "amde.aim_ultra.world_model",
    "amde_v75",
    "amde_v75.resources",
    "amde_v75.ledger",
    "amde_v75.adapters.aim_ultra_ga",
    "amde_v8",
    "amde_v8.world_model",
    "amde_v8.verifier",
    "amde_v8.voi",
    "amde_v8.optimizer_router",
    "amde_v8.domain_packs",
    "amde_v8.failure_frontier",
    "amde_v8.unified_bridge",
    "_amde_v75_core",
)


@dataclass(frozen=True)
class ResourceContractView:
    """Clarifies authoritative vs specialized resource controllers without deletion."""

    authoritative_lean_controller: str
    aim_ultra_controller: str
    legacy_runtime_monitor: str
    live_report: dict[str, Any]
    note: str = (
        "amde_v75.resources.ResourceControllerV2 is the zero-dependency enforcement truth source; "
        "amde.aim_ultra.resource_v2 adds psutil 6-metric accounting; amde.runtime.resources provides "
        "legacy hardware/GPU monitoring."
    )


@dataclass(frozen=True)
class VerificationAuthorityBoundary:
    """Explicit separation between proposal engines and verification authority."""

    aim_proposal_role: str = "PROPOSAL_ONLY"
    independent_verifier_role: str = "AUTHORITATIVE"
    system3_authority_preserved: bool = True
    aim_ultra_ga_read_only: bool = True
    aim_ultra_ga_tag: str = AIM_ULTRA_GA_TAG
    aim_ultra_ga_commit: str = AIM_ULTRA_GA_COMMIT
    v75_base_tag: str = V75_BASE_TAG
    regime_router_mode: str = "SHADOW_MODE_ONLY"
    voi_calibration_status: str = "INSUFFICIENT_EVIDENCE_UNCALIBRATED"


from amde_v8.capability_registry import _module_exists_without_import


def detect_layer_availability() -> dict[str, bool]:
    """Probe module presence without importing parent packages or optional deps."""
    return {mod_name: _module_exists_without_import(mod_name) for mod_name in _TRACKED_LAYER_SPECS}


def _primary_distribution_version() -> str:
    try:
        return importlib.metadata.version("amde-automl")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed-editable"


def _verify_agkti_pin(agkti_dir: Path, pin_file: Path) -> dict[str, Any]:
    pin_data: dict[str, Any] | None = None
    if pin_file.is_file():
        try:
            loaded = json.loads(pin_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                return {"verified": False, "pin_matched": False, "reason": "corrupt_pin_file_non_dict"}
            pin_data = loaded
        except (OSError, ValueError) as exc:
            return {"verified": False, "pin_matched": False, "reason": f"corrupt_pin_file:{type(exc).__name__}"}
    if not agkti_dir.is_dir():
        return {
            "verified": False,
            "package_dir": str(agkti_dir),
            "pin_file_present": pin_data is not None,
            "expected_sha256": pin_data.get("package_sha256") if pin_data else None,
            "reason": "agkti_package_dir_absent",
        }
    if pin_data is None or not pin_data.get("package_sha256"):
        return {
            "verified": False,
            "pin_matched": False,
            "package_dir": str(agkti_dir),
            "pin_file_present": False,
            "reason": "agkti_pin_file_missing_or_incomplete",
        }
    try:
        client = AgktiKnowledgeClient(agkti_dir)
        actual_sha = client.manifest.get("package_sha256")
        expected_sha = pin_data.get("package_sha256")
        pin_matched = actual_sha == expected_sha
        return {
            "verified": bool(pin_matched),
            "schema_version": client.manifest.get("schema_version"),
            "package_sha256": actual_sha,
            "expected_sha256": expected_sha,
            "pin_matched": pin_matched,
            "counts": client.manifest.get("counts"),
            "agkti_export_commit": pin_data.get("agkti_export_commit"),
        }
    except (AmdeV75Error, OSError, ValueError, KeyError, RuntimeError) as exc:
        return {
            "verified": False,
            "package_dir": str(agkti_dir),
            "pin_file_present": pin_data is not None,
            "reason": f"{type(exc).__name__}: {exc}",
        }


def build_unified_platform_status(
    *,
    agkti_dir: Path | None = None,
    pin_file: Path | None = None,
    git_dir: Path | None = None,
) -> dict[str, Any]:
    """Return a single coherent, zero-heavy-ML snapshot of the unified AMDE platform."""
    resolved_agkti = agkti_dir if agkti_dir is not None else DEFAULT_AGKTI_DIR
    resolved_pin = pin_file if pin_file is not None else DEFAULT_AGKTI_PIN_FILE
    resource_report = ResourceControllerV2().verify_enforcement().to_dict()
    resource_view = ResourceContractView(
        authoritative_lean_controller="amde_v75.resources.ResourceControllerV2",
        aim_ultra_controller="amde.aim_ultra.resource_v2.ResourceControllerV2",
        legacy_runtime_monitor="amde.runtime.resources.HardwareInfo",
        live_report=resource_report,
    )
    boundary = VerificationAuthorityBoundary()
    adapter = AimUltraGaAdapter(git_dir=git_dir)
    ga_result = adapter.verify_ga_anchor()
    pack_validation = DomainPackRegistry().validate_all()
    frontier_count = len(seed_default_v8_frontier())

    from amde_v8.anmc import ANMC_VERSION, is_anmc_disabled

    return {
        "schema_version": UNIFIED_STATUS_SCHEMA,
        "package_authority": "amde-automl",
        "primary_distribution_version": _primary_distribution_version(),
        "v75_version": V75_VERSION,
        "v8_version": V8_VERSION,
        "anmc": {
            "version": ANMC_VERSION,
            "disabled": is_anmc_disabled(),
            "allow_auto_download": False,
            "amf_bridge_lazy_only": True,
        },
        "ir_schema_version": IR_SCHEMA_VERSION,
        "numeric_contract_version": NUMERIC_CONTRACT_VERSION,
        "v8_slice_status": dict(V8_SLICE_STATUS),
        "profiles": {
            name: {
                "distribution_name": PROFILE_SPECS[name].distribution_name,
                "requires_aim": PROFILE_SPECS[name].requires_aim,
                "requires_llm": PROFILE_SPECS[name].requires_llm,
                "requires_gpu": PROFILE_SPECS[name].requires_gpu,
            }
            for name in ALL_PROFILES
        },
        "layers": detect_layer_availability(),
        "resource_contract": asdict(resource_view),
        "verification_boundary": asdict(boundary),
        "ledger_architecture": {
            "legacy_async_ledger": "amde.ledger.event_ledger (async writer, synchronous=NORMAL)",
            "aim_ultra_durable_wal": "amde.aim_ultra.ledger_wal (synchronous=FULL, BEGIN IMMEDIATE)",
            "v75_v8_lean_wal": "amde_v75.ledger.WalEventLedger (stdlib-only SQLite WAL hash chain)",
        },
        "world_model_separation": {
            "aim_ultra_surrogate": "amde.aim_ultra.world_model.CalibratedDiscoveryWorldModel (Bayesian ridge, numpy)",
            "v8_temporal_graph": "amde_v8.world_model.WorldModelEngine (entity-relation-contradiction, stdlib WAL)",
        },
        "agkti": _verify_agkti_pin(resolved_agkti, resolved_pin),
        "aim_ultra_ga": {
            "ok": ga_result.ok,
            "upstream_tag": ga_result.upstream_tag,
            "upstream_commit": ga_result.upstream_commit,
            "error_class": ga_result.error_class,
            "message": ga_result.message,
        },
        "domain_packs": {
            "all_valid": pack_validation["all_valid"],
            "count": pack_validation["count"],
        },
        "failure_frontier_default_entries": frontier_count,
        "heavy_ml_loaded": any(m in sys.modules for m in _HEAVY_ML_MODULES),
    }


__all__ = [
    "DEFAULT_AGKTI_DIR",
    "DEFAULT_AGKTI_PIN_FILE",
    "UNIFIED_STATUS_SCHEMA",
    "ResourceContractView",
    "VerificationAuthorityBoundary",
    "build_unified_platform_status",
    "detect_layer_availability",
]
