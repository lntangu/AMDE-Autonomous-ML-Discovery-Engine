"""Unified developer CLI for AMDE V7.5 Foundation (zero eager heavy ML imports)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sqlite3
import sys
from typing import Any

from amde_v75 import (
    AIM_ULTRA_GA_COMMIT,
    AIM_ULTRA_GA_TAG,
    IR_SCHEMA_VERSION,
    NUMERIC_CONTRACT_VERSION,
    __version__,
)
from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter
from amde_v75.compute import load_verified_native_core
from amde_v75.core import RuntimeConfig, strict_json_loads
from amde_v75.extensions import V8_EXTENSION_CAPABILITIES
from amde_v75.ir import IRProgram, IntelligencePlanIR
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.resources import ResourceControllerV2


def _emit(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amde-v75", description="AMDE V7.5 Foundation CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show version, contracts, and V8 extension points.")
    sub.add_parser("doctor", help="Run stdlib-only health diagnostics.")
    sub.add_parser("sbom", help="Emit deterministic CycloneDX-style dependency SBOM.")

    ag = sub.add_parser("agkti", help="AGKTI knowledge package commands.")
    ag_sub = ag.add_subparsers(dest="ag_cmd", required=True)
    ag_v = ag_sub.add_parser("verify", help="Verify AGKTI Engineering Knowledge Package SHA-256.")
    ag_v.add_argument("--dir", type=Path, default=Path(RuntimeConfig().agkti_package_dir))

    ir = sub.add_parser("ir", help="IR validation commands.")
    ir_sub = ir.add_subparsers(dest="ir_cmd", required=True)
    ir_val = ir_sub.add_parser("validate", help="Validate an IRProgram or IntelligencePlanIR JSON file.")
    ir_val.add_argument("file", type=Path)

    au = sub.add_parser("aim-ultra", help="Read-only AIM ULTRA GA adapter commands.")
    au_sub = au.add_subparsers(dest="au_cmd", required=True)
    au_sub.add_parser("status", help="Verify read-only AIM ULTRA GA tag and replay digest.")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "info":
        _emit({
            "version": __version__,
            "ir_schema_version": IR_SCHEMA_VERSION,
            "numeric_contract_version": NUMERIC_CONTRACT_VERSION,
            "aim_ultra_ga": {"tag": AIM_ULTRA_GA_TAG, "commit": AIM_ULTRA_GA_COMMIT, "integration": "read_only_subprocess_adapter"},
            "v8_extensions": V8_EXTENSION_CAPABILITIES,
            "heavy_ml_loaded_on_startup": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
        })
        return 0

    if args.cmd == "doctor":
        nat = load_verified_native_core()
        rc = ResourceControllerV2()
        agkti_ok = False
        agkti_sha = None
        try:
            kc = AgktiKnowledgeClient(RuntimeConfig().agkti_package_dir)
            agkti_ok = True
            agkti_sha = kc.manifest.get("package_sha256")
        except Exception:
            agkti_ok = False
        au = AimUltraGaAdapter().verify_ga_anchor()
        _emit({
            "python": platform.python_version(),
            "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version,
            "native_core_loaded": nat is not None,
            "native_contract": nat.egraph_contract_version() if nat is not None else "python_reference",
            "resources": rc.verify_enforcement().to_dict(),
            "agkti_package_verified": agkti_ok,
            "agkti_package_sha256": agkti_sha,
            "aim_ultra_ga_verified": au.ok,
            "heavy_ml_loaded": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
        })
        return 0

    if args.cmd == "sbom":
        components = []
        for dist_name in ("amde-v75-foundation", "numpy", "scikit-learn", "psutil", "pytest", "ruff"):
            try:
                ver = importlib.metadata.version(dist_name)
                components.append({"name": dist_name, "version": ver, "installed": True})
            except importlib.metadata.PackageNotFoundError:
                components.append({"name": dist_name, "version": None, "installed": False})
        _emit({"bomFormat": "CycloneDX-minimal", "specVersion": "1.5", "component": {"name": "amde-v75-foundation", "version": __version__}, "dependencies": components})
        return 0

    if args.cmd == "agkti" and args.ag_cmd == "verify":
        kc = AgktiKnowledgeClient(args.dir)
        _emit({"valid": True, "schema_version": kc.manifest["schema_version"], "package_sha256": kc.manifest["package_sha256"], "counts": kc.manifest["counts"]})
        return 0

    if args.cmd == "ir" and args.ir_cmd == "validate":
        data = strict_json_loads(args.file.read_text(encoding="utf-8"))
        if "plan_id" in data:
            plan = IntelligencePlanIR(**data)
            plan.validate()
            _emit({"valid": True, "kind": "IntelligencePlanIR", "schema_version": plan.schema_version})
        else:
            prog = IRProgram.from_dict(data)
            prog.validate()
            _emit({"valid": True, "kind": "IRProgram", "structural_hash": prog.structural_hash()})
        return 0

    if args.cmd == "aim-ultra" and args.au_cmd == "status":
        res = AimUltraGaAdapter().verify_ga_anchor()
        _emit(res.__dict__)
        return 0 if res.ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
