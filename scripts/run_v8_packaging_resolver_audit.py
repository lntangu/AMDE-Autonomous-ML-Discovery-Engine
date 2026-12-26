"""Priority 5 — V8 Single-Distribution Optional-Extras Resolver Matrix Audit.

Uses `uv pip compile` (standard PEP 508 resolver, zero edits to `pyproject.toml`, zero PyPI publish)
to measure exact resolved dependency graphs across:
- `v7_1_1_default` (current base dependencies)
- `v8_minimal_core` (`psutil`, `numpy`, `scipy`, `scikit-learn`)
- `v8_gbdt` (`minimal + [gbdt]`)
- `v8_viz` (`minimal + [viz]`)
- `v8_signing` (`minimal + [signing]`)
- `v8_aim` (`minimal`)
- `v8_full_vision` (`minimal + [full-vision]`)
- `v8_full_audio` (`minimal + [full-audio]`)
- `v8_full_all_extras` (`minimal + [gbdt,viz,signing,full-vision,full-audio]`)

Also inspects exact installed size & cold-import / CLI latency of the existing clean wheel venv
if available, and verifies `CVE-2026-92786` (`lightgbm`) and `CVE-2026-137940` (`pillow`) presence.

Outputs `evidence/packaging_resolver_matrix_v2.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

UV = "/home/lnta/.local/bin/uv"

PROFILES: dict[str, list[str]] = {
    "v7_1_1_default": [
        "psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3",
        "lightgbm>=4.0", "xgboost>=2.0.0", "catboost>=1.2.0", "pandas>=2.0", "matplotlib>=3.7",
    ],
    "v8_minimal_core": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3"],
    "v8_gbdt": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "lightgbm>=4.0", "xgboost>=2.0.0", "catboost>=1.2.0"],
    "v8_viz": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "matplotlib>=3.7", "pandas>=2.0"],
    "v8_signing": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "cryptography>=42.0"],
    "v8_aim": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3"],
    "v8_full_vision": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "torch>=2.1", "torchvision>=0.16"],
    "v8_full_audio": ["psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "torch>=2.1", "transformers>=4.40"],
    "v8_full_all_extras": [
        "psutil>=5.9", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3",
        "lightgbm>=4.0", "xgboost>=2.0.0", "catboost>=1.2.0", "pandas>=2.0", "matplotlib>=3.7",
        "cryptography>=42.0", "torch>=2.1", "torchvision>=0.16", "transformers>=4.40",
    ],
}

HEAVY_FLAGS = ("nvidia-", "torch", "lightgbm", "xgboost", "catboost", "pillow", "matplotlib", "pandas", "transformers")


def _resolve(reqs: list[str], *, python_version: str = "3.12") -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as tf:
        tf.write("\n".join(reqs) + "\n")
        in_path = Path(tf.name)
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [UV, "pip", "compile", "--python-version", python_version, "--quiet", "--no-header", "--no-annotate", str(in_path)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        el_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if proc.returncode != 0:
            return {"status": "RESOLVE_ERROR", "stderr": proc.stderr[:300], "resolve_ms": el_ms}
        pkgs = sorted(
            ln.strip()
            for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.strip().startswith("#") and "==" in ln
        )
        names_l = [p.split("==")[0].lower() for p in pkgs]
        flagged = [p for p in pkgs if any(tok in p.split("==")[0].lower() for tok in HEAVY_FLAGS)]
        return {
            "status": "RESOLVED",
            "python_version": python_version,
            "resolve_ms": el_ms,
            "package_count": len(pkgs),
            "packages": pkgs,
            "flagged_heavy_or_advisory_pkgs": flagged,
            "contains_nvidia_cuda": any(n.startswith("nvidia-") for n in names_l),
            "contains_lightgbm_cve_2026_92786": any(p.lower() == "lightgbm==4.7.0" for p in pkgs),
            "contains_pillow_cve_2026_137940": any(p.lower() == "pillow==13.0.0" for p in pkgs),
        }
    finally:
        in_path.unlink(missing_ok=True)


def _measure_clean_venv() -> dict:
    venv_py = Path("/tmp/amde_cli_OjrrMD/venv/bin/python")
    if not venv_py.exists():
        return {"status": "CLEAN_VENV_NOT_FOUND"}
    venv_root = venv_py.parent.parent
    total_bytes = 0
    for root, _, files in os.walk(venv_root / "lib"):
        for f in files:
            try:
                total_bytes += (Path(root) / f).stat().st_size
            except OSError:
                pass
    # Measure cold import latency of amde_v8 + CLI --help + verify heavy ML stays lazy!
    def _run_ms(args: list[str]) -> tuple[int, float, str]:
        t0 = time.perf_counter()
        p = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
        return p.returncode, round((time.perf_counter() - t0) * 1000.0, 2), (p.stdout + p.stderr).strip()[:200]

    rc_imp, imp_ms, imp_out = _run_ms([str(venv_py), "-c", "import sys, amde_v8; print(any(m in sys.modules for m in ('numpy','scipy','sklearn','pandas','matplotlib','lightgbm','xgboost','catboost','torch')))"])
    cli_bin = venv_py.parent / "amde-v8"
    rc_cli, cli_ms, cli_out = _run_ms([str(cli_bin), "--help"])
    rc_miss, _, miss_out = _run_ms([str(venv_py), "-c", "import amde_v8.time_series_pack as t; print(t.SUPPORTED_CALIBRATION_POLICIES)"])
    pip_list = subprocess.run([UV, "pip", "list", "--python", str(venv_py), "--format", "freeze"], capture_output=True, text=True, timeout=15, check=False)
    dists = [ln.strip() for ln in pip_list.stdout.splitlines() if ln.strip() and "==" in ln or "@ " in ln or re.match(r"^[A-Za-z0-9_.-]+==", ln)]
    return {
        "status": "MEASURED",
        "venv_path": str(venv_root),
        "installed_lib_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "installed_dist_count": len(dists),
        "cold_import_amde_v8_ms": imp_ms,
        "cold_import_rc": rc_imp,
        "eager_heavy_ml_imported": imp_out,
        "cli_amde_v8_help_ms": cli_ms,
        "cli_rc": rc_cli,
        "cli_out_prefix": cli_out[:120],
        "time_series_import_rc": rc_miss,
        "time_series_check": miss_out[:120],
    }


def main() -> int:
    matrix = {}
    for name, reqs in PROFILES.items():
        r = _resolve(reqs, python_version="3.12")
        matrix[name] = r
        print("RESOLVED", name, "count=", r.get("package_count"), "cuda=", r.get("contains_nvidia_cuda"), "lgbm_cve=", r.get("contains_lightgbm_cve_2026_92786"), "pil_cve=", r.get("contains_pillow_cve_2026_137940"))
    clean_venv = _measure_clean_venv()
    print("CLEAN_VENV:", clean_venv)

    out = {
        "schema": "amde-v8-packaging-resolver-matrix/2.0.0",
        "preserves_v1": "evidence/packaging_dependency_graph_v1.json",
        "resolver": "uv pip compile (PEP 508 standard resolver, Linux x86_64 Py3.12 target)",
        "migration_architecture": {
            "recommended_model": "Single canonical `amde-automl` distribution with optional extras in v8.0.0 (zero dual-distribution file ownership conflict).",
            "optional_meta_package": "`amde-v8-classic` only as empty meta-package depending on `amde-automl==8.0.0` (zero files under src/amde_v8).",
            "v7_1_1_preserved": True,
            "published_in_this_mission": False,
        },
        "profiles": matrix,
        "minimal_clean_wheel_venv_measurements": clean_venv,
    }
    Path("evidence/packaging_resolver_matrix_v2.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE evidence/packaging_resolver_matrix_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
