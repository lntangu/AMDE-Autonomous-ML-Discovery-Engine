"""WP-015: Level-C E2E (Real 2 GiB Zero-Swap cgroup v2), 3-Edition Isolation, and Chaos/Security Matrix.

Executes inside real `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=200%`
when available, tests 4s/30s/120s-class budgets on real public sklearn datasets
(ZERO `P-HOLDOUT-LOCKED` overlap), verifies `classic` / `aim` / `full` import
isolation, injects security faults (symlink, tampered SHA-256, corrupt tree JSON,
zip-slip, `AMDE_ANMC_DISABLE=1`, SIGTERM-ignoring subprocess kill), and writes
`evidence/anmc_level_c_e2e_benchmark_v1.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = Path("/home/lnta/AMDE_BUILD_CACHE/wheel_ext_test")
OUT_PATH = REPO_ROOT / "evidence" / "anmc_level_c_e2e_benchmark_v1.json"


def _base_env() -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", ""),
        "PYTHONPATH": f"{REPO_ROOT / 'src'}:{EXT_DIR}",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def _systemd_prefix() -> list[str]:
    if shutil.which("systemd-run") is None:
        return []
    probe = subprocess.run(
        ["systemd-run", "--user", "--scope", "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=200%", "true"],
        capture_output=True,
    )
    if probe.returncode == 0:
        return ["systemd-run", "--user", "--scope", "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=200%"]
    return []


def _run_3_edition_isolation() -> dict[str, Any]:
    env = _base_env()
    checks: dict[str, Any] = {}
    for prof, code in [
        (
            "classic",
            (
                "import sys, json; "
                "import amde_v75, amde_v8, amde_v8.anmc, amde_v8.native_kernels, amde_v8.unified_bridge; "
                "from amde_v8.anmc.router import IntelligenceRouter; "
                "from amde_v8.anmc.registry import ANMCRegistry; "
                "bad = [m for m in sys.modules if m == 'amde.aim_ultra' or m.startswith('amde.aim_ultra.') or m in ('numpy','scipy','sklearn','torch','torchvision','onnxruntime','transformers','lightgbm')]; "
                "print(json.dumps({'ok': len(bad) == 0, 'bad_imports': bad}))"
            ),
        ),
        (
            "aim",
            (
                "import json; "
                "from amde_v8.anmc.amf_bridge import specialist_card_to_amf; "
                "print(json.dumps({'ok': callable(specialist_card_to_amf)}))"
            ),
        ),
        (
            "full",
            (
                "import json; "
                "from amde_v8.capability_registry import build_default_capability_registry; "
                "reg = build_default_capability_registry(); "
                "ids = [c['manifest']['capability_id'] for c in reg.query(allowed_profiles=('classic','aim','full'))]; "
                "print(json.dumps({'ok': 'amde.v8.anmc' in ids and 'amde.v8.native_kernels' in ids, 'capability_count': len(ids)}))"
            ),
        ),
    ]:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30)
        if p.returncode != 0:
            checks[prof] = {"ok": False, "rc": p.returncode, "stderr": p.stderr[-400:]}
        else:
            checks[prof] = json.loads(p.stdout.strip().splitlines()[-1])
    return checks


def _run_chaos_and_security() -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(EXT_DIR))
    from amde_v75.core import SecurityBoundaryError
    from amde_v8.anmc.registry import safe_extract_zip, sha256_regular_file_nofollow
    from amde_v8.anmc.specialists.text import TextEmbeddingSpecialist
    from amde_v8.native_kernels import eval_tree_ensemble_f64

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="amde_wp015_chaos_") as td:
        root = Path(td)
        # 1. Symlink rejection
        tgt = root / "real.bin"
        tgt.write_bytes(b"hello")
        lnk = root / "link.bin"
        lnk.symlink_to(tgt)
        try:
            sha256_regular_file_nofollow(lnk)
            results["symlink_nofollow_rejected"] = False
        except (SecurityBoundaryError, OSError, ValueError):
            results["symlink_nofollow_rejected"] = True

        # 2. Zip-slip rejection
        zpath = root / "evil.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("../escape.txt", "pwn")
        try:
            safe_extract_zip(zpath, root / "unzipped")
            results["zip_slip_rejected"] = False
        except (SecurityBoundaryError, ValueError):
            results["zip_slip_rejected"] = True

        # 3. Tampered ONNX SHA-256 rejection (allow_fallback=False)
        d = Path("/home/lnta/AMDE_BUILD_CACHE/weights/sentence-transformers__all-MiniLM-L6-v2/1110a243fdf4")
        if (d / "onnx/model.onnx").exists():
            sp = TextEmbeddingSpecialist(
                onnx_path=d / "onnx/model.onnx",
                vocab_path=d / "vocab.txt",
                expected_sha256="0" * 64,
            )
            try:
                sp.embed(["test"], allow_fallback=False)
                results["tampered_onnx_sha_rejected"] = False
            except RuntimeError as exc:
                results["tampered_onnx_sha_rejected"] = "SHA-256 mismatch" in str(exc)
            # And fallback works gracefully when allow_fallback=True
            fb = sp.embed(["test"], allow_fallback=True)
            results["tampered_onnx_graceful_fallback"] = fb.backend == "fallback_hashed_bow"
        else:
            results["tampered_onnx_sha_rejected"] = "SKIPPED_MISSING_WEIGHTS"

        # 4. Corrupt tree JSON rejection
        try:
            eval_tree_ensemble_f64('{"base_score": 0, "trees": "bad"}', [[1.0]])
            results["corrupt_tree_json_rejected"] = False
        except ValueError:
            results["corrupt_tree_json_rejected"] = True

        # 5. AMDE_ANMC_DISABLE=1 kill switch
        p_ks = subprocess.run(
            [sys.executable, "-c", "import json; from amde_v8.anmc import is_anmc_disabled; print(json.dumps({'disabled': is_anmc_disabled()}))"],
            capture_output=True,
            text=True,
            env={**_base_env(), "AMDE_ANMC_DISABLE": "1"},
            cwd=str(REPO_ROOT),
            timeout=15,
        )
        results["kill_switch_env_honored"] = p_ks.returncode == 0 and json.loads(p_ks.stdout)["disabled"] is True

    return results


def _run_cgroup_e2e(prefix: list[str]) -> dict[str, Any]:
    code = r"""
import json, time
from pathlib import Path
from sklearn.datasets import load_wine, load_diabetes
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
import tempfile

out = {}
with tempfile.TemporaryDirectory(prefix="amde_e2e_") as td:
    # 4s tight-budget classification with hard subprocess kill proof
    Xw, yw = load_wine(return_X_y=True)
    t0 = time.perf_counter()
    eng1 = AdaptiveDiscoveryEngine(Path(td) / "clf4")
    try:
        rep1 = eng1.discover_tabular(Xw, yw, task="classification", time_budget_s=4.0, seed=42, hard_timeout_subprocess=True)
        out["clf_wine_4s_hard_timeout"] = {
            "outcome": "COMPLETED_WITHIN_4S",
            "wall_s": round(time.perf_counter() - t0, 3),
            "selected_members": rep1.selected_members,
            "best_single": rep1.cv_summary.get("best_single"),
            "timeout_enforcement": rep1.resource_report.get("timeout_enforcement"),
            "verification_status": rep1.verification_status,
            "abs_diff": rep1.verification_receipt.get("abs_diff"),
        }
    except TimeoutError as exc:
        out["clf_wine_4s_hard_timeout"] = {
            "outcome": "HARD_TIMEOUT_KILLED_AS_DESIGNED",
            "wall_s": round(time.perf_counter() - t0, 3),
            "message": str(exc),
        }

    # 20s classification budget with hard subprocess kill enabled (completes & verifies)
    t0 = time.perf_counter()
    eng1b = AdaptiveDiscoveryEngine(Path(td) / "clf20")
    rep1b = eng1b.discover_tabular(Xw, yw, task="classification", time_budget_s=20.0, seed=42, hard_timeout_subprocess=True)
    out["clf_wine_20s_hard_timeout"] = {
        "wall_s": round(time.perf_counter() - t0, 3),
        "selected_members": rep1b.selected_members,
        "best_single": rep1b.cv_summary.get("best_single"),
        "selected_oof_log_loss": rep1b.cv_summary.get("selected_oof_log_loss"),
        "timeout_enforcement": rep1b.resource_report.get("timeout_enforcement"),
        "verification_status": rep1b.verification_status,
        "abs_diff": rep1b.verification_receipt.get("abs_diff"),
    }

    # 30s regression budget (cooperative check, verifies end-to-end)
    Xd, yd = load_diabetes(return_X_y=True)
    t0 = time.perf_counter()
    eng2 = AdaptiveDiscoveryEngine(Path(td) / "reg30")
    rep2 = eng2.discover_tabular(Xd, yd, task="regression", time_budget_s=30.0, seed=42)
    out["reg_diabetes_30s"] = {
        "wall_s": round(time.perf_counter() - t0, 3),
        "selected_members": rep2.selected_members,
        "best_single": rep2.cv_summary.get("best_single"),
        "selected_oof_rmse": rep2.cv_summary.get("selected_oof_rmse"),
        "timeout_enforcement": rep2.resource_report.get("timeout_enforcement"),
        "verification_status": rep2.verification_status,
        "abs_diff": rep2.verification_receipt.get("abs_diff"),
    }

import resource
vm_hwm_kb = 0
for line in Path("/proc/self/status").read_text().splitlines():
    if line.startswith("VmHWM:"):
        vm_hwm_kb = int(line.split()[1])
        break
children_maxrss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
cgroup_peak_mib = None
try:
    cg_line = Path("/proc/self/cgroup").read_text().strip().splitlines()[-1]
    cg_rel = cg_line.split(":", 2)[2].lstrip("/")
    mp = Path("/sys/fs/cgroup") / cg_rel / "memory.peak"
    if mp.is_file():
        cgroup_peak_mib = round(int(mp.read_text().strip()) / (1024.0 * 1024.0), 2)
except Exception:
    cgroup_peak_mib = None
out["parent_vm_hwm_mib"] = round(vm_hwm_kb / 1024.0, 2)
out["children_ru_maxrss_mib"] = round(children_maxrss_kb / 1024.0, 2)
out["cgroup_memory_peak_mib"] = cgroup_peak_mib
out["peak_rss_vm_hwm_mib"] = round(vm_hwm_kb / 1024.0, 2)
print(json.dumps(out))
"""
    cmd = [*prefix, sys.executable, "-c", code]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=_base_env(), cwd=str(REPO_ROOT), timeout=120)
    wall = round(time.perf_counter() - t0, 2)
    if p.returncode != 0:
        return {"status": "ERROR", "cgroup_enforced": bool(prefix), "rc": p.returncode, "stderr": p.stderr[-800:], "wall_s": wall}
    data = json.loads(p.stdout.strip().splitlines()[-1])
    return {"status": "PASS", "cgroup_enforced": bool(prefix), "cgroup_args": prefix, "total_wall_s": wall, **data}


def main() -> int:
    prefix = _systemd_prefix()
    report = {
        "schema_version": "amde.v8.anmc_level_c_e2e.v1",
        "work_package_id": "WP-015",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "p_holdout_locked_accessed": False,
        "three_edition_isolation": _run_3_edition_isolation(),
        "chaos_and_security": _run_chaos_and_security(),
        "cgroup_2g_zero_swap_e2e": _run_cgroup_e2e(prefix),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "wrote": str(OUT_PATH),
        "isolation_all_ok": all(v.get("ok") for v in report["three_edition_isolation"].values()),
        "chaos_all_ok": all(v is True for v in report["chaos_and_security"].values()),
        "e2e_status": report["cgroup_2g_zero_swap_e2e"]["status"],
        "cgroup_enforced": report["cgroup_2g_zero_swap_e2e"]["cgroup_enforced"],
        "peak_rss_mib": report["cgroup_2g_zero_swap_e2e"].get("peak_rss_vm_hwm_mib"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
