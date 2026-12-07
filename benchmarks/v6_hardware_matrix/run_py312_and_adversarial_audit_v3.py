#!/usr/bin/env python3
"""Versioned v3 Audit: Full Adversarial Sub-Check Diagnostics, Python 3.12 Parity & E2E Non-Regression.

Preserves v1 (`host_benchmark_results.json`) and v2 (`host_matched_audit_v2.json`,
`dual_wheel_forensic_audit_v2.json`) untouched while writing new v3 evidence to
`benchmarks/v6_hardware_matrix/results/adversarial_and_py312_parity_audit_v3.json`.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from run_matched_audit import run_adversarial_and_fallback_checks  # noqa: E402
from amde.v6 import (  # noqa: E402
    OptimizerState,
    ResourceOverrides,
    SE_QDM_Engine,
    build_discovery_tasks,
    compile_program,
    detect_hardware_capabilities,
    execute_step,
    make_simulated_capabilities,
    native_backend_info,
    step_program,
)

OUT_JSON = ROOT / "benchmarks" / "v6_hardware_matrix" / "results" / "adversarial_and_py312_parity_audit_v3.json"


def _run_py312_parity_probe(py312_exe: Path) -> dict[str, Any]:
    probe = r"""
import json, sys, numpy as np, scipy, sklearn
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path("src").resolve()))
from amde.v6 import (
    SE_QDM_Engine, ResourceOverrides, build_discovery_tasks, make_simulated_capabilities,
    compile_program, execute_step, step_program, OptimizerState
)

fallback_caps = make_simulated_capabilities(
    label="cpu_only_no_torch_no_native",
    physical_cores=2,
    logical_cores=2,
    total_ram_mb=4096.0,
    gpu_available=False,
    gpu_backend="none",
    native_c_available=False,
    torch_installed=False,
)
tasks = build_discovery_tasks()[:2]
repeats = []
for rep in range(5):
    with patch("amde.v6.planner.detect_hardware_capabilities", return_value=fallback_caps), \
         patch("amde.v6.backends.step_native_c", side_effect=OSError("native binary unavailable")), \
         patch("amde.v6.backends.step_torch_gpu", side_effect=ImportError("torch unavailable")):
        res_fb = SE_QDM_Engine(execution_profile="auto").run(tasks, budget=6, seed=11)
        res_ref = SE_QDM_Engine(execution_profile="auto", resource_overrides=ResourceOverrides(backend="reference_ast")).run(tasks, budget=6, seed=11)
    repeats.append({
        "rep": rep + 1,
        "fb_fitness": float(res_fb["best_fitness"]),
        "ref_fitness": float(res_ref["best_fitness"]),
        "abs_diff": abs(float(res_fb["best_fitness"]) - float(res_ref["best_fitness"])),
        "fb_hash": res_fb["best_program"].structural_hash(),
        "ref_hash": res_ref["best_program"].structural_hash(),
        "fb_trajectory": res_fb["trajectory"],
        "ref_trajectory": res_ref["trajectory"],
        "fb_per_task": res_fb["per_task"],
        "ref_per_task": res_ref["per_task"],
        "fb_backend": res_fb["execution_decision"]["backend"],
    })

prog = res_ref["best_program"]
comp = compile_program(prog)
lr = float(res_ref["best_lr"])
bitwise_parity = {}
for t in tasks:
    bitwise_parity[t.task_id] = {}
    for b in ("pure_python", "compiled_numpy"):
        xr, xb = t.init_x.copy(), t.init_x.copy()
        sr, sb = OptimizerState.zeros_like(xr), OptimizerState.zeros_like(xb)
        rngr, rngb = np.random.RandomState(t.seed), np.random.RandomState(t.seed)
        max_x_err = 0.0
        max_d_err = 0.0
        for s in range(t.steps):
            _, gr = t.loss_and_grad(xr, s, rngr)
            _, gb = t.loss_and_grad(xb, s, rngb)
            xr, sr, dr = step_program(prog, sr, gr, xr, lr, backend="reference_ast")
            xb, sb, db = execute_step(prog, sb, gb, xb, lr, backend=b, compiled=comp)
            max_x_err = max(max_x_err, float(np.max(np.abs(xr - xb))))
            max_d_err = max(max_d_err, float(np.max(np.abs(dr - db))))
        bitwise_parity[t.task_id][b] = {"max_x_err": max_x_err, "max_d_err": max_d_err}

print(json.dumps({
    "python_version": sys.version.split()[0],
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "sklearn_version": sklearn.__version__,
    "all_5_repeats_exact_fitness_match": all(r["abs_diff"] == 0.0 for r in repeats),
    "all_5_repeats_hash_match": all(r["fb_hash"] == r["ref_hash"] for r in repeats),
    "repeats": repeats,
    "bitwise_step_parity": bitwise_parity,
}))
"""
    res = subprocess.run(
        [str(py312_exe), "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Python 3.12 probe failed:\n{res.stdout}\n{res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def _run_e2e_non_regression_check() -> dict[str, Any]:
    """Quick 3-trial paired check confirming reduction-order parity fix preserves ~1.95x E2E speedup."""
    tasks = build_discovery_tasks()
    backends = ["reference_ast", "adaptive_auto", "pure_python"]
    times: dict[str, list[float]] = {b: [] for b in backends}
    fits: dict[str, float] = {}
    hashes: dict[str, str] = {}
    selected: dict[str, str] = {}

    for b in backends:
        ov = ResourceOverrides(max_workers=1, blas_threads=1) if b == "adaptive_auto" else ResourceOverrides(max_workers=1, blas_threads=1, backend=b)
        SE_QDM_Engine(execution_profile="auto", resource_overrides=ov).run(tasks, budget=40, seed=11)

    for t_idx in range(3):
        order = backends[t_idx % len(backends) :] + backends[: t_idx % len(backends)]
        for b in order:
            ov = ResourceOverrides(max_workers=1, blas_threads=1) if b == "adaptive_auto" else ResourceOverrides(max_workers=1, blas_threads=1, backend=b)
            t0 = time.perf_counter()
            r = SE_QDM_Engine(execution_profile="auto", resource_overrides=ov).run(tasks, budget=40, seed=11)
            times[b].append(round(time.perf_counter() - t0, 4))
            fits[b] = round(float(r["best_fitness"]), 6)
            hashes[b] = r["best_program"].structural_hash()
            selected[b] = r["execution_decision"]["backend"]

    ref_med = statistics.median(times["reference_ast"])
    return {
        "suite": "build_discovery_tasks (max_dim=12, budget=40, seed=11, 3 interleaved warm trials post-fix)",
        "rows": {
            b: {
                "selected_backend": selected[b],
                "times_s": times[b],
                "median_s": round(statistics.median(times[b]), 4),
                "speedup_vs_ref_ast": round(ref_med / max(statistics.median(times[b]), 1e-6), 3),
                "best_fitness": fits[b],
                "program_hash": hashes[b],
            }
            for b in backends
        },
        "exact_parity_all_backends": (
            len(set(fits.values())) == 1 and len(set(hashes.values())) == 1
        ),
    }


def main() -> int:
    py312_exe = Path("/tmp/amde_py312_repro/bin/python")
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "host_python": sys.version.split()[0],
        "host_native_backend": native_backend_info(),
        "adversarial_and_fallback_full_diagnostics": run_adversarial_and_fallback_checks(),
        "post_fix_e2e_non_regression": _run_e2e_non_regression_check(),
    }
    if py312_exe.is_file():
        payload["python312_exact_ci_parity_repro"] = _run_py312_parity_probe(py312_exe)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"V3 adversarial & Python 3.12 parity audit saved -> {OUT_JSON}")
    adv = payload["adversarial_and_fallback_full_diagnostics"]["adversarial_checks_detailed"]
    for b, opts in adv.items():
        summary = {
            o: {
                "all_passed": d["all_passed"],
                "math_sandbox": d["mathematical_and_sandbox_passed"],
                "scaling_100ms": d["performance_scaling_passed"],
            }
            for o, d in opts.items()
        }
        print(f"  {b:15s}: {summary}")
    print("  post_fix_e2e:", json.dumps(payload["post_fix_e2e_non_regression"]["rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
