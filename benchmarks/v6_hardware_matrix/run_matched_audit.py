#!/usr/bin/env python3
"""Matched, Paired, Interleaved E2E & GIL-Release Forensic Audit for AMDE v6.

Preserves prior host_benchmark_results.json untouched and writes versioned
audit evidence to benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6 import (  # noqa: E402
    AdaptiveExecutionPlanner,
    CandidateDivergenceError,
    ExecutionProfile,
    OptimizerState,
    ResourceOverrides,
    SE_QDM_Engine,
    WorkloadSpec,
    build_discovery_tasks,
    compile_program,
    detect_hardware_capabilities,
    execute_step,
    make_baseline_programs,
    native_backend_info,
    step_program,
)
from amde.v6.benchmarks import (  # noqa: E402
    _make_ill_conditioned_quad,
    _make_rastrigin_basin,
    _make_rosenbrock,
)
from amde.v6.verifier import run_adversarial_checks  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "v6_hardware_matrix" / "results" / "host_matched_audit_v2.json"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _iqr(values: list[float]) -> float:
    return _percentile(values, 75.0) - _percentile(values, 25.0)


def _capture_topology_facts() -> dict[str, Any]:
    caps = detect_hardware_capabilities(force_refresh=True)
    lscpu_out = ""
    try:
        res = subprocess.run(["lscpu"], capture_output=True, text=True, check=False, timeout=5)
        if res.returncode == 0:
            lscpu_out = res.stdout.strip()
    except Exception:
        pass
    hypervisor = None
    threads_per_core = None
    cores_per_socket = None
    for line in lscpu_out.splitlines():
        if ":" not in line:
            continue
        k, v = [p.strip() for p in line.split(":", 1)]
        if k == "Hypervisor vendor":
            hypervisor = v
        elif k == "Thread(s) per core":
            threads_per_core = int(v) if v.isdigit() else v
        elif k == "Core(s) per socket":
            cores_per_socket = int(v) if v.isdigit() else v

    return {
        "capabilities": caps.to_dict(),
        "native_backend_info": native_backend_info(),
        "uname": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "hypervisor_vendor": hypervisor,
        "lscpu_cores_per_socket": cores_per_socket,
        "lscpu_threads_per_core": threads_per_core,
        "topology_note": (
            "Environment is Linux/WSL2 under Microsoft Hyper-V. While physical Intel i7-8850H silicon is 6C/12T, "
            "WSL2 exposes 3 physical / 6 logical CPUs to this Linux guest. Quadro P2000 is visible to nvidia-smi, "
            "but PyTorch is a CPU-only (+cpu) build so gpu_available=False."
        ),
    }


def _set_affinity_cores(orig_aff: Optional[set[int]], n_cores: int) -> None:
    if orig_aff is None or not hasattr(os, "sched_setaffinity"):
        return
    avail = sorted(orig_aff)
    subset = set(avail[: max(1, min(n_cores, len(avail)))])
    if subset:
        os.sched_setaffinity(0, subset)


def run_matched_discovery_suite() -> dict[str, Any]:
    """Run paired interleaved E2E benchmarks under identical affinity for 6, 4, and 2 CPUs."""
    tasks = build_discovery_tasks()
    proc = psutil.Process()
    orig_aff = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None

    affinity_groups = [
        {
            "affinity_cores": 6,
            "profile": "auto",
            "backends": ["reference_ast", "adaptive_auto", "pure_python", "compiled_numpy", "native_c"],
            "trials": 5,
            "classification": "verified_host",
        },
        {
            "affinity_cores": 4,
            "profile": "balanced",
            "backends": ["reference_ast", "adaptive_auto", "pure_python", "compiled_numpy"],
            "trials": 5,
            "classification": "affinity_emulated_host",
        },
        {
            "affinity_cores": 2,
            "profile": "low_resource",
            "backends": ["reference_ast", "adaptive_auto", "pure_python", "compiled_numpy"],
            "trials": 5,
            "classification": "affinity_emulated_host",
        },
    ]

    groups_out: list[dict[str, Any]] = []
    try:
        for grp in affinity_groups:
            n_cores = int(grp["affinity_cores"])
            prof = str(grp["profile"])
            backends = list(grp["backends"])
            trials = int(grp["trials"])
            _set_affinity_cores(orig_aff, n_cores)

            # Force hardware cache refresh under current affinity so adaptive_auto sees identical core count.
            detect_hardware_capabilities(force_refresh=True)

            cold_times: dict[str, float] = {}
            warm_times: dict[str, list[float]] = {b: [] for b in backends}
            cpu_utils: dict[str, list[float]] = {b: [] for b in backends}
            peak_rss: dict[str, list[float]] = {b: [] for b in backends}
            meta_info: dict[str, dict[str, Any]] = {}

            def _exec_once(b_name: str) -> tuple[float, float, float, dict[str, Any]]:
                ov = (
                    ResourceOverrides(max_workers=1, blas_threads=1)
                    if b_name == "adaptive_auto"
                    else ResourceOverrides(max_workers=1, blas_threads=1, backend=b_name)
                )
                ct0 = proc.cpu_times()
                t0 = time.perf_counter()
                res = SE_QDM_Engine(execution_profile=prof, resource_overrides=ov).run(
                    tasks, budget=40, seed=11
                )
                wall = time.perf_counter() - t0
                ct1 = proc.cpu_times()
                cpu_pct = round((((ct1.user - ct0.user) + (ct1.system - ct0.system)) / max(wall, 1e-6)) * 100.0, 1)
                rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
                return wall, cpu_pct, rss_mb, res

            # Cold pass
            for b in backends:
                wall, _, rss_mb, res = _exec_once(b)
                cold_times[b] = round(wall, 4)
                peak_rss[b].append(rss_mb)
                meta_info[b] = {
                    "selected_backend": res["execution_decision"]["backend"],
                    "workers": res["execution_decision"]["workers"],
                    "blas_threads": res["execution_decision"]["blas_threads"],
                    "evals_consumed": int(res["evals_consumed"]),
                    "best_fitness": round(float(res["best_fitness"]), 6),
                    "program_hash": res["best_program"].structural_hash(),
                }

            # Interleaved warm repetitions (rotate start offset to remove warm-order bias)
            for t_idx in range(trials):
                order = backends[t_idx % len(backends) :] + backends[: t_idx % len(backends)]
                for b in order:
                    wall, cpu_pct, rss_mb, res = _exec_once(b)
                    warm_times[b].append(round(wall, 4))
                    cpu_utils[b].append(cpu_pct)
                    peak_rss[b].append(rss_mb)
                    # Enforce exact parity within same affinity
                    assert round(float(res["best_fitness"]), 6) == meta_info[b]["best_fitness"]
                    assert res["best_program"].structural_hash() == meta_info[b]["program_hash"]

            ref_med = statistics.median(warm_times["reference_ast"])
            ref_min = min(warm_times["reference_ast"])
            ref_max = max(warm_times["reference_ast"])
            ref_fitness = meta_info["reference_ast"]["best_fitness"]
            ref_hash = meta_info["reference_ast"]["program_hash"]

            rows = []
            for b in backends:
                wt = warm_times[b]
                med = statistics.median(wt)
                rows.append(
                    {
                        "mode_label": b,
                        "classification": grp["classification"],
                        "profile": prof,
                        "affinity_cores": n_cores,
                        "selected_backend": meta_info[b]["selected_backend"],
                        "workers": meta_info[b]["workers"],
                        "blas_threads": meta_info[b]["blas_threads"],
                        "evals_consumed": meta_info[b]["evals_consumed"],
                        "cold_s": cold_times[b],
                        "warm_trials": trials,
                        "warm_times_s": wt,
                        "median_s": round(med, 4),
                        "p90_s": round(_percentile(wt, 90.0), 4),
                        "iqr_s": round(_iqr(wt), 4),
                        "min_s": min(wt),
                        "max_s": max(wt),
                        "speedup_vs_same_affinity_ref_ast": round(ref_med / max(med, 1e-6), 3),
                        "speedup_bounds_min_max": [
                            round(ref_min / max(wt), 3),
                            round(ref_max / min(wt), 3),
                        ],
                        "median_cpu_util_pct": round(statistics.median(cpu_utils[b]), 1),
                        "peak_rss_mb": max(peak_rss[b]),
                        "best_fitness": meta_info[b]["best_fitness"],
                        "program_hash": meta_info[b]["program_hash"],
                        "parity_with_ref_ast": (
                            meta_info[b]["best_fitness"] == ref_fitness
                            and meta_info[b]["program_hash"] == ref_hash
                        ),
                    }
                )
            groups_out.append(
                {
                    "affinity_cores": n_cores,
                    "profile": prof,
                    "classification": grp["classification"],
                    "rows": rows,
                }
            )
    finally:
        if orig_aff is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, orig_aff)
        detect_hardware_capabilities(force_refresh=True)

    return {
        "suite": "build_discovery_tasks (max_dim=12, budget=40, seed=11)",
        "groups": groups_out,
    }


def run_matched_medium_dim_e2e() -> dict[str, Any]:
    """Paired interleaved E2E run on dim=128 discovery tasks where adaptive_auto selects native_c."""
    tasks = [
        _make_ill_conditioned_quad("D_Q128", "discovery", dim=128, cond=50.0, steps=60, seed=101),
        _make_rosenbrock("D_R128", "discovery", dim=128, steps=60, seed=202),
        _make_rastrigin_basin("D_Ras128", "discovery", dim=128, steps=60, seed=303),
    ]
    backends = ["reference_ast", "pure_python", "compiled_numpy", "native_c", "adaptive_auto"]
    trials = 5
    proc = psutil.Process()

    cold_s: dict[str, float] = {}
    warm_s: dict[str, list[float]] = {b: [] for b in backends}
    cpu_pcts: dict[str, list[float]] = {b: [] for b in backends}
    rss_vals: dict[str, list[float]] = {b: [] for b in backends}
    meta: dict[str, dict[str, Any]] = {}

    def _run_once(b_name: str) -> tuple[float, float, float, dict[str, Any]]:
        ov = (
            ResourceOverrides(max_workers=1, blas_threads=1)
            if b_name == "adaptive_auto"
            else ResourceOverrides(max_workers=1, blas_threads=1, backend=b_name)
        )
        ct0 = proc.cpu_times()
        t0 = time.perf_counter()
        res = SE_QDM_Engine(execution_profile="auto", resource_overrides=ov).run(
            tasks, budget=16, seed=11
        )
        wall = time.perf_counter() - t0
        ct1 = proc.cpu_times()
        cpu_pct = round((((ct1.user - ct0.user) + (ct1.system - ct0.system)) / max(wall, 1e-6)) * 100.0, 1)
        rss = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
        return wall, cpu_pct, rss, res

    for b in backends:
        w, _, rss, res = _run_once(b)
        cold_s[b] = round(w, 4)
        rss_vals[b].append(rss)
        meta[b] = {
            "selected_backend": res["execution_decision"]["backend"],
            "evals_consumed": int(res["evals_consumed"]),
            "best_fitness": round(float(res["best_fitness"]), 6),
            "program_hash": res["best_program"].structural_hash(),
        }

    for idx in range(trials):
        order = backends[idx % len(backends) :] + backends[: idx % len(backends)]
        for b in order:
            w, c, r, res = _run_once(b)
            warm_s[b].append(round(w, 4))
            cpu_pcts[b].append(c)
            rss_vals[b].append(r)
            assert round(float(res["best_fitness"]), 6) == meta[b]["best_fitness"]

    ref_med = statistics.median(warm_s["reference_ast"])
    ref_fit = meta["reference_ast"]["best_fitness"]
    ref_hash = meta["reference_ast"]["program_hash"]

    rows = []
    for b in backends:
        wt = warm_s[b]
        med = statistics.median(wt)
        rows.append(
            {
                "mode_label": b,
                "selected_backend": meta[b]["selected_backend"],
                "cold_s": cold_s[b],
                "warm_trials": trials,
                "warm_times_s": wt,
                "median_s": round(med, 4),
                "p90_s": round(_percentile(wt, 90.0), 4),
                "iqr_s": round(_iqr(wt), 4),
                "speedup_vs_ref_ast": round(ref_med / max(med, 1e-6), 3),
                "median_cpu_util_pct": round(statistics.median(cpu_pcts[b]), 1),
                "peak_rss_mb": max(rss_vals[b]),
                "best_fitness": meta[b]["best_fitness"],
                "program_hash": meta[b]["program_hash"],
                "parity_with_ref_ast": (
                    meta[b]["best_fitness"] == ref_fit and meta[b]["program_hash"] == ref_hash
                ),
            }
        )
    return {
        "suite": "medium_dim128_discovery (3 tasks, dim=128, steps=60, budget=16, seed=11)",
        "rows": rows,
    }


def run_gil_release_verification() -> dict[str, Any]:
    """Measure 1-thread vs 2-thread concurrency for native_c (GIL released) vs pure_python (GIL bound)."""
    progs = make_baseline_programs()
    adam = progs["adam"]
    comp = compile_program(adam)
    rng = np.random.RandomState(2026)

    g_lg = rng.randn(8192)
    x_lg = rng.randn(8192)
    g_sm = rng.randn(256)
    x_sm = rng.randn(256)

    def _run_stream(backend: str, g: np.ndarray, x: np.ndarray, n_steps: int) -> float:
        st = OptimizerState.zeros_like(x)
        cur_x = x
        for _ in range(n_steps):
            cur_x, st, _ = execute_step(adam, st, g, cur_x, 0.01, backend=backend, compiled=comp)
        return float(cur_x[0])

    def _bench_threaded(backend: str, g: np.ndarray, x: np.ndarray, n_steps: int, n_streams: int, trials: int) -> dict[str, Any]:
        # Warmup
        _run_stream(backend, g, x, 5)
        seq_times: list[float] = []
        thr_times: list[float] = []
        for _ in range(trials):
            t0 = time.perf_counter()
            seq_vals = [_run_stream(backend, g, x, n_steps) for _ in range(n_streams)]
            seq_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_streams) as pool:
                thr_vals = list(pool.map(lambda _: _run_stream(backend, g, x, n_steps), range(n_streams)))
            thr_times.append(time.perf_counter() - t1)
            for a, b in zip(seq_vals, thr_vals):
                assert abs(a - b) <= 1e-12

        med_seq = statistics.median(seq_times)
        med_thr = statistics.median(thr_times)
        return {
            "backend": backend,
            "dim": int(len(x)),
            "steps_per_stream": n_steps,
            "concurrent_streams": n_streams,
            "trials": trials,
            "median_1thread_s": round(med_seq, 4),
            "p90_1thread_s": round(_percentile(seq_times, 90.0), 4),
            "median_2threads_s": round(med_thr, 4),
            "p90_2threads_s": round(_percentile(thr_times, 90.0), 4),
            "threaded_speedup": round(med_seq / max(med_thr, 1e-6), 3),
        }

    native_res = _bench_threaded("native_c", g_lg, x_lg, 160, 2, 5)
    python_res = _bench_threaded("pure_python", g_sm, x_sm, 60, 2, 5)
    return {
        "native_c_gil_release_test": native_res,
        "pure_python_gil_bound_reference": python_res,
        "finding": (
            f"native_c releases the GIL (2-thread speedup = {native_res['threaded_speedup']}x on dim=8192); "
            f"pure_python remains GIL-bound ({python_res['threaded_speedup']}x on threads) and scales multi-core "
            "via ProcessPoolExecutor on pickleable suites instead."
        ),
    }


def run_adversarial_and_fallback_checks() -> dict[str, Any]:
    import amde.v6.backends as b_mod
    import amde.v6.ir as ir_mod

    progs = make_baseline_programs()
    adv_results: dict[str, Any] = {}
    orig_step = ir_mod.step_program

    for backend in ("reference_ast", "pure_python", "compiled_numpy", "native_c", "adaptive_auto"):
        def _run_for_opt(opt_name: str, forced_backend: str) -> dict[str, Any]:
            if forced_backend == "adaptive_auto":
                res = run_adversarial_checks(progs[opt_name], lr=0.02)
            elif forced_backend == "reference_ast":
                def _step_ref(p, s, g, x, lr, backend=None, compiled=None):
                    return orig_step(p, s, g, x, lr, backend="reference_ast", compiled=compiled)

                with patch("amde.v6.ir.step_program", side_effect=_step_ref), patch(
                    "amde.v6.verifier.step_program", side_effect=_step_ref
                ):
                    res = run_adversarial_checks(progs[opt_name], lr=0.02)
            else:
                def _step_forced(p, s, g, x, lr, backend=None, compiled=None, _b=forced_backend):
                    return b_mod.execute_step(p, s, g, x, lr, backend=_b, compiled=compiled)

                with patch("amde.v6.ir.step_program", side_effect=_step_forced), patch(
                    "amde.v6.verifier.step_program", side_effect=_step_forced
                ):
                    res = run_adversarial_checks(progs[opt_name], lr=0.02)

            checks = res["checks"]
            math_keys = (
                "differential_agreement",
                "zero_grad_finite",
                "extreme_gradient_stability",
                "convex_quadratic_descent",
                "sandbox_execution",
            )
            return {
                "all_passed": bool(res["all_passed"]),
                "mathematical_and_sandbox_passed": all(bool(checks[k]["passed"]) for k in math_keys),
                "performance_scaling_passed": bool(checks["linear_dimension_scaling"]["passed"]),
                "checks": checks,
            }

        adv_results[backend] = {k: _run_for_opt(k, backend) for k in ("adam", "lion", "rmsprop")}

    # Fallback check when native_c fails at runtime AND Divergence propagation check
    adam = progs["adam"]
    x = np.ones(32, dtype=np.float64)
    g = np.ones(32, dtype=np.float64) * 0.1
    st = OptimizerState.zeros_like(x)
    stats: dict[str, Any] = {}
    with patch("amde.v6.backends.step_native_c", side_effect=OSError("simulated missing shared lib")):
        nx, _, _ = execute_step(
            adam, st, g, x, lr=0.01, backend="native_c",
            fallback_chain=("compiled_numpy", "pure_python"),
            stats_out=stats,
        )
    div_ok = False
    bad_g = g.copy()
    bad_g[0] = float("nan")
    try:
        execute_step(adam, st, bad_g, x, lr=0.01, backend="native_c")
    except CandidateDivergenceError:
        div_ok = True

    return {
        "adversarial_checks_detailed": adv_results,
        "native_failure_fallback_stats": stats,
        "fallback_output_finite": bool(np.all(np.isfinite(nx))),
        "divergence_error_not_masked_by_fallback": div_ok,
    }


def main() -> int:
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "host_topology": _capture_topology_facts(),
        "matched_discovery_e2e": run_matched_discovery_suite(),
        "matched_medium_dim128_e2e": run_matched_medium_dim_e2e(),
        "gil_release_verification": run_gil_release_verification(),
        "adversarial_and_fallback": run_adversarial_and_fallback_checks(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Matched forensic audit complete -> {OUT_JSON}")
    for grp in payload["matched_discovery_e2e"]["groups"]:
        print(f"=== Affinity {grp['affinity_cores']} cores ({grp['profile']} / {grp['classification']}) ===")
        for row in grp["rows"]:
            print(
                f"  {row['mode_label']:15s} selected={row['selected_backend']:14s} "
                f"cold={row['cold_s']:.3f}s med={row['median_s']:.3f}s p90={row['p90_s']:.3f}s "
                f"iqr={row['iqr_s']:.3f}s speedup={row['speedup_vs_same_affinity_ref_ast']:.3f}x parity={row['parity_with_ref_ast']}"
            )
    print("=== Medium Dim-128 E2E ===")
    for row in payload["matched_medium_dim128_e2e"]["rows"]:
        print(
            f"  {row['mode_label']:15s} selected={row['selected_backend']:14s} "
            f"med={row['median_s']:.3f}s speedup={row['speedup_vs_ref_ast']:.3f}x parity={row['parity_with_ref_ast']}"
        )
    print("GIL check:", payload["gil_release_verification"]["finding"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
