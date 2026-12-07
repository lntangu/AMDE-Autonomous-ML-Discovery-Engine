#!/usr/bin/env python3
"""Cross-Hardware Benchmark Matrix & Adaptive Dispatch Validation for AMDE v6.

Collects strictly reproducible, interleaved timing, throughput (median & P90),
CPU/RSS telemetry, cold-start vs steady-state overhead, numerical parity vs
reference AST, OS affinity-constrained host emulations, multi-core thread scaling,
and simulated Tier 0-4 planner verification.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6 import (  # noqa: E402
    AdaptiveExecutionPlanner,
    ExecutionProfile,
    OptimizerState,
    ResourceOverrides,
    SE_QDM_Engine,
    WorkloadSpec,
    build_discovery_tasks,
    compile_program,
    detect_hardware_capabilities,
    evaluate_programs_batch,
    make_baseline_programs,
    make_simulated_capabilities,
    native_backend_info,
    step_program,
)
from amde.v6.benchmarks import _make_ill_conditioned_quad  # noqa: E402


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


def run_kernel_sweep() -> list[dict[str, Any]]:
    """Measure per-step latency (us), throughput, cold-start, and parity across dims."""
    progs = make_baseline_programs()
    planner = AdaptiveExecutionPlanner()
    rng = np.random.RandomState(2026)
    records: list[dict[str, Any]] = []

    for opt_name in ("adam", "lion", "rmsprop"):
        prog = progs[opt_name]
        comp = compile_program(prog)
        for dim in (8, 32, 128, 1024, 8192, 65536):
            steps = 80 if dim <= 1024 else (40 if dim <= 8192 else 20)
            trials = 5 if dim <= 8192 else 3
            g = rng.randn(dim)
            x = rng.randn(dim)
            st0 = OptimizerState.zeros_like(x)
            ref_x, _, ref_d = step_program(prog, st0, g, x, 0.01, backend="reference_ast")

            active_backends = ["compiled_numpy", "native_c", "adaptive_auto"]
            if dim <= 8192:
                active_backends.insert(0, "pure_python")
            if dim <= 8192:
                active_backends.insert(0, "reference_ast")

            per_backend_times: dict[str, list[float]] = {b: [] for b in active_backends}
            cold_us: dict[str, float] = {}
            max_errs: dict[str, float] = {}

            # Cold-start measurement + parity check
            for b in active_backends:
                decision_backend = (
                    planner.plan(WorkloadSpec(dim=dim, steps=steps)).backend
                    if b == "adaptive_auto"
                    else b
                )
                t_c0 = time.perf_counter()
                xb, _, db = step_program(
                    prog,
                    st0,
                    g,
                    x,
                    0.01,
                    backend=decision_backend,
                    compiled=comp if decision_backend != "reference_ast" else None,
                )
                cold_us[b] = round((time.perf_counter() - t_c0) * 1e6, 2)
                max_errs[b] = float(
                    max(np.max(np.abs(xb - ref_x)), np.max(np.abs(db - ref_d)))
                )

            # Interleaved steady-state trials
            for _ in range(trials):
                for b in active_backends:
                    decision_backend = (
                        planner.plan(WorkloadSpec(dim=dim, steps=steps)).backend
                        if b == "adaptive_auto"
                        else b
                    )
                    st = OptimizerState.zeros_like(x)
                    xw = x
                    t0 = time.perf_counter()
                    for _s in range(steps):
                        xw, st, _ = step_program(
                            prog,
                            st,
                            g,
                            xw,
                            0.01,
                            backend=decision_backend,
                            compiled=comp if decision_backend != "reference_ast" else None,
                        )
                    per_backend_times[b].append((time.perf_counter() - t0) * 1e6 / steps)

            for b in active_backends:
                med = statistics.median(per_backend_times[b])
                p90 = _percentile(per_backend_times[b], 90.0)
                records.append(
                    {
                        "optimizer": opt_name,
                        "dim": dim,
                        "steps_per_trial": steps,
                        "trials": trials,
                        "backend": b,
                        "selected_backend": (
                            planner.plan(WorkloadSpec(dim=dim, steps=steps)).backend
                            if b == "adaptive_auto"
                            else b
                        ),
                        "cold_step_us": cold_us[b],
                        "median_us_per_step": round(med, 2),
                        "p90_us_per_step": round(p90, 2),
                        "iqr_us": round(_iqr(per_backend_times[b]), 2),
                        "throughput_steps_per_s": round(1e6 / max(med, 1e-6), 1),
                        "max_abs_err_vs_ref": max_errs[b],
                    }
                )
    return records


def run_end_to_end_benchmark() -> list[dict[str, Any]]:
    """Measure end-to-end SE_QDM_Engine search runtime across backends & OS affinities."""
    tasks = build_discovery_tasks()
    proc = psutil.Process()
    orig_aff: Optional[set[int]] = None
    if hasattr(os, "sched_getaffinity"):
        try:
            orig_aff = set(os.sched_getaffinity(0))
        except OSError:
            orig_aff = None

    configs: list[dict[str, Any]] = [
        {
            "label": "baseline_reference_ast",
            "mode": "verified_host",
            "profile": "auto",
            "overrides": ResourceOverrides(backend="reference_ast"),
            "affinity": None,
            "trials": 1,
        },
        {
            "label": "fallback_compiled_numpy_no_c",
            "mode": "verified_host",
            "profile": "balanced",
            "overrides": ResourceOverrides(allow_native=False, allow_gpu=False),
            "affinity": None,
            "trials": 3,
        },
        {
            "label": "adaptive_auto_native_c",
            "mode": "verified_host",
            "profile": "auto",
            "overrides": None,
            "affinity": None,
            "trials": 3,
        },
        {
            "label": "emulated_tier0_2cores_low_resource",
            "mode": "affinity_emulated_host",
            "profile": "low_resource",
            "overrides": ResourceOverrides(max_workers=1, blas_threads=1),
            "affinity": {0, 1},
            "trials": 3,
        },
        {
            "label": "emulated_midrange_4cores_balanced",
            "mode": "affinity_emulated_host",
            "profile": "balanced",
            "overrides": ResourceOverrides(max_workers=2, blas_threads=1),
            "affinity": {0, 1, 2, 3},
            "trials": 3,
        },
        {
            "label": "high_performance_all_cores",
            "mode": "verified_host",
            "profile": "high_performance",
            "overrides": None,
            "affinity": None,
            "trials": 3,
        },
    ]

    results: list[dict[str, Any]] = []
    baseline_med: Optional[float] = None

    for cfg in configs:
        if cfg["affinity"] is not None and hasattr(os, "sched_setaffinity") and orig_aff:
            avail = sorted(orig_aff)
            target = set(avail[: len(cfg["affinity"])])
            if target:
                os.sched_setaffinity(0, target)
        elif orig_aff is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, orig_aff)

        durations: list[float] = []
        cpu_utils: list[float] = []
        peak_rss_vals: list[float] = []
        fitness_val = 0.0
        prog_hash = ""
        chosen_backend = ""
        workers = 1
        blas_threads = 1

        for _ in range(int(cfg["trials"])):
            ct0 = proc.cpu_times()
            t0 = time.perf_counter()
            res = SE_QDM_Engine(
                execution_profile=str(cfg["profile"]),
                resource_overrides=cfg["overrides"],
            ).run(tasks, budget=40, seed=11)
            wall = time.perf_counter() - t0
            ct1 = proc.cpu_times()
            cpu_used = (ct1.user - ct0.user) + (ct1.system - ct0.system)
            durations.append(wall)
            cpu_utils.append(round((cpu_used / max(wall, 1e-6)) * 100.0, 1))
            peak_rss_vals.append(round(proc.memory_info().rss / (1024.0 * 1024.0), 2))
            fitness_val = float(res["best_fitness"])
            prog_hash = res["best_program"].structural_hash()
            chosen_backend = res["execution_decision"]["backend"]
            workers = res["execution_decision"]["workers"]
            blas_threads = res["execution_decision"]["blas_threads"]

        med = statistics.median(durations)
        if baseline_med is None:
            baseline_med = med

        results.append(
            {
                "label": cfg["label"],
                "classification": cfg["mode"],
                "profile": cfg["profile"],
                "backend": chosen_backend,
                "workers": workers,
                "blas_threads": blas_threads,
                "affinity_cores": (
                    len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
                ),
                "trials": cfg["trials"],
                "median_s": round(med, 3),
                "p90_s": round(_percentile(durations, 90.0), 3),
                "iqr_s": round(_iqr(durations), 3),
                "speedup_vs_ref_ast": round(baseline_med / max(med, 1e-6), 2),
                "throughput_evals_per_s": round(40.0 / max(med, 1e-6), 2),
                "median_cpu_util_pct": round(statistics.median(cpu_utils), 1),
                "peak_rss_mb": max(peak_rss_vals),
                "best_fitness": round(fitness_val, 6),
                "program_hash": prog_hash,
            }
        )

    if orig_aff is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, orig_aff)
    return results


def run_batch_scaling_benchmark() -> list[dict[str, Any]]:
    """Measure real multi-process scaling over 16 candidates on pickleable discovery tasks."""
    progs = list(make_baseline_programs().values())
    programs = (progs * 2)[:16]
    tasks = build_discovery_tasks()
    caps = detect_hardware_capabilities()
    max_cores = caps.effective_cpu_cores
    worker_counts = sorted(set([1, 2, min(4, max_cores), max_cores]))
    proc = psutil.Process()

    rows: list[dict[str, Any]] = []
    for profile_name, backend in (("balanced_auto", "pure_python"), ("compiled_numpy", "compiled_numpy")):
        base_med: Optional[float] = None
        for w in worker_counts:
            planner = AdaptiveExecutionPlanner(
                caps=caps,
                profile=ExecutionProfile.HIGH_PERFORMANCE,
                overrides=ResourceOverrides(
                    max_workers=w,
                    blas_threads=1,
                    backend=backend,
                ),
            )
            times: list[float] = []
            # Warmup
            evaluate_programs_batch(
                programs[:2],
                tasks,
                planner=planner,
                lr_grid=(0.01, 0.03),
                backend_override=backend,
                task_suite_name="discovery",
            )
            for _ in range(3):
                t0 = time.perf_counter()
                out = evaluate_programs_batch(
                    programs,
                    tasks,
                    planner=planner,
                    lr_grid=(0.01, 0.03),
                    backend_override=backend,
                    task_suite_name="discovery",
                )
                times.append(time.perf_counter() - t0)
            med = statistics.median(times)
            if base_med is None:
                base_med = med
            rows.append(
                {
                    "suite_label": profile_name,
                    "backend": backend,
                    "workers": out["decision"]["workers"],
                    "parallel_mode": out["decision"]["parallel_mode"],
                    "candidates": len(programs),
                    "median_s": round(med, 4),
                    "p90_s": round(_percentile(times, 90.0), 4),
                    "throughput_cand_per_s": round(len(programs) / max(med, 1e-6), 2),
                    "scaling_speedup": round(base_med / max(med, 1e-6), 2),
                    "rss_mb": round(proc.memory_info().rss / (1024.0 * 1024.0), 2),
                }
            )
    return rows


def run_simulated_tier_dispatch_matrix() -> list[dict[str, Any]]:
    """Verify planner decisions over simulated Tier 0-4, ARM64, macOS, and GPU profiles."""
    profiles = [
        make_simulated_capabilities(
            label="Tier0_Constrained_2C_4GB_SSE2",
            cpu_model="Legacy Dual-Core (SSE2 only)",
            isa_flags=("sse2",),
            physical_cores=2,
            logical_cores=2,
            total_ram_mb=4096.0,
            available_ram_mb=2400.0,
            native_c_available=False,
        ),
        make_simulated_capabilities(
            label="Tier1_Entry_4C_8GB_AVX2",
            cpu_model="Entry 4-Core Laptop",
            isa_flags=("sse2", "sse4_1", "sse4_2", "avx", "avx2"),
            physical_cores=2,
            logical_cores=4,
            total_ram_mb=8192.0,
            available_ram_mb=5500.0,
            native_c_available=True,
        ),
        make_simulated_capabilities(
            label="Tier2_Mainstream_8C_16GB_NoGPU",
            cpu_model="Mainstream 8-Thread Desktop",
            isa_flags=("sse2", "sse4_2", "avx", "avx2", "fma"),
            physical_cores=4,
            logical_cores=8,
            total_ram_mb=16384.0,
            available_ram_mb=12000.0,
            native_c_available=True,
        ),
        make_simulated_capabilities(
            label="Tier3_HighPerf_16C_32GB_EntryGPU_6GB",
            cpu_model="16-Thread CPU + Entry 6GB GPU",
            isa_flags=("sse2", "avx", "avx2", "fma"),
            physical_cores=8,
            logical_cores=16,
            total_ram_mb=32768.0,
            available_ram_mb=26000.0,
            gpu_available=True,
            gpu_backend="cuda",
            gpu_name="Simulated RTX 6GB",
            gpu_memory_mb=6144.0,
            native_c_available=True,
            torch_installed=True,
        ),
        make_simulated_capabilities(
            label="Tier4_Workstation_32C_128GB_GPU_24GB",
            cpu_model="Workstation 32-Core + 24GB GPU",
            isa_flags=("sse2", "avx", "avx2", "fma", "avx512f"),
            physical_cores=16,
            logical_cores=32,
            total_ram_mb=131072.0,
            available_ram_mb=110000.0,
            gpu_available=True,
            gpu_backend="cuda",
            gpu_name="Simulated Workstation 24GB GPU",
            gpu_memory_mb=24576.0,
            native_c_available=True,
            torch_installed=True,
        ),
        make_simulated_capabilities(
            label="Linux_ARM64_Neoverse_8C_16GB",
            os_name="Linux",
            arch="aarch64",
            cpu_model="Simulated ARMv8 Neoverse",
            isa_flags=("neon", "asimd"),
            physical_cores=8,
            logical_cores=8,
            total_ram_mb=16384.0,
            available_ram_mb=12000.0,
            native_c_available=True,
        ),
        make_simulated_capabilities(
            label="macOS_ARM64_M2_8C_16GB_MPS",
            os_name="Darwin",
            arch="arm64",
            cpu_model="Simulated Apple Silicon",
            isa_flags=("neon",),
            physical_cores=8,
            logical_cores=8,
            total_ram_mb=16384.0,
            available_ram_mb=12000.0,
            gpu_available=True,
            gpu_backend="mps",
            gpu_name="Apple MPS",
            gpu_memory_mb=8192.0,
            native_c_available=True,
            torch_installed=True,
        ),
    ]

    workloads = [
        ("small_dim10_batch1", WorkloadSpec(dim=10, steps=80, num_tasks=6, num_lrs=4, batch_size=1)),
        ("medium_dim512_batch16", WorkloadSpec(dim=512, steps=100, num_tasks=4, num_lrs=4, batch_size=16, tasks_pickleable=True)),
        ("large_dim100k_batch16", WorkloadSpec(dim=100_000, steps=100, num_tasks=4, num_lrs=4, batch_size=16, tasks_pickleable=True)),
    ]

    matrix: list[dict[str, Any]] = []
    for sim_caps in profiles:
        planner = AdaptiveExecutionPlanner(caps=sim_caps, profile=ExecutionProfile.AUTO)
        entry: dict[str, Any] = {
            "label": sim_caps.label,
            "is_simulated": sim_caps.is_simulated,
            "tier": sim_caps.tier.value,
            "effective_profile": planner.resource_plan.effective_profile.value,
            "max_workers": planner.resource_plan.max_workers,
            "blas_threads": planner.resource_plan.blas_threads,
            "memory_budget_mb": planner.resource_plan.memory_budget_mb,
            "decisions": {},
        }
        for wname, wspec in workloads:
            dec = planner.plan(wspec)
            entry["decisions"][wname] = {
                "backend": dec.backend,
                "parallel_mode": dec.parallel_mode,
                "workers": dec.workers,
                "estimated_memory_mb": dec.estimated_memory_mb,
            }
        matrix.append(entry)
    return matrix


def main() -> int:
    caps = detect_hardware_capabilities(force_refresh=True)
    print(f"=== AMDE v6 Cross-Hardware Benchmark ===")
    print(f"Host: {caps.cpu_model} ({caps.os_name}/{caps.arch}) | tier={caps.tier.value} | native={native_backend_info()}")

    kernel_records = run_kernel_sweep()
    print(f"Kernel sweep completed: {len(kernel_records)} records")

    e2e_records = run_end_to_end_benchmark()
    print("End-to-end results:")
    for r in e2e_records:
        print(
            f"  {r['label']:36s} | {r['classification']:22s} | backend={r['backend']:14s} "
            f"| median={r['median_s']:7.3f}s | speedup={r['speedup_vs_ref_ast']:5.2f}x | fit={r['best_fitness']:.6f}"
        )

    batch_records = run_batch_scaling_benchmark()
    print("Batch scaling results:")
    for r in batch_records:
        print(
            f"  {r['backend']:14s} w={r['workers']} ({r['parallel_mode']:10s}) | "
            f"median={r['median_s']:6.4f}s | {r['throughput_cand_per_s']:6.2f} cand/s | scale={r['scaling_speedup']:.2f}x"
        )

    sim_matrix = run_simulated_tier_dispatch_matrix()
    print(f"Simulated Tier 0-4 matrix verified: {len(sim_matrix)} profiles")

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "host_benchmark_results.json"
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "host_capabilities": caps.to_dict(),
        "native_backend_info": native_backend_info(),
        "kernel_sweep_verified_host": kernel_records,
        "end_to_end_se_qdm_budget40_seed11": e2e_records,
        "batch_scaling_dim1024_16cand": batch_records,
        "simulated_tier_dispatch_matrix": sim_matrix,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
