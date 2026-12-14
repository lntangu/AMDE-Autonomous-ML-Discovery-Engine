"""AMDE 7.0 Reproducible Execution & Discovery Benchmark Suite.

Produces:
1. Execution benchmark JSON (`--output-exec`):
   - Cold import latency (`import amde`, `import amde.v6`, `import amde.v7`).
   - Interleaved single-step microbenchmark (`dim=10, 64, 512, 4096, 65536`) across
     `reference_ast`, `pure_python`, `compiled_numpy`, `native_c` (C99 compiled to /tmp),
     `rust_scalar`, and `rust_simd`, with max abs diff vs `reference_ast`.
   - Fused Discovery suite rollout benchmark (6 tasks x 4 LRs): V6 backends vs Rust
     scalar, Rust SIMD, and Rust Rayon batch-8.
   - E-Graph canonicalization & BehavioralProbe benchmarks (Python vs Rust).

2. Discovery benchmark JSON (`--output-discovery`):
   - Human baselines (sgd, momentum, nesterov, sign_sgd, adagrad, rmsprop, adam) on
     frozen Discovery, Validation, and Sealed OOD suites.
   - Protocol A (eval_budget=60, 10 seeds): AMDE_V7 vs AMDE_V6_Full, Random, StandardGP,
     RegEvo_LionStyle under matched Discovery eval_budget AND matched Validation top-3
     selection, with fresh single-use SealedOODSuite per seed, exact paired sign-flip
     permutation p-values (2^N exact), Holm-Bonferroni correction, 95% bootstrap CIs,
     Win/Loss/Tie, and paired Cohen's d.
   - Protocol B (compute_budget=2.0s, 5 seeds): AMDE_V7_Compute_ASHA and
     AMDE_V7_Compute_NoASHA vs AMDE_V6_Full and Random under identical wall-clock cap,
     measuring evals/sec, Discovery/Val/Sealed OOD fitness, and Time-to-Target-Fitness.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from amde.v6.backends import (
    compile_program,
    step_compiled_numpy,
    step_pure_python,
    step_reference_ast,
)
from amde.v6.benchmarks import (
    SealedOODSuite,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
)
from amde.v6.egraph import BehavioralProbe, canonicalize_program
from amde.v6.engine import (
    SE_QDM_Engine,
    run_random_search_baseline,
    run_regularized_evolution_baseline,
    run_standard_gp_baseline,
)
from amde.v6.ir import AlgIRProgram, OptimizerState, make_baseline_programs
from amde.v6.operators import random_program
from amde.v7.discovery import (
    AMDEV7DiscoveryEngine,
    V7DiscoveryConfig,
    compute_stability_score,
)
from amde.v7.native import (
    NATIVE_AVAILABLE,
    get_native_runtime_info,
    native_algir_step,
    native_behavioral_probe,
    native_egraph_canonicalize,
    native_eval_batch,
    native_eval_task_suite,
)
from amde.v7.runtime import AMDEComputeRuntime


REPO_ROOT = Path(__file__).resolve().parents[2]


def _percentile(values: Sequence[float], q: float) -> float:
    arr = sorted(float(v) for v in values)
    if not arr:
        return 0.0
    pos = (len(arr) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return arr[lo]
    return arr[lo] + (arr[hi] - arr[lo]) * (pos - lo)


def _measure_cold_import_ms(module_name: str, trials: int = 3) -> dict[str, Any]:
    samples_ms: list[float] = []
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
    code = (
        "import time; t0 = time.perf_counter(); "
        f"import {module_name}; "
        "print((time.perf_counter() - t0) * 1000.0)"
    )
    for _ in range(trials):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=30,
        )
        samples_ms.append(float(proc.stdout.strip().splitlines()[-1]))
    return {
        "module": module_name,
        "trials": trials,
        "median_ms": round(statistics.median(samples_ms), 2),
        "p90_ms": round(_percentile(samples_ms, 0.9), 2),
        "samples_ms": [round(x, 2) for x in samples_ms],
    }


def _compile_temp_c99_so() -> Path | None:
    c_src = REPO_ROOT / "src" / "amde" / "v6" / "_native" / "algir_core.c"
    if not c_src.exists():
        return None
    out_dir = Path(tempfile.gettempdir()) / "amde_v7_c99_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "_algir_core.so"
    for compiler in ("clang", "gcc"):
        try:
            subprocess.run(
                [compiler, "-O3", "-std=c99", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(so_path)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            if so_path.exists():
                return so_path
        except Exception:
            continue
    return None


def _make_c99_stepper(so_path: Path):
    import amde.v7.native as v7_nat

    lib = ctypes.CDLL(str(so_path))
    fn = lib.amde_algir_step
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    fn.restype = ctypes.c_int

    def _step(program: AlgIRProgram, state: OptimizerState, g: np.ndarray, x: np.ndarray, lr: float):
        cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = v7_nat._compiled_tuple(program)
        n = x.size
        out_x = np.empty(n, dtype=np.float64)
        out_m = np.empty(n, dtype=np.float64)
        out_v = np.empty(n, dtype=np.float64)
        out_d = np.empty(n, dtype=np.float64)
        code_buf = ctypes.create_string_buffer(cb)
        rc = fn(
            ctypes.cast(code_buf, ctypes.c_void_p),
            int(nm), int(nv), int(nd),
            int(mr), int(vr), int(dr),
            int(mv), int(vv), int(dv),
            int(nr),
            int(n),
            g.ctypes.data_as(c_f64_p),
            x.ctypes.data_as(c_f64_p),
            state.m.ctypes.data_as(c_f64_p),
            state.v.ctypes.data_as(c_f64_p),
            state.prev_g.ctypes.data_as(c_f64_p),
            state.prev_x.ctypes.data_as(c_f64_p),
            float(state.t),
            float(lr),
            out_x.ctypes.data_as(c_f64_p),
            out_m.ctypes.data_as(c_f64_p),
            out_v.ctypes.data_as(c_f64_p),
            out_d.ctypes.data_as(c_f64_p),
        )
        if rc != 0:
            raise ValueError(f"C99 kernel error rc={rc}")
        return out_x, OptimizerState(m=out_m, v=out_v, prev_g=g, prev_x=x, t=state.t + 1), out_d

    return _step


def run_execution_benchmark() -> dict[str, Any]:
    adam = make_baseline_programs()["adam"]
    comp_adam = compile_program(adam)
    so_path = _compile_temp_c99_so()
    c99_step = _make_c99_stepper(so_path) if so_path is not None else None

    # 1. Cold imports
    cold_imports = [
        _measure_cold_import_ms("amde", trials=3),
        _measure_cold_import_ms("amde.v6", trials=3),
        _measure_cold_import_ms("amde.v7", trials=3),
    ]

    # 2. Single-step interleaved microbenchmark
    import amde.v7.native as v7_nat

    single_step_rows: list[dict[str, Any]] = []
    for dim, iters in [(10, 200), (64, 150), (512, 80), (4096, 30), (65536, 8)]:
        rng = np.random.RandomState(2026 + dim)
        x0 = rng.randn(dim).astype(np.float64)
        g0 = rng.randn(dim).astype(np.float64) * 0.1
        st0 = OptimizerState(
            m=rng.randn(dim).astype(np.float64) * 0.05,
            v=np.abs(rng.randn(dim).astype(np.float64)) * 0.05 + 1e-4,
            prev_g=g0.copy(),
            prev_x=x0.copy(),
            t=5,
        )
        ref_x, _, _ = step_reference_ast(adam, st0, g0, x0, 0.01)

        backends: list[tuple[str, Any]] = [
            ("reference_ast", lambda: step_reference_ast(adam, st0, g0, x0, 0.01)),
            ("pure_python", lambda: step_pure_python(comp_adam, st0, g0, x0, 0.01)),
            ("compiled_numpy", lambda: step_compiled_numpy(comp_adam, st0, g0, x0, 0.01)),
        ]
        if c99_step is not None:
            backends.append(("native_c_c99", lambda: c99_step(adam, st0, g0, x0, 0.01)))
        if NATIVE_AVAILABLE:
            mod = v7_nat._NATIVE_MOD
            cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = v7_nat._compiled_tuple(adam)
            gb, xb = g0.tobytes(), x0.tobytes()
            mb, vb = st0.m.tobytes(), st0.v.tobytes()
            pgb, pxb = st0.prev_g.tobytes(), st0.prev_x.tobytes()

            def _rust_raw(use_simd: bool):
                oxb, omb, ovb, odb = mod.algir_step_raw(
                    cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr,
                    g0.tobytes(), x0.tobytes(), st0.m.tobytes(), st0.v.tobytes(),
                    st0.prev_g.tobytes(), st0.prev_x.tobytes(),
                    float(st0.t), 0.01, use_simd,
                )
                return np.frombuffer(oxb, dtype=np.float64), None, None

            backends.append(("rust_scalar_raw", lambda: _rust_raw(False)))
            backends.append(("rust_simd_raw", lambda: _rust_raw(True)))

        # Warmup
        diffs: dict[str, float] = {}
        for bname, fn in backends:
            out_x, _, _ = fn()
            diffs[bname] = float(np.max(np.abs(out_x - ref_x)))

        timings: dict[str, list[float]] = {bname: [] for bname, _ in backends}
        # Interleaved trials to eliminate thermal/frequency drift bias
        for _ in range(iters):
            for bname, fn in backends:
                t0 = time.perf_counter()
                fn()
                timings[bname].append((time.perf_counter() - t0) * 1e6)

        row: dict[str, Any] = {"dim": dim, "iters": iters, "backends": {}}
        for bname, samples in timings.items():
            row["backends"][bname] = {
                "median_us": round(statistics.median(samples), 3),
                "p90_us": round(_percentile(samples, 0.9), 3),
                "max_abs_diff_vs_ast": diffs[bname],
            }
        single_step_rows.append(row)

    # 3. Fused Discovery task-suite evaluation benchmark (6 tasks x 4 LRs)
    disc_tasks = build_discovery_tasks()
    suite_timings: dict[str, list[float]] = {
        "v6_pure_python": [],
        "v6_compiled_numpy": [],
        "v7_rust_scalar_fused": [],
        "v7_rust_simd_fused": [],
        "v7_rust_rayon_batch8_per_prog": [],
    }
    # Warmup
    evaluate_program_on_tasks(adam, disc_tasks, backend="pure_python")
    evaluate_program_on_tasks(adam, disc_tasks, backend="compiled_numpy")
    native_eval_task_suite(adam, disc_tasks, use_simd=False)
    native_eval_task_suite(adam, disc_tasks, use_simd=True)
    native_eval_batch([adam] * 8, disc_tasks, workers=4, use_simd=True)

    for _ in range(5):
        t0 = time.perf_counter()
        evaluate_program_on_tasks(adam, disc_tasks, backend="pure_python")
        suite_timings["v6_pure_python"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        evaluate_program_on_tasks(adam, disc_tasks, backend="compiled_numpy")
        suite_timings["v6_compiled_numpy"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        native_eval_task_suite(adam, disc_tasks, use_simd=False)
        suite_timings["v7_rust_scalar_fused"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        native_eval_task_suite(adam, disc_tasks, use_simd=True)
        suite_timings["v7_rust_simd_fused"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        native_eval_batch([adam] * 8, disc_tasks, workers=4, use_simd=True)
        suite_timings["v7_rust_rayon_batch8_per_prog"].append(((time.perf_counter() - t0) * 1000.0) / 8.0)

    suite_summary: dict[str, Any] = {}
    py_med = statistics.median(suite_timings["v6_pure_python"])
    np_med = statistics.median(suite_timings["v6_compiled_numpy"])
    for k, samples in suite_timings.items():
        med = statistics.median(samples)
        suite_summary[k] = {
            "median_ms": round(med, 3),
            "p90_ms": round(_percentile(samples, 0.9), 3),
            "speedup_vs_v6_pure_python": round(py_med / max(1e-9, med), 2),
            "speedup_vs_v6_compiled_numpy": round(np_med / max(1e-9, med), 2),
        }

    # 4. E-Graph & BehavioralProbe benchmarks (30 deterministic programs)
    rng_p = random.Random(2026)
    test_progs = list(make_baseline_programs().values()) + [random_program(rng_p, name=f"r{i}") for i in range(24)]
    probe = BehavioralProbe(dim=8)

    eg_py_ms: list[float] = []
    eg_rs_ms: list[float] = []
    eg_batch_ms: list[float] = []
    pr_py_ms: list[float] = []
    pr_rs_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for p in test_progs:
            canonicalize_program(p)
        eg_py_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for p in test_progs:
            native_egraph_canonicalize(p)
        eg_rs_ms.append((time.perf_counter() - t0) * 1000.0)

        if NATIVE_AVAILABLE:
            pjs = json.dumps([p.to_dict() for p in test_progs], separators=(",", ":"))
            t0 = time.perf_counter()
            v7_nat._NATIVE_MOD.egraph_canonicalize_batch_json(pjs, 4, 512)
            eg_batch_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for p in test_progs:
            probe.probe(p)
        pr_py_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for p in test_progs:
            native_behavioral_probe(p, probe, check_scale_invariance=True)
        pr_rs_ms.append((time.perf_counter() - t0) * 1000.0)

    eg_py_med = statistics.median(eg_py_ms)
    eg_rs_med = statistics.median(eg_rs_ms)
    eg_b_med = statistics.median(eg_batch_ms) if eg_batch_ms else eg_rs_med
    pr_py_med = statistics.median(pr_py_ms)
    pr_rs_med = statistics.median(pr_rs_ms)

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "native_rust_available": bool(NATIVE_AVAILABLE),
        "cuda_used": False,
        "runtime_info": get_native_runtime_info(),
        "acr_devices": [d.__dict__ for d in AMDEComputeRuntime().list_devices()],
        "cold_imports": cold_imports,
        "single_step_microbenchmark": single_step_rows,
        "fused_discovery_suite_benchmark": suite_summary,
        "egraph_benchmark_30_programs": {
            "python_median_ms": round(eg_py_med, 3),
            "rust_single_median_ms": round(eg_rs_med, 3),
            "rust_rayon_batch_median_ms": round(eg_b_med, 3),
            "speedup_single": round(eg_py_med / max(1e-9, eg_rs_med), 2),
            "speedup_batch": round(eg_py_med / max(1e-9, eg_b_med), 2),
        },
        "behavioral_probe_benchmark_30_programs": {
            "python_median_ms": round(pr_py_med, 3),
            "rust_with_100x_scale_median_ms": round(pr_rs_med, 3),
            "speedup": round(pr_py_med / max(1e-9, pr_rs_med), 2),
        },
    }


def _exact_sign_flip_p(diffs: Sequence[float]) -> float:
    arr = [float(d) for d in diffs]
    n = len(arr)
    if n == 0:
        return 1.0
    obs = abs(sum(arr) / n)
    if obs <= 1e-12:
        return 1.0
    if n <= 14:
        extreme = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(sum(s * d for s, d in zip(signs, arr)) / n)
            if val >= obs - 1e-12:
                extreme += 1
        return extreme / total
    rng = random.Random(2026)
    reps = 10000
    extreme = 0
    for _ in range(reps):
        val = abs(sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in arr) / n)
        if val >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (reps + 1)


def _bootstrap_ci_mean(diffs: Sequence[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


def _paired_stats(v7_scores: Sequence[float], comp_scores: Sequence[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(v7_scores, comp_scores)]
    mean_diff = sum(diffs) / max(1, len(diffs))
    std_diff = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    cohen_d = (mean_diff / std_diff) if std_diff > 1e-12 else 0.0
    wins = sum(1 for d in diffs if d > 1e-6)
    losses = sum(1 for d in diffs if d < -1e-6)
    ties = len(diffs) - wins - losses
    p_raw = _exact_sign_flip_p(diffs)
    ci_lo, ci_hi = _bootstrap_ci_mean(diffs)
    return {
        "n_seeds": len(diffs),
        "v7_mean": round(sum(v7_scores) / max(1, len(v7_scores)), 6),
        "v7_std": round(statistics.stdev(v7_scores), 6) if len(v7_scores) > 1 else 0.0,
        "comp_mean": round(sum(comp_scores) / max(1, len(comp_scores)), 6),
        "comp_std": round(statistics.stdev(comp_scores), 6) if len(comp_scores) > 1 else 0.0,
        "mean_diff_v7_minus_comp": round(mean_diff, 6),
        "ci95_diff": [ci_lo, ci_hi],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "cohen_d_paired": round(cohen_d, 4),
        "p_raw_exact_signflip": round(p_raw, 6),
    }


def _apply_holm(stats_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    items = sorted(stats_map.items(), key=lambda kv: kv[1]["p_raw_exact_signflip"])
    m = len(items)
    running_max = 0.0
    for idx, (name, rec) in enumerate(items):
        adj = min(1.0, (m - idx) * rec["p_raw_exact_signflip"])
        running_max = max(running_max, adj)
        rec["p_holm"] = round(running_max, 6)
        if running_max < 0.05:
            rec["verdict"] = "SIGNIFICANT_WIN" if rec["mean_diff_v7_minus_comp"] > 0 else "SIGNIFICANT_LOSS"
        else:
            rec["verdict"] = "INCONCLUSIVE_NO_SIGNIFICANT_DIFF"
    return stats_map


def _select_validation_candidate(
    programs: Sequence[AlgIRProgram],
    val_tasks: Sequence[Any],
    *,
    use_stability: bool,
    top_k: int = 3,
    complexity_penalty: float = 0.002,
) -> tuple[AlgIRProgram, dict[str, Any]]:
    unique: list[AlgIRProgram] = []
    seen: set[str] = set()
    for p in programs:
        h = p.structural_hash()
        if h not in seen:
            seen.add(h)
            unique.append(p)
        if len(unique) >= top_k:
            break
    assert unique, "No candidate programs provided for validation selection"
    val_res_list = native_eval_batch(unique, val_tasks, workers=4, use_simd=True)
    best_i = 0
    best_key = (-1.0, -1.0)
    for i, (p, vr) in enumerate(zip(unique, val_res_list)):
        stab = compute_stability_score(vr, p.total_nodes(), complexity_penalty=complexity_penalty)
        key = (stab["stability_score"], stab["raw_fitness"]) if use_stability else (stab["raw_fitness"], stab["raw_fitness"])
        if key > best_key:
            best_key = key
            best_i = i
    return unique[best_i], val_res_list[best_i]


def _build_optuna_parametric_program(params: dict[str, Any], name: str) -> AlgIRProgram:
    """Build a valid AlgIRProgram from an Optuna continuous/categorical hyperparameter vector.

    Spans SGD, Momentum, Nesterov, RMSProp, Adam, SignSGD, Lion, and clipped adaptive blends
    using the exact same AlgIR primitives and evaluation budgets as AMDE V7/V6.
    """
    from amde.v6.ir import IRNode, IRType

    g = IRNode("var", IRType.VEC, name="g")
    x = IRNode("var", IRType.VEC, name="x")
    m = IRNode("var", IRType.VEC, name="m")
    v = IRNode("var", IRType.VEC, name="v")

    b1 = IRNode("const", IRType.SCALAR, value=round(float(params["beta1"]), 4))
    b2 = IRNode("const", IRType.SCALAR, value=round(float(params["beta2"]), 4))
    m_expr = IRNode("lerp", IRType.VEC, args=(g, m, b1))

    v_mode = str(params["v_mode"])
    if v_mode == "sq":
        v_in = IRNode("square", IRType.VEC, args=(g,))
    elif v_mode == "abs":
        v_in = IRNode("abs", IRType.VEC, args=(g,))
    else:
        v_in = IRNode("square", IRType.VEC, args=(m,))
    v_expr = IRNode("lerp", IRType.VEC, args=(v_in, v, b2))

    # Candidate direction uses updated state register `m` directly (matches AlgIR triad semantics)
    alpha_m = IRNode("const", IRType.SCALAR, value=round(float(params["alpha_mom"]), 4))
    dir_raw = IRNode("lerp", IRType.VEC, args=(g, m, alpha_m))

    norm_mode = str(params["norm_mode"])
    if norm_mode == "rsqrt_v":
        core = IRNode("mul", IRType.VEC, args=(dir_raw, IRNode("rsqrt_safe", IRType.VEC, args=(v,))))
    elif norm_mode == "div_sqrt_v":
        core = IRNode("div_pos", IRType.VEC, args=(dir_raw, IRNode("sqrt_abs", IRType.VEC, args=(v,))))
    elif norm_mode == "sign":
        core = IRNode("sign", IRType.VEC, args=(dir_raw,))
    elif norm_mode == "tanh":
        core = IRNode("tanh", IRType.VEC, args=(dir_raw,))
    elif norm_mode == "rms_norm":
        core = IRNode("div_pos", IRType.VEC, args=(dir_raw, IRNode("rms_norm", IRType.SCALAR, args=(dir_raw,))))
    else:
        core = dir_raw

    # Optional sign/tanh hybrid blend (Lion-Adam interpolation)
    sign_w = float(params["sign_blend"])
    if sign_w > 0.05 and norm_mode != "sign":
        core = IRNode(
            "lerp",
            IRType.VEC,
            args=(core, IRNode("sign", IRType.VEC, args=(dir_raw,)), IRNode("const", IRType.SCALAR, value=round(sign_w, 4))),
        )

    # Optional symmetric clipping
    clip_c = float(params["clip_val"])
    if clip_c < 9.5:
        core = IRNode("clip_sym", IRType.VEC, args=(core, IRNode("const", IRType.SCALAR, value=round(clip_c, 4))))

    # Optional decoupled weight decay
    wd = float(params["weight_decay"])
    if wd > 1e-4:
        core = IRNode("add", IRType.VEC, args=(core, IRNode("mul", IRType.VEC, args=(IRNode("const", IRType.SCALAR, value=round(wd, 5)), x))))

    return AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=core, name=name)


def run_optuna_tpe_baseline(
    tasks: Sequence[Any],
    *,
    budget: int = 60,
    seed: int = 42,
    time_budget_s: float | None = None,
) -> dict[str, Any]:
    """External open-source Optuna 5.0 TPE competitor searching parameterized AlgIR optimizers."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.monotonic()
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    scored: list[tuple[float, AlgIRProgram, dict[str, Any]]] = []
    evals = 0

    def _objective(trial: Any) -> float:
        nonlocal evals
        if time_budget_s is not None and evals > 0 and (time.monotonic() - t0) >= time_budget_s:
            study.stop()
            return 0.0
        params = {
            "beta1": trial.suggest_float("beta1", 0.0, 0.99),
            "beta2": trial.suggest_float("beta2", 0.5, 0.999),
            "alpha_mom": trial.suggest_float("alpha_mom", 0.0, 1.0),
            "v_mode": trial.suggest_categorical("v_mode", ["sq", "abs", "m_sq"]),
            "norm_mode": trial.suggest_categorical("norm_mode", ["rsqrt_v", "div_sqrt_v", "sign", "tanh", "rms_norm", "none"]),
            "sign_blend": trial.suggest_float("sign_blend", 0.0, 0.8),
            "clip_val": trial.suggest_float("clip_val", 0.5, 10.0),
            "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.05),
        }
        prog = _build_optuna_parametric_program(params, name=f"optuna_t{trial.number}")
        res = native_eval_task_suite(prog, tasks, use_simd=True)
        evals += 1
        fit = float(res["fitness"])
        scored.append((fit, prog, res))
        return fit

    study.optimize(_objective, n_trials=budget, timeout=time_budget_s)
    elapsed = time.monotonic() - t0
    scored.sort(key=lambda item: item[0], reverse=True)
    best_fit, best_prog, best_eval = scored[0]
    top_progs: list[AlgIRProgram] = []
    seen_h: set[str] = set()
    for _, p, _ in scored:
        h = p.structural_hash()
        if h not in seen_h:
            seen_h.add(h)
            top_progs.append(p)
        if len(top_progs) >= 5:
            break
    return {
        "method": "Optuna_TPE_Parametric",
        "best_program": best_prog,
        "best_eval": best_eval,
        "best_fitness": best_fit,
        "evals_consumed": evals,
        "elapsed_s": round(elapsed, 4),
        "top_programs": top_progs,
    }


def run_discovery_benchmark(
    *,
    eval_budget: int = 60,
    eval_seeds: Sequence[int] = (11, 23, 37, 53, 71, 89, 101, 127, 149, 173),
    compute_budget_s: float = 2.0,
    compute_seeds: Sequence[int] = (11, 23, 37, 53, 71, 89, 101, 127, 149, 173),
    validation_top_k: int = 3,
    include_optuna: bool = True,
) -> dict[str, Any]:
    disc_tasks = build_discovery_tasks()
    val_tasks = build_validation_tasks()

    # Human baselines (evaluated cleanly on frozen Discovery, Validation, and one Sealed OOD instance)
    human_baselines: dict[str, Any] = {}
    base_ood = SealedOODSuite()
    base_ood_tasks = base_ood.open_tasks(base_ood.token)
    for bname, bprog in make_baseline_programs().items():
        d_res = native_eval_task_suite(bprog, disc_tasks)
        v_res = native_eval_task_suite(bprog, val_tasks)
        frozen_lr = float(v_res["best_lr"])
        o_res = native_eval_task_suite(bprog, base_ood_tasks, fixed_lr=frozen_lr)
        human_baselines[bname] = {
            "discovery_fitness": float(d_res["fitness"]),
            "validation_fitness": float(v_res["fitness"]),
            "sealed_ood_fitness": float(o_res["fitness"]),
            "frozen_lr": frozen_lr,
            "nodes": bprog.total_nodes(),
        }

    # Protocol A: Strictly matched eval_budget across 10 seeds (and matched validation_top_k=3!)
    eval_methods = ["AMDE_V7", "AMDE_V6_Full", "Random", "StandardGP", "RegEvo_LionStyle"]
    if include_optuna:
        eval_methods.append("Optuna_TPE_Parametric")
    eval_records: dict[str, list[dict[str, Any]]] = {m: [] for m in eval_methods}

    for seed in eval_seeds:
        print(f"[Protocol A eval_budget={eval_budget}] seed={seed}...", flush=True)
        seed_winners: dict[str, tuple[AlgIRProgram, dict[str, Any]]] = {}

        # 1. AMDE_V7
        v7_cfg = V7DiscoveryConfig(
            protocol="eval_budget",
            eval_budget=eval_budget,
            seed=seed,
            validation_top_k=validation_top_k,
        )
        t_s = time.perf_counter()
        v7_out = AMDEV7DiscoveryEngine(v7_cfg).discover(disc_tasks)
        v7_wall = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            v7_out["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=v7_cfg.effective_complexity_penalty,
        )
        seed_winners["AMDE_V7"] = (sel_p, {"raw": v7_out, "val": sel_v, "wall_s": v7_wall})

        # 2. AMDE_V6_Full (default adaptive backend, exact same budget & top-3 validation)
        t_s = time.perf_counter()
        v6_out = SE_QDM_Engine().run(disc_tasks, budget=eval_budget, seed=seed)
        v6_wall = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            v6_out["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners["AMDE_V6_Full"] = (sel_p, {"raw": v6_out, "val": sel_v, "wall_s": v6_wall})

        # 3. Random
        t_s = time.perf_counter()
        rnd_out = run_random_search_baseline(disc_tasks, budget=eval_budget, seed=seed)
        rnd_wall = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            rnd_out["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners["Random"] = (sel_p, {"raw": rnd_out, "val": sel_v, "wall_s": rnd_wall})

        # 4. StandardGP
        t_s = time.perf_counter()
        gp_out = run_standard_gp_baseline(disc_tasks, budget=eval_budget, seed=seed)
        gp_wall = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            gp_out["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners["StandardGP"] = (sel_p, {"raw": gp_out, "val": sel_v, "wall_s": gp_wall})

        # 5. RegEvo_LionStyle
        t_s = time.perf_counter()
        re_out = run_regularized_evolution_baseline(disc_tasks, budget=eval_budget, seed=seed)
        re_wall = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            re_out["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners["RegEvo_LionStyle"] = (sel_p, {"raw": re_out, "val": sel_v, "wall_s": re_wall})

        if include_optuna:
            t_s = time.perf_counter()
            opt_out = run_optuna_tpe_baseline(disc_tasks, budget=eval_budget, seed=seed)
            opt_wall = time.perf_counter() - t_s
            sel_p, sel_v = _select_validation_candidate(
                opt_out["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
            )
            seed_winners["Optuna_TPE_Parametric"] = (sel_p, {"raw": opt_out, "val": sel_v, "wall_s": opt_wall})

        # Single-use unopened SealedOODSuite opened strictly AFTER all Validation selections
        seed_ood = SealedOODSuite()
        assert not seed_ood.is_opened
        ood_tasks = seed_ood.open_tasks(seed_ood.token)
        for m in eval_methods:
            win_prog, bundle = seed_winners[m]
            raw = bundle["raw"]
            val_res = bundle["val"]
            frozen_lr = float(val_res["best_lr"])
            ood_res = native_eval_task_suite(win_prog, ood_tasks, fixed_lr=frozen_lr)
            eval_records[m].append(
                {
                    "seed": seed,
                    "evals_consumed": int(raw["evals_consumed"]),
                    "elapsed_s": round(float(bundle["wall_s"]), 4),
                    "discovery_fitness": float(raw["best_fitness"]),
                    "validation_fitness": float(val_res["fitness"]),
                    "sealed_ood_fitness": float(ood_res["fitness"]),
                    "frozen_lr": frozen_lr,
                    "selected_program_nodes": win_prog.total_nodes(),
                    "selected_program_hash": win_prog.structural_hash()[:16],
                    "surrogate_screened": int(raw.get("surrogate_screened", 0)),
                    "scale_probe_rejections": int(raw.get("scale_probe_rejections", 0)),
                }
            )

    eval_summary: dict[str, Any] = {}
    for m in eval_methods:
        recs = eval_records[m]
        eval_summary[m] = {
            "mean_discovery": round(statistics.mean(r["discovery_fitness"] for r in recs), 6),
            "std_discovery": round(statistics.stdev(r["discovery_fitness"] for r in recs), 6),
            "mean_validation": round(statistics.mean(r["validation_fitness"] for r in recs), 6),
            "std_validation": round(statistics.stdev(r["validation_fitness"] for r in recs), 6),
            "mean_sealed_ood": round(statistics.mean(r["sealed_ood_fitness"] for r in recs), 6),
            "std_sealed_ood": round(statistics.stdev(r["sealed_ood_fitness"] for r in recs), 6),
            "median_sealed_ood": round(statistics.median(r["sealed_ood_fitness"] for r in recs), 6),
            "mean_elapsed_s": round(statistics.mean(r["elapsed_s"] for r in recs), 4),
            "mean_evals": round(statistics.mean(r["evals_consumed"] for r in recs), 2),
        }

    eval_paired_stats: dict[str, dict[str, Any]] = {}
    eval_comps = [m for m in eval_methods if m != "AMDE_V7"]
    for metric_key in ("discovery_fitness", "validation_fitness", "sealed_ood_fitness"):
        v7_vals = [r[metric_key] for r in eval_records["AMDE_V7"]]
        comp_map: dict[str, dict[str, Any]] = {}
        for comp in eval_comps:
            comp_vals = [r[metric_key] for r in eval_records[comp]]
            comp_map[comp] = _paired_stats(v7_vals, comp_vals)
        eval_paired_stats[metric_key] = _apply_holm(comp_map)

    # Protocol B: Strictly matched wall-clock compute_budget across 10 seeds (sequential, uncontended!)
    comp_methods = ["AMDE_V7_Compute", "AMDE_V6_Full", "Random"]
    if include_optuna:
        comp_methods.append("Optuna_TPE_Parametric")
    comp_records: dict[str, list[dict[str, Any]]] = {m: [] for m in comp_methods}

    for seed in compute_seeds:
        print(f"[Protocol B compute_budget={compute_budget_s}s] seed={seed}...", flush=True)
        seed_winners_b: dict[str, tuple[AlgIRProgram, dict[str, Any]]] = {}

        cfg = V7DiscoveryConfig(
            protocol="compute_budget",
            eval_budget=2000,
            time_budget_s=compute_budget_s,
            seed=seed,
            workers=4,
            use_asha_screening=False,
            validation_top_k=validation_top_k,
        )
        t_s = time.perf_counter()
        out = AMDEV7DiscoveryEngine(cfg).discover(disc_tasks)
        wall_s = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            out["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=cfg.effective_complexity_penalty,
        )
        seed_winners_b["AMDE_V7_Compute"] = (sel_p, {"raw": out, "val": sel_v, "wall_s": wall_s})

        t_s = time.perf_counter()
        v6_b = SE_QDM_Engine().run(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
        v6_bw = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            v6_b["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners_b["AMDE_V6_Full"] = (sel_p, {"raw": v6_b, "val": sel_v, "wall_s": v6_bw})

        t_s = time.perf_counter()
        rnd_b = run_random_search_baseline(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
        rnd_bw = time.perf_counter() - t_s
        sel_p, sel_v = _select_validation_candidate(
            rnd_b["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        seed_winners_b["Random"] = (sel_p, {"raw": rnd_b, "val": sel_v, "wall_s": rnd_bw})

        if include_optuna:
            t_s = time.perf_counter()
            opt_b = run_optuna_tpe_baseline(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
            opt_bw = time.perf_counter() - t_s
            sel_p, sel_v = _select_validation_candidate(
                opt_b["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
            )
            seed_winners_b["Optuna_TPE_Parametric"] = (sel_p, {"raw": opt_b, "val": sel_v, "wall_s": opt_bw})

        # Compute Time-to-Target-Discovery (TTQ): seconds for V7 to reach V6's final 2.0s Discovery fitness
        v6_target_disc = float(v6_b["best_fitness"])
        v7_traj = out.get("trajectory", [])
        ttq_v7_s = None
        for pt in v7_traj:
            if float(pt.get("best_raw_fitness", 0.0)) >= v6_target_disc - 1e-9:
                ttq_v7_s = float(pt.get("elapsed_s", wall_s))
                break

        seed_ood = SealedOODSuite()
        ood_tasks = seed_ood.open_tasks(seed_ood.token)
        for m in comp_methods:
            win_prog, bundle = seed_winners_b[m]
            raw = bundle["raw"]
            val_res = bundle["val"]
            frozen_lr = float(val_res["best_lr"])
            ood_res = native_eval_task_suite(win_prog, ood_tasks, fixed_lr=frozen_lr)
            elapsed = max(1e-6, float(bundle["wall_s"]))
            rec = {
                "seed": seed,
                "evals_consumed": int(raw["evals_consumed"]),
                "elapsed_s": round(elapsed, 4),
                "evals_per_sec": round(int(raw["evals_consumed"]) / elapsed, 3),
                "discovery_fitness": float(raw["best_fitness"]),
                "validation_fitness": float(val_res["fitness"]),
                "sealed_ood_fitness": float(ood_res["fitness"]),
                "frozen_lr": frozen_lr,
                "surrogate_screened": int(raw.get("surrogate_screened", 0)),
            }
            if m == "AMDE_V7_Compute":
                rec["ttq_to_match_v6_2s_disc_s"] = round(ttq_v7_s, 4) if ttq_v7_s is not None else None
                rec["ttq_speedup_vs_v6_2s"] = (
                    round(v6_bw / max(1e-4, ttq_v7_s), 2) if ttq_v7_s is not None else None
                )
            comp_records[m].append(rec)

    comp_summary: dict[str, Any] = {}
    for m in comp_methods:
        recs = comp_records[m]
        comp_summary[m] = {
            "mean_evals": round(statistics.mean(r["evals_consumed"] for r in recs), 2),
            "mean_elapsed_s": round(statistics.mean(r["elapsed_s"] for r in recs), 4),
            "mean_evals_per_sec": round(statistics.mean(r["evals_per_sec"] for r in recs), 3),
            "mean_discovery": round(statistics.mean(r["discovery_fitness"] for r in recs), 6),
            "mean_validation": round(statistics.mean(r["validation_fitness"] for r in recs), 6),
            "mean_sealed_ood": round(statistics.mean(r["sealed_ood_fitness"] for r in recs), 6),
            "std_sealed_ood": round(statistics.stdev(r["sealed_ood_fitness"] for r in recs), 6),
            "median_sealed_ood": round(statistics.median(r["sealed_ood_fitness"] for r in recs), 6),
        }

    ttq_vals = [r["ttq_speedup_vs_v6_2s"] for r in comp_records["AMDE_V7_Compute"] if r.get("ttq_speedup_vs_v6_2s") is not None]
    comp_paired_stats: dict[str, dict[str, Any]] = {}
    for metric_key in ("discovery_fitness", "validation_fitness", "sealed_ood_fitness"):
        v7_m = [r[metric_key] for r in comp_records["AMDE_V7_Compute"]]
        sub_map: dict[str, dict[str, Any]] = {}
        for comp in [c for c in comp_methods if c != "AMDE_V7_Compute"]:
            sub_map[comp] = _paired_stats(v7_m, [r[metric_key] for r in comp_records[comp]])
        comp_paired_stats[f"AMDE_V7_Compute_vs_baselines_{metric_key}"] = _apply_holm(sub_map)

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_used": False,
        "native_rust_available": bool(NATIVE_AVAILABLE),
        "human_baselines": human_baselines,
        "protocol_a_eval_budget": {
            "eval_budget": eval_budget,
            "validation_top_k": validation_top_k,
            "seeds": list(eval_seeds),
            "summary": eval_summary,
            "paired_stats_v7_vs_baselines": eval_paired_stats,
            "per_seed_records": eval_records,
        },
        "protocol_b_compute_budget": {
            "time_budget_s": compute_budget_s,
            "validation_top_k": validation_top_k,
            "seeds": list(compute_seeds),
            "summary": comp_summary,
            "throughput_ratio_v7_vs_v6": round(
                comp_summary["AMDE_V7_Compute"]["mean_evals_per_sec"]
                / max(1e-9, comp_summary["AMDE_V6_Full"]["mean_evals_per_sec"]),
                2,
            ),
            "median_ttq_speedup_vs_v6_2s": round(statistics.median(ttq_vals), 2) if ttq_vals else None,
            "ttq_matched_seeds": f"{len(ttq_vals)}/{len(compute_seeds)}",
            "paired_stats": comp_paired_stats,
            "per_seed_records": comp_records,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AMDE 7.0 execution and discovery benchmarks.")
    parser.add_argument("--skip-exec", action="store_true")
    parser.add_argument("--skip-discovery", action="store_true")
    parser.add_argument("--eval-budget", type=int, default=60)
    parser.add_argument("--compute-budget-s", type=float, default=2.0)
    parser.add_argument("--output-exec", type=Path, default=REPO_ROOT / "reports" / "v7" / "execution_benchmark.json")
    parser.add_argument("--output-discovery", type=Path, default=REPO_ROOT / "reports" / "v7" / "discovery_benchmark_round1.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    args.output_exec.parent.mkdir(parents=True, exist_ok=True)
    args.output_discovery.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_exec:
        print("=== Running Execution Benchmark ===", flush=True)
        exec_rep = run_execution_benchmark()
        args.output_exec.write_text(json.dumps(exec_rep, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_exec}", flush=True)
        print("Fused suite summary:", json.dumps(exec_rep["fused_discovery_suite_benchmark"], indent=2), flush=True)

    if not args.skip_discovery:
        print("=== Running Discovery Benchmark ===", flush=True)
        disc_rep = run_discovery_benchmark(
            eval_budget=args.eval_budget,
            compute_budget_s=args.compute_budget_s,
        )
        args.output_discovery.write_text(json.dumps(disc_rep, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_discovery}", flush=True)
        print("Protocol A (eval_budget) summary:", json.dumps(disc_rep["protocol_a_eval_budget"]["summary"], indent=2), flush=True)
        print("Protocol A Sealed OOD paired stats:", json.dumps(disc_rep["protocol_a_eval_budget"]["paired_stats_v7_vs_baselines"]["sealed_ood_fitness"], indent=2), flush=True)
        print("Protocol B (compute_budget) summary:", json.dumps(disc_rep["protocol_b_compute_budget"]["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
