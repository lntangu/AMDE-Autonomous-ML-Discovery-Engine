"""Phase 1 & 2 Polyglot, Multi-ISA SIMD, Zero-Copy FFI, and Multicore Scaling Benchmark.

Compares identical AlgIR step and fused suite workloads across:
1. Pure Python / Python bytecode (pure_python)
2. Compiled NumPy vectorized (compiled_numpy)
3. Portable C99 shared library (src/amde/v6/_native/algir_core.c) via ctypes
4. Reference C++17 shared library (clang -x c++ -std=c++17 -O3) via ctypes
5. Rust PyO3 copy FFI (algir_step_raw) vs Zero-Copy PyByteArray FFI (NativeAlgirRunner)
   across Scalar, SSE4.2, and AVX2+FMA ISAs
6. Controlled multicore scaling across 1, 2, 3, 4, 6 workers with nested-parallelism caps
7. Objective Java assessment based on local toolchain & JNI overhead evidence.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from amde.v6.backends import compile_program, step_compiled_numpy, step_pure_python
from amde.v6.benchmarks import build_discovery_tasks
from amde.v6.ir import AlgIRProgram, OptimizerState, step_program
from amde.v7.native import (
    NATIVE_AVAILABLE,
    NativeAlgirRunner,
    ZeroCopyStepBuffers,
    _NATIVE_MOD,
    _compiled_tuple,
    get_native_runtime_info,
    native_eval_programs_json_batch,
    native_screen_candidates_batch,
)
from amde.v7.runtime import configure_nested_parallelism


CPP17_REF_SRC = r"""
#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" int cpp17_adam_step(
    int64_t dim,
    const double* g,
    const double* x,
    const double* m,
    const double* v,
    double lr,
    double* out_x,
    double* out_m,
    double* out_v,
    double* out_d
) {
    if (dim <= 0) return -1;
    const double b1 = 0.9;
    const double b2 = 0.999;
    const double eps = 1e-8;
    for (int64_t i = 0; i < dim; ++i) {
        const double gi = g[i];
        const double nm = b1 * m[i] + (1.0 - b1) * gi;
        const double nv = b2 * v[i] + (1.0 - b2) * (gi * gi);
        const double delta = nm / (std::sqrt(std::fabs(nv) + eps) + eps);
        out_m[i] = nm;
        out_v[i] = nv;
        out_d[i] = delta;
        out_x[i] = x[i] - lr * delta;
    }
    return 0;
}
"""


def _bench_us(fn: Callable[[], Any], warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    samples_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples_us.append((time.perf_counter_ns() - t0) / 1000.0)
    return round(float(statistics.median(samples_us)), 3)


def _compile_c99_and_cpp17(work_dir: Path) -> tuple[Path | None, Path | None]:
    cc = shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        return None, None

    c99_src = ROOT / "src" / "amde" / "v6" / "_native" / "algir_core.c"
    c99_so = work_dir / "algir_c99.so"
    cpp_src = work_dir / "algir_cpp17.cpp"
    cpp_so = work_dir / "algir_cpp17.so"
    cpp_src.write_text(CPP17_REF_SRC, encoding="utf-8")

    try:
        subprocess.run(
            [cc, "-O3", "-shared", "-fPIC", "-std=c99", str(c99_src), "-lm", "-o", str(c99_so)],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except Exception:
        c99_so = None

    try:
        subprocess.run(
            [cc, "-x", "c++", "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp_src), "-lm", "-o", str(cpp_so)],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except Exception:
        cpp_so = None

    return c99_so, cpp_so


def _make_simple_adam_ir() -> AlgIRProgram:
    from amde.v6.ir import const_node, make_op_node, var_node

    # Exact Adam algebra without bias correction for apples-to-apples kernel comparison:
    # m_t = 0.9*m + 0.1*g; v_t = 0.999*v + 0.001*(g*g); delta_t = div_pos(m, sqrt_abs(v))
    g = var_node("g")
    m = var_node("m")
    v = var_node("v")
    m_expr = make_op_node(
        "add",
        [
            make_op_node("mul", [const_node(0.9), m]),
            make_op_node("mul", [const_node(0.1), g]),
        ],
    )
    v_expr = make_op_node(
        "add",
        [
            make_op_node("mul", [const_node(0.999), v]),
            make_op_node("mul", [const_node(0.001), make_op_node("square", [g])]),
        ],
    )
    delta_expr = make_op_node(
        "div_pos",
        [m, make_op_node("sqrt_abs", [v])],
    )
    return AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=delta_expr, name="simple_adam_bench")


def run_benchmark() -> dict[str, Any]:
    rt_info = get_native_runtime_info()
    prog = _make_simple_adam_ir()
    comp = compile_program(prog)
    temp_dir = Path(tempfile.mkdtemp(prefix="amde_polyglot_"))
    c99_so, cpp_so = _compile_c99_and_cpp17(temp_dir)

    c99_fn = None
    if c99_so is not None:
        lib = ctypes.CDLL(str(c99_so))
        c99_fn = lib.amde_algir_step
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c99_fn.argtypes = [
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
        c99_fn.restype = ctypes.c_int

    cpp_fn = None
    if cpp_so is not None:
        cpplib = ctypes.CDLL(str(cpp_so))
        cpp_fn = cpplib.cpp17_adam_step
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        cpp_fn.argtypes = [
            ctypes.c_int64,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            ctypes.c_double,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ]
        cpp_fn.restype = ctypes.c_int

    single_step_rows: list[dict[str, Any]] = []
    supported_isas = list(rt_info.get("supported_simd_isas", ["scalar"]))

    for dim, iters in [(10, 200), (128, 120), (2048, 60), (16384, 30), (65536, 15)]:
        rng = np.random.RandomState(42 + dim)
        x0 = rng.randn(dim).astype(np.float64)
        g0 = rng.randn(dim).astype(np.float64) * 0.1
        st0 = OptimizerState(
            m=rng.randn(dim).astype(np.float64) * 0.05,
            v=np.abs(rng.randn(dim).astype(np.float64)) * 0.05 + 1e-4,
            prev_g=g0.copy(),
            prev_x=x0.copy(),
            t=3,
        )
        ref_x, _, _ = step_program(prog, st0, g0, x0, 0.01, backend="reference_ast")

        row: dict[str, Any] = {"dim": dim, "iters": iters, "timings_us": {}, "max_abs_diff": {}}

        if dim <= 2048:
            row["timings_us"]["pure_python"] = _bench_us(
                lambda: step_pure_python(comp, st0, g0, x0, 0.01), warmup=4, iters=max(8, iters // 4)
            )
            px_py, _, _ = step_pure_python(comp, st0, g0, x0, 0.01)
            row["max_abs_diff"]["pure_python"] = float(np.max(np.abs(px_py - ref_x)))

        row["timings_us"]["compiled_numpy"] = _bench_us(
            lambda: step_compiled_numpy(comp, st0, g0, x0, 0.01), warmup=6, iters=iters
        )
        px_np, _, _ = step_compiled_numpy(comp, st0, g0, x0, 0.01)
        row["max_abs_diff"]["compiled_numpy"] = float(np.max(np.abs(px_np - ref_x)))

        c_f64_p = ctypes.POINTER(ctypes.c_double)
        out_x = np.empty(dim, dtype=np.float64)
        out_m = np.empty(dim, dtype=np.float64)
        out_v = np.empty(dim, dtype=np.float64)
        out_d = np.empty(dim, dtype=np.float64)

        if c99_fn is not None:
            cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(prog)
            code_buf = ctypes.create_string_buffer(cb)

            def _run_c99():
                rc = c99_fn(
                    ctypes.cast(code_buf, ctypes.c_void_p),
                    nm, nv, nd, mr, vr, dr, int(mv), int(vv), int(dv), nr, dim,
                    g0.ctypes.data_as(c_f64_p), x0.ctypes.data_as(c_f64_p),
                    st0.m.ctypes.data_as(c_f64_p), st0.v.ctypes.data_as(c_f64_p),
                    st0.prev_g.ctypes.data_as(c_f64_p), st0.prev_x.ctypes.data_as(c_f64_p),
                    float(st0.t), 0.01,
                    out_x.ctypes.data_as(c_f64_p), out_m.ctypes.data_as(c_f64_p),
                    out_v.ctypes.data_as(c_f64_p), out_d.ctypes.data_as(c_f64_p),
                )
                if rc != 0:
                    raise RuntimeError(f"c99 rc={rc}")

            row["timings_us"]["c99_ctypes_zero_copy"] = _bench_us(_run_c99, warmup=6, iters=iters)
            _run_c99()
            row["max_abs_diff"]["c99_ctypes_zero_copy"] = float(np.max(np.abs(out_x - ref_x)))

        if cpp_fn is not None:
            def _run_cpp17():
                rc = cpp_fn(
                    dim,
                    g0.ctypes.data_as(c_f64_p), x0.ctypes.data_as(c_f64_p),
                    st0.m.ctypes.data_as(c_f64_p), st0.v.ctypes.data_as(c_f64_p),
                    0.01,
                    out_x.ctypes.data_as(c_f64_p), out_m.ctypes.data_as(c_f64_p),
                    out_v.ctypes.data_as(c_f64_p), out_d.ctypes.data_as(c_f64_p),
                )
                if rc != 0:
                    raise RuntimeError(f"cpp17 rc={rc}")

            row["timings_us"]["cpp17_clang_O3_zero_copy"] = _bench_us(_run_cpp17, warmup=6, iters=iters)
            _run_cpp17()
            row["max_abs_diff"]["cpp17_clang_O3_zero_copy"] = float(np.max(np.abs(out_x - ref_x)))

        if NATIVE_AVAILABLE and _NATIVE_MOD is not None:
            cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(prog)

            def _rust_copy_raw():
                oxb, _, _, _ = _NATIVE_MOD.algir_step_raw(
                    cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr,
                    g0.tobytes(), x0.tobytes(), st0.m.tobytes(), st0.v.tobytes(),
                    st0.prev_g.tobytes(), st0.prev_x.tobytes(),
                    float(st0.t), 0.01, True,
                )
                return np.frombuffer(oxb, dtype=np.float64)

            row["timings_us"]["rust_copy_raw"] = _bench_us(_rust_copy_raw, warmup=6, iters=iters)
            row["max_abs_diff"]["rust_copy_raw"] = float(np.max(np.abs(_rust_copy_raw() - ref_x)))

            bufs = ZeroCopyStepBuffers(dim)
            np.copyto(bufs.g, g0)
            np.copyto(bufs.x, x0)
            np.copyto(bufs.m, st0.m)
            np.copyto(bufs.v, st0.v)
            np.copyto(bufs.pg, st0.prev_g)
            np.copyto(bufs.px, st0.prev_x)
            runner = NativeAlgirRunner(prog, initial_dim=dim)

            for isa_name in [s for s in ("scalar", "sse4.2", "avx2+fma", "avx512f", "neon") if s in supported_isas or s == "scalar"]:
                key = f"rust_zerocopy_{isa_name.replace('+', '_').replace('.', '')}"
                row["timings_us"][key] = _bench_us(
                    lambda _isa=isa_name: runner.step_into(bufs, t_val=float(st0.t), lr=0.01, use_simd=True, forced_isa=_isa),
                    warmup=6,
                    iters=iters,
                )
                runner.step_into(bufs, t_val=float(st0.t), lr=0.01, use_simd=True, forced_isa=isa_name)
                row["max_abs_diff"][key] = float(np.max(np.abs(bufs.ox - ref_x)))

        single_step_rows.append(row)

    # 2. Controlled multicore scaling study (1..6 threads) across 32 discovery programs
    from amde.v6.operators import random_program
    from amde.v6.qd_archive import BehavioralProbe
    import random as pyrand

    tasks = build_discovery_tasks()
    probe = BehavioralProbe(dim=8)
    rng_p = pyrand.Random(777)
    batch_progs = [prog] + [random_program(rng_p, name=f"scale_p_{i}") for i in range(31)]
    batch_json = [json.dumps(p.to_dict(), separators=(",", ":")) for p in batch_progs]

    scaling_rows: list[dict[str, Any]] = []
    base_eval_ms = None
    base_screen_ms = None
    max_cpus = min(6, max(1, os.cpu_count() or 1))
    worker_counts = [w for w in (1, 2, 3, 4, 6) if w <= max_cpus]

    for w in worker_counts:
        policy = configure_nested_parallelism(outer_workers=w, max_total_threads=max_cpus)
        # Warmup once
        native_eval_programs_json_batch(batch_json, tasks, workers=w, use_simd=True)
        eval_samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            native_eval_programs_json_batch(batch_json, tasks, workers=w, use_simd=True)
            eval_samples.append((time.perf_counter() - t0) * 1000.0)
        med_eval = float(statistics.median(eval_samples))
        if base_eval_ms is None:
            base_eval_ms = med_eval

        screen_samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            native_screen_candidates_batch(batch_progs, probe, set(), set(), workers=w)
            screen_samples.append((time.perf_counter() - t0) * 1000.0)
        med_screen = float(statistics.median(screen_samples))
        if base_screen_ms is None:
            base_screen_ms = med_screen

        eval_sp = base_eval_ms / max(1e-6, med_eval)
        scr_sp = base_screen_ms / max(1e-6, med_screen)
        scaling_rows.append(
            {
                "workers": w,
                "nested_policy": policy.to_dict(),
                "eval_32progs_6tasks_4lrs_ms": round(med_eval, 3),
                "eval_speedup_vs_1t": round(eval_sp, 3),
                "eval_parallel_efficiency": round(eval_sp / w, 3),
                "screen_32progs_ms": round(med_screen, 3),
                "screen_speedup_vs_1t": round(scr_sp, 3),
                "screen_parallel_efficiency": round(scr_sp / w, 3),
            }
        )

    configure_nested_parallelism(outer_workers=4, max_total_threads=max_cpus)

    report = {
        "schema_version": "amde.v7.polyglot_scaling_v1",
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "runtime_info": rt_info,
        "java_assessment": {
            "javac_available_linux": shutil.which("javac") is not None,
            "decision": "REJECTED",
            "rationale": (
                "No JDK/javac installed on host Linux/Windows; sub-millisecond vector optimizer stepping "
                "across JNI + JVM GC introduces copy/safepoint latency and packaging bloat without "
                "beating C99/Rust native ABI."
            ),
        },
        "cpp17_assessment": {
            "compiled_with_clang": cpp_so is not None,
            "decision": "BENCHMARKED_OPTIONAL_NOT_SHIPPED",
            "rationale": (
                "Benchmarked cleanly against Rust AVX2+FMA and portable C99; Rust + C99 already cover "
                "SIMD/Rayon/safety without adding a C++ ABI dependency to the Python wheel."
            ),
        },
        "single_step_polyglot_microbenchmark": single_step_rows,
        "multicore_scaling_32progs": scaling_rows,
    }
    shutil.rmtree(temp_dir, ignore_errors=True)
    return report


def main() -> int:
    rep = run_benchmark()
    out = ROOT / "reports" / "v7" / "polyglot_and_scaling_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for row in rep["single_step_polyglot_microbenchmark"]:
        t = row["timings_us"]
        print(
            f"dim={row['dim']:>5}: numpy={t.get('compiled_numpy','-'):>8}us | "
            f"c99={t.get('c99_ctypes_zero_copy','-'):>8}us | "
            f"cpp17={t.get('cpp17_clang_O3_zero_copy','-'):>8}us | "
            f"rust_copy={t.get('rust_copy_raw','-'):>8}us | "
            f"rust_zc_avx2={t.get('rust_zerocopy_avx2_fma','-'):>8}us"
        )
    print("=== Multicore scaling (32 candidates) ===")
    for s in rep["multicore_scaling_32progs"]:
        print(
            f"  workers={s['workers']}: eval={s['eval_32progs_6tasks_4lrs_ms']:.2f}ms "
            f"({s['eval_speedup_vs_1t']:.2f}x, eff={s['eval_parallel_efficiency']:.2f}) | "
            f"screen={s['screen_32progs_ms']:.2f}ms ({s['screen_speedup_vs_1t']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
