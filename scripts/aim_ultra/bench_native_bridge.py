"""Repeated-trial benchmark for AIM ULTRA native Rust/C99 bridge and E-Graph canonicalization (M2).

Compares `reference_numpy`, `compiled_numpy`, `rust_native` (or honest fallback),
`native_c` (or honest fallback), and `egraph` canonicalization across N >= 5 trials.
Reports median, IQR, p95, min, max, backend_id, fallback_reason, numerical parity,
and hardware/environment metadata without fabricating native speedups.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from amde.aim_ultra.ir import (
    AlgIRProgram,
    OptimizerState,
    canonicalize_program,
    const_node,
    egraph_canonicalize_program,
    make_adam_like_program,
    negotiate_backend,
    op_node,
    step_program_reference,
    var_node,
)
from amde.aim_ultra.resource_v2 import collect_memory_report
from amde.v7.native import get_native_runtime_info


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    vals = sorted(float(v) for v in samples_ms)
    q25 = _quantile(vals, 0.25)
    q50 = _quantile(vals, 0.50)
    q75 = _quantile(vals, 0.75)
    p95 = _quantile(vals, 0.95)
    return {
        "trials": float(len(vals)),
        "median_ms": round(q50, 4),
        "iqr_ms": round(max(0.0, q75 - q25), 4),
        "p95_ms": round(p95, 4),
        "min_ms": round(vals[0], 4),
        "max_ms": round(vals[-1], 4),
    }


def _make_redundant_benchmark_program() -> AlgIRProgram:
    return AlgIRProgram(
        name="bench_redundant_adam",
        m_expr=op_node(
            "lerp",
            op_node("add", op_node("neg", op_node("neg", var_node("g"))), const_node(0.0)),
            op_node("mul", const_node(1.0), var_node("m")),
            const_node(0.9),
        ),
        v_expr=op_node(
            "lerp",
            op_node("square", op_node("abs", var_node("g"))),
            op_node("sub", var_node("v"), const_node(0.0)),
            const_node(0.999),
        ),
        delta_expr=op_node(
            "div_pos",
            op_node("clip_unit", op_node("tanh", var_node("m"))),
            op_node("sqrt_abs", var_node("v")),
        ),
    )


def bench_backend(
    requested_backend: str,
    program: AlgIRProgram,
    *,
    dim: int,
    steps: int,
    trials: int,
    lr: float = 0.03,
) -> dict[str, Any]:
    rec, runner = negotiate_backend(
        requested_backend,
        require_conformance=True,
        probe_optional_native=True,
        program=program,
    )
    rng = np.random.default_rng(2026)
    x0 = rng.normal(size=dim).astype(np.float64)
    grad_seq = [rng.normal(size=dim).astype(np.float64) for _ in range(steps)]

    # Reference trajectory for numerical parity check
    st_ref = OptimizerState.zeros_like(x0)
    for g in grad_seq:
        st_ref = step_program_reference(program, st_ref, g, lr)

    # Warmup trial
    st_warm = OptimizerState.zeros_like(x0)
    for g in grad_seq:
        st_warm = runner(program, st_warm, g, lr)

    trial_ms: list[float] = []
    worst_err = 0.0
    for _ in range(trials):
        st = OptimizerState.zeros_like(x0)
        t0 = time.perf_counter()
        for g in grad_seq:
            st = runner(program, st, g, lr)
        trial_ms.append((time.perf_counter() - t0) * 1000.0)
        err = max(
            float(np.max(np.abs(st.x - st_ref.x))),
            float(np.max(np.abs(st.m - st_ref.m))),
            float(np.max(np.abs(st.v - st_ref.v))),
        )
        worst_err = max(worst_err, err)

    return {
        "requested_backend": requested_backend,
        "backend_id": rec.backend_id,
        "backend_kind": rec.backend_kind.value,
        "fallback_from": rec.fallback_from,
        "fallback_reason": rec.fallback_reason,
        "conformance_verified": rec.conformance_verified,
        "max_abs_err_vs_reference": worst_err,
        "dim": dim,
        "steps": steps,
        "timing": _summarize_ms(trial_ms),
    }


def bench_egraph(*, trials: int) -> dict[str, Any]:
    redundant = _make_redundant_benchmark_program()
    # Warmup
    eg_res = egraph_canonicalize_program(redundant)
    full_res = canonicalize_program(redundant, use_egraph=True)

    eg_ms: list[float] = []
    full_ms: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        eg_res = egraph_canonicalize_program(redundant)
        eg_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        full_res = canonicalize_program(redundant, use_egraph=True)
        full_ms.append((time.perf_counter() - t1) * 1000.0)

    return {
        "program_name": redundant.name,
        "original_nodes": redundant.total_nodes(),
        "egraph_only": {
            "canonical_nodes": eg_res.canonical_program.total_nodes(),
            "rules_applied": list(eg_res.rules_applied),
            "canonical_hash": eg_res.canonical_hash,
            "timing": _summarize_ms(eg_ms),
        },
        "canonicalize_with_egraph": {
            "canonical_nodes": full_res.canonical_program.total_nodes(),
            "rules_applied": list(full_res.rules_applied),
            "canonical_hash": full_res.canonical_hash,
            "timing": _summarize_ms(full_ms),
        },
    }


def run_benchmark(*, trials: int = 7, dim: int = 512, steps: int = 64) -> dict[str, Any]:
    if trials < 5:
        raise ValueError(f"Repeated-trial protocol requires trials >= 5, got {trials}")

    program = make_adam_like_program()
    backends = ["reference_numpy", "compiled_numpy", "rust_native", "native_c"]
    backend_results = [
        bench_backend(b, program, dim=dim, steps=steps, trials=trials)
        for b in backends
    ]
    egraph_result = bench_egraph(trials=trials)
    mem_rep = collect_memory_report(probe_gpu=False)

    return {
        "schema_version": "4.0.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "trials": trials,
            "warmup_trials": 1,
            "dim": dim,
            "steps_per_trial": steps,
        },
        "environment": {
            "platform": platform.platform(),
            "sys_platform": sys.platform,
            "machine": platform.machine(),
            "python_version": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "native_runtime_info": get_native_runtime_info(),
            "memory_report": mem_rep.to_dict(),
        },
        "backends": backend_results,
        "egraph": egraph_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark AIM ULTRA native bridge and E-Graph canonicalization.")
    parser.add_argument("--trials", type=int, default=7, help="Repeated trials per backend (must be >= 5).")
    parser.add_argument("--dim", type=int, default=512, help="Parameter vector dimension.")
    parser.add_argument("--steps", type=int, default=64, help="Optimizer steps per trial.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = run_benchmark(trials=args.trials, dim=args.dim, steps=args.steps)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(text.encode("utf-8"))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
