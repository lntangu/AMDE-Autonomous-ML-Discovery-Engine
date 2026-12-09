"""Repeatable hardware crossover calibration and local reference fixture handling."""

from __future__ import annotations

import statistics
import time
from typing import Any, Sequence

import numpy as np

from amde.v6.backends import compile_program, execute_step, native_backend_info
from amde.v6.hardware import detect_hardware_capabilities
from amde.v6.ir import OptimizerState, make_baseline_programs


# Reference-only fixture provided from Windows i7-8850H + NVIDIA Quadro P2000 (4 GB VRAM, PyTorch 2.14.1+cu126).
# Strictly treated as one machine's empirical reference, NOT a global universal threshold.
WINDOWS_P2000_LOCAL_REFERENCE: dict[str, Any] = {
    "classification": "USER_SUPPLIED_LOCAL_REFERENCE_SINGLE_HOST",
    "host_profile": {
        "os": "Windows",
        "python": "3.14.7",
        "cpu": "Intel Core i7-8850H (6C/12T)",
        "ram_gb": 32,
        "gpu": "NVIDIA Quadro P2000 (4 GB VRAM, CC 6.1)",
        "torch": "2.14.1+cu126",
        "adam_max_abs_err_c_vs_cuda": 4.44e-16,
    },
    "rows": [
        {"dim": 65536, "numpy_ms": 5.000, "native_c_ms": 3.767, "cuda_ms": 7.694, "native_c_over_cuda": 0.490},
        {"dim": 98304, "numpy_ms": 6.191, "native_c_ms": 5.897, "cuda_ms": 8.183, "native_c_over_cuda": 0.721},
        {"dim": 131072, "numpy_ms": 14.019, "native_c_ms": 8.782, "cuda_ms": 10.537, "native_c_over_cuda": 0.833},
        {"dim": 196608, "numpy_ms": 18.740, "native_c_ms": 13.499, "cuda_ms": 12.802, "native_c_over_cuda": 1.054},
        {"dim": 262144, "numpy_ms": 23.120, "native_c_ms": 16.751, "cuda_ms": 16.458, "native_c_over_cuda": 1.018},
        {"dim": 524288, "numpy_ms": 42.592, "native_c_ms": 32.884, "native_c_ms_note": None, "cuda_ms": 23.801, "native_c_over_cuda": 1.382},
        {"dim": 1048576, "numpy_ms": 96.205, "native_c_ms": 72.937, "cuda_ms": 48.361, "native_c_over_cuda": 1.508},
    ],
}


def calibrate_planner_thresholds(
    *,
    dims: Sequence[int] = (16, 128, 4096, 32768),
    steps_per_trial: int = 20,
    trials: int = 3,
    optimizer_name: str = "adam",
    seed: int = 11,
) -> dict[str, Any]:
    """Measure host-specific backend latencies across dimensions without hardcoding global optima."""
    caps = detect_hardware_capabilities()
    nat = native_backend_info()
    prog = make_baseline_programs()[optimizer_name]
    compiled = compile_program(prog)

    backends = ["compiled_numpy"]
    if all(d <= 4096 for d in dims):
        backends.insert(0, "pure_python")
    if nat.get("available"):
        backends.append("native_c")
    if caps.gpu_available:
        backends.append("torch_gpu")

    rng = np.random.RandomState(seed)
    measurements: list[dict[str, Any]] = []
    recommended: dict[int, str] = {}

    for dim in dims:
        d = int(dim)
        x0 = rng.randn(d).astype(np.float64)
        g0 = rng.randn(d).astype(np.float64)
        active_backends = [b for b in backends if not (b == "pure_python" and d > 4096)]
        row: dict[str, Any] = {"dim": d, "backend_median_ms": {}}
        for bname in active_backends:
            times_ms: list[float] = []
            # Warmup + trials
            for trial_idx in range(trials + 1):
                state = OptimizerState.zeros_like(x0)
                x = x0.copy()
                t0 = time.perf_counter()
                for _ in range(steps_per_trial):
                    x, state, _delta = execute_step(
                        prog,
                        state,
                        g0,
                        x,
                        0.01,
                        backend=bname,
                        compiled=compiled,
                    )
                dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, steps_per_trial)
                if trial_idx > 0:
                    times_ms.append(dt_ms)
            row["backend_median_ms"][bname] = round(statistics.median(times_ms), 4)
        best_b = min(row["backend_median_ms"].items(), key=lambda kv: kv[1])[0]
        row["fastest_on_this_host"] = best_b
        recommended[d] = best_b
        measurements.append(row)

    return {
        "host_hardware": caps.to_dict(),
        "native_backend": nat,
        "optimizer": optimizer_name,
        "steps_per_trial": steps_per_trial,
        "trials": trials,
        "host_specific_notice": "Measured solely on local host hardware; do not extrapolate as universal hardware thresholds.",
        "measurements": measurements,
        "recommended_by_dim_local": recommended,
        "windows_p2000_reference_fixture": WINDOWS_P2000_LOCAL_REFERENCE,
    }
