"""ACR hardware-adaptive dispatch, software-GPU filtering, and zero-CUDA compliance tests."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from amde.v7.native import NATIVE_AVAILABLE, get_native_runtime_info
from amde.v7.runtime import (
    GPU_MIN_ELEMENTS,
    SINGLE_STEP_NUMPY_CROSSOVER_DIM,
    AMDEComputeRuntime,
    AcrWorkload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestV7AcrAndCudaFree(unittest.TestCase):
    def test_runtime_info_and_dispatch_strictly_cuda_free(self) -> None:
        info = get_native_runtime_info()
        self.assertFalse(info["cuda_used"])

        acr = AMDEComputeRuntime()
        # Small fused suite stays on CPU (never GPU)
        dec_small = acr.dispatch(
            AcrWorkload(
                dim=64,
                steps=80,
                batch_size=1,
                is_built_in_task_suite=True,
                memory_limit_mb=1.0,
            )
        )
        self.assertFalse(dec_small.cuda_used)
        self.assertEqual(dec_small.memory_limit_mb, 1.0)
        self.assertFalse(dec_small.memory_limit_enforced)
        self.assertNotIn("gpu", dec_small.selected_backend.lower())

        # Single-step dim >= 2048 routes to NumPy crossover
        dec_cross = acr.dispatch(
            AcrWorkload(
                dim=SINGLE_STEP_NUMPY_CROSSOVER_DIM * 2,
                steps=1,
                batch_size=1,
                is_built_in_task_suite=False,
                require_f64_strict=True,
            )
        )
        self.assertFalse(dec_cross.cuda_used)
        self.assertEqual(dec_cross.selected_backend, "compiled_numpy")

        # Strict f64 never routes to f32 wgpu shader even at huge size
        dec_strict_f64 = acr.dispatch(
            AcrWorkload(
                dim=GPU_MIN_ELEMENTS * 2,
                steps=40,
                batch_size=1,
                is_built_in_task_suite=False,
                require_f64_strict=True,
                allow_gpu=True,
            )
        )
        self.assertFalse(dec_strict_f64.cuda_used)
        self.assertNotIn("wgpu", dec_strict_f64.selected_backend.lower())

    def test_software_adapters_never_counted_as_hardware_gpus(self) -> None:
        acr = AMDEComputeRuntime()
        hw_gpus = acr.hardware_gpu_devices()
        for dev in hw_gpus:
            self.assertIn(dev.device_type, ("DiscreteGpu", "IntegratedGpu"))
            self.assertNotIn("llvmpipe", dev.name.lower())
            self.assertNotIn("basic render driver", dev.name.lower())

        # Even with allow_gpu=True and f32 allowed, if no physical GPU exists (e.g., WSL2 llvmpipe),
        # dispatch must NOT pick wgpu over llvmpipe!
        dec_gpu = acr.dispatch(
            AcrWorkload(
                dim=GPU_MIN_ELEMENTS * 2,
                steps=60,
                batch_size=1,
                is_built_in_task_suite=False,
                require_f64_strict=False,
                allow_gpu=True,
            )
        )
        self.assertFalse(dec_gpu.cuda_used)
        if not hw_gpus:
            self.assertNotIn("wgpu", dec_gpu.selected_backend.lower())

    @unittest.skipUnless(NATIVE_AVAILABLE, "compiled _amde_v7_native is required")
    def test_gpu_benchmark_invalid_inputs_return_typed_errors_without_panic(self) -> None:
        rt = AMDEComputeRuntime()
        zero = rt.benchmark_gpu(elements=0, steps=10)
        self.assertFalse(zero["executed"])
        self.assertIn("elements", zero["error"])

        out_of_range = rt.benchmark_gpu(adapter_index=10_000, elements=1024, steps=2)
        self.assertFalse(out_of_range["executed"])
        self.assertIn("adapter_index", out_of_range["error"])

        zero_steps = rt.benchmark_gpu(elements=1024, steps=0)
        self.assertFalse(zero_steps["executed"])
        self.assertIn("steps", zero_steps["error"])

    @unittest.skipUnless(NATIVE_AVAILABLE, "compiled _amde_v7_native is required")
    def test_concurrent_benchmark_rejects_nonfinite_fraction_and_invalid_index(self) -> None:
        rt = AMDEComputeRuntime()
        nan_frac = rt.benchmark_concurrent_cpu_gpu(elements=4096, steps=2, gpu_fraction=float("nan"))
        self.assertFalse(nan_frac["executed"])
        self.assertIn("gpu_fraction", nan_frac["error"])

        bad_index = rt.benchmark_concurrent_cpu_gpu(
            adapter_index=10_000, elements=4096, steps=2, gpu_fraction=0.5
        )
        self.assertFalse(bad_index["executed"])
        self.assertIn("adapter_index", bad_index["error"])

    def test_static_zero_cuda_dependencies_in_v7_and_rust(self) -> None:
        """Scan Rust manifests/sources and src/amde/v7 AST for any forbidden CUDA dependency or import."""
        import ast

        forbidden_cargo = re.compile(r"\b(cudarc|cust|rust-cuda|cudnn|cublas|nvcc|nvrtc|candle-cuda)\b", re.IGNORECASE)
        forbidden_modules = {"torch", "cupy", "pycuda", "numba", "cudarc"}

        cargo_files = list((REPO_ROOT / "rust").rglob("Cargo.toml")) + [REPO_ROOT / "rust" / "Cargo.lock"]
        self.assertGreaterEqual(len(cargo_files), 5)
        for path in cargo_files:
            if "target" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(forbidden_cargo.search(text), f"Forbidden CUDA crate found in {path}")

        for path in (REPO_ROOT / "src" / "amde" / "v7").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0].lower()
                        self.assertNotIn(root, forbidden_modules, f"Forbidden import {alias.name} in {path}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0].lower()
                    self.assertNotIn(root, forbidden_modules, f"Forbidden import from {node.module} in {path}")
                elif isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr.lower(), "cuda", f"Forbidden .cuda attribute in {path}")

    def test_windows_physical_gpu_report_schema_and_cuda_free(self) -> None:
        rep_path = REPO_ROOT / "reports" / "v7" / "windows_physical_gpu_acr_bench.json"
        self.assertTrue(rep_path.exists(), "Expected verified Windows physical GPU ACR benchmark artifact")
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertFalse(data["cuda_used"])
        self.assertGreaterEqual(len(data["adapters"]), 2)
        hw_benches = [
            b for b in data["benchmarks"]
            if b["executed"] and b["adapter"]["device_type"] in ("DiscreteGpu", "IntegratedGpu")
        ]
        self.assertGreaterEqual(len(hw_benches), 6)
        for b in hw_benches:
            self.assertLess(b["max_abs_diff_vs_cpu"], 1e-4)
            self.assertGreater(b["gpu_vs_cpu_speedup"], 1.0)


if __name__ == "__main__":
    unittest.main()
