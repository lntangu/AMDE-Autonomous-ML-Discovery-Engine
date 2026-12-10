"""Unit tests for Phase 3 concurrent CPU+GPU cost model, clean CPU fallback, and zero-CUDA invariants."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v7.runtime import AMDEComputeRuntime, AcrWorkload


class V7ConcurrentAcrTests(unittest.TestCase):
    def test_concurrent_benchmark_executes_or_falls_back_cleanly(self) -> None:
        rt = AMDEComputeRuntime()
        rep = rt.benchmark_concurrent_cpu_gpu(elements=8192, steps=10, gpu_fraction=0.75, cpu_threads=2)
        self.assertFalse(rep["cuda_used"])
        self.assertTrue(rep["executed"] or rep.get("fallback_used", False))
        if rep.get("executed"):
            self.assertLess(rep.get("max_abs_diff_vs_cpu", 1.0), 1e-4)

    def test_small_workload_stays_on_cpu_without_gpu_overhead(self) -> None:
        rt = AMDEComputeRuntime()
        dec = rt.dispatch(AcrWorkload(dim=32, steps=50, batch_size=1, allow_gpu=True, require_f64_strict=False))
        self.assertFalse(dec.cuda_used)
        self.assertNotIn("wgpu", dec.selected_backend)

    def test_v7_source_tree_has_zero_cuda_imports(self) -> None:
        v7_dir = SRC / "amde" / "v7"
        for py_file in v7_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            any(tok in alias.name.lower() for tok in ("torch", "cupy", "pycuda", "cudarc")),
                            f"Forbidden GPU/CUDA import {alias.name} in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        any(tok in node.module.lower() for tok in ("torch", "cupy", "pycuda", "cudarc")),
                        f"Forbidden GPU/CUDA from-import {node.module} in {py_file}",
                    )

    def test_physical_windows_concurrent_and_cuda_comparison_reports_valid(self) -> None:
        conc_p = ROOT / "reports" / "v7" / "windows_concurrent_cpu_gpu_bench.json"
        cmp_p = ROOT / "reports" / "v7" / "gpu_cuda_vs_portable_benchmark.json"
        self.assertTrue(conc_p.exists())
        self.assertTrue(cmp_p.exists())
        conc = json.loads(conc_p.read_text(encoding="utf-8"))
        self.assertFalse(conc["cuda_used"])
        self.assertGreaterEqual(len(conc.get("concurrent_benchmarks", [])), 4)
        self.assertTrue(any(cb["executed"] and cb["max_abs_diff_vs_cpu"] < 1e-4 for cb in conc["concurrent_benchmarks"]))
        cmp_d = json.loads(cmp_p.read_text(encoding="utf-8"))
        self.assertTrue(cmp_d["cuda_12_6_nvrtc"]["available"])
        self.assertGreaterEqual(len(cmp_d["cuda_12_6_nvrtc"]["runs"]), 3)
        self.assertGreaterEqual(len(cmp_d["opencl_physical"]["runs"]), 6)


if __name__ == "__main__":
    unittest.main()
