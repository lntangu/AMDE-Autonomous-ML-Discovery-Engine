"""Black-box acceptance tests for R4 / M3: C99/Rust native parity and honest L0-L6 GPU/hybrid runtime."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from amde.discovery.genome import (
    DEFAULT_DSL,
    DEFAULT_MODEL,
    DEFAULT_OPTIMIZER,
    DEFAULT_RECIPE,
    GENOME_SCHEMA_VERSION,
    Genome,
)
from amde.models.capabilities import (
    cpu_only_capability_scope,
    discover_backend_capabilities,
    probe_cuda_gpu_backends,
    set_cached_cuda_probe,
)
from amde.models.torch_trainer import train_and_predict_torch
from amde.v6.backends import (
    compile_program,
    execute_step,
    native_backend_info,
    step_native_c,
    step_reference_ast,
    step_torch_gpu,
)
from amde.v6.hardware import detect_hardware_capabilities
from amde.v6.ir import OptimizerState, make_baseline_programs
from amde.v7.native import (
    NATIVE_AVAILABLE,
    NativeAlgirRunner,
    ZeroCopyStepBuffers,
    get_native_runtime_info,
)
from amde.v7.runtime import AMDEComputeRuntime, AcrWorkload
from amde.wrapper import AMDEClassifier


class V711NativeAndHardwareTests(unittest.TestCase):
    def test_c99_native_real_entry_and_parity(self) -> None:
        info = native_backend_info()
        if not info.get("available"):
            self.skipTest("C99 _algir_native/_algir_core not built in this environment")
        self.assertIn(info.get("provider"), ("cpython_ext", "ctypes_cdll"))
        self.assertTrue(info.get("gil_released"))

        prog = make_baseline_programs()["adam"]
        comp = compile_program(prog)
        rng = np.random.RandomState(42)
        dim = 64
        g = rng.randn(dim).astype(np.float64)
        x = rng.randn(dim).astype(np.float64)
        st = OptimizerState(
            m=rng.randn(dim).astype(np.float64) * 0.1,
            v=np.abs(rng.randn(dim).astype(np.float64)) + 0.05,
            prev_g=rng.randn(dim).astype(np.float64),
            prev_x=rng.randn(dim).astype(np.float64),
            t=3,
        )

        nx_ref, st_ref, d_ref = step_reference_ast(prog, st, g, x, lr=0.01)
        nx_c, st_c, d_c = step_native_c(comp, st, g, x, lr=0.01)
        np.testing.assert_allclose(nx_c, nx_ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(d_c, d_ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(st_c.m, st_ref.m, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(st_c.v, st_ref.v, atol=1e-11, rtol=1e-11)

    def test_rust_native_zero_copy_parity_and_cuda_free(self) -> None:
        info = get_native_runtime_info()
        self.assertFalse(info["cuda_used"])
        if not NATIVE_AVAILABLE:
            self.skipTest("_amde_v7_native extension not built/installed")
        self.assertTrue(info["native_rust"])

        prog = make_baseline_programs()["adam"]
        runner = NativeAlgirRunner(prog, initial_dim=128)
        self.assertTrue(runner.uses_native_zero_copy)

        dim = 128
        rng = np.random.RandomState(9)
        bufs = ZeroCopyStepBuffers(dim)
        bufs.g[:] = rng.randn(dim)
        bufs.x[:] = rng.randn(dim)
        bufs.m[:] = rng.randn(dim) * 0.1
        bufs.v[:] = np.abs(rng.randn(dim)) + 0.05
        bufs.pg[:] = rng.randn(dim)
        bufs.px[:] = rng.randn(dim)

        st = OptimizerState(
            m=bufs.m.copy(),
            v=bufs.v.copy(),
            prev_g=bufs.pg.copy(),
            prev_x=bufs.px.copy(),
            t=4,
        )
        nx_ref, st_ref, d_ref = step_reference_ast(prog, st, bufs.g.copy(), bufs.x.copy(), lr=0.01)
        runner.step_into(bufs, t_val=4.0, lr=0.01, use_simd=True)

        np.testing.assert_allclose(bufs.ox, nx_ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(bufs.od, d_ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(bufs.om, st_ref.m, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(bufs.ov, st_ref.v, atol=1e-11, rtol=1e-11)

    def test_core_automl_is_honestly_l0_cpu_only(self) -> None:
        with cpu_only_capability_scope():
            set_cached_cuda_probe(None)
            caps = discover_backend_capabilities(refresh=True)
        for fam, cap in caps.items():
            self.assertFalse(cap.supports_gpu, f"CPU-only scope {fam} unexpectedly claimed GPU support")
            self.assertTrue(cap.supports_cpu)
        set_cached_cuda_probe(None)
        discover_backend_capabilities(refresh=True)

        rng = np.random.RandomState(5)
        X = rng.randn(320, 8)
        y = ((X[:, 0] + 0.5 * X[:, 1]) > 0).astype(int)
        clf_cpu = AMDEClassifier(time_budget=4, seed=5, n_jobs=2, device="cpu", use_stacking=False, verbose=0).fit(X, y)
        self.assertTrue(clf_cpu.is_fitted_)
        self.assertEqual(clf_cpu.predict(X[:10]).shape, (10,))
        self.assertEqual(clf_cpu.hardware_telemetry_["execution_level"], "L0")
        self.assertEqual(clf_cpu.hardware_telemetry_["gpu_candidates_executed"], 0)

        probe = probe_cuda_gpu_backends(refresh=True)
        if probe.get("cuda_available"):
            clf_hyb = AMDEClassifier(
                time_budget=10,
                seed=5,
                n_jobs=3,
                device="hybrid",
                use_stacking=False,
                verbose=0,
            ).fit(X, y)
            self.assertEqual(clf_hyb.hardware_telemetry_["execution_level"], "L4")
            self.assertGreater(clf_hyb.hardware_telemetry_["gpu_candidates_executed"], 0)
            self.assertGreater(clf_hyb.hardware_telemetry_["cpu_candidates_executed"], 0)
            self.assertGreater(clf_hyb.hardware_telemetry_["cpu_gpu_overlap_ms"], 0.0)

    def test_polyglot_end_to_end_native_execution_and_fallback(self) -> None:
        rng = np.random.RandomState(42)
        X = rng.randn(320, 8).astype(np.float64)
        y = ((X[:, 0] - 0.5 * X[:, 1]) > 0).astype(int)

        clf = AMDEClassifier(time_budget=4, n_jobs=1, device="cpu", seed=42, use_stacking=False, verbose=0).fit(X, y)
        trace = clf.native_execution_trace_
        self.assertEqual(trace["execution_level"], "L0")

        native_mod = None
        if NATIVE_AVAILABLE:
            from amde.v7.native import get_native_module

            native_mod = get_native_module()
        if native_mod is not None and hasattr(native_mod, "compute_duplicate_groups_f64"):
            self.assertGreater(trace["rust_grouping_calls"], 0)
            self.assertIsInstance(trace["acr_runtime"], dict)
            self.assertTrue(trace["acr_runtime"].get("rust_available"))

        c99_info = native_backend_info()
        if c99_info.get("available"):
            self.assertGreater(trace["c99_sanitize_calls"], 0)
            self.assertIn(trace["c99_provider"], ("c99_pep3118", "c99_ctypes"))

        # Verify pure-Python/NumPy fallback mode fits and predicts identically
        saved_disable = os.environ.get("AMDE_DISABLE_NATIVE_BUILD")
        try:
            os.environ["AMDE_DISABLE_NATIVE_BUILD"] = "1"
            with (
                patch("amde.validation.split._get_split_native_mod", return_value=None),
                patch("amde.preprocessing.tabular._try_c99_sanitize_clip_f64", return_value=None),
            ):
                clf_fb = AMDEClassifier(
                    time_budget=4,
                    n_jobs=1,
                    device="cpu",
                    seed=42,
                    use_stacking=False,
                    verbose=0,
                ).fit(X, y)
            self.assertEqual(clf_fb.native_execution_trace_["rust_grouping_calls"], 0)
            self.assertEqual(clf_fb.native_execution_trace_["c99_provider"], "numpy_fallback")
            np.testing.assert_array_equal(clf.predict(X[:20]), clf_fb.predict(X[:20]))
        finally:
            if saved_disable is None:
                os.environ.pop("AMDE_DISABLE_NATIVE_BUILD", None)
            else:
                os.environ["AMDE_DISABLE_NATIVE_BUILD"] = saved_disable

    def test_l2_torch_gpu_or_explicit_cpu_fallback(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        prog = make_baseline_programs()["adam"]
        comp = compile_program(prog)
        rng = np.random.RandomState(12)
        dim = 32
        g = rng.randn(dim).astype(np.float64)
        x = rng.randn(dim).astype(np.float64)
        st = OptimizerState(
            m=np.zeros(dim, dtype=np.float64),
            v=np.ones(dim, dtype=np.float64) * 0.1,
            prev_g=g.copy(),
            prev_x=x.copy(),
            t=1,
        )

        hw = detect_hardware_capabilities(force_refresh=True)
        usable_gpu = bool(hw.gpu_available)

        if usable_gpu:
            nx_ref, _, d_ref = step_reference_ast(prog, st, g, x, lr=0.01)
            nx_gpu, _, d_gpu = step_torch_gpu(comp, st, g, x, lr=0.01)
            np.testing.assert_allclose(nx_gpu, nx_ref, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(d_gpu, d_ref, atol=1e-10, rtol=1e-10)
        else:
            with self.assertRaises(RuntimeError):
                step_torch_gpu(comp, st, g, x, lr=0.01)
            stats: dict[str, object] = {}
            nx_fb, _, _ = execute_step(
                prog,
                st,
                g,
                x,
                lr=0.01,
                backend="torch_gpu",
                compiled=comp,
                stats_out=stats,
            )
            self.assertEqual(nx_fb.shape, (dim,))
            self.assertTrue(stats.get("fallback_used"))
            self.assertIn(stats.get("selected_backend"), ("native_c", "compiled_numpy", "pure_python"))

        genome = Genome(
            {
                "schema_version": GENOME_SCHEMA_VERSION,
                "level": "A",
                "model": dict(DEFAULT_MODEL),
                "optimizer": dict(DEFAULT_OPTIMIZER),
                "recipe": {**DEFAULT_RECIPE, "epochs": 3},
                "dsl": dict(DEFAULT_DSL),
            }
        )
        tr_x = rng.randn(32, 4).tolist()
        tr_y = [float(r[0] > 0) for r in tr_x]
        va_x = rng.randn(16, 4).tolist()
        va_y = [float(r[0] > 0) for r in va_x]
        dev_x = rng.randn(10, 4).tolist()
        if not usable_gpu:
            with self.assertRaises(RuntimeError):
                train_and_predict_torch(
                    genome,
                    train_x=tr_x,
                    train_y=tr_y,
                    val_x=va_x,
                    val_y=va_y,
                    dev_x=dev_x,
                    task_kind="classification",
                    eval_seed=42,
                    task_id="unit-l2",
                    device="cuda",
                )
        res_cpu = train_and_predict_torch(
            genome,
            train_x=tr_x,
            train_y=tr_y,
            val_x=va_x,
            val_y=va_y,
            dev_x=dev_x,
            task_kind="classification",
            eval_seed=42,
            task_id="unit-l2",
            device="cpu",
        )
        self.assertEqual(len(res_cpu["predictions"]), 10)

    def test_l4_acr_cuda_free_and_llvmpipe_honest_routing(self) -> None:
        rt = AMDEComputeRuntime()
        info = rt.info()
        self.assertFalse(info["cuda_used"])
        decision = rt.select_backend(AcrWorkload(dim=4096, steps=20, allow_gpu=True))
        self.assertFalse(decision.cuda_used)
        # On hosts where Vulkan only exposes llvmpipe software rasterizer, ACR must not treat it as GPU hardware
        devices = rt.list_devices()
        if devices and all(d.device_type.lower() == "cpu" or "llvmpipe" in d.name.lower() for d in devices):
            self.assertNotIn("wgpu", decision.selected_backend.lower())


if __name__ == "__main__":
    unittest.main()
