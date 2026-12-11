"""Unit tests for Phase 2 multi-ISA SIMD, cached Rayon pool, PyByteArray zero-copy FFI, and nested-parallelism caps."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from amde.v6.ir import AlgIRProgram, OptimizerState, const_node, make_op_node, step_program, var_node
from amde.v7.native import (
    NATIVE_AVAILABLE,
    NativeAlgirRunner,
    ZeroCopyStepBuffers,
    get_native_runtime_info,
)
from amde.v7.runtime import ThreadBudgetPolicy, configure_nested_parallelism


class V7ZeroCopyAndSimdTests(unittest.TestCase):
    def _sample_program(self) -> AlgIRProgram:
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
        return AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=delta_expr, name="zc_test_adam")

    def test_zero_copy_buffers_and_runner_parity_across_boundary_dims(self) -> None:
        prog = self._sample_program()
        rt = get_native_runtime_info()
        supported = rt.get("supported_simd_isas", []) or ["scalar"]
        for dim in (1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 513):
            rng = np.random.RandomState(1000 + dim)
            x0 = rng.randn(dim).astype(np.float64)
            g0 = rng.randn(dim).astype(np.float64) * 0.2
            m0 = rng.randn(dim).astype(np.float64) * 0.05
            v0 = np.abs(rng.randn(dim).astype(np.float64)) * 0.05 + 1e-4
            st = OptimizerState(m=m0, v=v0, prev_g=g0, prev_x=x0, t=4)
            ref_x, ref_st, ref_d = step_program(prog, st, g0, x0, 0.02, backend="reference_ast")

            bufs = ZeroCopyStepBuffers(dim)
            np.copyto(bufs.g, g0)
            np.copyto(bufs.x, x0)
            np.copyto(bufs.m, m0)
            np.copyto(bufs.v, v0)
            np.copyto(bufs.pg, g0)
            np.copyto(bufs.px, x0)
            runner = NativeAlgirRunner(prog, initial_dim=dim)
            if NATIVE_AVAILABLE:
                self.assertTrue(runner.uses_native_zero_copy)
                for isa in supported:
                    runner.step_into(bufs, t_val=4.0, lr=0.02, use_simd=True, forced_isa=isa)
                    self.assertLess(float(np.max(np.abs(bufs.ox - ref_x))), 1e-12)
                    self.assertLess(float(np.max(np.abs(bufs.om - ref_st.m))), 1e-12)
                    self.assertLess(float(np.max(np.abs(bufs.ov - ref_st.v))), 1e-12)
                    self.assertLess(float(np.max(np.abs(bufs.od - ref_d))), 1e-12)
            else:
                runner.step_into(bufs, t_val=4.0, lr=0.02, use_simd=False)
                self.assertLess(float(np.max(np.abs(bufs.ox - ref_x))), 1e-12)

    @unittest.skipUnless(NATIVE_AVAILABLE, "Requires native _amde_v7_native extension")
    def test_zero_copy_rejects_aliased_or_mismatched_bytearrays(self) -> None:
        prog = self._sample_program()
        runner = NativeAlgirRunner(prog, initial_dim=16)
        bufs = ZeroCopyStepBuffers(16)
        np.copyto(bufs.g, np.ones(16))
        np.copyto(bufs.x, np.ones(16))
        # Alias output ox_ba to input x_ba must fail cleanly without UB
        with self.assertRaises(ValueError):
            runner._native_prog.step_bytearray_into(
                bufs.g_ba, bufs.x_ba, bufs.m_ba, bufs.v_ba, bufs.pg_ba, bufs.px_ba,
                bufs.x_ba, bufs.om_ba, bufs.ov_ba, bufs.od_ba,
                1.0, 0.01, True, None,
            )
        # Duplicate output bytearray object must fail cleanly
        with self.assertRaises(ValueError):
            runner._native_prog.step_bytearray_into(
                bufs.g_ba, bufs.x_ba, bufs.m_ba, bufs.v_ba, bufs.pg_ba, bufs.px_ba,
                bufs.ox_ba, bufs.ox_ba, bufs.ov_ba, bufs.od_ba,
                1.0, 0.01, True, None,
            )
        # Unsupported ISA rejected cleanly
        with self.assertRaises(ValueError):
            runner.step_into(bufs, t_val=1.0, lr=0.01, use_simd=True, forced_isa="nonexistent_isa")

    def test_nested_parallelism_policy_bounds_product(self) -> None:
        from unittest.mock import patch

        thread_keys = (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
            "RAYON_NUM_THREADS",
        )
        with patch.dict(os.environ, {}, clear=False):
            pol = configure_nested_parallelism(outer_workers=3, max_total_threads=6, apply_env=True)
            self.assertIsInstance(pol, ThreadBudgetPolicy)
            self.assertLessEqual(pol.outer_workers * pol.inner_threads, pol.total_cap)
            for key in thread_keys[:-1]:
                self.assertEqual(os.environ.get(key), str(pol.inner_threads))
            self.assertEqual(os.environ.get("RAYON_NUM_THREADS"), str(pol.outer_workers))


if __name__ == "__main__":
    unittest.main()
