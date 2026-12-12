"""Regression tests for Rust NativeTaskSpec validation and PyO3 typed exception mapping."""

from __future__ import annotations

import json
import unittest

import amde.v7.native as v7_native
from amde.v6.backends import compile_program
from amde.v6.ir import make_baseline_programs


def _sgd_tuple() -> tuple[bytes, int, int, int, int, int, int, bool, bool, bool, int]:
    sgd = make_baseline_programs()["sgd"]
    c = compile_program(sgd)
    return (
        c.code_bytes,
        c.n_m,
        c.n_v,
        c.n_d,
        c.m_reg,
        c.v_reg,
        c.d_reg,
        c.m_is_vec,
        c.v_is_vec,
        c.d_is_vec,
        c.n_regs,
    )


class TestV7NativeTaskValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = v7_native.get_native_module()
        if self.mod is None:
            self.skipTest("_amde_v7_native extension is not built/installed")
        self.sgd = _sgd_tuple()

    def test_short_and_empty_slices_raise_value_error_not_panic(self) -> None:
        short_quad = {
            "kind": "Quadratic",
            "task_id": "bad_short_quad",
            "dim": 4,
            "steps": 4,
            "init_x": [0.1, 0.2, 0.3, 0.4],
            "hess_row_major": [1.0] * 15,
            "x_star": [0.0] * 4,
            "drift_rate": 0.0,
            "noise_flat": [],
        }
        empty_quad = {
            "kind": "Quadratic",
            "task_id": "bad_empty_quad",
            "dim": 4,
            "steps": 2,
            "init_x": [],
            "hess_row_major": [1.0] * 16,
            "x_star": [0.0] * 4,
            "drift_rate": 0.0,
            "noise_flat": [],
        }
        for payload in (short_quad, empty_quad):
            with self.assertRaises(ValueError) as ctx:
                self.mod.rollout_single_task_json(*self.sgd, json.dumps(payload), 0.01, None, True)
            self.assertNotIn("caught panic", str(ctx.exception))
            with self.assertRaises(ValueError):
                self.mod.eval_task_suite_json(*self.sgd, json.dumps([payload]), [0.01], None, True)
            with self.assertRaises(ValueError):
                self.mod.eval_batch_rayon_json([self.sgd], json.dumps([payload]), [0.01], None, 2, True)

    def test_zero_dimension_and_invalid_indices_raise_value_error(self) -> None:
        zero_rb = {
            "kind": "Rosenbrock",
            "task_id": "zero_dim_rb",
            "dim": 0,
            "steps": 2,
            "init_x": [],
        }
        with self.assertRaises(ValueError):
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(zero_rb), 0.01, None, False)

        bad_cls = {
            "kind": "Softmax4Class",
            "task_id": "bad_cls_idx",
            "n_samples": 1,
            "dim_in": 2,
            "n_cls": 4,
            "steps": 1,
            "init_x": [0.0] * 12,
            "x_mat": [0.1, 0.2],
            "y_idx": [4],
        }
        with self.assertRaises(ValueError):
            self.mod.eval_task_suite_json(*self.sgd, json.dumps([bad_cls]), [0.01], None, False)

        bad_batch = {
            "kind": "SklearnMlp2Layer",
            "task_id": "bad_batch_idx",
            "d_in": 2,
            "hidden": 2,
            "n_out": 1,
            "is_reg": False,
            "batch_size": 1,
            "n_train": 2,
            "n_test": 1,
            "steps": 1,
            "init_x": [0.0] * 9,
            "x_train": [0.1] * 4,
            "y_train_reg": [],
            "y_train_cls": [0, 1],
            "x_test": [0.1] * 2,
            "y_test_reg": [],
            "y_test_cls": [0],
            "batch_indices": [0, 99],
        }
        with self.assertRaises(ValueError):
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(bad_batch), 0.01, None, False)

    def test_overflowing_shape_raises_overflow_error(self) -> None:
        huge = 2**62
        overflow_quad = {
            "kind": "Quadratic",
            "task_id": "overflow_quad",
            "dim": huge,
            "steps": 1,
            "init_x": [],
            "hess_row_major": [],
            "x_star": [],
            "drift_rate": 0.0,
            "noise_flat": [],
        }
        with self.assertRaises(OverflowError):
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(overflow_quad), 0.01, None, False)

    def test_unsupported_layout_raises_not_implemented_error(self) -> None:
        unsupported_cls = {
            "kind": "Softmax4Class",
            "task_id": "ncls_17",
            "n_samples": 1,
            "dim_in": 2,
            "n_cls": 17,
            "steps": 1,
            "init_x": [0.0] * 51,
            "x_mat": [0.0, 0.0],
            "y_idx": [0],
        }
        with self.assertRaises(NotImplementedError):
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(unsupported_cls), 0.01, None, False)

    def test_valid_task_scalar_and_simd_parity(self) -> None:
        valid_quad = {
            "kind": "Quadratic",
            "task_id": "valid_quad_8d",
            "dim": 8,
            "steps": 8,
            "init_x": [0.8] * 8,
            "hess_row_major": [1.5 if i == j else 0.0 for i in range(8) for j in range(8)],
            "x_star": [0.0] * 8,
            "drift_rate": 0.0,
            "noise_flat": [],
        }
        s_out = json.loads(
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(valid_quad), 0.05, None, False)
        )
        v_out = json.loads(
            self.mod.rollout_single_task_json(*self.sgd, json.dumps(valid_quad), 0.05, None, True)
        )
        self.assertFalse(s_out["diverged"])
        self.assertLess(abs(s_out["score"] - v_out["score"]), 1e-12)
        self.assertLess(abs(s_out["final_loss"] - v_out["final_loss"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
