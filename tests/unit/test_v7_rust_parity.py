"""Numerical parity, panic-safety, and pure-Python fallback tests for AMDE 7.0 Rust core."""

from __future__ import annotations

import json
import random
import unittest
from dataclasses import replace

import numpy as np

import amde.v7.native as v7_native
from amde.v6.backends import step_reference_ast
from amde.v6.benchmarks import (
    SealedOODSuite,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
)
from amde.v6.egraph import BehavioralProbe, canonicalize_program
from amde.v6.ir import CandidateDivergenceError, OptimizerState, make_baseline_programs
from amde.v6.operators import random_program


class TestV7RustParityAndFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = make_baseline_programs()
        self.disc_tasks = build_discovery_tasks()
        self.val_tasks = build_validation_tasks()
        self.probe = BehavioralProbe(dim=8)

    def test_single_step_parity_across_dimensions_and_crossover(self) -> None:
        adam = self.baselines["adam"]
        for dim in (10, 64, 512, 4096):
            rng = np.random.RandomState(100 + dim)
            x = rng.randn(dim).astype(np.float64)
            g = rng.randn(dim).astype(np.float64) * 0.1
            st = OptimizerState(
                m=rng.randn(dim).astype(np.float64) * 0.05,
                v=np.abs(rng.randn(dim).astype(np.float64)) * 0.05 + 1e-4,
                prev_g=g.copy(),
                prev_x=x.copy(),
                t=3,
            )
            ref_x, ref_st, ref_d = step_reference_ast(adam, st, g, x, lr=0.01)
            for use_simd in (False, True):
                out_x, out_st, out_d = v7_native.native_algir_step(adam, st, g, x, lr=0.01, use_simd=use_simd)
                self.assertLess(float(np.max(np.abs(out_x - ref_x))), 1e-11, f"dim={dim} simd={use_simd}")
                self.assertLess(float(np.max(np.abs(out_d - ref_d))), 1e-11, f"dim={dim} simd={use_simd}")
                self.assertLess(float(np.max(np.abs(out_st.m - ref_st.m))), 1e-11)
                self.assertLess(float(np.max(np.abs(out_st.v - ref_st.v))), 1e-11)
                self.assertEqual(out_st.t, ref_st.t)

    def test_fused_task_suite_parity_discovery_validation_and_ood(self) -> None:
        ood_suite = SealedOODSuite()
        ood_tasks = ood_suite.open_tasks(ood_suite.token)

        strict_baselines = ("sgd", "momentum", "nesterov", "adagrad", "adam")
        for bname in strict_baselines:
            prog = self.baselines[bname]
            for sname, tasks in (("discovery", self.disc_tasks), ("validation", self.val_tasks), ("ood", ood_tasks)):
                v6_res = evaluate_program_on_tasks(prog, tasks, backend="compiled_numpy")
                v7_res = v7_native.native_eval_task_suite(prog, tasks, use_simd=True)
                diff = abs(float(v6_res["fitness"]) - float(v7_res["fitness"]))
                self.assertLess(diff, 1e-10, f"Mismatch on {bname}/{sname}: v6={v6_res['fitness']} v7={v7_res['fitness']}")
                self.assertEqual(v6_res["best_lr"], v7_res["best_lr"])

        # sign_sgd discontinuous sign() boundary tolerance <= 1e-5
        sign_prog = self.baselines["sign_sgd"]
        for sname, tasks in (("discovery", self.disc_tasks), ("validation", self.val_tasks), ("ood", ood_tasks)):
            v6_res = evaluate_program_on_tasks(sign_prog, tasks, backend="compiled_numpy")
            v7_res = v7_native.native_eval_task_suite(sign_prog, tasks, use_simd=True)
            self.assertLessEqual(abs(float(v6_res["fitness"]) - float(v7_res["fitness"])), 1e-5, f"sign_sgd/{sname}")

        # Verify 20-step exact parity on OOD4_digits_mlp for rmsprop (pre-Lyapunov-drift horizon)
        digits = [t for t in ood_tasks if t.task_id == "OOD4_digits_mlp"][0]
        digits_20 = replace(digits, steps=20)
        rms = self.baselines["rmsprop"]
        r6 = evaluate_program_on_tasks(rms, [digits_20], fixed_lr=0.1, backend="compiled_numpy")
        r7 = v7_native.native_eval_task_suite(rms, [digits_20], fixed_lr=0.1, use_simd=True)
        self.assertLess(abs(float(r6["fitness"]) - float(r7["fitness"])), 1e-6)

    def test_egraph_and_behavioral_probe_exact_hash_parity(self) -> None:
        for bname, prog in self.baselines.items():
            _, h6 = canonicalize_program(prog)
            _, h7 = v7_native.native_egraph_canonicalize(prog)
            self.assertEqual(h6, h7, f"EGraph hash mismatch on {bname}")

            p6 = self.probe.probe(prog)
            p7 = v7_native.native_behavioral_probe(prog, self.probe, check_scale_invariance=True)
            self.assertEqual(p6.valid, p7["valid"], f"Probe valid mismatch on {bname}")
            if p6.valid:
                self.assertEqual(p6.behavioral_hash, p7["behavioral_hash"], f"Probe hash mismatch on {bname}")
                self.assertGreaterEqual(p7["scale_stability"], 0.0)
                self.assertLessEqual(p7["scale_stability"], 1.0)
                self.assertGreaterEqual(p7["horizon_stability"], 0.0)
                self.assertLessEqual(p7["horizon_stability"], 1.0)
                self.assertGreaterEqual(p7["aniso_equalization"], 0.0)
                self.assertLessEqual(p7["aniso_equalization"], 1.0)

    def test_fused_batch_screening_and_json_eval_parity(self) -> None:
        rng = random.Random(2026)
        progs = [self.baselines["adam"], self.baselines["rmsprop"], self.baselines["adam"]] + [
            random_program(rng, name=f"rp_{i}") for i in range(10)
        ]
        scr = v7_native.native_screen_candidates_batch(
            progs, self.probe, set(), set(), check_scale_invariance=True, workers=2
        )
        # Duplicate adam must be filtered deterministically
        self.assertGreaterEqual(scr["algebraic_dups"], 1)
        self.assertGreaterEqual(len(scr["survivors"]), 2)
        for s in scr["survivors"]:
            self.assertEqual(len(s["features"]), 18)
            self.assertEqual(len(s["descriptor"]), 4)

        c_jsons = [s["canonical_json"] for s in scr["survivors"][:3]]
        batch_res = v7_native.native_eval_programs_json_batch(c_jsons, self.val_tasks, workers=2, use_simd=True)
        self.assertEqual(len(batch_res), len(c_jsons))
        from amde.v6.ir import AlgIRProgram

        for cj, bres in zip(c_jsons, batch_res):
            prog = AlgIRProgram.from_dict(json.loads(cj))
            ref = evaluate_program_on_tasks(prog, self.val_tasks, backend="compiled_numpy")
            self.assertLessEqual(abs(float(bres["fitness"]) - float(ref["fitness"])), 1e-5)

    def test_divergence_fails_closed_without_crashing_python(self) -> None:
        adam = self.baselines["adam"]
        x = np.zeros(8, dtype=np.float64)
        g_nan = np.array([float("nan")] + [1.0] * 7, dtype=np.float64)
        st = OptimizerState.zeros_like(x)
        with self.assertRaises(CandidateDivergenceError):
            v7_native.native_algir_step(adam, st, g_nan, x, lr=0.01, use_simd=True)

    def test_pure_python_fallback_matches_native_schema_and_values(self) -> None:
        adam = self.baselines["adam"]
        nat_res = v7_native.native_eval_task_suite(adam, self.val_tasks, max_steps_override=25)
        nat_scr = v7_native.native_screen_candidates_batch(
            [adam, self.baselines["sgd"]], self.probe, set(), set(), workers=2
        )

        orig_mod = v7_native._NATIVE_MOD
        try:
            v7_native._NATIVE_MOD = None
            py_res = v7_native.native_eval_task_suite(adam, self.val_tasks, max_steps_override=25)
            py_scr = v7_native.native_screen_candidates_batch(
                [adam, self.baselines["sgd"]], self.probe, set(), set(), workers=2
            )
            py_json_eval = v7_native.native_eval_programs_json_batch(
                [json.dumps(adam.to_dict())], self.val_tasks, max_steps_override=25
            )
        finally:
            v7_native._NATIVE_MOD = orig_mod

        self.assertEqual(set(nat_res.keys()), set(py_res.keys()))
        self.assertLess(abs(float(nat_res["fitness"]) - float(py_res["fitness"])), 1e-10)
        self.assertEqual(len(py_res["per_lr_scores"]), 4)
        self.assertEqual(len(nat_res["per_lr_scores"]), 4)
        self.assertEqual(len(py_scr["survivors"]), len(nat_scr["survivors"]))
        self.assertEqual(len(py_scr["survivors"][0]["features"]), 18)
        self.assertLess(abs(float(py_json_eval[0]["fitness"]) - float(nat_res["fitness"])), 1e-10)


if __name__ == "__main__":
    unittest.main()
