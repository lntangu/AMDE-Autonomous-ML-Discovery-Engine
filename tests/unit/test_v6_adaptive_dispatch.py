"""Tests for adaptive backend dispatch, fallback safety, low-resource stress, and parity."""

from __future__ import annotations

import io
import json
import random
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6 import (  # noqa: E402
    AdaptiveExecutionPlanner,
    CandidateDivergenceError,
    ExecutionProfile,
    OptimizerState,
    ResourceOverrides,
    SE_QDM_Engine,
    WorkloadSpec,
    build_discovery_tasks,
    cli,
    compile_program,
    evaluate_programs_batch,
    execute_step,
    make_baseline_programs,
    make_simulated_capabilities,
    native_backend_info,
    step_program,
)
from amde.v6.operators import random_program  # noqa: E402


class V6AdaptiveDispatchTests(unittest.TestCase):
    """Verify adaptive execution quality gates, numerical parity, and CLI compatibility."""

    def test_numerical_parity_and_divergence_across_all_backends(self) -> None:
        progs = list(make_baseline_programs().values())
        rng = random.Random(99)
        for idx in range(20):
            progs.append(random_program(rng, name=f"rand_parity_{idx}"))

        np_rng = np.random.RandomState(123)
        g = np_rng.randn(24)
        x = np_rng.randn(24)

        backends = ["pure_python", "compiled_numpy"]
        if native_backend_info()["available"]:
            backends.append("native_c")

        for prog in progs:
            comp = compile_program(prog)
            st0 = OptimizerState.zeros_like(x)
            xref, _, dref = step_program(prog, st0, g, x, lr=0.02, backend="reference_ast")
            for b in backends:
                xb, _, db = execute_step(prog, st0, g, x, lr=0.02, backend=b, compiled=comp)
                np.testing.assert_allclose(xb, xref, atol=1e-10, rtol=1e-10, err_msg=f"{prog.name} on {b}")
                np.testing.assert_allclose(db, dref, atol=1e-10, rtol=1e-10, err_msg=f"{prog.name} delta on {b}")

        # Identical CandidateDivergenceError behavior on NaN and Overflow
        adam = make_baseline_programs()["adam"]
        comp_adam = compile_program(adam)
        bad_g_nan = g.copy()
        bad_g_nan[0] = float("nan")
        bad_x_ov = x.copy()
        bad_x_ov[0] = 1e13
        st_bad = OptimizerState.zeros_like(x)
        for b in ["reference_ast", *backends]:
            with self.assertRaises(CandidateDivergenceError):
                execute_step(adam, st_bad, bad_g_nan, x, lr=0.02, backend=b, compiled=comp_adam)
            with self.assertRaises(CandidateDivergenceError):
                execute_step(adam, st_bad, g, bad_x_ov, lr=0.02, backend=b, compiled=comp_adam)

    def test_workload_aware_backend_and_gpu_crossover(self) -> None:
        ws_gpu = make_simulated_capabilities(
            label="ws_gpu_32c",
            isa_flags=("sse2", "avx2", "fma", "avx512f"),
            physical_cores=16,
            logical_cores=32,
            total_ram_mb=131072.0,
            gpu_available=True,
            gpu_backend="cuda",
            gpu_memory_mb=24576.0,
            native_c_available=True,
            torch_installed=True,
        )
        planner = AdaptiveExecutionPlanner(caps=ws_gpu, profile=ExecutionProfile.AUTO)

        # Small workload MUST stay on CPU even when a 24GB GPU is present
        small = planner.plan(WorkloadSpec(dim=10, steps=80, num_tasks=6, num_lrs=4, batch_size=1))
        self.assertEqual(small.backend, "pure_python")
        self.assertEqual(small.parallel_mode, "sequential")
        self.assertEqual(small.workers, 1)

        # Medium vector (dim=512) picks native_c, sequential when tasks are non-pickleable closures
        med = planner.plan(WorkloadSpec(dim=512, steps=100, batch_size=8, tasks_pickleable=False))
        self.assertEqual(med.backend, "native_c")
        self.assertEqual(med.parallel_mode, "sequential")

        # Large tensor workload dispatches to GPU + multi-process batch when pickleable
        large = planner.plan(
            WorkloadSpec(dim=100_000, steps=100, num_tasks=4, num_lrs=4, batch_size=16, tasks_pickleable=True)
        )
        self.assertEqual(large.backend, "torch_gpu")
        self.assertEqual(large.parallel_mode, "processes")
        self.assertGreater(large.workers, 1)

    def test_compiler_free_fallback_crossover_and_graceful_gpu_failover(self) -> None:
        no_native = make_simulated_capabilities(
            label="no_c_laptop",
            physical_cores=4,
            logical_cores=4,
            total_ram_mb=8192.0,
            native_c_available=False,
        )
        planner = AdaptiveExecutionPlanner(caps=no_native, profile=ExecutionProfile.AUTO)
        self.assertEqual(planner.plan(WorkloadSpec(dim=8, steps=50)).backend, "pure_python")
        self.assertEqual(planner.plan(WorkloadSpec(dim=256, steps=50)).backend, "compiled_numpy")

        # Simulated torch_gpu OOM gracefully falls back to CPU compiled_numpy
        adam = make_baseline_programs()["adam"]
        x = np.ones(16, dtype=np.float64)
        g = np.ones(16, dtype=np.float64) * 0.1
        st = OptimizerState.zeros_like(x)
        stats: dict = {}
        with patch("amde.v6.backends.step_torch_gpu", side_effect=RuntimeError("CUDA out of memory")):
            nx, _, _ = execute_step(
                adam,
                st,
                g,
                x,
                lr=0.05,
                backend="torch_gpu",
                fallback_chain=("compiled_numpy", "pure_python"),
                stats_out=stats,
            )
        self.assertTrue(np.all(np.isfinite(nx)))
        self.assertTrue(stats["fallback_used"])
        self.assertEqual(stats["selected_backend"], "compiled_numpy")

    def test_low_resource_profile_preserves_exact_budget_and_determinism(self) -> None:
        tasks = build_discovery_tasks()[:2]
        res_low = SE_QDM_Engine(execution_profile="low_resource").run(tasks, budget=12, seed=11)
        res_bal = SE_QDM_Engine(execution_profile="balanced").run(tasks, budget=12, seed=11)

        self.assertEqual(res_low["evals_consumed"], 12)
        self.assertEqual(res_bal["evals_consumed"], 12)
        self.assertAlmostEqual(res_low["best_fitness"], res_bal["best_fitness"], places=6)
        self.assertEqual(res_low["best_program"].structural_hash(), res_bal["best_program"].structural_hash())
        self.assertEqual(res_low["resource_plan"]["max_workers"], 1)
        self.assertEqual(res_low["resource_plan"]["blas_threads"], 1)
        self.assertLessEqual(res_low["resource_plan"]["memory_budget_mb"], 512.0)

    def test_batch_evaluation_processes_vs_sequential_parity(self) -> None:
        progs = list(make_baseline_programs().values())[:4]
        tasks = build_discovery_tasks()
        p_seq = AdaptiveExecutionPlanner(profile=ExecutionProfile.LOW_RESOURCE)
        p_mp = AdaptiveExecutionPlanner(
            profile=ExecutionProfile.HIGH_PERFORMANCE,
            overrides=ResourceOverrides(max_workers=2, blas_threads=1, allow_multiprocessing=True),
        )
        out_seq = evaluate_programs_batch(progs, tasks, planner=p_seq, lr_grid=(0.01, 0.03), task_suite_name="discovery")
        out_mp = evaluate_programs_batch(progs, tasks, planner=p_mp, lr_grid=(0.01, 0.03), task_suite_name="discovery")
        for r1, r2 in zip(out_seq["results"], out_mp["results"]):
            self.assertAlmostEqual(r1["fitness"], r2["fitness"], places=6)
            self.assertEqual(r1["best_lr"], r2["best_lr"])

    def test_cli_hardware_and_demo_profile_flags(self) -> None:
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = cli.main(["hardware", "--profile", "low_resource", "--dim", "32", "--json"])
        self.assertEqual(rc1, 0)
        d1 = json.loads(buf1.getvalue())
        self.assertEqual(d1["resource_plan"]["effective_profile"], "low_resource")
        self.assertEqual(d1["resource_plan"]["max_workers"], 1)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli.main(["demo", "--budget", "6", "--seed", "11", "--profile", "balanced", "--json"])
        self.assertEqual(rc2, 0)
        d2 = json.loads(buf2.getvalue())
        self.assertEqual(d2["evals_consumed"], 6)
        self.assertEqual(d2["profile"], "balanced")


if __name__ == "__main__":
    unittest.main()
