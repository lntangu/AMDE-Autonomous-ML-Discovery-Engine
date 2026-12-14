"""Unit tests for Phase 6 Confirmatory OOD Suite C1..C8, ConfirmatoryOODGuard, and F-01/F-06."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

import numpy as np

from amde.v6.benchmarks import (
    OptimizationTask,
    _build_ood_tasks,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
)
from amde.v6.ir import make_baseline_programs
from amde.v7.confirmatory_suite import (
    CONFIRMATORY_SUITE_SHA256,
    ConfirmatoryOODGuard,
    compute_confirmatory_suite_sha256,
)
from amde.v7.native import NATIVE_AVAILABLE, native_eval_task_suite


class TestV7ConfirmatorySuite(unittest.TestCase):
    def test_schema_sha256_and_zero_overlap_with_existing_tiers(self) -> None:
        guard = ConfirmatoryOODGuard()
        self.assertEqual(guard.suite_sha256, CONFIRMATORY_SUITE_SHA256)
        self.assertFalse(guard.is_opened)

        with self.assertRaises(PermissionError):
            guard.open_tasks("invalid-token")

        tasks = guard.open_tasks(guard.token)
        self.assertTrue(guard.is_opened)
        self.assertEqual(len(tasks), 8)
        self.assertEqual(compute_confirmatory_suite_sha256(tasks), CONFIRMATORY_SUITE_SHA256)

        with self.assertRaises(RuntimeError):
            guard.open_tasks(guard.token)

        c_ids = {t.task_id for t in tasks}
        existing_ids = (
            {t.task_id for t in build_discovery_tasks()}
            | {t.task_id for t in build_validation_tasks()}
            | {t.task_id for t in _build_ood_tasks()}
        )
        self.assertEqual(c_ids & existing_ids, set())
        for t in tasks:
            self.assertEqual(t.tier, "confirmatory_ood")
            self.assertTrue(t.task_id.startswith("C"))
            self.assertFalse(t.task_id.startswith("ADV_"))
            self.assertGreater(t.dim, 0)
            self.assertGreater(t.steps, 0)

    def test_adam_runs_cleanly_on_all_confirmatory_tasks(self) -> None:
        guard = ConfirmatoryOODGuard()
        tasks = guard.open_tasks(guard.token)
        adam = make_baseline_programs()["adam"]
        res = evaluate_program_on_tasks(adam, tasks)
        self.assertFalse(res["diverged_all"])
        self.assertGreater(res["fitness"], 0.1)
        for t in tasks:
            detail = res["per_task"][t.task_id]
            self.assertFalse(detail["diverged"], msg=f"Adam diverged on {t.task_id}: {detail}")

    def test_all_human_baselines_confirmatory_ood_freezes_validation_lr_python_and_native(self) -> None:
        val_tasks = build_validation_tasks()
        guard = ConfirmatoryOODGuard()
        conf_tasks = guard.open_tasks(guard.token)
        baselines = make_baseline_programs()
        self.assertEqual(len(baselines), 9)

        diverging_from_unfrozen: list[str] = []
        for bname, bprog in baselines.items():
            v_py = evaluate_program_on_tasks(bprog, val_tasks)
            v_nat = native_eval_task_suite(bprog, val_tasks, use_simd=True)
            val_lr = float(v_py["best_lr"])
            self.assertAlmostEqual(float(v_nat["best_lr"]), val_lr, places=12)

            c_frozen_py = evaluate_program_on_tasks(bprog, conf_tasks, fixed_lr=val_lr)
            c_frozen_nat = native_eval_task_suite(bprog, conf_tasks, fixed_lr=val_lr, use_simd=True)
            c_unfrozen_py = evaluate_program_on_tasks(bprog, conf_tasks)

            self.assertAlmostEqual(float(c_frozen_py["best_lr"]), val_lr, places=12)
            self.assertAlmostEqual(float(c_frozen_nat["best_lr"]), val_lr, places=12)
            self.assertEqual(len(c_frozen_nat["per_lr_scores"]), 1)
            self.assertAlmostEqual(float(c_frozen_nat["per_lr_scores"][0][0]), val_lr, places=12)
            self.assertAlmostEqual(float(c_frozen_py["fitness"]), float(c_frozen_nat["fitness"]), places=6)
            self.assertLessEqual(float(c_frozen_py["fitness"]), float(c_unfrozen_py["fitness"]) + 1e-12)
            if abs(float(c_unfrozen_py["best_lr"]) - val_lr) > 1e-12:
                diverging_from_unfrozen.append(bname)

        self.assertIn("nesterov", diverging_from_unfrozen)

    def test_adversarial_ood_different_lr_cannot_override_frozen_validation_lr(self) -> None:
        from amde.v7.discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig

        # Synthetic validation task favors small lr=0.01 (diverges at large lr=0.5 due to high curvature);
        # synthetic OOD task has tiny curvature so large lr=0.5 scores much better on OOD than lr=0.01.
        def make_quad_task(task_id: str, tier: str, curv: float, steps: int = 8) -> OptimizationTask:
            hess = np.array([curv, curv], dtype=float)

            def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
                grad = hess * x
                loss = 0.5 * float(np.sum(hess * (x ** 2)))
                return loss, grad

            return OptimizationTask(
                task_id=task_id,
                tier=tier,
                domain="synthetic_quad",
                dim=2,
                steps=steps,
                seed=7,
                init_x=np.array([2.0, -2.0], dtype=float),
                loss_and_grad=lg,
            )

        adv_val = [make_quad_task("ADV_VAL", "validation", curv=8.0, steps=10)]
        adv_ood = [make_quad_task("ADV_OOD", "ood", curv=0.25, steps=4)]
        sgd = make_baseline_programs()["sgd"]

        v_res = evaluate_program_on_tasks(sgd, adv_val, lr_grid=(0.05, 0.5))
        self.assertEqual(float(v_res["best_lr"]), 0.05)

        ood_unfrozen = evaluate_program_on_tasks(sgd, adv_ood, lr_grid=(0.05, 0.5))
        ood_frozen = evaluate_program_on_tasks(sgd, adv_ood, fixed_lr=float(v_res["best_lr"]))
        self.assertEqual(float(ood_unfrozen["best_lr"]), 0.5)
        self.assertEqual(float(ood_frozen["best_lr"]), 0.05)
        self.assertLess(float(ood_frozen["fitness"]), float(ood_unfrozen["fitness"]) - 0.1)

        class _SingleUseSyntheticSuite:
            def __init__(self) -> None:
                self.token = "tok"
                self.is_opened = False

            def open_tasks(self, tok: str) -> list[OptimizationTask]:
                self.is_opened = True
                return list(adv_ood)

        cfg = V7DiscoveryConfig(protocol="eval_budget", eval_budget=4, seed=11, lr_grid=(0.05, 0.5), use_simd=False)
        out = AMDEV7DiscoveryEngine(cfg).discover(
            build_discovery_tasks()[:2],
            validation_tasks=adv_val,
            ood_suite=_SingleUseSyntheticSuite(),
        )
        ood_info = out["sealed_ood"]
        self.assertEqual(ood_info["frozen_lr_source"], "validation")
        self.assertEqual(float(ood_info["frozen_lr"]), float(out["validation"]["validation_best_lr"]))
        self.assertEqual(float(ood_info["sealed_ood_best_lr"]), float(out["validation"]["validation_best_lr"]))
        self.assertEqual(len(ood_info["sealed_ood_eval"]["per_lr_scores"]), 1)
        # Ensure NATIVE_AVAILABLE state is exercised consistently without hiding fallback bugs
        _ = NATIVE_AVAILABLE

    def test_confirmatory_and_benchmark_scripts_always_pass_fixed_lr_to_ood_calls(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        target_scripts = (
            repo_root / "scripts" / "v7" / "run_v7_omega_confirmatory.py",
            repo_root / "scripts" / "v7" / "run_v7_benchmarks.py",
        )
        ood_arg_names = {"conf_tasks", "ood_tasks", "base_ood_tasks"}
        checked_calls = 0
        for script_path in target_scripts:
            tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func_name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
                if func_name not in {"native_eval_task_suite", "eval_task_suite", "evaluate_program_on_tasks"}:
                    continue
                arg_ids = {
                    sub.id
                    for arg in list(node.args) + [kw.value for kw in node.keywords]
                    for sub in ast.walk(arg)
                    if isinstance(sub, ast.Name)
                }
                if arg_ids & ood_arg_names:
                    checked_calls += 1
                    kw_names = {kw.arg for kw in node.keywords}
                    self.assertIn(
                        "fixed_lr",
                        kw_names,
                        msg=f"{script_path.name}:{node.lineno} calls {func_name} on {sorted(arg_ids & ood_arg_names)} without fixed_lr=",
                    )
        self.assertGreaterEqual(checked_calls, 5)

    def test_legacy_arena_discovery_explicit_protocol_disclosure(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = (repo_root / "src" / "amde" / "arena" / "championships" / "discovery.py").read_text(encoding="utf-8")
        self.assertIn('"ood_lr_protocol": "legacy_arena_v1_grid_sweep"', src)
        self.assertIn("Legacy Arena v1.0.0 grid-sweep OOD protocol", src)


if __name__ == "__main__":
    unittest.main()
