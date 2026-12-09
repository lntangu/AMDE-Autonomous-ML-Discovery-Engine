"""Determinism, budget separation, zero-OOD-leakage, CLI, and packaging tests for AMDE 7.0."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

import amde
import amde.v7
import amde.v7.native as v7_native
from amde.v6.benchmarks import SealedOODSuite, build_discovery_tasks, build_validation_tasks
from amde.v7.cli import main as v7_cli_main
from amde.v7.discovery import (
    AMDEV7DiscoveryEngine,
    V7DiscoveryConfig,
    compute_stability_score,
)


class TestV7DiscoveryAndPackaging(unittest.TestCase):
    def setUp(self) -> None:
        self.disc_tasks = build_discovery_tasks()
        self.val_tasks = build_validation_tasks()

    def test_eval_budget_deterministic_reproducibility_and_budget_cap(self) -> None:
        cfg = V7DiscoveryConfig(protocol="eval_budget", eval_budget=14, seed=42, validation_top_k=3)
        out1 = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, validation_tasks=self.val_tasks)
        out2 = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, validation_tasks=self.val_tasks)

        self.assertEqual(out1["evals_consumed"], out2["evals_consumed"])
        self.assertLessEqual(out1["evals_consumed"], 14)
        self.assertEqual(out1["asha_rung1_evals"], 0)
        self.assertEqual(out1["best_fitness"], out2["best_fitness"])
        self.assertEqual(out1["best_program"].structural_hash(), out2["best_program"].structural_hash())
        self.assertFalse(out1["cuda_used"])

    def test_compute_budget_requires_positive_time_and_respects_envelope(self) -> None:
        with self.assertRaises(ValueError):
            V7DiscoveryConfig(protocol="compute_budget", time_budget_s=None)
        with self.assertRaises(ValueError):
            V7DiscoveryConfig(protocol="compute_budget", time_budget_s=0.0)

        cfg = V7DiscoveryConfig(protocol="compute_budget", eval_budget=500, time_budget_s=0.5, seed=11, workers=2)
        out = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks)
        self.assertGreaterEqual(out["evals_consumed"], 1)
        self.assertLessEqual(out["elapsed_s"], 2.0)
        self.assertFalse(out["cuda_used"])

    def test_zero_ood_leakage_barrier(self) -> None:
        # Already opened SealedOODSuite must be rejected immediately
        opened = SealedOODSuite()
        opened.open_tasks(opened.token)
        cfg = V7DiscoveryConfig(protocol="eval_budget", eval_budget=8, seed=11)
        with self.assertRaises(RuntimeError):
            AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, ood_suite=opened)

        # Fresh SealedOODSuite is opened strictly once at the end
        fresh = SealedOODSuite()
        self.assertFalse(fresh.is_opened)
        out = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, validation_tasks=self.val_tasks, ood_suite=fresh)
        self.assertTrue(fresh.is_opened)
        self.assertIsNotNone(out["sealed_ood"])
        self.assertTrue(out["sealed_ood"]["ood_suite_opened_once"])
        self.assertGreaterEqual(out["sealed_ood"]["sealed_ood_fitness"], 0.0)

    def test_stability_score_zero_fitness_cannot_get_lr_bonus(self) -> None:
        zero_res = {
            "fitness": 0.0,
            "diverged_all": False,
            "per_task": {"t1": {"score": 0.0}},
            "per_lr_scores": [[0.01, 0.0], [0.03, 0.0]],
        }
        stab = compute_stability_score(zero_res, total_nodes=10)
        self.assertEqual(stab["stability_score"], 0.0)
        # Verify budget-scaled MDL complexity penalty defaults
        cfg_ev = V7DiscoveryConfig(protocol="eval_budget", eval_budget=60)
        cfg_cp = V7DiscoveryConfig(protocol="compute_budget", time_budget_s=2.0)
        self.assertAlmostEqual(cfg_ev.effective_complexity_penalty, 0.002)
        self.assertAlmostEqual(cfg_cp.effective_complexity_penalty, 0.025)

    def test_pure_python_fallback_discovery_smoke(self) -> None:
        orig_mod = v7_native._NATIVE_MOD
        try:
            v7_native._NATIVE_MOD = None
            cfg = V7DiscoveryConfig(
                protocol="eval_budget",
                eval_budget=4,
                init_screen_pool=6,
                pool_size=4,
                seed=7,
            )
            out = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks[:2])
            self.assertEqual(out["evals_consumed"], 4)
            self.assertFalse(out["cuda_used"])
        finally:
            v7_native._NATIVE_MOD = orig_mod

    def test_v7_cli_subcommands_and_version_contract(self) -> None:
        # Preserve V6 stable version contract in pyproject.toml / amde.__version__
        self.assertEqual(amde.__version__, "6.0.0")
        self.assertEqual(amde.v7.__version__, "7.0.0.dev0")

        for argv in (
            ["info", "--json"],
            ["devices", "--json"],
            ["dispatch", "--dim", "64", "--steps", "80", "--json"],
            ["discover", "--protocol", "eval_budget", "--eval-budget", "6", "--seed", "11", "--json"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = v7_cli_main(argv)
            self.assertEqual(rc, 0, f"CLI failed for {argv}")
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["cuda_used"])


if __name__ == "__main__":
    unittest.main()
