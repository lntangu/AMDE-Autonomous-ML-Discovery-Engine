"""Determinism, budget separation, zero-OOD-leakage, CLI, and packaging tests for AMDE 7.0."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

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

        cfg = V7DiscoveryConfig(protocol="compute_budget", eval_budget=500, time_budget_s=2.0, seed=11, workers=2)
        out = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks)
        self.assertGreaterEqual(out["evals_consumed"], 1)
        self.assertLessEqual(out["elapsed_s"], 8.0)
        self.assertFalse(out["cuda_used"])

    def test_zero_ood_leakage_barrier(self) -> None:
        # Already opened SealedOODSuite must be rejected immediately
        opened = SealedOODSuite()
        opened.open_tasks(opened.token)
        cfg = V7DiscoveryConfig(protocol="eval_budget", eval_budget=8, seed=11)
        with self.assertRaises(RuntimeError):
            AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, ood_suite=opened)

        # Fresh SealedOODSuite is opened strictly once at the end and never retunes LR
        fresh = SealedOODSuite()
        self.assertFalse(fresh.is_opened)
        out = AMDEV7DiscoveryEngine(cfg).discover(self.disc_tasks, validation_tasks=self.val_tasks, ood_suite=fresh)
        self.assertTrue(fresh.is_opened)
        self.assertIsNotNone(out["sealed_ood"])
        self.assertTrue(out["sealed_ood"]["ood_suite_opened_once"])
        self.assertGreaterEqual(out["sealed_ood"]["sealed_ood_fitness"], 0.0)
        self.assertEqual(out["sealed_ood"]["frozen_lr_source"], "validation")
        self.assertEqual(out["sealed_ood"]["frozen_lr"], out["validation"]["validation_best_lr"])
        self.assertEqual(out["sealed_ood"]["sealed_ood_best_lr"], out["validation"]["validation_best_lr"])
        self.assertEqual(len(out["sealed_ood"]["sealed_ood_eval"]["per_lr_scores"]), 1)

    def test_ood_freezes_validation_lr_never_retunes_on_ood(self) -> None:
        lr_grid = (0.005, 0.02, 0.1, 0.5)
        cfg = V7DiscoveryConfig(protocol="eval_budget", eval_budget=8, seed=11, lr_grid=lr_grid)

        # Validation path freezes validation_best_lr across multi-LR grid
        out_val = AMDEV7DiscoveryEngine(cfg).discover(
            self.disc_tasks,
            validation_tasks=self.val_tasks,
            ood_suite=SealedOODSuite(),
        )
        ood_val = out_val["sealed_ood"]
        self.assertEqual(ood_val["frozen_lr_source"], "validation")
        self.assertEqual(ood_val["frozen_lr"], out_val["validation"]["validation_best_lr"])
        self.assertEqual(ood_val["sealed_ood_best_lr"], out_val["validation"]["validation_best_lr"])
        self.assertEqual(len(ood_val["sealed_ood_eval"]["per_lr_scores"]), 1)
        self.assertEqual(
            [float(item[0]) for item in ood_val["sealed_ood_eval"]["per_lr_scores"]],
            [float(ood_val["frozen_lr"])],
        )

        # Without validation_tasks, discovery best_lr is frozen (never swept on OOD)
        out_disc = AMDEV7DiscoveryEngine(cfg).discover(
            self.disc_tasks,
            validation_tasks=None,
            ood_suite=SealedOODSuite(),
        )
        ood_disc = out_disc["sealed_ood"]
        self.assertEqual(ood_disc["frozen_lr_source"], "discovery")
        self.assertEqual(ood_disc["frozen_lr"], out_disc["best_eval"]["best_lr"])
        self.assertEqual(ood_disc["sealed_ood_best_lr"], out_disc["best_eval"]["best_lr"])
        self.assertEqual(
            [float(item[0]) for item in ood_disc["sealed_ood_eval"]["per_lr_scores"]],
            [float(ood_disc["frozen_lr"])],
        )

        # Pure-Python fallback reproduces identical frozen-LR contract
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        env["AMDE_DISABLE_NATIVE_BUILD"] = "1"
        code = (
            "from amde.v6.benchmarks import SealedOODSuite, build_discovery_tasks, build_validation_tasks; "
            "from amde.v7.discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig; "
            "cfg = V7DiscoveryConfig(protocol='eval_budget', eval_budget=8, seed=11, lr_grid=(0.005, 0.02, 0.1, 0.5)); "
            "out = AMDEV7DiscoveryEngine(cfg).discover(build_discovery_tasks(), validation_tasks=build_validation_tasks(), ood_suite=SealedOODSuite()); "
            "ood = out['sealed_ood']; "
            "assert ood['frozen_lr_source'] == 'validation'; "
            "assert ood['frozen_lr'] == out['validation']['validation_best_lr']; "
            "assert ood['sealed_ood_best_lr'] == ood['frozen_lr']; "
            "assert [float(x[0]) for x in ood['sealed_ood_eval']['per_lr_scores']] == [float(ood['frozen_lr'])]"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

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
        self.assertEqual(amde.__version__, "7.1.1")
        self.assertEqual(amde.v7.__version__, "7.1.1")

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

    def test_pyproject_release_metadata(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        parsed = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        project = parsed["project"]
        is_v8_layout = (repo_root / "manifests" / "v8.0.0" / "SHA256SUMS_V8.txt").is_file()
        expected_root_ver = "8.0.2.dev0" if is_v8_layout else "7.1.1"
        self.assertEqual(project["version"], expected_root_ver)
        self.assertIn("Development Status :: 5 - Production/Stable", project["classifiers"])
        self.assertEqual(project["scripts"]["amde-v7"], "amde.v7.cli:main")
        self.assertEqual(parsed["tool"]["setuptools"]["package-data"]["amde.data"], ["*.json"])

        root_readme = (repo_root / "README.md").read_text(encoding="utf-8")
        if is_v8_layout:
            self.assertIn("**Current release: AMDE V8.0.1 (`amde-automl==8.0.1`, Git tag `v8.0.1`)**", root_readme)
            self.assertIn("amde-automl==8.0.1", root_readme)
        else:
            self.assertIn("**Current release: AMDE V7.1 Stable (`7.1.1`)**", root_readme)
            self.assertIn("amde-automl==7.1.1", root_readme)
        self.assertNotIn("Current public release: AMDE V7 Alpha", root_readme)
        self.assertNotIn("amde_automl-7.0.0a1", root_readme)

        native_readme = (repo_root / "rust" / "crates" / "amde_py" / "README.md").read_text(encoding="utf-8")
        self.assertIn("`amde-v7-native` (`7.1.1`)", native_readme)
        self.assertIn("amde-v7-native==7.1.1", native_readme)
        self.assertNotIn("This is an Alpha component", native_readme)

        vi_guide = (repo_root / "docs" / "GETTING_STARTED_VI.md").read_text(encoding="utf-8")
        self.assertIn("AMDE V7.1 Stable (`7.1.1`)", vi_guide)
        self.assertNotIn("amde_automl-7.0.0a1", vi_guide)

        citation = (repo_root / "docs" / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("version: 7.1.1", citation)
        self.assertNotIn("5.0.0", citation)
        root_citation = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("version: 7.1.1", root_citation)
        self.assertNotIn("5.1.1", root_citation)

        v7_init = (repo_root / "src" / "amde" / "v7" / "__init__.py").read_text(encoding="utf-8")
        v7_cli = (repo_root / "src" / "amde" / "v7" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("AMDE 7.0 Experimental", v7_init)
        self.assertNotIn("AMDE 7.0 Experimental", v7_cli)

    def test_packaged_config_matches_checkout_copy(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        for name in ("default.json", "resource_policy.json"):
            checkout = (repo_root / "config" / name).read_bytes()
            packaged = (repo_root / "src" / "amde" / "data" / name).read_bytes()
            self.assertEqual(checkout, packaged, f"{name} drifted from packaged resource")

    def test_config_and_resource_policy_fall_back_to_packaged_resources(self) -> None:
        from amde.config import ResourcePolicy, load_config

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = load_config(project_root=root)
            self.assertEqual(cfg.get("engine_version"), "7.1.1")
            self.assertIsNone(cfg.source_path)
            policy = ResourcePolicy.load(root)
            self.assertIsNone(policy.source_path)
            self.assertGreater(int(policy.data["cpu"]["min_workers"]), 0)

    def test_clean_install_doctor_banner_and_config_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
            missing_root = Path(td) / "nonexistent_root"
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from amde.cli import main; raise SystemExit(main())",
                    "--root",
                    str(missing_root),
                    "doctor",
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"AMDE {amde.__version__}", result.stdout)
            self.assertNotIn("AMDE 1.3.0", result.stdout)
            self.assertIn("RAM:", result.stdout)
            self.assertIn("Disk:", result.stdout)

    def test_amde2_module_main_guard(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        result = subprocess.run(
            [sys.executable, "-m", "amde.runtime.amde2", "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout)

    def test_ci_workflow_runs_all_v7_modules_against_native_wheel(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        workflow = (repo_root / ".github" / "workflows" / "v7-rust-acr.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("maturin build", workflow)
        self.assertIn("NATIVE_AVAILABLE", workflow)
        self.assertIn("tests/unit/test_v7_*.py", workflow)
        for os_name in ("ubuntu-latest", "windows-latest", "macos-latest"):
            self.assertIn(os_name, workflow)
        self.assertIn("AMDE_DISABLE_NATIVE_BUILD=1", workflow)
        self.assertIn("PYTHON_FALLBACK_CONFIRMED", workflow)


if __name__ == "__main__":
    unittest.main()
