"""Black-box acceptance tests for One-Day feasibility, budget enforcement, preflight, and CLI."""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
ONE_DAY_DOCS = ROOT / "docs" / "championship" / "one-day"
GC2_SRC = ROOT / "src" / "amde" / "arena" / "gc2"


class GC2OneDayFeasibilityAndAdversarialTests(unittest.TestCase):
    """Acceptance tests for SPEC.md §§3.1(6), 4, and 7.2(1, 6)."""

    def test_all_one_day_modules_python310_hygiene_and_pep562_lazy_exports(self) -> None:
        one_day_modules = (
            "one_day_protocol",
            "contextual",
            "multifidelity",
            "sequential_bai",
            "confirmation",
            "feasibility",
            "one_day_runner",
        )
        for mod_name in one_day_modules:
            path = GC2_SRC / f"{mod_name}.py"
            self.assertTrue(path.is_file(), f"Missing module {path}")
            src = path.read_text(encoding="utf-8")
            self.assertIn("from __future__ import annotations", src, msg=f"{mod_name}.py missing future annotations")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id == "StrEnum":
                    self.fail(f"{mod_name}.py uses StrEnum (Python 3.11+ only)")
                if isinstance(node, ast.Attribute) and node.attr == "UTC":
                    if isinstance(node.value, ast.Name) and node.value.id == "datetime":
                        self.fail(f"{mod_name}.py uses datetime.UTC (Python 3.11+ only)")

        probe = (
            "import sys\n"
            "for blocked in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml', 'yaml'):\n"
            "    sys.modules[blocked] = None\n"
            "class BlockOptional:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml', 'yaml'):\n"
            "            raise ModuleNotFoundError(f'No module named {fullname!r}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, BlockOptional())\n"
            "import amde.arena.gc2 as gc2\n"
            "one_day = ('one_day_protocol', 'contextual', 'multifidelity', 'sequential_bai', 'confirmation', 'feasibility', 'one_day_runner')\n"
            "loaded = [m for m in one_day if f'amde.arena.gc2.{m}' in sys.modules]\n"
            "assert not loaded, f'Eagerly imported One-Day modules: {loaded}'\n"
            "assert gc2.GC2_ONE_DAY_PROTOCOL_VERSION == '2.1.0-one-day'\n"
            "print('LAZY_EXPORTS_OK')\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("LAZY_EXPORTS_OK", proc.stdout)

    def test_one_day_budget_enforcer_fidelity_keys_contingency_and_wall_clock(self) -> None:
        from amde.arena.gc2.budget import BudgetExceededError, BudgetValidationError
        from amde.arena.gc2.one_day_runner import OneDayBudgetEnforcer
        from amde.arena.gc2.protocol import CampaignStage, FailureClass

        enforcer = OneDayBudgetEnforcer(max_wall_clock_s=100.0)

        # Same (stage, entrant, dataset, seed) across low/medium/high are distinct keys
        for fid in ("low", "medium", "high"):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                fidelity=fid,
                entrant_id="ent_a",
                dataset_id="ds_0",
                seed=101,
                estimated_duration_s=10.0,
            )

        # Duplicate primary attempt on identical (stage, fidelity, entrant, dataset, seed) is rejected
        with self.assertRaises((BudgetValidationError, BudgetExceededError, ValueError)):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                fidelity="high",
                entrant_id="ent_a",
                dataset_id="ds_0",
                seed=101,
                estimated_duration_s=10.0,
            )

        # Model failure retry is forbidden; infra interruption retry is permitted
        with self.assertRaises(BudgetValidationError):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                fidelity="high",
                entrant_id="ent_a",
                dataset_id="ds_0",
                seed=101,
                is_retry=True,
                retry_reason=FailureClass.MODEL_FAILURE,
                estimated_duration_s=5.0,
            )

        enforcer.authorize_attempt(
            stage=CampaignStage.SCREENING,
            fidelity="high",
            entrant_id="ent_a",
            dataset_id="ds_0",
            seed=101,
            is_retry=True,
            retry_reason=FailureClass.HARDWARE_INTERRUPT,
            estimated_duration_s=5.0,
        )

        # Single active Main Track concurrency slot guard
        with enforcer.main_track_slot("ent_a"):
            with self.assertRaises(BudgetExceededError):
                with enforcer.main_track_slot("ent_b"):
                    pass

        # Phase 1 wall-clock reservation triggers before cumulative cap is exhausted
        enforcer.record_wall_time(60.0)
        self.assertTrue(enforcer.should_stop_phase1_for_reserve(n_survivors=2))
        with self.assertRaises(BudgetExceededError):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                fidelity="high",
                entrant_id="ent_b",
                dataset_id="ds_1",
                seed=101,
                estimated_duration_s=5.0,
            )

        # Cumulative wall-clock overrun above max_wall_clock_s is rejected
        enforcer.record_wall_time(35.0)
        with self.assertRaises(BudgetExceededError):
            enforcer.authorize_attempt(
                stage=CampaignStage.CONFIRMATORY,
                fidelity="high",
                entrant_id="ent_b",
                dataset_id="ds_1",
                seed=303,
                estimated_duration_s=20.0,
            )

    def test_hardware_probe_and_24h_feasibility_regimes(self) -> None:
        from amde.arena.gc2.feasibility import model_24h_feasibility, probe_local_hardware

        hw = probe_local_hardware()
        self.assertIsInstance(hw, dict)
        self.assertGreater(int(hw["cpu"]["logical_threads"]), 0)

        rep = model_24h_feasibility(
            n_entrants=10,
            max_concurrent_main_entrants=1,
            gpu_separate_track=True,
        )
        self.assertIsInstance(rep, dict)
        self.assertEqual(rep.get("max_concurrent_main_entrants"), 1)
        self.assertTrue(rep.get("gpu_separate_track"))

        # Check startup overhead assumptions & P10/P50/P90 regimes
        serialized = json.dumps(rep).lower()
        self.assertIn("h2o", serialized)
        self.assertIn("p50", serialized)
        self.assertIn("p90", serialized)

    def test_staged_dataset_content_hash_and_path_traversal_fail_closed(self) -> None:
        import pandas as pd

        from amde.arena.gc2.datasets import serialize_dataframe_preserving_dtypes
        from amde.arena.gc2.one_day_runner import OneDayCampaignRunner
        from amde.arena.gc2.store import ObservatoryStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_id = "audit_fixture"
            staged = serialize_dataframe_preserving_dtypes(
                pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": [0, 1, 0, 1]}),
                root / ds_id,
                name="data",
            )
            metadata = {
                "dataset_id": ds_id,
                "content_sha256": staged["content_sha256"],
                "target_column": "target",
                "task_type": "binary",
                "category": "iid_classification",
            }
            runner = OneDayCampaignRunner(
                repo_root=ROOT,
                store=ObservatoryStore(root / "observatory.db"),
                staging_dir=root,
            )

            with staged["parquet_path"].open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                runner._load_staged_splits(metadata, 101, {ds_id: metadata})

            with self.assertRaisesRegex(ValueError, "escapes configured staging directory"):
                runner._load_staged_splits({**metadata, "dataset_id": "../outside"}, 101)

    def test_one_day_preflight_fails_closed_on_missing_or_blocked_gates(self) -> None:
        from amde.arena.gc2.one_day_runner import evaluate_one_day_preflight

        pf = evaluate_one_day_preflight(ROOT, mode="OFFICIAL_SANDBOXED")
        self.assertIsInstance(pf, dict)
        self.assertIn("gates", pf)
        self.assertFalse(pf.get("ready_for_official_campaign", True))

        pf_demo = evaluate_one_day_preflight(ROOT, mode="DEMO_NON_OFFICIAL")
        self.assertIsInstance(pf_demo, dict)
        self.assertIn("gates", pf_demo)
        self.assertTrue(pf_demo.get("ready_for_demo"))

    def test_cli_validate_one_day_accepts_valid_and_rejects_overlapping_configs(self) -> None:
        from amde.arena.gc2.cli import main as cli_main

        proto_path = ONE_DAY_DOCS / "protocol_one_day_2_1_0.json"
        camp_path = ONE_DAY_DOCS / "campaign_one_day.yaml"
        self.assertTrue(proto_path.is_file())
        self.assertTrue(camp_path.is_file())

        rc = cli_main(["validate-one-day", "--protocol", str(proto_path), "--campaign", str(camp_path)])
        self.assertEqual(rc, 0)

        with tempfile.TemporaryDirectory() as tmp:
            bad_camp = yaml.safe_load(camp_path.read_text(encoding="utf-8"))
            bad_camp["stages"]["stage_b_confirmatory"]["datasets"][0]["dataset_id"] = (
                bad_camp["stages"]["stage_a_screening"]["datasets"][0]["dataset_id"]
            )
            bad_camp_path = Path(tmp) / "bad_campaign.yaml"
            bad_camp_path.write_text(yaml.safe_dump(bad_camp), encoding="utf-8")
            rc_bad = cli_main(["validate-one-day", "--protocol", str(proto_path), "--campaign", str(bad_camp_path)])
            self.assertNotEqual(rc_bad, 0)


if __name__ == "__main__":
    unittest.main()
