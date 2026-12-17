"""Functional and boundary tests for GC2 protocol, 1,367 budget arithmetic, registry, and AMDE V7.1 adapter."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import jsonschema
import yaml
from sklearn.datasets import make_classification, make_regression

from amde.arena.gc2.budget import (
    BudgetExceededError,
    BudgetValidationError,
    CampaignBudgetEnforcer,
    compute_fair_budget_allocation,
    validate_campaign_budget_spec,
)
from amde.arena.gc2.protocol import CampaignStage, FailureClass, validate_protocol_spec
from amde.arena.gc2.registry import AMDEv71AutoMLAdapter, evaluate_entrant_eligibility, validate_competitor_registry


ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"


class GC2ProtocolBudgetRegistryTests(unittest.TestCase):
    """Unit tests for GC2 protocol schemas, budget arithmetic, eligibility, and optional deps."""

    def test_optional_dependency_isolation(self) -> None:
        script = (
            "import sys\n"
            "for blocked in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml'):\n"
            "    sys.modules[blocked] = None\n"
            "class BlockWeb:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        top = fullname.split('.')[0]\n"
            "        if top in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml'):\n"
            "            raise ModuleNotFoundError(f'No module named {fullname!r}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, BlockWeb())\n"
            "import amde.arena.gc2 as gc2\n"
            "from amde.arena.gc2 import adaptive, budget, cli, datasets, protocol, registry, runner, statistics, store\n"
            "assert gc2.GC2_PROTOCOL_VERSION == '2.0.0'\n"
            "try:\n"
            "    getattr(gc2, 'create_observatory_app')\n"
            "    raise AssertionError('Expected ImportError when fastapi is unavailable')\n"
            "except ImportError as exc:\n"
            "    assert 'observatory' in str(exc).lower(), str(exc)\n"
            "print('ISOLATION_OK')\n"
        )
        worker_script = (
            "import sys\n"
            "for blocked in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml', 'yaml'):\n"
            "    sys.modules[blocked] = None\n"
            "class BlockWorker:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in ('fastapi', 'uvicorn', 'starlette', 'pyarrow', 'openml', 'yaml'):\n"
            "            raise ModuleNotFoundError(f'No module named {fullname!r}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, BlockWorker())\n"
            "from amde.arena.gc2.adapters import build_gc2_adapter\n"
            "import scripts.gc2_container_worker as cw\n"
            "assert build_gc2_adapter('flaml_automl').entrant_id == 'flaml_automl'\n"
            "assert hasattr(cw, 'main')\n"
            "print('WORKER_ISOLATION_OK')\n"
        )
        env = os.environ.copy()
        src_path = str(ROOT / "src")
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("ISOLATION_OK", proc.stdout)
        proc2 = subprocess.run(
            [sys.executable, "-c", worker_script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr or proc2.stdout)
        self.assertIn("WORKER_ISOLATION_OK", proc2.stdout)

    def test_machine_readable_protocol_registry_and_reuse_matrix(self) -> None:
        proto = json.loads((GC2_DOCS / "protocol_version_draft.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_protocol_spec(proto), [])

        schema = json.loads((GC2_DOCS / "competitor_registry.schema.json").read_text(encoding="utf-8"))
        reg = json.loads((GC2_DOCS / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        summary = validate_competitor_registry(reg, schema)
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["eligible_main_track_count"], 10)
        self.assertIn("amde_v7_1_automl", summary["eligible_main_track_ids"])
        self.assertNotIn("amde_v5_classifier", summary["eligible_main_track_ids"])

        ev_schema = json.loads((GC2_DOCS / "observatory_event_schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(ev_schema)

        reuse = json.loads((GC2_DOCS / "reuse_matrix.json").read_text(encoding="utf-8"))
        self.assertEqual(len(reuse["modules"]), 11)
        total_pd = sum(m["effort_pd"] for m in reuse["modules"])
        self.assertAlmostEqual(total_pd, 150.0, places=4)
        for m in reuse["modules"]:
            self.assertEqual(
                m["reuse_pct"] + m["refactor_pct"] + m["replace_pct"] + m["build_new_pct"],
                100,
            )

    def test_campaign_1367_budget_validation_and_disjointness(self) -> None:
        spec = yaml.safe_load((GC2_DOCS / "benchmark_campaign_1367.yaml").read_text(encoding="utf-8"))
        summary = validate_campaign_budget_spec(spec)
        self.assertEqual(summary["scheduled_executions"], 1350)
        self.assertEqual(summary["contingency_reserve"], 17)
        self.assertEqual(summary["max_total_executions"], 1367)

        # Stage A/B overlap must fail
        bad_overlap = copy.deepcopy(spec)
        bad_overlap["stages"]["stage_b_confirmatory"]["datasets"][0]["dataset_id"] = (
            bad_overlap["stages"]["stage_a_screening"]["datasets"][0]["dataset_id"]
        )
        with self.assertRaisesRegex(BudgetValidationError, "disjoint"):
            validate_campaign_budget_spec(bad_overlap)

        # Exceeding 1367 cap must fail
        bad_cap = copy.deepcopy(spec)
        bad_cap["budget_cap"]["max_total_executions"] = 1368
        with self.assertRaisesRegex(BudgetValidationError, "1367"):
            validate_campaign_budget_spec(bad_cap)

        # Fair recalculation for K=10 and alternative entrant counts
        alloc_10 = compute_fair_budget_allocation(10)
        self.assertEqual(alloc_10["stage_a_datasets"], 32)
        self.assertEqual(alloc_10["stage_b_datasets"], 30)
        self.assertEqual(alloc_10["scheduled_executions"], 1350)
        self.assertEqual(alloc_10["contingency_reserve"], 17)

        alloc_8 = compute_fair_budget_allocation(8)
        self.assertEqual(alloc_8["max_total_executions"], 1367)
        self.assertEqual(alloc_8["scheduled_executions"] + alloc_8["contingency_reserve"], 1367)
        self.assertEqual(alloc_8["stage_c_executions"], 64)
        self.assertEqual(alloc_8["stage_d_executions"], 24)

        # Overlapping seeds or unknown contingency failure classes must fail
        bad_seeds = copy.deepcopy(spec)
        bad_seeds["stages"]["stage_b_confirmatory"]["seeds"] = [101, 404]
        with self.assertRaisesRegex(BudgetValidationError, "disjoint"):
            validate_campaign_budget_spec(bad_seeds)

        bad_fc = copy.deepcopy(spec)
        bad_fc["contingency_policy"]["allowed_failure_classes"].append("ARBITRARY_RERUN")
        with self.assertRaisesRegex(BudgetValidationError, "Unrecognized"):
            validate_campaign_budget_spec(bad_fc)

    def test_budget_enforcer_blocks_attempt_1368_and_forbids_model_retries(self) -> None:
        enforcer = CampaignBudgetEnforcer(max_total_executions=1367, scheduled_cap=1350, contingency_reserve=17)

        # Cannot retry an unattempted primary key
        with self.assertRaisesRegex(BudgetValidationError, "unattempted"):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id="ent_0",
                dataset_id="ds_0",
                seed=101,
                is_retry=True,
                retry_reason=FailureClass.HARDWARE_INTERRUPT,
            )

        # Consume all 1350 scheduled executions (10 entrants x 135 tasks/seeds)
        for i in range(1350):
            auth = enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id=f"ent_{i % 10}",
                dataset_id=f"ds_{(i // 10) // 2}",
                seed=101 + ((i // 10) % 2),
            )
            self.assertEqual(auth.attempt_index, i + 1)

        # 1351st primary scheduled run must be rejected
        with self.assertRaises(BudgetExceededError):
            enforcer.authorize_attempt(
                stage=CampaignStage.CONFIRMATORY,
                entrant_id="extra",
                dataset_id="ds_extra",
                seed=303,
            )

        # Model failure or timeout is forbidden from consuming contingency reserve
        for forbidden in (FailureClass.MODEL_FAILURE, FailureClass.TIMEOUT, FailureClass.BUDGET_OVERRUN):
            with self.assertRaises(BudgetValidationError):
                enforcer.authorize_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="ent_0",
                    dataset_id="ds_0",
                    seed=101,
                    is_retry=True,
                    retry_reason=forbidden,
                )

        # Valid infra interruption consumes contingency reserve up to 17
        for r in range(17):
            auth = enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id=f"ent_{r % 10}",
                dataset_id="ds_0",
                seed=101,
                is_retry=True,
                retry_reason=FailureClass.HARDWARE_INTERRUPT,
            )
            self.assertTrue(auth.is_contingency)

        self.assertEqual(enforcer.total_attempts, 1367)
        # Attempt #1368 must ALWAYS raise BudgetExceededError
        with self.assertRaises(BudgetExceededError):
            enforcer.authorize_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id="ent_0",
                dataset_id="ds_0",
                seed=101,
                is_retry=True,
                retry_reason=FailureClass.HARDWARE_INTERRUPT,
            )

    def test_equal_rules_eligibility_checks(self) -> None:
        reg = json.loads((GC2_DOCS / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        by_id = {e["entrant_id"]: e for e in reg["entrants"]}

        res_v5 = evaluate_entrant_eligibility(by_id["amde_v5_classifier"])
        self.assertFalse(res_v5["computed_eligible_main_track"])

        res_h2o_sec = evaluate_entrant_eligibility(by_id["h2o_secure_3_48"])
        self.assertFalse(res_h2o_sec["computed_eligible_main_track"])

        res_v71 = evaluate_entrant_eligibility(by_id["amde_v7_1_automl"])
        self.assertTrue(res_v71["computed_eligible_main_track"])

    def test_amde_v7_1_adapter_runs_classification_and_regression(self) -> None:
        adapter = AMDEv71AutoMLAdapter()

        Xc, yc = make_classification(n_samples=120, n_features=8, n_informative=5, random_state=7)
        res_cls = adapter.run_task(
            X_train=Xc[:80],
            y_train=yc[:80],
            X_val=Xc[80:100],
            y_val=yc[80:100],
            X_test=Xc[100:],
            task_type="binary",
            seed=11,
            time_budget_s=14.0,
            max_evals=5,
            max_workers=1,
            budget_protocol="evaluation_budget",
        )
        self.assertEqual(res_cls.status, "ok", res_cls.error)
        self.assertGreaterEqual(res_cls.eval_trials, 1)
        self.assertIsNotNone(res_cls.y_test_pred)
        self.assertEqual(len(res_cls.y_test_pred), 20)
        self.assertIsNotNone(res_cls.y_test_proba)
        self.assertEqual(res_cls.y_test_proba.shape, (20, 2))
        self.assertGreater(res_cls.peak_rss_mb, 0.0)

        Xr, yr = make_regression(n_samples=120, n_features=8, n_informative=5, noise=2.0, random_state=9)
        res_reg = adapter.run_task(
            X_train=Xr[:80],
            y_train=yr[:80],
            X_val=Xr[80:100],
            y_val=yr[80:100],
            X_test=Xr[100:],
            task_type="regression",
            seed=11,
            time_budget_s=4.0,
            max_evals=3,
            max_workers=1,
        )
        self.assertEqual(res_reg.status, "ok", res_reg.error)
        self.assertIsNotNone(res_reg.y_test_pred)
        self.assertEqual(len(res_reg.y_test_pred), 20)


if __name__ == "__main__":
    unittest.main()
