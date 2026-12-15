"""Black-box acceptance tests for GC2 One-Day protocol, contextual intelligence, and multi-fidelity racing."""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
import unittest
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
ONE_DAY_DOCS = ROOT / "docs" / "championship" / "one-day"
GC2_SRC = ROOT / "src" / "amde" / "arena" / "gc2"


class GC2OneDayProtocolAndContextTests(unittest.TestCase):
    """Acceptance tests for SPEC.md §§1.2, 2.1, 2.2, 3.1(1-3), and 7.2(1-3)."""

    def test_gc2_2_0_0_immutability_preserved(self) -> None:
        import amde.arena.gc2 as gc2

        self.assertEqual(gc2.GC2_PROTOCOL_VERSION, "2.0.0")
        self.assertEqual(gc2.MAX_CAMPAIGN_EXECUTIONS, 1367)

    def test_one_day_protocol_constants_enums_and_budgets(self) -> None:
        from amde.arena.gc2.one_day_protocol import (
            GC2_ONE_DAY_MISSION_ID,
            GC2_ONE_DAY_PROTOCOL_VERSION,
            ONE_DAY_ALPHA_CONF,
            ONE_DAY_ALPHA_ELIM,
            ONE_DAY_COMPOSITE_WEIGHTS,
            ONE_DAY_FIDELITY_BUDGETS_S,
            ONE_DAY_FWER_ALPHA,
            ONE_DAY_MAX_WALL_CLOCK_S,
            ONE_DAY_MIN_COMPLETION_RATE,
            ONE_DAY_MIN_PAIRED_COVERAGE,
            ONE_DAY_ROPE_DELTA,
            FidelityLevel,
            OneDayVerdict,
        )

        self.assertEqual(GC2_ONE_DAY_PROTOCOL_VERSION, "2.1.0-one-day")
        self.assertEqual(GC2_ONE_DAY_MISSION_ID, "AMDE-GC2-ONE-DAY-001")
        self.assertEqual(ONE_DAY_MAX_WALL_CLOCK_S, 86400.0)
        self.assertAlmostEqual(ONE_DAY_FWER_ALPHA, 0.01, places=9)
        self.assertAlmostEqual(ONE_DAY_ALPHA_ELIM, 0.005, places=9)
        self.assertAlmostEqual(ONE_DAY_ALPHA_CONF, 0.005, places=9)
        self.assertAlmostEqual(ONE_DAY_ALPHA_ELIM + ONE_DAY_ALPHA_CONF, ONE_DAY_FWER_ALPHA, places=9)
        self.assertAlmostEqual(ONE_DAY_ROPE_DELTA, 0.01, places=9)
        self.assertAlmostEqual(ONE_DAY_MIN_COMPLETION_RATE, 0.75, places=9)
        self.assertAlmostEqual(ONE_DAY_MIN_PAIRED_COVERAGE, 0.75, places=9)

        expected_weights = {
            "predictive_quality": 0.45,
            "generalization": 0.20,
            "reliability": 0.15,
            "robustness": 0.10,
            "compute_efficiency": 0.10,
        }
        self.assertEqual(dict(ONE_DAY_COMPOSITE_WEIGHTS), expected_weights)
        self.assertAlmostEqual(sum(ONE_DAY_COMPOSITE_WEIGHTS.values()), 1.0, places=9)

        self.assertTrue(issubclass(OneDayVerdict, str))
        self.assertTrue(issubclass(OneDayVerdict, Enum))
        self.assertEqual(
            {v.value for v in OneDayVerdict},
            {"CERTIFIED_WINNER", "VERIFIED_TIE", "INCONCLUSIVE", "FAILED_INTEGRITY"},
        )

        self.assertTrue(issubclass(FidelityLevel, str))
        self.assertTrue(issubclass(FidelityLevel, Enum))
        self.assertEqual({f.value for f in FidelityLevel}, {"low", "medium", "high"})

        expected_budgets = {
            "low": {"small": 20.0, "medium": 30.0, "large": 45.0},
            "medium": {"small": 40.0, "medium": 80.0, "large": 135.0},
            "high": {"small": 60.0, "medium": 180.0, "large": 300.0},
        }
        for level, tiers in expected_budgets.items():
            self.assertIn(level, ONE_DAY_FIDELITY_BUDGETS_S)
            for tier, sec in tiers.items():
                self.assertEqual(float(ONE_DAY_FIDELITY_BUDGETS_S[level][tier]), sec)

    def test_one_day_protocol_and_campaign_configs_validate_and_reject_violations(self) -> None:
        from amde.arena.gc2.one_day_protocol import (
            validate_one_day_campaign_spec,
            validate_one_day_protocol_spec,
        )

        proto_path = ONE_DAY_DOCS / "protocol_one_day_2_1_0.json"
        camp_path = ONE_DAY_DOCS / "campaign_one_day.yaml"
        self.assertTrue(proto_path.is_file(), f"Missing {proto_path}")
        self.assertTrue(camp_path.is_file(), f"Missing {camp_path}")

        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        self.assertEqual(validate_one_day_protocol_spec(proto), [])

        camp = yaml.safe_load(camp_path.read_text(encoding="utf-8"))
        summary = validate_one_day_campaign_spec(camp)
        self.assertIsInstance(summary, dict)

        # Negative protocol mutations (table-driven)
        bad_proto_cases = [
            ("wrong_version", lambda d: d.__setitem__("protocol_version", "2.0.0")),
            ("weights_not_one", lambda d: d["composite_weights"].__setitem__("robustness", 0.25)),
            (
                "alpha_exceeds_fwer",
                lambda d: (
                    d["statistical_thresholds"].__setitem__("alpha_elim", 0.008)
                    if "statistical_thresholds" in d
                    else d.__setitem__("alpha_elim", 0.008)
                ),
            ),
        ]
        for label, mutator in bad_proto_cases:
            with self.subTest(protocol_case=label):
                bad = copy.deepcopy(proto)
                mutator(bad)
                if label == "alpha_exceeds_fwer":
                    if "alpha_elim" in bad:
                        bad["alpha_elim"] = 0.008
                    if "statistical_thresholds" in bad and isinstance(bad["statistical_thresholds"], dict):
                        bad["statistical_thresholds"]["alpha_elim"] = 0.008
                errs = validate_one_day_protocol_spec(bad)
                self.assertGreater(len(errs), 0, f"Expected protocol validation errors for {label}")

        # Negative campaign mutations (table-driven)
        stage_a_ds0 = camp["stages"]["stage_a_screening"]["datasets"][0]
        bad_camp_cases = [
            ("overlap_dataset_id", lambda c: c["stages"]["stage_b_confirmatory"]["datasets"][0].__setitem__("dataset_id", stage_a_ds0["dataset_id"])),
            ("overlap_external_id", lambda c: c["stages"]["stage_b_confirmatory"]["datasets"][0].__setitem__("external_id", stage_a_ds0["external_id"])),
            ("overlap_openml_data_id", lambda c: c["stages"]["stage_b_confirmatory"]["datasets"][0].__setitem__("openml_data_id", stage_a_ds0["openml_data_id"])),
            ("overlap_family_key", lambda c: c["stages"]["stage_b_confirmatory"]["datasets"][0].__setitem__("dataset_family_key", stage_a_ds0["dataset_family_key"])),
            ("overlap_seeds", lambda c: c["stages"]["stage_b_confirmatory"].__setitem__("seeds", list(camp["stages"]["stage_a_screening"]["seeds"]))),
        ]
        for label, mutator in bad_camp_cases:
            with self.subTest(campaign_case=label):
                bad = copy.deepcopy(camp)
                mutator(bad)
                with self.assertRaises(Exception):
                    validate_one_day_campaign_spec(bad)

        # Concurrency & GPU track isolation checks
        bad_conc = copy.deepcopy(camp)
        if "max_concurrent_main_entrants" in bad_conc:
            bad_conc["max_concurrent_main_entrants"] = 2
        elif isinstance(bad_conc.get("execution_policy"), dict):
            bad_conc["execution_policy"]["max_concurrent_main_entrants"] = 2
        else:
            bad_conc["max_concurrent_main_entrants"] = 2
        with self.assertRaises(Exception):
            validate_one_day_campaign_spec(bad_conc)

        bad_gpu = copy.deepcopy(camp)
        if "gpu_separate_track" in bad_gpu:
            bad_gpu["gpu_separate_track"] = False
        elif isinstance(bad_gpu.get("execution_policy"), dict):
            bad_gpu["execution_policy"]["gpu_separate_track"] = False
        else:
            bad_gpu["gpu_separate_track"] = False
        with self.assertRaises(Exception):
            validate_one_day_campaign_spec(bad_gpu)

    def test_lazy_imports_and_python_310_compatibility_hygiene(self) -> None:
        m1_modules = (
            "one_day_protocol",
            "contextual",
            "multifidelity",
        )
        # 1. Static AST check: Python 3.10+ compatibility (no StrEnum, no datetime.UTC, uses future annotations)
        for mod_name in m1_modules:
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

        # 2. Subprocess isolation check: `import amde.arena.gc2` and M1 modules work cleanly
        #    when optional web/data deps are unavailable and do not eagerly load One-Day modules.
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
            "from amde.arena.gc2 import one_day_protocol, contextual, multifidelity\n"
            "assert one_day_protocol.GC2_ONE_DAY_PROTOCOL_VERSION == '2.1.0-one-day'\n"
            "assert hasattr(contextual, 'extract_training_context')\n"
            "assert hasattr(multifidelity, 'MultiFidelityRacer')\n"
            "print('M1_ISOLATION_OK')\n"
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
        self.assertIn("M1_ISOLATION_OK", proc.stdout)

    def test_contextual_training_feature_extraction_and_leakage_guard(self) -> None:
        from amde.arena.gc2.contextual import LeakageViolationError, extract_training_context

        rng = np.random.default_rng(42)
        X_train = pd.DataFrame(
            {
                "num_a": rng.normal(size=80),
                "num_b": np.where(np.arange(80) % 10 == 0, np.nan, rng.uniform(size=80)),
                "cat_c": pd.Series(["x", "y", "z", "x"] * 20, dtype="category"),
            }
        )
        y_train = np.array([0] * 60 + [1] * 20)

        ctx = extract_training_context(
            X_train,
            y_train,
            dataset_id="oml_test_ds",
            task_type="binary",
            category="iid_classification",
            budget_tier="small",
            stage="stage_a_screening",
        )
        expected_keys = (
            "n_train_rows",
            "n_features",
            "log10_cells",
            "numeric_ratio",
            "categorical_ratio",
            "missing_rate",
            "n_classes",
            "class_imbalance_ratio",
            "target_dispersion",
            "train_duplicate_rate",
            "max_train_feature_target_corr",
            "context_difficulty_score",
        )
        for key in expected_keys:
            self.assertIn(key, ctx, msg=f"Missing context key: {key}")
        self.assertEqual(ctx["n_train_rows"], 80)
        self.assertEqual(ctx["n_features"], 3)
        self.assertEqual(ctx["n_classes"], 2)
        self.assertGreater(ctx["missing_rate"], 0.0)
        self.assertGreater(ctx["numeric_ratio"], 0.5)
        self.assertGreater(ctx["categorical_ratio"], 0.0)

        # Fail-closed leakage guards (table-driven)
        forbidden_cases = [
            {"X_test": X_train.iloc[:5]},
            {"y_test": y_train[:5]},
            {"stage": "stage_b_confirmatory"},
            {"confirmatory_scores": [0.8, 0.9]},
        ]
        for extra_kwargs in forbidden_cases:
            with self.subTest(forbidden=list(extra_kwargs.keys())):
                call_kwargs = {
                    "dataset_id": "oml_test_ds",
                    "task_type": "binary",
                    "category": "iid_classification",
                    "budget_tier": "small",
                    "stage": "stage_a_screening",
                }
                call_kwargs.update(extra_kwargs)
                with self.assertRaises(LeakageViolationError):
                    extract_training_context(X_train, y_train, **call_kwargs)

    def test_contextual_scheduler_stratified_non_adaptive_ordering(self) -> None:
        from amde.arena.gc2.contextual import ContextualDatasetScheduler

        categories = [
            "iid_classification",
            "iid_regression",
            "temporal_generalization",
            "grouped_generalization",
            "distribution_shift",
        ]
        tiers = ["small", "medium", "large"]
        datasets = []
        idx = 0
        for cat in categories:
            for tier in tiers:
                for rep in range(2):
                    datasets.append(
                        {
                            "dataset_id": f"ds_{idx:02d}_{cat}_{tier}_{rep}",
                            "category": cat,
                            "budget_tier": tier,
                        }
                    )
                    idx += 1

        sched = ContextualDatasetScheduler()
        order1 = sched.plan_stratified_order(datasets, campaign_id="camp_a", stage="stage_b_confirmatory")
        order2 = sched.plan_stratified_order(list(reversed(datasets)), campaign_id="camp_a", stage="stage_b_confirmatory")

        self.assertEqual([d["dataset_id"] for d in order1], [d["dataset_id"] for d in order2])
        self.assertEqual({d["dataset_id"] for d in order1}, {d["dataset_id"] for d in datasets})

        # Early prefix (first 12 datasets) must balance categories AND size tiers (never small->medium->large)
        prefix_12 = order1[:12]
        self.assertGreaterEqual(len({d["category"] for d in prefix_12}), 4)
        self.assertEqual({d["budget_tier"] for d in prefix_12}, {"small", "medium", "large"})

    def test_multifidelity_calibration_and_no_early_skill_elimination(self) -> None:
        from amde.arena.gc2.multifidelity import MultiFidelityRacer, calibrate_fidelity_transfer

        low_good = [0.10 + 0.05 * i for i in range(15)]
        high_good = [0.15 + 0.052 * i for i in range(15)]
        cal_ok = calibrate_fidelity_transfer(
            low_good,
            high_good,
            source_fidelity="low",
            target_fidelity="high",
            min_pairs=12,
            min_spearman_rho=0.60,
        )
        self.assertTrue(cal_ok.calibration_passed)
        self.assertGreaterEqual(cal_ok.spearman_rho, 0.90)
        self.assertEqual(cal_ok.n_pairs, 15)

        # Uncorrelated low vs high must fail calibration gate
        rng = np.random.default_rng(7)
        low_bad = list(np.linspace(0.1, 0.9, 14))
        high_bad = list(rng.permutation(low_bad))
        # Ensure Spearman rho < 0.60 deterministically
        high_bad = [low_bad[i] if i % 2 == 0 else low_bad[-1 - i] for i in range(14)]
        cal_fail = calibrate_fidelity_transfer(
            low_bad,
            high_bad,
            source_fidelity="low",
            target_fidelity="high",
            min_pairs=12,
            min_spearman_rho=0.60,
        )
        self.assertFalse(cal_fail.calibration_passed)

        # Insufficient pairs (< 12) must fail calibration gate
        cal_short = calibrate_fidelity_transfer(low_good[:8], high_good[:8], source_fidelity="low", target_fidelity="high")
        self.assertFalse(cal_short.calibration_passed)

        # MultiFidelityRacer must NEVER eliminate arms on low or medium fidelity skill
        entrants = ["arm_a", "arm_b", "arm_c"]
        racer = MultiFidelityRacer(campaign_id="camp_1")
        self.assertFalse(racer.can_eliminate_on_skill("low"))
        self.assertFalse(racer.can_eliminate_on_skill("medium"))
        self.assertTrue(racer.can_eliminate_on_skill("high"))
        self.assertGreaterEqual(racer.get_hard_wall_grace_s("h2o_automl_oss", "low"), 75.0)
        self.assertGreaterEqual(racer.get_hard_wall_grace_s("fedot_automl", "low"), 75.0)

        for ds_i in range(15):
            racer.record_observation(entrant_id="arm_a", dataset_id=f"d_{ds_i}", fidelity="low", skill_score=0.95)
            racer.record_observation(entrant_id="arm_b", dataset_id=f"d_{ds_i}", fidelity="low", skill_score=0.10)
            racer.record_observation(entrant_id="arm_c", dataset_id=f"d_{ds_i}", fidelity="low", skill_score=0.50)

        promo_low = racer.promote_candidates(entrants, from_fidelity="low", dataset_id="d_0", calibration=cal_ok)
        self.assertEqual(promo_low["eliminated_entrants"], [])
        self.assertFalse(promo_low["skill_elimination_permitted"])
        self.assertEqual(set(promo_low["prioritized_entrants"]), set(entrants))

        # Prioritization order uses calibrated ranking when calibration_passed=True,
        # and falls back cleanly when calibration_passed=False
        prio_cal = racer.prioritize_entrants(
            entrants,
            target_fidelity="high",
            source_fidelity="low",
            dataset_id="d_0",
            calibration=cal_ok,
        )
        self.assertEqual(prio_cal[0], "arm_a")
        self.assertEqual(prio_cal[-1], "arm_b")
        self.assertEqual(set(prio_cal), set(entrants))

        prio_uncal = racer.prioritize_entrants(
            entrants,
            target_fidelity="high",
            source_fidelity="low",
            dataset_id="d_0",
            calibration=cal_fail,
        )
        self.assertEqual(set(prio_uncal), set(entrants))


if __name__ == "__main__":
    unittest.main()
