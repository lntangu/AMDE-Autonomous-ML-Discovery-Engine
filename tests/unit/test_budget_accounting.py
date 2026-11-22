"""Unit tests for Remediation C: Compute-Budget Accounting & Phase Tracking in AMDE."""

import time
import unittest
import numpy as np
from sklearn.datasets import load_iris

from amde.wrapper import AMDEClassifier


class TestBudgetAccounting(unittest.TestCase):
    """Verifies that AMDE strictly accounts for execution phases, wall-clock time, and deadlines."""

    def setUp(self):
        X, y = load_iris(return_X_y=True)
        self.X, self.y = X, y

    def test_budget_ledger_schema_and_contents(self):
        clf = AMDEClassifier(time_budget=5, max_evaluations=3, seed=42)
        clf.fit(self.X, self.y)

        self.assertTrue(hasattr(clf, "budget_ledger_"))
        ledger = clf.budget_ledger_

        required_keys = [
            "total_budget_s",
            "effective_search_budget_s",
            "start_timestamp_iso",
            "end_timestamp_iso",
            "total_wallclock_duration_s",
            "phases",
            "evaluations_completed",
            "evaluations_timed_out",
            "evaluations_failed",
            "budget_exceeded",
        ]
        for k in required_keys:
            self.assertIn(k, ledger, f"Missing key in budget_ledger_: {k}")

        self.assertFalse(ledger["budget_exceeded"])
        self.assertTrue(clf.budget_respected_)

        # Verify phase breakdown
        phases = ledger["phases"]
        expected_phases = [
            "initialization",
            "data_preparation",
            "preprocessing",
            "hyperparameter_search",
            "ensemble_stacking",
            "model_fitting",
            "finalization",
        ]
        for p in expected_phases:
            self.assertIn(p, phases, f"Missing phase in budget_ledger_['phases']: {p}")
            self.assertGreaterEqual(phases[p], 0.0)

        # Check that sum of phases is close to total wallclock duration
        phase_sum = sum(phases.values())
        self.assertAlmostEqual(phase_sum, ledger["total_wallclock_duration_s"], delta=0.5)

    def test_validation_split_info_attached(self):
        clf = AMDEClassifier(time_budget=4, max_evaluations=2, seed=42)
        clf.fit(self.X, self.y)

        self.assertTrue(hasattr(clf, "validation_split_info_"))
        split_info = clf.validation_split_info_
        self.assertIn("train_groups_count", split_info)
        self.assertIn("val_groups_count", split_info)
        self.assertIn("cross_partition_overlap_count", split_info)
        self.assertEqual(split_info["cross_partition_overlap_count"], 0)

    def test_external_deadline_enforcement(self):
        # Set an external deadline of 3.0 seconds from now
        t0 = time.monotonic()
        deadline = t0 + 3.0

        clf = AMDEClassifier(
            time_budget=30,  # nominal budget large
            external_deadline_s=deadline,  # external deadline tight
            seed=42,
        )
        clf.fit(self.X, self.y)
        elapsed = time.monotonic() - t0

        # Must finish within deadline (with reasonable OS scheduling margin)
        self.assertLess(elapsed, 4.5, f"Execution overran external deadline: {elapsed}s > 4.5s")
        self.assertTrue(clf.is_fitted_)
        self.assertIn("hyperparameter_search", clf.budget_ledger_["phases"])


if __name__ == "__main__":
    unittest.main()
