"""Unit tests for Phase 6 Confirmatory OOD Suite C1..C8 and ConfirmatoryOODGuard."""

from __future__ import annotations

import unittest

from amde.v6.benchmarks import (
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


if __name__ == "__main__":
    unittest.main()
