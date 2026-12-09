"""Statistical inference, scoring normalization, ranking, and leakage-audit tests."""

from __future__ import annotations

import unittest

import numpy as np

from amde.arena.datasets.leakage_audit import audit_split_leakage
from amde.arena.datasets.registry import build_smoke_automl_suite
from amde.arena.datasets.splits import ArenaSplit, build_disjoint_split
from amde.arena.scoring.metrics import evaluate_predictions
from amde.arena.scoring.normalization import normalize_task_scores
from amde.arena.scoring.ranking import compute_task_ranks_and_elo
from amde.arena.statistics.report import build_statistical_audit


class ArenaStatisticsAndScoringTests(unittest.TestCase):
    def test_evaluate_predictions_classification_and_regression(self) -> None:
        m_bin = evaluate_predictions(
            task_type="binary",
            y_true=np.array([0, 0, 1, 1]),
            y_pred=np.array([0, 0, 1, 1]),
            y_proba=np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]),
        )
        self.assertAlmostEqual(m_bin["roc_auc"], 1.0, places=6)

        m_reg = evaluate_predictions(
            task_type="regression",
            y_true=np.array([1.0, 2.0, 3.0, 4.0]),
            y_pred=np.array([1.0, 2.0, 3.0, 4.0]),
        )
        self.assertAlmostEqual(m_reg["rmse"], 0.0, places=6)

    def test_normalization_and_failed_entrant_ranking(self) -> None:
        records = [
            {"entrant_id": "a", "task_id": "t1", "status": "ok", "score": 0.9},
            {"entrant_id": "b", "task_id": "t1", "status": "ok", "score": 0.7},
            {"entrant_id": "c", "task_id": "t1", "status": "failed", "score": None},
            {"entrant_id": "a", "task_id": "t2", "status": "ok", "score": 0.8},
            {"entrant_id": "b", "task_id": "t2", "status": "ok", "score": 0.8},
            {"entrant_id": "c", "task_id": "t2", "status": "ok", "score": 0.4},
        ]
        normed = normalize_task_scores(records)
        by_key = {(r["entrant_id"], r["task_id"]): r for r in normed}
        self.assertAlmostEqual(by_key[("a", "t1")]["normalized_score"], 1.0)
        self.assertAlmostEqual(by_key[("c", "t1")]["normalized_score"], 0.0)
        self.assertAlmostEqual(by_key[("c", "t1")]["normalized_regret"], 1.0)

        rk = compute_task_ranks_and_elo(normed, score_key="normalized_score")
        standings = {row["entrant_id"]: row for row in rk["ranking"]}
        self.assertLess(standings["a"]["mean_rank"], standings["c"]["mean_rank"])
        self.assertEqual(standings["c"]["failures"], 1)

    def test_single_seed_significance_invalid_and_multiseed_holm(self) -> None:
        records = []
        for idx in range(8):
            records.append({"entrant_id": "cand", "task_id": f"t{idx}", "status": "ok", "score": 0.85})
            records.append({"entrant_id": "ref", "task_id": f"t{idx}", "status": "ok", "score": 0.55})
            records.append({"entrant_id": "other", "task_id": f"t{idx}", "status": "ok", "score": 0.60})

        s1 = build_statistical_audit(records, reference_entrant="ref", n_seeds=1)
        self.assertFalse(s1["significance_valid"])
        self.assertFalse(s1["pairwise_vs_reference"]["cand"]["significance_valid"])

        s5 = build_statistical_audit(records, reference_entrant="ref", n_seeds=5)
        self.assertTrue(s5["significance_valid"])
        self.assertIn("p_adjusted", s5["pairwise_vs_reference"]["cand"])
        self.assertTrue(s5["pairwise_vs_reference"]["cand"]["significant"])

    def test_no_task_seed_pseudoreplication_collapses_seeds_per_task_unit(self) -> None:
        # 4 tasks x 5 seeds = 20 observations, but only 4 independent task units -> n_units must be 4 (< 6 -> insufficient)
        records = []
        for t in range(4):
            for s in (11, 23, 37, 53, 71):
                records.append({"entrant_id": "cand", "task_id": f"smoke_seed{s}", "ood_task": f"task_{t}", "seed": s, "status": "ok", "score": 0.9})
                records.append({"entrant_id": "ref", "task_id": f"smoke_seed{s}", "ood_task": f"task_{t}", "seed": s, "status": "ok", "score": 0.6})
        audit = build_statistical_audit(records, reference_entrant="ref", n_seeds=5, unit_key="ood_task")
        pair = audit["pairwise_vs_reference"]["cand"]
        self.assertEqual(pair["n_units"], 4)
        self.assertFalse(pair["significant"])

        # With 6 independent tasks x 2 seeds -> n_units must be 6 (never 12)
        records6 = []
        for t in range(6):
            for s in (11, 23):
                records6.append({"entrant_id": "cand", "task_id": f"full_seed{s}", "ood_task": f"task_{t}", "seed": s, "status": "ok", "score": 0.9})
                records6.append({"entrant_id": "ref", "task_id": f"full_seed{s}", "ood_task": f"task_{t}", "seed": s, "status": "ok", "score": 0.5})
        audit6 = build_statistical_audit(records6, reference_entrant="ref", n_seeds=2, unit_key="ood_task")
        self.assertEqual(audit6["pairwise_vs_reference"]["cand"]["n_units"], 6)

    def test_smoke_splits_pass_and_injected_leakage_is_detected(self) -> None:
        for ds in build_smoke_automl_suite():
            sp = build_disjoint_split(
                ds.X,
                ds.y,
                task_type=ds.task_type,
                split_kind=ds.split_kind,
                seed=11,
                groups=ds.groups,
                timestamps=ds.timestamps,
            )
            audit = audit_split_leakage(ds.X, sp)
            self.assertTrue(audit.passed, f"{ds.dataset_id} failed leakage audit: {audit.violations}")

        # Duplicate row across train & test must fail leakage check
        X_dup = np.vstack([np.ones((6, 4)), np.zeros((6, 4))])
        sp_bad = ArenaSplit(
            split_kind="iid",
            seed=11,
            train_idx=np.array([0, 1, 6, 7]),
            val_idx=np.array([8, 9]),
            test_idx=np.array([2, 10]),  # row 2 duplicates row 0 in train
        )
        bad_audit = audit_split_leakage(X_dup, sp_bad)
        self.assertFalse(bad_audit.passed)
        self.assertTrue(any("Duplicate" in v for v in bad_audit.violations))


if __name__ == "__main__":
    unittest.main()
