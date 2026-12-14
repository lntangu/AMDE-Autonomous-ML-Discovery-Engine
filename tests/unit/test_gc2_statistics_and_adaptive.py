"""Scientific statistics, scale-invariance, Bradley-Terry order-invariance, and adaptive fairness tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import yaml

from amde.arena.gc2.adaptive import AdaptiveBenchmarkController
from amde.arena.gc2.protocol import CampaignStage, GC2Verdict
from amde.arena.gc2.statistics import (
    compute_bradley_terry_mle,
    compute_gc2_leaderboards_and_verdict,
    evaluate_gc2_predictions,
)


ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"


class GC2StatisticsAndAdaptiveTests(unittest.TestCase):
    """Unit tests for GC2 metrics, Bradley-Terry MLE, 6-state verdicts, and adaptive fairness."""

    def test_metrics_scale_invariance_and_no_probability_substitution(self) -> None:
        y_train = np.array([10.0, 20.0, 30.0, 40.0])
        y_true = np.array([12.0, 22.0, 28.0, 42.0])
        y_pred = np.array([13.0, 21.0, 30.0, 40.0])

        m1 = evaluate_gc2_predictions(task_type="regression", y_true=y_true, y_pred=y_pred, y_train=y_train)
        m2 = evaluate_gc2_predictions(
            task_type="regression",
            y_true=y_true * 10000.0,
            y_pred=y_pred * 10000.0,
            y_train=y_train * 10000.0,
        )
        self.assertAlmostEqual(m1["norm_rmse_skill"], m2["norm_rmse_skill"], places=6)
        self.assertAlmostEqual(m1["r2"], m2["r2"], places=6)

        # Zero-variance constant target edge case
        m_const = evaluate_gc2_predictions(
            task_type="regression",
            y_true=np.array([5.0, 5.0, 5.0]),
            y_pred=np.array([5.0, 5.0, 5.0]),
            y_train=np.array([5.0, 5.0, 5.0]),
        )
        self.assertEqual(m_const["norm_rmse_skill"], 1.0)

        # Strict no-substitution when roc_auc requested without y_proba
        m_noproba = evaluate_gc2_predictions(
            task_type="binary",
            y_true=np.array([0, 1, 0, 1]),
            y_pred=np.array([0, 1, 0, 1]),
            y_proba=None,
            primary_metric="roc_auc",
        )
        self.assertEqual(m_noproba["status"], "missing_probabilities")
        self.assertIsNone(m_noproba["primary_score"])

        # pr_auc and neg_log_loss metrics
        m_pr = evaluate_gc2_predictions(
            task_type="binary",
            y_true=np.array([0, 0, 1, 1]),
            y_pred=np.array([0, 0, 1, 1]),
            y_proba=np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]),
            primary_metric="pr_auc",
        )
        self.assertEqual(m_pr["status"], "ok")
        self.assertAlmostEqual(m_pr["primary_score"], 1.0, places=6)

        m_nll = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=np.array([0, 1, 2]),
            y_pred=np.array([0, 1, 2]),
            y_proba=np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
            primary_metric="neg_log_loss",
        )
        self.assertEqual(m_nll["status"], "ok")
        self.assertLess(m_nll["primary_score"], 0.0)

    def test_bradley_terry_mle_is_order_invariant(self) -> None:
        w1 = {
            "a": {"b": 8.0, "c": 9.0, "d": 10.0},
            "b": {"a": 2.0, "c": 7.0, "d": 8.0},
            "c": {"a": 1.0, "b": 3.0, "d": 6.0},
            "d": {"a": 0.0, "b": 2.0, "c": 4.0},
        }
        w2 = {k: w1[k] for k in ["d", "b", "a", "c"]}
        r1 = compute_bradley_terry_mle(w1)
        r2 = compute_bradley_terry_mle(w2)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["a"], r1["b"])
        self.assertGreater(r1["b"], r1["c"])
        self.assertGreater(r1["c"], r1["d"])

    def test_verdict_logic_all_six_outcomes_and_anti_survival_bias(self) -> None:
        # 1. INVALIDATED on leakage failure
        inv = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": "a", "dataset_id": "d1", "task_type": "binary", "seed": 1, "status": "ok", "score": 0.9, "leakage_audit_passed": False},
                {"entrant_id": "b", "dataset_id": "d1", "task_type": "binary", "seed": 1, "status": "ok", "score": 0.8},
            ]
        )
        self.assertEqual(inv["verdict"], GC2Verdict.INVALIDATED.value)

        # 2. NOT_ELIGIBLE when < 2 eligible entrants
        ne = compute_gc2_leaderboards_and_verdict(
            [{"entrant_id": "a", "dataset_id": "d1", "task_type": "binary", "seed": 1, "status": "ok", "score": 0.9}],
            eligible_entrants=["a"],
        )
        self.assertEqual(ne["verdict"], GC2Verdict.NOT_ELIGIBLE.value)

        # 3. INCOMPLETE on 1 dataset even with 5 seeds (no pseudoreplication)
        inc = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": ent, "dataset_id": "d1", "task_type": "binary", "seed": s, "status": "ok", "score": 0.9 if ent == "a" else 0.5}
                for ent in ("a", "b")
                for s in (1, 2, 3, 4, 5)
            ]
        )
        self.assertEqual(inc["verdict"], GC2Verdict.INCOMPLETE.value)

        # 4. VERIFIED_WINNER across 10 datasets x 2 seeds with clear margin
        win_recs = []
        for ds_i in range(10):
            for s in (101, 202):
                win_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.92})
                win_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.72})
        win = compute_gc2_leaderboards_and_verdict(win_recs, bootstrap_reps=400)
        self.assertEqual(win["verdict"], GC2Verdict.VERIFIED_WINNER.value)
        self.assertEqual(win["leader"], "a")
        self.assertEqual(len(win["leaderboards"]), 8)

        # 5. VERIFIED_TIE within ROPE (non-identical scores anchored against a 3rd baseline)
        tie_recs = []
        for ds_i in range(8):
            for s in (101, 202):
                tie_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.851 if ds_i % 2 == 0 else 0.850})
                tie_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.850 if ds_i % 2 == 0 else 0.851})
                tie_recs.append({"entrant_id": "c_anchor", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.500})
        tie = compute_gc2_leaderboards_and_verdict(tie_recs, bootstrap_reps=400)
        self.assertEqual(tie["verdict"], GC2Verdict.VERIFIED_TIE.value)
        self.assertIsNone(tie["leaderboards"]["overall_complete_automl"][0]["components"]["robustness"])

        # 5b. Stage A screening alone must NEVER declare VERIFIED_WINNER
        sa_recs = [
            {"entrant_id": ent, "dataset_id": f"ds_{ds_i}", "stage": "stage_a_screening", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95 if ent == "a" else 0.55}
            for ds_i in range(8)
            for s in (101, 202)
            for ent in ("a", "b")
        ]
        sa_only = compute_gc2_leaderboards_and_verdict(sa_recs, bootstrap_reps=400)
        self.assertEqual(sa_only["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(sa_only.get("exploratory_only"))

        # 5c. Failure floor strictly below lowest valid score 0.0
        floor_recs = [
            {"entrant_id": "strong", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.91}
            for ds_i in range(4) for s in (101, 202)
        ] + [
            {"entrant_id": "valid_ok", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.89}
            for ds_i in range(4) for s in (101, 202)
        ] + [
            {"entrant_id": "crasher", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "failed", "score": None}
            for ds_i in range(4) for s in (101, 202)
        ]
        fl_res = compute_gc2_leaderboards_and_verdict(floor_recs, min_completion_rate=0.0, bootstrap_reps=400)
        pq_rows = {r["entrant_id"]: r for r in fl_res["leaderboards"]["predictive_quality"]}
        self.assertGreater(pq_rows["valid_ok"]["mean_score"], pq_rows["crasher"]["mean_score"])
        self.assertLess(pq_rows["valid_ok"]["mean_rank"], pq_rows["crasher"]["mean_rank"])
        self.assertGreater(pq_rows["valid_ok"]["bradley_terry_rating"], pq_rows["crasher"]["bradley_terry_rating"])

        # 5d. Stage C-only runs must never declare VERIFIED_WINNER
        sc_only = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": ent, "dataset_id": f"cond_{i}", "stage": "stage_c_robustness", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95 if ent == "a" else 0.55}
                for i in range(8) for s in (101, 202) for ent in ("a", "b")
            ],
            bootstrap_reps=400,
        )
        self.assertEqual(sc_only["verdict"], GC2Verdict.INCOMPLETE.value)

        # 6. INCONCLUSIVE when leader wins 4/6 datasets (p_adj > 0.05)
        inc_recs = []
        for ds_i in range(6):
            for s in (101, 202):
                sa = 0.90 if ds_i < 4 else 0.70
                sb = 0.70 if ds_i < 4 else 0.88
                inc_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": sa})
                inc_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": sb})
        inconc = compute_gc2_leaderboards_and_verdict(inc_recs, bootstrap_reps=400)
        self.assertEqual(inconc["verdict"], GC2Verdict.INCONCLUSIVE.value)

        # 7. Anti-survival-bias: failing half the datasets cannot beat a consistent entrant
        surv_recs = []
        for ds_i in range(8):
            for s in (101, 202):
                if ds_i < 4:
                    surv_recs.append({"entrant_id": "crasher", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95})
                else:
                    surv_recs.append({"entrant_id": "crasher", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "failed", "score": None})
                surv_recs.append({"entrant_id": "steady", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.88})
        surv = compute_gc2_leaderboards_and_verdict(surv_recs, min_completion_rate=0.5, bootstrap_reps=400)
        self.assertEqual(surv["leaderboards"]["predictive_quality"][0]["entrant_id"], "steady")

    def test_adaptive_controller_fairness_and_anonymity(self) -> None:
        spec = yaml.safe_load((GC2_DOCS / "benchmark_campaign_1367.yaml").read_text(encoding="utf-8"))
        reg = json.loads((GC2_DOCS / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        eligible = [e for e in reg["entrants"] if e["eligibility_status"] == "ELIGIBLE"]

        ctrl = AdaptiveBenchmarkController(campaign_id="gc2_test")
        jobs = ctrl.plan_stage_schedule(
            stage=CampaignStage.CONFIRMATORY,
            datasets=spec["stages"]["stage_b_confirmatory"]["datasets"],
            seeds=spec["stages"]["stage_b_confirmatory"]["seeds"],
            entrants=eligible,
        )
        self.assertTrue(ctrl.frozen_confirmatory)
        with self.assertRaises(TypeError):
            ctrl.tier_budgets_s["small"] = 999  # type: ignore[index]
        self.assertEqual(len(jobs), 600)
        fairness = ctrl.verify_fairness_invariants(jobs)
        self.assertTrue(fairness["fair"])
        self.assertEqual(fairness["tasks_per_entrant"], 60)


if __name__ == "__main__":
    unittest.main()
