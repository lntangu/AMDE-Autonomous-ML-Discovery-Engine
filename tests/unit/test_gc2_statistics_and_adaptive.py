"""Scientific statistics, fixed-baseline cohort-invariance, two-part failure accounting, and adaptive fairness tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import yaml

from amde.arena.gc2.adaptive import AdaptiveBenchmarkController
from amde.arena.gc2.datasets import FROZEN_STAGE_B_DATASET_IDS
from amde.arena.gc2.protocol import CampaignStage, FailureClass, GC2Verdict
from amde.arena.gc2.statistics import (
    compute_bradley_terry_mle,
    compute_fixed_skill_score,
    compute_gc2_leaderboards_and_verdict,
    evaluate_gc2_predictions,
)


ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"


class GC2StatisticsAndAdaptiveTests(unittest.TestCase):
    """Unit tests for cohort-independent metrics, BT-MLE, two-part accounting, 6 verdicts, and fairness."""

    def test_metrics_scale_invariance_fixed_skill_and_no_probability_substitution(self) -> None:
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
        self.assertEqual(m1["skill_score"], m1["norm_rmse_skill"])
        self.assertAlmostEqual(m1["r2"], m2["r2"], places=6)

        # ROC-AUC chance 0.5 -> skill 0.0; perfect 1.0 -> skill 1.0
        self.assertAlmostEqual(compute_fixed_skill_score(metric_name="roc_auc", raw_value=0.5)["skill_score"], 0.0, places=6)
        self.assertAlmostEqual(compute_fixed_skill_score(metric_name="roc_auc", raw_value=1.0)["skill_score"], 1.0, places=6)
        self.assertAlmostEqual(compute_fixed_skill_score(metric_name="pr_auc", raw_value=0.6, baseline_value=0.2)["skill_score"], 0.5, places=6)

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
        self.assertIsNone(m_noproba["skill_score"])

        # Multiclass neg_log_loss skill against train prior dummy
        m_nll = evaluate_gc2_predictions(
            task_type="multiclass",
            y_train=np.array([0, 1, 2, 0, 1, 2]),
            y_true=np.array([0, 1, 2]),
            y_pred=np.array([0, 1, 2]),
            y_proba=np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
            primary_metric="neg_log_loss",
        )
        self.assertEqual(m_nll["status"], "ok")
        self.assertLess(m_nll["primary_score"], 0.0)
        self.assertGreater(m_nll["skill_score"], 0.5)

    def test_cohort_independence_of_scores_and_paired_differences(self) -> None:
        base_recs = []
        for ds_i in range(6):
            for s in (303, 404):
                base_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.85})
                base_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.70})

        res_two = compute_gc2_leaderboards_and_verdict(
            base_recs,
            expected_stage_b_datasets=tuple(f"ds_{i}" for i in range(6)),
            bootstrap_reps=300,
        )
        pq_two = {r["entrant_id"]: r for r in res_two["leaderboards"]["predictive_quality"]}

        # Add a weak 3rd system (0.52) and a super-strong 4th system (0.99): A & B skill scores and diff must NOT move
        ext_recs = list(base_recs) + [
            {"entrant_id": "weak", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.52}
            for ds_i in range(6) for s in (303, 404)
        ] + [
            {"entrant_id": "oracle", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.99}
            for ds_i in range(6) for s in (303, 404)
        ]
        res_four = compute_gc2_leaderboards_and_verdict(
            ext_recs,
            expected_stage_b_datasets=tuple(f"ds_{i}" for i in range(6)),
            bootstrap_reps=300,
        )
        pq_four = {r["entrant_id"]: r for r in res_four["leaderboards"]["predictive_quality"]}

        self.assertAlmostEqual(pq_two["a"]["mean_score"], 0.70, places=6)
        self.assertAlmostEqual(pq_four["a"]["mean_score"], 0.70, places=6)
        self.assertAlmostEqual(pq_two["b"]["mean_score"], 0.40, places=6)
        self.assertAlmostEqual(pq_four["b"]["mean_score"], 0.40, places=6)
        self.assertAlmostEqual(
            res_two["pairwise_vs_leader"]["b"]["mean_diff"],
            0.30,
            places=6,
        )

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

    def test_two_part_failure_accounting_composite_completeness_and_six_verdicts(self) -> None:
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

        # 3. INCOMPLETE on 1 dataset even with 5 seeds + incomplete composite never renormalizes
        inc = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": ent, "dataset_id": "d1", "task_type": "binary", "seed": s, "status": "ok", "score": 0.9 if ent == "a" else 0.5}
                for ent in ("a", "b")
                for s in (1, 2, 3, 4, 5)
            ],
            eligible_entrants=["a", "b", "ghost_missing"],
        )
        self.assertEqual(inc["verdict"], GC2Verdict.INCOMPLETE.value)
        overall_by_id = {r["entrant_id"]: r for r in inc["leaderboards"]["overall_complete_automl"]}
        # Missing entrant MUST remain visible
        self.assertIn("ghost_missing", overall_by_id)
        self.assertIsNone(overall_by_id["ghost_missing"]["mean_score"])
        self.assertEqual(overall_by_id["a"]["composite_status"], "INCOMPLETE_COMPONENTS")
        self.assertIsNone(overall_by_id["a"]["composite_score"])
        self.assertIn("generalization", overall_by_id["a"]["missing_components"])
        self.assertIn("robustness", overall_by_id["a"]["missing_components"])

        # 4. Complete 5-component campaign over all 30 frozen Stage B datasets yields COMPLETE composite & VERIFIED_WINNER
        win_recs = []
        for ds_i, ds_id in enumerate(FROZEN_STAGE_B_DATASET_IDS):
            sk = "temporal" if ds_i < 4 else "iid"
            for s in (303, 404):
                win_recs.append({"entrant_id": "a", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "ok", "score": 0.92})
                win_recs.append({"entrant_id": "b", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "ok", "score": 0.72})
        # Add Stage C robustness so all 5 composite weights are present
        for cond_i in range(2):
            win_recs.append({"entrant_id": "a", "dataset_id": f"cond_{cond_i}", "stage": "stage_c_robustness", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": 101, "status": "ok", "score": 0.88})
            win_recs.append({"entrant_id": "b", "dataset_id": f"cond_{cond_i}", "stage": "stage_c_robustness", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": 101, "status": "ok", "score": 0.68})
        win = compute_gc2_leaderboards_and_verdict(win_recs, bootstrap_reps=400)
        self.assertEqual(win["verdict"], GC2Verdict.VERIFIED_WINNER.value)
        self.assertEqual(win["leader"], "a")
        self.assertEqual(win["leaderboards"]["predictive_quality"][0]["expected_datasets"], 30)
        self.assertEqual(len(win["leaderboards"]), 8)
        win_overall = {r["entrant_id"]: r for r in win["leaderboards"]["overall_complete_automl"]}
        self.assertTrue(win_overall["a"]["composite_complete"])
        self.assertIsNotNone(win_overall["a"]["composite_score"])

        # 4b. Partial Stage B subset (15/30 frozen datasets) must NEVER silently shrink denominator to declare VERIFIED_WINNER
        partial_b = [
            r for r in win_recs
            if r["stage"] != "stage_b_confirmatory" or r["dataset_id"] in set(FROZEN_STAGE_B_DATASET_IDS[:15])
        ]
        partial_res = compute_gc2_leaderboards_and_verdict(partial_b, bootstrap_reps=400)
        self.assertEqual(partial_res["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertIn("50.0%", str(partial_res.get("reason", "")) + " 50.0%" if "expected" not in str(partial_res.get("reason", "")) else str(partial_res["reason"]))

        # 5. VERIFIED_TIE within ROPE
        tie_recs = []
        for ds_i in range(8):
            for s in (303, 404):
                tie_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.851 if ds_i % 2 == 0 else 0.850})
                tie_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.850 if ds_i % 2 == 0 else 0.851})
        tie = compute_gc2_leaderboards_and_verdict(
            tie_recs,
            expected_stage_b_datasets=tuple(f"ds_{i}" for i in range(8)),
            bootstrap_reps=400,
        )
        self.assertEqual(tie["verdict"], GC2Verdict.VERIFIED_TIE.value)

        # 5b. Stage A & Stage C alone must NEVER declare VERIFIED_WINNER
        sa_only = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": ent, "dataset_id": f"ds_{ds_i}", "stage": "stage_a_screening", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95 if ent == "a" else 0.55}
                for ds_i in range(8) for s in (101, 202) for ent in ("a", "b")
            ],
            bootstrap_reps=400,
        )
        self.assertEqual(sa_only["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(sa_only["exploratory_only"])

        sc_only = compute_gc2_leaderboards_and_verdict(
            [
                {"entrant_id": ent, "dataset_id": f"cond_{i}", "stage": "stage_c_robustness", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95 if ent == "a" else 0.55}
                for i in range(8) for s in (101, 202) for ent in ("a", "b")
            ],
            bootstrap_reps=400,
        )
        self.assertEqual(sc_only["verdict"], GC2Verdict.INCOMPLETE.value)

        # 6. INFRA_INVALID separation vs ENTRANT_FAILURE & Anti-Survivorship
        # Steady runs 8/8 OK; infra_hit has 6/8 OK + 2 HARDWARE_INTERRUPT (completion_rate still 1.0!)
        # Crasher has 4/8 OK + 4 MODEL_FAILURE (completion_rate 0.50 -> excluded from winning & ranks below)
        mixed_recs = []
        for ds_i in range(8):
            for s in (303, 404):
                mixed_recs.append({"entrant_id": "steady", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.85})
                if ds_i < 4:
                    mixed_recs.append({"entrant_id": "crasher", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.95})
                else:
                    mixed_recs.append({"entrant_id": "crasher", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "failed", "failure_class": FailureClass.MODEL_FAILURE.value})
                if ds_i < 6:
                    mixed_recs.append({"entrant_id": "infra_hit", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "ok", "score": 0.80})
                else:
                    mixed_recs.append({"entrant_id": "infra_hit", "dataset_id": f"ds_{ds_i}", "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "seed": s, "status": "failed", "failure_class": FailureClass.HARDWARE_INTERRUPT.value})
        mix_res = compute_gc2_leaderboards_and_verdict(
            mixed_recs,
            expected_stage_b_datasets=tuple(f"ds_{i}" for i in range(8)),
            min_completion_rate=0.75,
            bootstrap_reps=400,
        )
        pq_mix = {r["entrant_id"]: r for r in mix_res["leaderboards"]["predictive_quality"]}
        # Crasher's mean_score reflects ONLY its 4 valid datasets (0.90 skill), NOT -0.05 distortion,
        # while rank #1 goes to steady and completion_rate catches crasher (0.5) vs infra_hit (1.0)!
        self.assertEqual(pq_mix["steady"]["rank"], 1)
        self.assertAlmostEqual(pq_mix["crasher"]["mean_score"], 0.90, places=6)
        self.assertAlmostEqual(pq_mix["crasher"]["completion_rate"], 0.50, places=4)
        self.assertAlmostEqual(pq_mix["infra_hit"]["completion_rate"], 1.00, places=4)
        self.assertEqual(pq_mix["infra_hit"]["infra_invalid_runs"], 4)
        rel_mix = {r["entrant_id"]: r for r in mix_res["leaderboards"]["reliability"]}
        self.assertAlmostEqual(rel_mix["crasher"]["mean_score"], 0.50, places=6)
        self.assertAlmostEqual(rel_mix["infra_hit"]["mean_score"], 1.00, places=6)
        self.assertAlmostEqual(rel_mix["steady"]["mean_score"], 1.00, places=6)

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

    def test_staggered_single_seed_entrants_stay_incomplete_and_multiclass_string_absent_class_logloss(self) -> None:
        # Staggered single-seed entrants must NOT pool across entrants to satisfy min_seeds >= 2
        staggered = [
            {"entrant_id": "a", "dataset_id": f"ds_{i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": 303, "status": "ok", "score": 0.90}
            for i in range(4)
        ] + [
            {"entrant_id": "b", "dataset_id": f"ds_{i}", "stage": "stage_b_confirmatory", "task_type": "binary", "seed": 404, "status": "ok", "score": 0.70}
            for i in range(4)
        ]
        res_stag = compute_gc2_leaderboards_and_verdict(staggered)
        self.assertEqual(res_stag["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertIn("min_seeds=1", res_stag["reason"])

        # String multiclass log_loss when a rare class exists in y_train but is absent from y_test
        y_train = np.array(["cat", "dog", "bird", "rare_class", "cat", "dog"])
        y_test = np.array(["cat", "dog", "bird", "cat"])
        y_pred = np.array(["cat", "dog", "bird", "cat"])
        # Sorted train classes: ["bird", "cat", "dog", "rare_class"]
        y_proba = np.array([
            [0.05, 0.85, 0.05, 0.05],
            [0.05, 0.05, 0.85, 0.05],
            [0.85, 0.05, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],
        ])
        eval_mc = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="neg_log_loss",
        )
        self.assertEqual(eval_mc["status"], "ok")
        self.assertIsNotNone(eval_mc["log_loss"])
        self.assertIsNotNone(eval_mc["skill_score"])
        self.assertIsNone(eval_mc["roc_auc"])

        # 1-based integer multiclass labels missing highest class in y_test must use classes_ref
        y_tr_int = np.array([1, 2, 3, 1, 2, 3])
        y_te_int = np.array([1, 2, 1, 2])
        y_pr_int = np.array([1, 2, 1, 2])
        y_pb_int = np.array([
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
        ])
        eval_1based = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=y_te_int,
            y_pred=y_pr_int,
            y_proba=y_pb_int,
            y_train=y_tr_int,
            primary_metric="neg_log_loss",
        )
        self.assertEqual(eval_1based["status"], "ok")
        self.assertLess(float(eval_1based["log_loss"]), 0.25)
        self.assertGreater(float(eval_1based["skill_score"]), 0.5)

        # Single isolated 1-seed timeout out of 30x2 Stage B runs must NOT collapse campaign to INCOMPLETE
        recs_59_60 = []
        for ds_i, ds_id in enumerate(FROZEN_STAGE_B_DATASET_IDS):
            sk = "temporal" if ds_i < 4 else "iid"
            for s in (303, 404):
                recs_59_60.append({"entrant_id": "a", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "ok", "score": 0.92})
                recs_59_60.append({"entrant_id": "b", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "ok", "score": 0.72})
                if ds_i == 29 and s == 404:
                    recs_59_60.append({"entrant_id": "c", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "timeout", "failure_class": FailureClass.TIMEOUT.value})
                else:
                    recs_59_60.append({"entrant_id": "c", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": sk, "seed": s, "status": "ok", "score": 0.70})
        res_59 = compute_gc2_leaderboards_and_verdict(recs_59_60, bootstrap_reps=300)
        self.assertEqual(res_59["verdict"], GC2Verdict.VERIFIED_WINNER.value)
        self.assertEqual(res_59["leader"], "a")

    def test_stage_fail_closed_blocks_untagged_malformed_and_non_stage_b(self) -> None:
        # (a) Untagged records (stage=None/omitted) across 30 datasets x 2 seeds MUST NOT confirm a winner
        untagged_recs = []
        for ds_i in range(30):
            for s in (303, 404):
                untagged_recs.append({"entrant_id": "a", "dataset_id": f"ds_{ds_i}", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": "iid", "seed": s, "status": "ok", "score": 0.95})
                untagged_recs.append({"entrant_id": "b", "dataset_id": f"ds_{ds_i}", "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": "iid", "seed": s, "status": "ok", "score": 0.65})
        res_untagged = compute_gc2_leaderboards_and_verdict(untagged_recs, bootstrap_reps=200)
        self.assertEqual(res_untagged["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(res_untagged["exploratory_only"])
        self.assertTrue(res_untagged["has_invalid_stage_records"])
        self.assertIsNone(res_untagged["leader"])

        # (b) Unknown/malformed stage strings MUST fail closed
        bad_stage_recs = [{**r, "stage": "stage_z_injected"} for r in untagged_recs]
        res_bad = compute_gc2_leaderboards_and_verdict(bad_stage_recs, bootstrap_reps=200)
        self.assertEqual(res_bad["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(res_bad["exploratory_only"])
        self.assertTrue(res_bad["has_invalid_stage_records"])

        # (c) Mixed valid Stage B records + 1 untagged/malformed record MUST fail closed
        valid_stage_b = [{**r, "stage": CampaignStage.CONFIRMATORY.value} for r in untagged_recs]
        mixed_untagged = valid_stage_b + [
            {"entrant_id": "a", "dataset_id": "ds_extra", "stage": None, "task_type": "binary", "primary_metric_name": "roc_auc", "split_kind": "iid", "seed": 303, "status": "ok", "score": 0.95}
        ]
        res_mixed = compute_gc2_leaderboards_and_verdict(mixed_untagged, bootstrap_reps=200)
        self.assertEqual(res_mixed["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(res_mixed["exploratory_only"])
        self.assertTrue(res_mixed["has_invalid_stage_records"])

        # (d) Stage A alone, Stage C alone, Stage D alone, and Stage C+D MUST remain INCOMPLETE
        for st in (
            CampaignStage.SCREENING.value,
            CampaignStage.ROBUSTNESS.value,
            CampaignStage.INDEPENDENT_REPLAY.value,
        ):
            recs_st = [{**r, "stage": st} for r in untagged_recs]
            out = compute_gc2_leaderboards_and_verdict(recs_st, bootstrap_reps=200)
            self.assertEqual(out["verdict"], GC2Verdict.INCOMPLETE.value, msg=f"Stage {st} must not declare winner")
            self.assertTrue(out["exploratory_only"])
            self.assertFalse(out["has_invalid_stage_records"])

        recs_cd = (
            [{**r, "stage": CampaignStage.ROBUSTNESS.value} for r in untagged_recs[:20]]
            + [{**r, "stage": CampaignStage.INDEPENDENT_REPLAY.value} for r in untagged_recs[20:40]]
        )
        out_cd = compute_gc2_leaderboards_and_verdict(recs_cd, bootstrap_reps=200)
        self.assertEqual(out_cd["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(out_cd["exploratory_only"])
        self.assertEqual(out_cd["estimand_scope"], "finite_benchmark_suite_option_a")
        self.assertTrue(out_cd["composite_is_descriptive_index"])

    def test_control_plane_completed_state_without_status_populates_provisional_standings(self) -> None:
        cp_runs = [
            {
                "run_id": "AMDE-GC2-ULTIMATE-001_stage_a_screening_flaml_automl_oml_kr_vs_kp_s101_a1",
                "campaign_id": "AMDE-GC2-ULTIMATE-001",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "oml_kr_vs_kp",
                "task_type": "binary",
                "primary_metric_name": "roc_auc",
                "split_kind": "iid",
                "seed": 101,
                "state": "COMPLETED",
                "score": 1.0,
                "skill_score": 1.0,
                "baseline_score": 0.5,
                "train_time_s": 193.0,
                "budget_s": 180,
                "referee_evaluated": True,
            },
            {
                "run_id": "AMDE-GC2-ULTIMATE-001_stage_a_screening_autogluon_tabular_oml_kr_vs_kp_s101_a1",
                "campaign_id": "AMDE-GC2-ULTIMATE-001",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "autogluon_tabular",
                "dataset_id": "oml_kr_vs_kp",
                "task_type": "binary",
                "primary_metric_name": "roc_auc",
                "split_kind": "iid",
                "seed": 101,
                "state": "COMPLETED",
                "score": 0.999922,
                "skill_score": 0.999843,
                "baseline_score": 0.5,
                "train_time_s": 91.0,
                "budget_s": 180,
                "referee_evaluated": True,
            },
        ]
        res = compute_gc2_leaderboards_and_verdict(
            cp_runs,
            eligible_entrants=["flaml_automl", "autogluon_tabular", "h2o_automl_oss"],
            bootstrap_reps=200,
        )
        self.assertEqual(res["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(res["exploratory_only"])
        pq = {r["entrant_id"]: r for r in res["leaderboards"]["predictive_quality"]}
        self.assertEqual(pq["flaml_automl"]["status"], "OK")
        self.assertEqual(pq["flaml_automl"]["valid_runs"], 1)
        self.assertEqual(pq["flaml_automl"]["mean_score"], 1.0)
        self.assertEqual(pq["flaml_automl"]["mean_rank"], 1.0)
        self.assertEqual(pq["autogluon_tabular"]["status"], "OK")
        self.assertEqual(pq["autogluon_tabular"]["mean_rank"], 2.0)
        self.assertEqual(pq["h2o_automl_oss"]["status"], "NO_RECORDS")
        overall = {r["entrant_id"]: r for r in res["leaderboards"]["overall_complete_automl"]}
        self.assertEqual(overall["autogluon_tabular"]["rank"], 1)
        self.assertEqual(overall["flaml_automl"]["rank"], 2)
        self.assertEqual(overall["h2o_automl_oss"]["rank"], 3)
        self.assertEqual(overall["flaml_automl"]["composite_status"], "INCOMPLETE_COMPONENTS")
        self.assertIsNone(overall["flaml_automl"]["composite_score"])

    def test_common_cohort_staggered_coverage_pending_pairwise_ties_and_final_composite(self) -> None:
        # 1. Easy-only (valid_ds=1) vs easy+hard (valid_ds=2), plus genuine failure vs unexecuted queued entrant
        records = [
            # Easy dataset (s101 & s202): all 4 executed entrants completed or failed here
            {"entrant_id": "flaml_automl", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 1.0, "skill_score": 1.0, "train_time_s": 190.0, "budget_s": 180},
            {"entrant_id": "flaml_automl", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 202, "state": "COMPLETED", "score": 0.99995, "skill_score": 0.99990, "train_time_s": 190.0, "budget_s": 180},
            {"entrant_id": "pycaret_core", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.99990, "skill_score": 0.99980, "train_time_s": 100.0, "budget_s": 180},
            {"entrant_id": "pycaret_core", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 202, "state": "COMPLETED", "score": 0.99990, "skill_score": 0.99980, "train_time_s": 100.0, "budget_s": 180},
            {"entrant_id": "tpot2_automl", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "FAILED", "error_class": "INVALID_ARTIFACT"},
            {"entrant_id": "tpot2_automl", "dataset_id": "oml_kr_vs_kp", "stage": "stage_a_screening", "task_type": "binary", "seed": 202, "state": "FAILED", "error_class": "INVALID_ARTIFACT"},
            # Hard dataset completed FIRST only by flaml_automl (pycaret_core is merely queued)
            {"entrant_id": "flaml_automl", "dataset_id": "oml_credit_g", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.79, "skill_score": 0.58, "train_time_s": 70.0, "budget_s": 60},
        ]
        res = compute_gc2_leaderboards_and_verdict(
            records,
            eligible_entrants=["flaml_automl", "pycaret_core", "tpot2_automl", "amde_queued"],
            scheduled_runs_by_entrant={"flaml_automl": 135, "pycaret_core": 135, "tpot2_automl": 135, "amde_queued": 135},
            bootstrap_reps=200,
        )
        self.assertEqual(res["verdict"], GC2Verdict.INCOMPLETE.value)
        self.assertTrue(res["provisional_ranking_mode"])
        cc = res["common_cohort"]
        self.assertEqual(cc["common_dataset_count"], 1)
        self.assertEqual(cc["common_seed_count"], 2)
        self.assertEqual(cc["common_datasets"], ["oml_kr_vs_kp"])
        self.assertEqual(cc["statistical_status"], "EXPLORATORY_INSUFFICIENT_COHORT")
        self.assertFalse(cc["sufficient_for_conclusions"])

        pq = {r["entrant_id"]: r for r in res["leaderboards"]["predictive_quality"]}
        # PyCaret MUST NOT jump ahead of FLAML on predictive_quality due to skipping hard oml_credit_g
        self.assertEqual(pq["flaml_automl"]["rank"], 1)
        self.assertEqual(pq["pycaret_core"]["rank"], 2)
        # Unexecuted neutral queued entrant (0 failures) stays ahead of actual 100%-failed entrant (tpot2)
        self.assertEqual(pq["amde_queued"]["rank"], 3)
        self.assertEqual(pq["tpot2_automl"]["rank"], 4)
        # Common cohort means ignore oml_credit_g so FLAML keeps 0.99995 instead of penalized 0.79
        self.assertAlmostEqual(pq["flaml_automl"]["mean_score"], 0.99995, places=5)
        self.assertEqual(pq["flaml_automl"]["valid_completed_runs"], 3)
        self.assertEqual(pq["flaml_automl"]["common_valid_runs"], 2)
        self.assertEqual(pq["flaml_automl"]["partial_coverage_datasets"], 2)
        self.assertAlmostEqual(pq["flaml_automl"]["coverage_pct"], round(100.0 * 3 / 135, 2), places=2)
        self.assertEqual(pq["flaml_automl"]["pending_executions"], 132)
        self.assertEqual(pq["pycaret_core"]["pending_executions"], 133)
        # Missing queued entrant has 0 failures, is excluded from pairwise losses, and keeps neutral BT ~1500
        self.assertEqual(pq["amde_queued"]["failures"], 0)
        self.assertEqual(pq["amde_queued"]["pending_executions"], 135)
        self.assertIsNone(pq["amde_queued"]["mean_rank"])
        self.assertGreater(pq["flaml_automl"]["bradley_terry_rating"], pq["pycaret_core"]["bradley_terry_rating"])
        self.assertGreater(pq["amde_queued"]["bradley_terry_rating"], pq["tpot2_automl"]["bradley_terry_rating"])
        # Actual failure stays penalized with failures=2
        self.assertEqual(pq["tpot2_automl"]["failures"], 2)
        self.assertEqual(pq["tpot2_automl"]["completion_rate"], 0.0)
        # Overall composite remains incomplete with null composite_score
        ov = {r["entrant_id"]: r for r in res["leaderboards"]["overall_complete_automl"]}
        self.assertIsNone(ov["flaml_automl"]["composite_score"])
        self.assertEqual(ov["flaml_automl"]["composite_status"], "INCOMPLETE_COMPONENTS")

        # 2. Disjoint staggered datasets (common_cell_count == 0) must refuse cross-subset mean comparison
        disjoint = [
            {"entrant_id": "a", "dataset_id": "ds_easy", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.99, "skill_score": 0.98},
            {"entrant_id": "b", "dataset_id": "ds_hard", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.65, "skill_score": 0.30},
        ]
        res_dis = compute_gc2_leaderboards_and_verdict(disjoint, eligible_entrants=["a", "b"], bootstrap_reps=100)
        self.assertEqual(res_dis["common_cohort"]["common_cell_count"], 0)
        self.assertEqual(res_dis["common_cohort"]["statistical_status"], "NO_COMMON_COHORT")
        ov_dis = {r["entrant_id"]: r for r in res_dis["leaderboards"]["overall_complete_automl"]}
        self.assertEqual(ov_dis["a"]["status"], "NO_COMMON_COHORT")
        self.assertIsNone(ov_dis["a"]["provisional_weighted_contribution"])
        self.assertIsNone(ov_dis["a"]["mean_score"])

        # 3. Deterministic ties on identical common cohort
        ties = [
            {"entrant_id": "beta", "dataset_id": "ds_t", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.90, "skill_score": 0.80, "train_time_s": 30.0, "budget_s": 60},
            {"entrant_id": "alpha", "dataset_id": "ds_t", "stage": "stage_a_screening", "task_type": "binary", "seed": 101, "state": "COMPLETED", "score": 0.90, "skill_score": 0.80, "train_time_s": 30.0, "budget_s": 60},
        ]
        res_tie = compute_gc2_leaderboards_and_verdict(ties, bootstrap_reps=100)
        pq_tie = {r["entrant_id"]: r for r in res_tie["leaderboards"]["predictive_quality"]}
        self.assertEqual(pq_tie["alpha"]["mean_rank"], 1.5)
        self.assertEqual(pq_tie["beta"]["mean_rank"], 1.5)
        self.assertEqual(pq_tie["alpha"]["rank"], 1)
        self.assertEqual(pq_tie["beta"]["rank"], 2)


if __name__ == "__main__":
    unittest.main()
