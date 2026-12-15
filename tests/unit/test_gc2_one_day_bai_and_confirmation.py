"""Black-box acceptance tests for One-Day sequential BAI, betting CS, and independent confirmation."""

from __future__ import annotations

import math
import unittest

import numpy as np


class GC2OneDayBAIAndConfirmationTests(unittest.TestCase):
    """Acceptance tests for SPEC.md §§2.2, 3.1(4-5), and 7.2(4-5)."""

    def test_betting_cs_bounds_precision_and_anytime_coverage(self) -> None:
        from amde.arena.gc2.sequential_bai import betting_confidence_sequence

        # Empty / degenerate inputs degrade safely to [L, U]
        empty_cs = betting_confidence_sequence([], lower_bound=-2.0, upper_bound=2.0, alpha=1e-4)
        self.assertAlmostEqual(empty_cs["cs_low"], -2.0, places=4)
        self.assertAlmostEqual(empty_cs["cs_high"], 2.0, places=4)

        # Monotonic positive signal shrinks CS and refines bounds within bisection_tol
        pos_diffs = [1.40] * 28
        cs_pos = betting_confidence_sequence(pos_diffs, lower_bound=-2.0, upper_bound=2.0, alpha=1e-4, grid_size=1001, bisection_tol=1e-4)
        self.assertGreaterEqual(cs_pos["cs_low"], -2.0)
        self.assertLessEqual(cs_pos["cs_high"], 2.0)
        self.assertLess(cs_pos["cs_low"], 1.40)
        self.assertGreater(cs_pos["cs_high"], 1.40)
        self.assertGreater(cs_pos["cs_low"], 0.0)

        # Anytime coverage check under continuous peeking on heavy-tailed clipped t_3 noise around mu=0
        rng = np.random.default_rng(12345)
        alpha = 0.02
        n_reps = 150
        false_miscover = 0
        for _ in range(n_reps):
            # Symmetrically clipped t_3 has exact mean 0.0 and heavy tails in [-2, 2]
            raw = np.clip(0.35 * rng.standard_t(df=3, size=25), -2.0, 2.0)
            for t in range(1, len(raw) + 1):
                res = betting_confidence_sequence(raw[:t].tolist(), lower_bound=-2.0, upper_bound=2.0, alpha=alpha, grid_size=1001, bisection_tol=1e-4)
                if res["cs_low"] > 0.0 or res["cs_high"] < 0.0:
                    false_miscover += 1
                    break
        self.assertLessEqual(false_miscover / n_reps, 0.03)

    def test_bernoulli_reliability_ucb_anti_survivorship(self) -> None:
        from amde.arena.gc2.sequential_bai import bernoulli_reliability_ucb

        ucb_perfect = bernoulli_reliability_ucb([1] * 20, alpha=1e-4)
        self.assertGreaterEqual(ucb_perfect, 0.99)
        self.assertLessEqual(ucb_perfect, 1.0)

        ucb_crasher = bernoulli_reliability_ucb([1, 0, 0, 0] * 8, alpha=1e-4)
        self.assertLess(ucb_crasher, 0.75)

        # Reliability inputs are dataset-unit rates; nested seeds may be averaged first.
        ucb_partial = bernoulli_reliability_ucb([0.5] * 100, alpha=0.05)
        self.assertGreaterEqual(ucb_partial, 0.5)
        self.assertLess(ucb_partial, 0.75)

    def test_sequential_bai_unit_completion_partial_seed_and_crasher_resistance(self) -> None:
        from amde.arena.gc2.protocol import FailureClass
        from amde.arena.gc2.sequential_bai import SequentialBAIEngine

        entrants = ["steady", "weak", "crasher", "partial_fail"]
        engine = SequentialBAIEngine(
            entrants=entrants,
            alpha_elim_skill=0.004,
            alpha_elim_reliability=0.001,
            min_datasets_before_elim=8,
            expected_seeds_per_dataset=2,
        )

        # 1. Single-seed observations (seed 101 only) must NOT advance dataset martingale or eliminate
        for ds_i in range(12):
            engine.observe_run(entrant_id="steady", dataset_id=f"ds_{ds_i}", seed=101, fidelity="high", status="ok", skill_score=0.85)
            engine.observe_run(entrant_id="weak", dataset_id=f"ds_{ds_i}", seed=101, fidelity="high", status="ok", skill_score=-0.65)
        elims_before = engine.evaluate_eliminations()
        self.assertEqual(elims_before, [])
        self.assertEqual(set(engine.active_entrants), set(entrants))

        # 2. Low/medium fidelity outcomes must NEVER trigger skill elimination
        for ds_i in range(12):
            for s in (101, 202):
                engine.observe_run(entrant_id="steady", dataset_id=f"low_{ds_i}", seed=s, fidelity="low", status="ok", skill_score=0.95)
                engine.observe_run(entrant_id="weak", dataset_id=f"low_{ds_i}", seed=s, fidelity="low", status="ok", skill_score=-0.95)
        elims_low = engine.evaluate_eliminations()
        self.assertEqual(elims_low, [])
        self.assertEqual(set(engine.active_entrants), set(entrants))

        # 3. Complete seed 202 on high fidelity for steady vs weak (>= 8 datasets -> weak eliminated)
        for ds_i in range(24):
            if ds_i >= 12:
                engine.observe_run(entrant_id="steady", dataset_id=f"ds_{ds_i}", seed=101, fidelity="high", status="ok", skill_score=0.85)
                engine.observe_run(entrant_id="weak", dataset_id=f"ds_{ds_i}", seed=101, fidelity="high", status="ok", skill_score=-0.65)
            engine.observe_run(entrant_id="steady", dataset_id=f"ds_{ds_i}", seed=202, fidelity="high", status="ok", skill_score=0.85)
            engine.observe_run(entrant_id="weak", dataset_id=f"ds_{ds_i}", seed=202, fidelity="high", status="ok", skill_score=-0.65)

            # partial_fail has 1 valid high score (0.98) + 1 ENTRANT_FAILURE (conservative=-1.0, mean=-0.01)
            # It must NEVER eliminate steady!
            engine.observe_run(entrant_id="partial_fail", dataset_id=f"ds_{ds_i}", seed=101, fidelity="high", status="ok", skill_score=0.98)
            engine.observe_run(
                entrant_id="partial_fail",
                dataset_id=f"ds_{ds_i}",
                seed=202,
                fidelity="high",
                status="failed",
                failure_class=FailureClass.MODEL_FAILURE.value,
            )

            # crasher gets 0.99 on 1st 4 datasets then crashes on both seeds -> must NOT eliminate steady
            if ds_i < 4:
                for s in (101, 202):
                    engine.observe_run(entrant_id="crasher", dataset_id=f"ds_{ds_i}", seed=s, fidelity="high", status="ok", skill_score=0.99)
            else:
                for s in (101, 202):
                    engine.observe_run(
                        entrant_id="crasher",
                        dataset_id=f"ds_{ds_i}",
                        seed=s,
                        fidelity="high",
                        status="failed",
                        failure_class=FailureClass.MODEL_FAILURE.value,
                    )

        engine.evaluate_eliminations()
        self.assertIn("steady", engine.active_entrants)
        self.assertNotIn("weak", engine.active_entrants)
        self.assertGreaterEqual(len(engine.get_phase1_survivors()), 2)
        self.assertEqual(len(engine._entrant_completions["steady"]), 24)

    def test_sequential_bai_global_null_and_two_way_tie_false_elimination_bound(self) -> None:
        from amde.arena.gc2.sequential_bai import SequentialBAIEngine

        rng = np.random.default_rng(2026)
        false_top_elims = 0
        n_sims = 60
        for _ in range(n_sims):
            # 2-way exact tie on top ("a", "b") + 2 weaker arms ("c", "d")
            engine = SequentialBAIEngine(
                entrants=["a", "b", "c", "d"],
                alpha_elim_skill=0.004,
                alpha_elim_reliability=0.001,
                min_datasets_before_elim=8,
                expected_seeds_per_dataset=2,
            )
            for ds_i in range(32):
                common = float(np.clip(0.5 + 0.15 * rng.normal(), -0.8, 0.8))
                for s in (101, 202):
                    for arm, bias in (("a", 0.0), ("b", 0.0), ("c", -0.20), ("d", -0.25)):
                        score = float(np.clip(common + bias + 0.12 * rng.normal(), -1.0, 1.0))
                        engine.observe_run(entrant_id=arm, dataset_id=f"ds_{ds_i}", seed=s, fidelity="high", status="ok", skill_score=score)
                engine.evaluate_eliminations()
                if "a" not in engine.active_entrants or "b" not in engine.active_entrants:
                    false_top_elims += 1
                    break
        # Under alpha_elim = 0.005, empirical false elimination rate of a true top arm is near 0
        self.assertLessEqual(false_top_elims / n_sims, 0.02)

    def test_confirmation_verdicts_composite_gate_and_integrity_fail_closed(self) -> None:
        from amde.arena.gc2.confirmation import evaluate_one_day_confirmation
        from amde.arena.gc2.one_day_protocol import OneDayVerdict

        def _make_confirm_records(score_a: float, score_b: float, n_ds: int = 16, include_stage_c: bool = True, rob_a: float | None = None, rob_b: float | None = None):
            recs = []
            for ds_i in range(n_ds):
                sk = "temporal_generalization" if ds_i < 4 else "iid_classification"
                for s in (303, 404):
                    recs.append(
                        {
                            "entrant_id": "a",
                            "dataset_id": f"sb_{ds_i}",
                            "stage": "stage_b_confirmatory",
                            "fidelity": "high",
                            "task_type": "binary",
                            "category": sk,
                            "split_kind": sk,
                            "primary_metric_name": "roc_auc",
                            "seed": s,
                            "status": "ok",
                            "score": score_a,
                            "train_time_s": 10.0,
                            "budget_s": 60.0,
                        }
                    )
                    recs.append(
                        {
                            "entrant_id": "b",
                            "dataset_id": f"sb_{ds_i}",
                            "stage": "stage_b_confirmatory",
                            "fidelity": "high",
                            "task_type": "binary",
                            "category": sk,
                            "split_kind": sk,
                            "primary_metric_name": "roc_auc",
                            "seed": s,
                            "status": "ok",
                            "score": score_b,
                            "train_time_s": 10.0,
                            "budget_s": 60.0,
                        }
                    )
            if include_stage_c:
                for cond_i in range(4):
                    recs.append(
                        {
                            "entrant_id": "a",
                            "dataset_id": f"sc_{cond_i}",
                            "stage": "stage_c_robustness",
                            "fidelity": "high",
                            "task_type": "binary",
                            "primary_metric_name": "roc_auc",
                            "seed": 303,
                            "status": "ok",
                            "score": rob_a if rob_a is not None else score_a,
                        }
                    )
                    recs.append(
                        {
                            "entrant_id": "b",
                            "dataset_id": f"sc_{cond_i}",
                            "stage": "stage_c_robustness",
                            "fidelity": "high",
                            "task_type": "binary",
                            "primary_metric_name": "roc_auc",
                            "seed": 303,
                            "status": "ok",
                            "score": rob_b if rob_b is not None else score_b,
                        }
                    )
            return recs

        def _coverage_spec(n_ds: int) -> dict[str, object]:
            return {
                "expected_seeds": [303, 404],
                "expected_confirmation_datasets": [f"sb_{i}" for i in range(n_ds)],
            }

        # 1. Even clean separation cannot certify while no reviewed sampling model exists.
        win_res = evaluate_one_day_confirmation(
            _make_confirm_records(0.90, -0.40, n_ds=18, include_stage_c=True),
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            **_coverage_spec(18),
        )
        self.assertEqual(win_res["verdict"], OneDayVerdict.INCONCLUSIVE.value)
        self.assertEqual(win_res["leader"], "a")
        self.assertTrue(win_res["pq_separation_passed"])
        self.assertFalse(win_res["statistical_assumptions_validated"])

        # A direct caller cannot turn certification on with a boolean.
        with self.assertRaises(TypeError):
            evaluate_one_day_confirmation(
                _make_confirm_records(0.90, -0.40, n_ds=18, include_stage_c=True),
                eligible_entrants=["a", "b"],
                phase1_survivors=["a", "b"],
                statistical_assumptions_validated=True,
            )

        # Observed rows cannot define their own expected coverage frame.
        inferred_coverage = evaluate_one_day_confirmation(
            _make_confirm_records(0.90, -0.40, n_ds=18, include_stage_c=True),
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
        )
        self.assertFalse(inferred_coverage["confirmation_coverage_complete"])
        self.assertFalse(inferred_coverage["audit"]["confirmation_coverage_specified"])
        self.assertEqual(inferred_coverage["verdict"], OneDayVerdict.INCONCLUSIVE.value)

        # 2. Missing Stage C ROB component -> composite_score=None, downgrades to INCONCLUSIVE
        no_rob = evaluate_one_day_confirmation(
            _make_confirm_records(0.90, -0.40, n_ds=18, include_stage_c=False),
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            **_coverage_spec(18),
        )
        self.assertEqual(no_rob["verdict"], OneDayVerdict.INCONCLUSIVE.value)

        # 3. PQ leader a loses overall_complete_automl composite to b -> downgrades to INCONCLUSIVE, NEVER promotes b
        recs_comp_mismatch = _make_confirm_records(0.30, 0.00, n_ds=60, include_stage_c=True, rob_a=-0.95, rob_b=0.95)
        for r in recs_comp_mismatch:
            if r["stage"] == "stage_b_confirmatory" and r["entrant_id"] == "a":
                r["train_time_s"] = 59.0
            elif r["stage"] == "stage_b_confirmatory" and r["entrant_id"] == "b":
                r["train_time_s"] = 0.1
        comp_mismatch = evaluate_one_day_confirmation(
            recs_comp_mismatch,
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            **_coverage_spec(60),
        )
        self.assertEqual(comp_mismatch["verdict"], OneDayVerdict.INCONCLUSIVE.value)
        self.assertTrue(comp_mismatch.get("composite_gate_downgraded"))

        # 4. Within-ROPE equivalence -> VERIFIED_TIE
        tie_res = evaluate_one_day_confirmation(
            _make_confirm_records(0.850, 0.850, n_ds=16, include_stage_c=True),
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            **_coverage_spec(16),
        )
        # Note: verify exact verdict under [-2, 2] CS width at n=16 vs n=30
        self.assertEqual(tie_res["verdict"], OneDayVerdict.INCONCLUSIVE.value)

        # 5. Underpowered (< 12 datasets) or deadline_reached without separation -> INCONCLUSIVE
        short_res = evaluate_one_day_confirmation(
            _make_confirm_records(0.90, -0.40, n_ds=8, include_stage_c=True),
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            **_coverage_spec(8),
            deadline_reached=True,
        )
        self.assertEqual(short_res["verdict"], OneDayVerdict.INCONCLUSIVE.value)

        # 6. Integrity violations -> FAILED_INTEGRITY (leakage, E/C overlap, <2 eligible)
        leak_recs = _make_confirm_records(0.90, -0.40, n_ds=16, include_stage_c=True)
        leak_recs[0]["leakage_audit_passed"] = False
        self.assertEqual(
            evaluate_one_day_confirmation(leak_recs, eligible_entrants=["a", "b"], phase1_survivors=["a", "b"])["verdict"],
            OneDayVerdict.FAILED_INTEGRITY.value,
        )

        self.assertEqual(
            evaluate_one_day_confirmation(
                _make_confirm_records(0.90, -0.40, n_ds=16),
                eligible_entrants=["a", "b"],
                phase1_survivors=["a", "b"],
                phase1_datasets=["sb_0"],
            )["verdict"],
            OneDayVerdict.FAILED_INTEGRITY.value,
        )

        duplicate_recs = _make_confirm_records(0.90, -0.40, n_ds=16)
        duplicate_recs.append(dict(duplicate_recs[0]))
        self.assertEqual(
            evaluate_one_day_confirmation(
                duplicate_recs,
                eligible_entrants=["a", "b"],
                phase1_survivors=["a", "b"],
            )["verdict"],
            OneDayVerdict.FAILED_INTEGRITY.value,
        )

        incomplete_recs = _make_confirm_records(0.90, -0.40, n_ds=16)
        incomplete_recs = [
            r for r in incomplete_recs
            if not (r["entrant_id"] == "b" and r["dataset_id"] == "sb_0" and r["seed"] == 404)
        ]
        incomplete = evaluate_one_day_confirmation(
            incomplete_recs,
            eligible_entrants=["a", "b"],
            phase1_survivors=["a", "b"],
            expected_seeds=[303, 404],
            expected_confirmation_datasets=[f"sb_{i}" for i in range(16)],
        )
        self.assertFalse(incomplete["confirmation_coverage_complete"])
        self.assertNotEqual(incomplete["verdict"], OneDayVerdict.CERTIFIED_WINNER.value)

        self.assertEqual(
            evaluate_one_day_confirmation(
                _make_confirm_records(0.90, -0.40, n_ds=16),
                eligible_entrants=["a"],
                phase1_survivors=["a"],
            )["verdict"],
            OneDayVerdict.FAILED_INTEGRITY.value,
        )


if __name__ == "__main__":
    unittest.main()
