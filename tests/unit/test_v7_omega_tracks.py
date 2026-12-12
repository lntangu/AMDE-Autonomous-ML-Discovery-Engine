"""Unit tests for Phase 4 Five Algorithmic Breakthrough Tracks (7.1-7.5)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6.benchmarks import build_discovery_tasks, build_validation_tasks
from amde.v6.ir import AlgIRProgram, const_node, make_baseline_programs, make_op_node, var_node
from amde.v6.meta_policy import SearchPolicyGenome
from amde.v7.adaptive_selection import CostAwareVoISelector, expected_improvement
from amde.v7.adversarial import AdversarialCoEvolutionManager, ChallengeGenome
from amde.v7.behavioral_fingerprint import audit_fingerprint_fidelity
from amde.v7.compositional import CompositionalSynthesizer, TypedMotifLibrary, verify_state_dependency
from amde.v7.discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig
from amde.v7.meta_strategy import SearchExperienceLedger, TraceableMetaSearchPolicy


class TestV7OmegaTracks(unittest.TestCase):
    def test_track_7_1_cost_aware_voi_and_stopping(self) -> None:
        sel = CostAwareVoISelector(min_voi_threshold=0.01, stopping_patience=2, min_evals_before_stop=10)
        low_cost = sel.score(mu=0.65, sigma=0.08, best_y=0.60, total_nodes=8, features=[0.0] * 18, deficit_bonus=0.1, is_empty_niche=True)
        high_cost = sel.score(mu=0.65, sigma=0.08, best_y=0.60, total_nodes=48, features=[0.5] * 18, deficit_bonus=0.1, is_empty_niche=True)
        self.assertGreater(low_cost["voi_score"], high_cost["voi_score"])
        self.assertGreater(expected_improvement(0.7, 0.1, 0.6), expected_improvement(0.5, 0.01, 0.6))
        self.assertFalse(sel.record_batch_top_voi(1e-5, evals_consumed=5))
        self.assertFalse(sel.record_batch_top_voi(1e-5, evals_consumed=12))
        self.assertTrue(sel.record_batch_top_voi(1e-5, evals_consumed=13))

    def test_track_7_2_fingerprint_audit_fp_and_fn(self) -> None:
        audit = audit_fingerprint_fidelity(cosine_threshold=0.997, max_desc_diff=0.04)
        self.assertEqual(audit["false_positives"], 0, f"Unexpected FP collision among canonical optimizers: {audit}")
        self.assertEqual(audit["false_negatives"], 0, f"Equivalent rewrites missed: {audit}")

    def test_track_7_3_adversarial_isolation_and_scoring(self) -> None:
        with self.assertRaises(AssertionError):
            AdversarialCoEvolutionManager.assert_isolated_from_holdouts(["OOD1_highdim_quad"])
        with self.assertRaises(AssertionError):
            AdversarialCoEvolutionManager.assert_isolated_from_holdouts(["V1_aniso_quartic"])
        with self.assertRaises(AssertionError):
            AdversarialCoEvolutionManager.assert_isolated_from_holdouts(["C4_iris_mlp_3class"])

        mgr = AdversarialCoEvolutionManager(seed=42)
        baselines = make_baseline_programs()
        champions = list(baselines.values())[:3]
        scores = mgr.score_candidates([json.dumps(p.to_dict(), separators=(",", ":")) for p in champions], workers=2)
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
        # Solvability filter works cleanly
        solvable, fit = mgr.generator.check_adam_solvable(
            ChallengeGenome("ADV_sanity", "ill_cond_quad", dim=8, steps=60, cond=200.0, noise_std=0.0, drift_rate=0.0, heavy_tail=False, seed=4999),
            (0.003, 0.01, 0.03, 0.1),
        )
        self.assertTrue(solvable and fit >= 0.35)

    def test_track_7_4_dependency_aware_compositional_synthesis(self) -> None:
        # Dead state update: m_expr computes 0.9*m + 0.1*g, but delta_expr = g (ignores m!)
        dead_prog = AlgIRProgram(
            m_expr=make_op_node("add", [make_op_node("mul", [const_node(0.9), var_node("m")]), var_node("g")]),
            v_expr=const_node(0.0),
            delta_expr=var_node("g"),
            name="dead_state",
        )
        dep_dead = verify_state_dependency(dead_prog)
        self.assertTrue(dep_dead["dead_m"])
        self.assertFalse(dep_dead["valid_dependency_flow"])

        # Coupled Adam program must pass live dependency flow
        adam = make_baseline_programs()["adam"]
        dep_adam = verify_state_dependency(adam)
        self.assertTrue(dep_adam["valid_dependency_flow"])
        self.assertTrue(dep_adam["m_live"] and dep_adam["v_live"])

    def test_track_7_5_meta_experience_ledger_tamper_and_transfer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "experience.jsonl"
            ledger = SearchExperienceLedger(lpath)
            pol = SearchPolicyGenome.default()
            ledger.append(
                episode_id="ep1",
                protocol="eval_budget",
                policy=pol,
                op_success_rates={"mutate_subtree": 0.6, "mutate_point": 0.3, "crossover": 0.2, "egraph_rewrite": 0.1, "motif_inject": 0.4},
                validation_fitness=0.71,
                best_discovery_fitness=0.68,
                evals_consumed=40,
            )
            ok, _ = ledger.verify_chain()
            self.assertTrue(ok)

            meta = TraceableMetaSearchPolicy(lpath)
            rec1, info1 = meta.recommend_policy()
            rec2, _ = meta.recommend_policy()
            self.assertEqual(rec1.op_weights, rec2.op_weights)  # deterministic replay
            self.assertEqual(info1["episodes_used"], 1)
            self.assertGreater(rec1.op_weights[0], rec1.op_weights[3])  # boost high-success operator
            self.assertTrue(meta.should_rollback(0.60, 0.71))

            # Tamper 1 character -> must fail verify_chain
            raw = lpath.read_text(encoding="utf-8")
            tampered = raw.replace("0.71", "0.99", 1)
            lpath.write_text(tampered, encoding="utf-8")
            ok_after, _ = ledger.verify_chain()
            self.assertFalse(ok_after)

    def test_omega_integrated_discovery_runs_cleanly(self) -> None:
        tasks = build_discovery_tasks()[:3]
        vals = build_validation_tasks()[:2]
        cfg = V7DiscoveryConfig.omega_default(eval_budget=16, seed=42, workers=2)
        res = AMDEV7DiscoveryEngine(cfg).discover(tasks, validation_tasks=vals, ood_suite=None)
        self.assertIn("omega_tracks", res)
        self.assertIsNotNone(res["omega_tracks"]["track_7_1_voi"])
        self.assertIsNotNone(res["omega_tracks"]["track_7_3_adversarial"])
        self.assertIsNotNone(res["omega_tracks"]["track_7_4_compositional"])
        self.assertGreater(res["validation"]["validation_fitness"], 0.0)


if __name__ == "__main__":
    unittest.main()
