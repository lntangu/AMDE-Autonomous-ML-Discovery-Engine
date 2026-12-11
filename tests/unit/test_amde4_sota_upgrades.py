"""Unit Tests for AMDE 4.0 SOTA Tabular Performance Upgrades.

Verifies:
1. LightGBM integration into SearchSpace, EvaluationPipeline, and TPE.
2. Novelty enforcement loop dropping duplicate rate below 3%.
3. EventLedger async batching, high throughput, and SHA-256 chain verification.
"""

from __future__ import annotations

import random
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

from amde.archive.dedup import CandidateDeduplicator
from amde.core.contracts import EvaluationRequest, FidelityLevel, ResourceBudget
from amde.engine import AMDE4Engine
from amde.evaluation.pipeline import StandardEvaluationPipeline
from amde.ledger.event_ledger import EventLedger
from amde.space.search_space import SearchSpace
from amde.strategy.tpe import TPEStrategy


class AMDE4SOTAUpgradesTests(unittest.TestCase):
    """Test suite for AMDE 4.0 production SOTA performance upgrades."""

    def test_lightgbm_search_space_and_pipeline(self) -> None:
        """Task 1: Verifies LightGBM model family integration and evaluation execution."""
        ss = SearchSpace(n_features=6, is_classification=True)
        self.assertIn("lgbm", ss.MODEL_FAMILIES)
        self.assertIn("n_estimators", ss.lgbm_params)
        self.assertIn("max_depth", ss.lgbm_params)
        self.assertIn("learning_rate", ss.lgbm_params)
        self.assertIn("num_leaves", ss.lgbm_params)
        self.assertIn("subsample", ss.lgbm_params)

        rng = random.Random(42)
        # Verify sampling
        samples = [ss.sample_random(rng) for _ in range(50)]
        lgbm_samples = [c for c in samples if c.genome["model"]["family"] == "lgbm"]
        self.assertGreater(len(lgbm_samples), 0, "No LightGBM candidate sampled from search space")

        cand = lgbm_samples[0]
        # Verify mutation
        mut = ss.mutate_candidate(cand, rng, scale=0.25)
        self.assertEqual(mut.genome["model"]["family"], "lgbm")

        # The LightGBM native DLL must load before scikit-learn's private
        # OpenMP runtime on Windows. Run the integration path in a clean child
        # so module collection order from the broader unit suite cannot decide
        # which native runtime LightGBM binds to.
        program = r"""
import random
import numpy as np
from amde.evaluation.pipeline import StandardEvaluationPipeline
from amde.core.contracts import EvaluationRequest, FidelityLevel, ResourceBudget
from amde.space.search_space import SearchSpace

ss = SearchSpace(n_features=6, is_classification=True)
rng = random.Random(42)
samples = [ss.sample_random(rng) for _ in range(50)]
cand = next(c for c in samples if c.genome["model"]["family"] == "lgbm")
X_tr = np.random.RandomState(42).randn(40, 6).astype(np.float32)
y_tr = np.random.RandomState(43).randint(0, 2, size=40)
X_val = np.random.RandomState(44).randn(20, 6).astype(np.float32)
y_val = np.random.RandomState(45).randint(0, 2, size=20)
req = EvaluationRequest(
    request_id="test_lgbm_eval",
    candidate=cand,
    dataset_id="test_synth",
    split_hash="test_split_hash",
    seed=42,
    fidelity=FidelityLevel.full_fidelity(),
    resource_budget=ResourceBudget(max_evaluations=5),
)
res = StandardEvaluationPipeline().execute(req, X_tr, y_tr, X_val, y_val)
assert res.status == "completed", res.error_message
assert res.primary_metric >= 0.0
assert res.metrics.get("accuracy", 0.0) > 0.0
assert res.inference_latency_ms > 0.0
print("LIGHTGBM_PIPELINE_OK")
"""
        repo_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [sys.executable, "-c", program],
            cwd=repo_root,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LIGHTGBM_PIPELINE_OK", result.stdout)

    def test_novelty_enforcement_duplicate_rate(self) -> None:
        """Task 2: Verifies CandidateDeduplicator.has_seen and < 3% duplicate rate in search."""
        dedup = CandidateDeduplicator()
        self.assertFalse(dedup.has_seen("hash_abc"))
        self.assertFalse(dedup.is_duplicate("hash_abc"))
        self.assertEqual(dedup._total_proposals, 1)
        self.assertEqual(dedup._duplicate_attempts, 0)

        # Register hash_abc
        dedup.register("hash_abc")
        self.assertTrue(dedup.has_seen("hash_abc"))
        # has_seen should NOT increment proposal counters
        self.assertEqual(dedup._total_proposals, 1)

        # Run AMDE engine search over 30 evaluations and assert duplicate rate < 3%
        X_tr = np.random.randn(60, 4).astype(np.float32)
        y_tr = np.random.randint(0, 2, size=60)
        X_val = np.random.randn(20, 4).astype(np.float32)
        y_val = np.random.randint(0, 2, size=20)

        engine = AMDE4Engine(seed=42)
        result = engine.search(X_tr, y_tr, X_val, y_val, budget=30, dataset_name="dedup_test")
        self.assertLess(result["duplicate_rate"], 0.03)
        self.assertEqual(result["total_unique"], 30)

    def test_event_ledger_async_batching_and_chain(self) -> None:
        """Task 3: Verifies high-throughput async batch writes and cryptographic chain verification."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "async_ledger.db"
            ledger = EventLedger(db_path)

            t0 = time.perf_counter()
            for i in range(200):
                ledger.append_event(
                    event_id=f"evt_{i}",
                    experiment_id="exp_async",
                    event_type="test_step",
                    payload={"step": i, "val": i * 0.1},
                )
            append_duration = time.perf_counter() - t0

            # 200 writes must complete in under 500ms
            self.assertLess(append_duration, 0.5)

            # Flush and verify
            ledger.flush()
            events = ledger.get_events("exp_async")
            self.assertEqual(len(events), 200)

            valid, msg = ledger.verify_chain()
            self.assertTrue(valid, f"Chain verification failed: {msg}")
            self.assertEqual(msg, "VALID_200_EVENTS")

            sha = ledger.compute_ledger_sha256()
            self.assertIsInstance(sha, str)
            self.assertEqual(len(sha), 64)
            ledger.close()

    def test_xgboost_and_catboost_integration(self) -> None:
        """Verifies XGBoost and CatBoost search space sampling, mutation, and execution."""
        ss = SearchSpace(n_features=5, is_classification=True)
        self.assertIn("xgboost", ss.MODEL_FAMILIES)
        self.assertIn("catboost", ss.MODEL_FAMILIES)

        pipe = StandardEvaluationPipeline()
        X_tr = np.random.randn(50, 5).astype(np.float32)
        y_tr = np.random.randint(0, 2, size=50)
        X_val = np.random.randn(20, 5).astype(np.float32)
        y_val = np.random.randint(0, 2, size=20)

        # Test XGBoost
        xgb_cand = ss.sample_random(random.Random(123))
        xgb_cand.genome["model"] = {
            "family": "xgboost",
            "n_estimators": 10,
            "max_depth": 3,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
        req_xgb = EvaluationRequest(
            request_id="test_xgb_eval",
            candidate=xgb_cand,
            dataset_id="test_xgb",
            split_hash="fake_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(max_evaluations=5),
        )
        res_xgb = pipe.execute(req_xgb, X_tr, y_tr, X_val, y_val)
        self.assertEqual(res_xgb.status, "completed")
        self.assertGreaterEqual(res_xgb.primary_metric, 0.0)

        # Test CatBoost
        cat_cand = ss.sample_random(random.Random(456))
        cat_cand.genome["model"] = {
            "family": "catboost",
            "iterations": 10,
            "depth": 3,
            "learning_rate": 0.1,
            "l2_leaf_reg": 3.0,
        }
        req_cat = EvaluationRequest(
            request_id="test_cat_eval",
            candidate=cat_cand,
            dataset_id="test_cat",
            split_hash="fake_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(max_evaluations=5),
        )
        res_cat = pipe.execute(req_cat, X_tr, y_tr, X_val, y_val)
        self.assertEqual(res_cat.status, "completed")
        self.assertGreaterEqual(res_cat.primary_metric, 0.0)

    def test_dynamic_stacking_ensemble(self) -> None:
        """Verifies AMDE 5.0 Dynamic Stacking Ensemble (Super Learner) construction."""
        from amde.wrapper import AMDEClassifier
        from sklearn.datasets import load_breast_cancer

        X, y = load_breast_cancer(return_X_y=True)
        # 10s wall-clock budget was timing-dependent on slower Windows CI runners; deterministic stacking tests live in test_v5_1_1_ci_repair.py.
        clf = AMDEClassifier(time_budget=30, max_evaluations=12, seed=42, use_stacking=True, stacking_k=3)
        clf.fit(X, y)
        self.assertTrue(clf.is_fitted_)
        self.assertTrue(clf.is_stacking_active_)
        self.assertGreaterEqual(clf.stacking_models_count_, 2)

        preds = clf.predict(X[:10])
        self.assertEqual(len(preds), 10)
        probas = clf.predict_proba(X[:10])
        self.assertEqual(probas.shape, (10, 2))
        self.assertAlmostEqual(float(np.sum(probas[0])), 1.0, places=4)
        acc = clf.score(X, y)
        self.assertGreater(acc, 0.85)


if __name__ == "__main__":
    unittest.main()
