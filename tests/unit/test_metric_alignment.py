"""Unit tests for Remediation B: Objective Metric Alignment in AMDE."""

import unittest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from amde.core.contracts import Candidate, EvaluationRequest, FidelityLevel, ResourceBudget
from amde.core.identity import compute_candidate_hash
from amde.evaluation.pipeline import StandardEvaluationPipeline
from amde.engine import AMDE4Engine
from amde.wrapper import AMDEClassifier


class TestMetricAlignment(unittest.TestCase):
    """Verifies that AMDE aligns candidate ranking, evaluation, and scoring to the configured metric."""

    def setUp(self):
        # Create an imbalanced dataset: 90% class 0, 10% class 1
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            weights=[0.90, 0.10],
            random_state=42,
        )
        self.X_tr, self.X_va = X[:120], X[120:]
        self.y_tr, self.y_va = y[:120], y[120:]

        genome = {
            "model": {"family": "linear", "C": 1.0, "penalty": "l2"},
            "preprocessing": {"scaler": "standard", "imputer": "mean", "feature_selection": "none"},
        }
        self.candidate = Candidate(
            genome=genome,
            canonical_hash=compute_candidate_hash(genome),
        )

    def test_pipeline_balanced_accuracy_default(self):
        pipeline = StandardEvaluationPipeline(metric="balanced_accuracy")
        req = EvaluationRequest(
            request_id="req_bal",
            candidate=self.candidate,
            dataset_id="test_ds",
            split_hash="dummy_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(),
            primary_metric_name="balanced_accuracy",
        )
        res = pipeline.execute(req, self.X_tr, self.y_tr, self.X_va, self.y_va)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.primary_metric, res.metrics["balanced_accuracy"])

    def test_pipeline_accuracy_override(self):
        pipeline = StandardEvaluationPipeline(metric="accuracy")
        req = EvaluationRequest(
            request_id="req_acc",
            candidate=self.candidate,
            dataset_id="test_ds",
            split_hash="dummy_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(),
            primary_metric_name="accuracy",
        )
        res = pipeline.execute(req, self.X_tr, self.y_tr, self.X_va, self.y_va)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.primary_metric, res.metrics["accuracy"])

    def test_pipeline_macro_f1(self):
        pipeline = StandardEvaluationPipeline(metric="macro_f1")
        req = EvaluationRequest(
            request_id="req_f1",
            candidate=self.candidate,
            dataset_id="test_ds",
            split_hash="dummy_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(),
            primary_metric_name="macro_f1",
        )
        res = pipeline.execute(req, self.X_tr, self.y_tr, self.X_va, self.y_va)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.primary_metric, res.metrics["macro_f1"])

    def test_imbalanced_primary_metric_distinction(self):
        # In an imbalanced dataset, dummy or skewed models have high accuracy but ~0.50 balanced accuracy
        # Verify that primary_metric faithfully equals balanced_accuracy when configured
        pipeline = StandardEvaluationPipeline(metric="balanced_accuracy")
        req = EvaluationRequest(
            request_id="req_imbal",
            candidate=self.candidate,
            dataset_id="test_ds",
            split_hash="dummy_hash",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(),
            primary_metric_name="balanced_accuracy",
        )
        res = pipeline.execute(req, self.X_tr, self.y_tr, self.X_va, self.y_va)
        self.assertIn("balanced_accuracy", res.metrics)
        self.assertIn("accuracy", res.metrics)
        self.assertEqual(res.primary_metric, res.metrics["balanced_accuracy"])

    def test_engine_metric_configuration(self):
        engine = AMDE4Engine(n_features=10, seed=42, metric="balanced_accuracy")
        self.assertEqual(engine.metric, "balanced_accuracy")
        self.assertEqual(engine.eval_pipeline.metric, "balanced_accuracy")

        search_res = engine.search(
            self.X_tr, self.y_tr, self.X_va, self.y_va,
            dataset_name="test_search", budget=3, timeout_seconds=10.0
        )
        self.assertEqual(search_res["primary_metric_name"], "balanced_accuracy")
        if engine.trial_history:
            first_trial = engine.trial_history[0]
            # Val score in trial history should be balanced_accuracy
            self.assertGreater(first_trial["val_score"], 0.0)

    def test_wrapper_score_metric_alignment(self):
        clf_bal = AMDEClassifier(time_budget=5, max_evaluations=2, seed=42, metric="balanced_accuracy")
        self.assertEqual(clf_bal.metric, "balanced_accuracy")

        clf_bal.fit(self.X_tr, self.y_tr)
        preds = clf_bal.predict(self.X_va)

        expected_acc = float(accuracy_score(self.y_va, preds))
        expected_bal_acc = float(balanced_accuracy_score(self.y_va, preds))

        # Scikit-learn ClassifierMixin contract: score() returns mean accuracy
        self.assertAlmostEqual(clf_bal.score(self.X_va, self.y_va), expected_acc, places=5)

        # AMDE score_metric() evaluates configured optimization metric (balanced_accuracy)
        self.assertAlmostEqual(clf_bal.score_metric(self.X_va, self.y_va), expected_bal_acc, places=5)

        # Explicit metric override in score_metric()
        self.assertAlmostEqual(clf_bal.score_metric(self.X_va, self.y_va, metric="accuracy"), expected_acc, places=5)
        self.assertAlmostEqual(clf_bal.score_metric(self.X_va, self.y_va, metric="balanced_accuracy"), expected_bal_acc, places=5)

        # Unsupported metric raises ValueError
        with self.assertRaises(ValueError):
            clf_bal.score_metric(self.X_va, self.y_va, metric="non_existent_metric")

        # Test accuracy-configured classifier
        clf_acc = AMDEClassifier(time_budget=5, max_evaluations=2, seed=42, metric="accuracy")
        clf_acc.fit(self.X_tr, self.y_tr)
        preds_acc = clf_acc.predict(self.X_va)
        expected_acc_2 = float(accuracy_score(self.y_va, preds_acc))
        self.assertAlmostEqual(clf_acc.score(self.X_va, self.y_va), expected_acc_2, places=5)
        self.assertAlmostEqual(clf_acc.score_metric(self.X_va, self.y_va), expected_acc_2, places=5)


if __name__ == "__main__":
    unittest.main()
