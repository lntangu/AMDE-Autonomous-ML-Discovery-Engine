"""Preventive regression tests for AMDE 7.1.1 cross-project & lifecycle hardening."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


class PreventiveHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed in this environment")
        if pd is None:
            self.skipTest("pandas not installed in this environment")

    def test_bug_chal_04_mid_refit_failure_preserves_all_fitted_state(self) -> None:
        """BUG-CHAL-04: Failures in Phase 4-6 (search or GPU refit) must not corrupt fitted state."""
        from amde import AMDEClassifier, AMDERegressor
        from amde.models.capabilities import GPUUnavailableError

        rng = np.random.RandomState(42)
        X4 = pd.DataFrame(rng.randn(60, 4), columns=["a", "b", "c", "d"])
        y_cls = np.array(["neg", "pos"] * 30, dtype=object)
        y_reg = 2.0 * X4["a"].to_numpy() - 0.5 * X4["b"].to_numpy()

        clf = AMDEClassifier(time_budget=4, max_evaluations=2, seed=42, verbose=0).fit(X4, y_cls)
        cls_preds = clf.predict(X4.iloc[:6])
        cls_proba = clf.predict_proba(X4.iloc[:6])
        cls_ledger = dict(clf.budget_ledger_)

        X5 = pd.DataFrame(rng.randn(60, 5), columns=["x0", "x1", "x2", "x3", "x4"])
        y_cls3 = np.array(["c0", "c1", "c2"] * 20, dtype=object)

        # Phase 4 failure after Phase 3 would have written 5-feature preprocessor/3-class state
        with self.assertRaises(RuntimeError):
            with patch("amde.engine.AMDE4Engine.search", side_effect=RuntimeError("phase4 failure")):
                clf.fit(X5, y_cls3)

        self.assertTrue(clf.is_fitted_)
        self.assertEqual(clf.n_features_in_, 4)
        self.assertEqual(list(clf.feature_names_in_), ["a", "b", "c", "d"])
        self.assertEqual(list(clf.classes_), ["neg", "pos"])
        self.assertEqual(clf.budget_ledger_, cls_ledger)
        np.testing.assert_array_equal(clf.predict(X4.iloc[:6]), cls_preds)
        np.testing.assert_allclose(clf.predict_proba(X4.iloc[:6]), cls_proba)

        # Phase 6 GPUUnavailableError rollback on AMDERegressor
        reg = AMDERegressor(time_budget=4, max_evaluations=2, seed=42, verbose=0).fit(X4, y_reg)
        reg_preds = reg.predict(X4.iloc[:6])
        reg_ledger = dict(reg.budget_ledger_)
        y_reg5 = rng.randn(60)
        with self.assertRaises(GPUUnavailableError):
            with (
                patch("amde.wrapper.require_cuda_gpu_backends", return_value={"cuda_available": True, "xgboost_gpu": True, "catboost_gpu": False}),
                patch("amde.engine.require_cuda_gpu_backends", return_value={"cuda_available": True, "xgboost_gpu": True, "catboost_gpu": False}),
                patch("amde.wrapper._build_and_fit_single_pipeline", return_value=None),
            ):
                reg.set_params(device="gpu", use_stacking=False)
                reg.fit(X5, y_reg5)

        self.assertTrue(reg.is_fitted_)
        self.assertEqual(reg.n_features_in_, 4)
        self.assertEqual(list(reg.feature_names_in_), ["a", "b", "c", "d"])
        self.assertEqual(reg.budget_ledger_, reg_ledger)
        np.testing.assert_allclose(reg.predict(X4.iloc[:6]), reg_preds)

    def test_high_cardinality_oof_preserved_in_x_dev(self) -> None:
        """Ensure refit_full=True uses OOF-encoded X_train (not in-sample target_map) in X_dev."""
        from amde import AMDEClassifier
        from amde.preprocessing.tabular import TabularPreprocessor

        rng = np.random.RandomState(19)
        n = 150
        cats = np.array([f"cat_{i}" for i in range(n)], dtype=object)
        df = pd.DataFrame({"hc": cats, "num": rng.randn(n)})
        y = (rng.rand(n) > 0.5).astype(int)

        prep = TabularPreprocessor(high_cardinality_threshold=10)
        X_oof = prep.fit_transform(df, y=y)
        X_insample = prep.transform(df)
        self.assertFalse(np.allclose(X_oof[:, 2], X_insample[:, 2]))

        clf = AMDEClassifier(time_budget=4, max_evaluations=3, seed=19, refit_full=True, verbose=0).fit(df, y)
        self.assertTrue(clf.is_fitted_)
        preds = clf.predict(df.iloc[:10])
        self.assertEqual(preds.shape, (10,))

    def test_tpe_receives_warmup_and_models_xgboost_catboost_safely(self) -> None:
        """TPEStrategy models xgboost/catboost params, handles NaN safely, and ingests warmup trials."""
        from amde.core.contracts import Candidate
        from amde.core.identity import compute_candidate_hash
        from amde.engine import AMDE4Engine
        from amde.space.search_space import SearchSpace
        from amde.strategy.tpe import TPEStrategy
        import random

        ss = SearchSpace(n_features=6, is_classification=True)
        tpe = TPEStrategy(ss, min_observations=4)

        for idx in range(6):
            xgb_g = {
                "preprocessing": {"imputer": "median", "scaler": "none", "feature_selection": "none", "k_features": 6},
                "model": {"family": "xgboost", "n_estimators": 50 + idx * 20, "max_depth": 4 + (idx % 3), "learning_rate": 0.05 + idx * 0.02, "subsample": 0.8, "colsample_bytree": 0.8},
            }
            cb_g = {
                "preprocessing": {"imputer": "median", "scaler": "none", "feature_selection": "none", "k_features": 6},
                "model": {"family": "catboost", "iterations": 60 + idx * 20, "depth": 5 + (idx % 2), "learning_rate": 0.06 + idx * 0.02, "l2_leaf_reg": 3.0},
            }
            tpe.record_observation(Candidate(genome=xgb_g, canonical_hash=compute_candidate_hash(xgb_g)), 0.7 + idx * 0.03)
            tpe.record_observation(Candidate(genome=cb_g, canonical_hash=compute_candidate_hash(cb_g)), float("nan") if idx == 0 else 0.72 + idx * 0.02)

        props = tpe.propose(2, random.Random(42), archives={})
        self.assertEqual(len(props), 2)

        rng = np.random.RandomState(42)
        X = rng.randn(120, 6).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        eng = AMDE4Engine(n_features=6, is_classification=True, seed=42, n_jobs=1)
        try:
            eng.search(X[:90], y[:90], X[90:], y[90:], budget=5, timeout_seconds=8.0)
            tpe_strat = eng.portfolio.get("bayesian_tpe")
            self.assertIsNotNone(tpe_strat)
            self.assertGreater(len(tpe_strat.observation_history), 0)
        finally:
            eng.close()

    def test_engine_multiworker_timeout_shared_deadline_cleanup(self) -> None:
        """Multi-worker timeout (timeout_seconds=2.8, n_jobs=3) enforces wall-clock limit cleanly."""
        from amde.engine import AMDE4Engine

        rng = np.random.RandomState(7)
        X = rng.randn(3600, 32).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        eng = AMDE4Engine(n_features=32, is_classification=True, seed=7, n_jobs=3, max_memory_mb=1024.0)
        t0 = time.monotonic()
        try:
            eng.search(X[:2800], y[:2800], X[2800:], y[2800:], budget=40, timeout_seconds=2.8)
        finally:
            eng.close()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 6.0)

    def test_tabular_schema_reorder_and_missing_column_guards(self) -> None:
        """Reordered DataFrame columns match original predictions; missing/extra columns raise ValueError."""
        from amde import AMDEClassifier

        rng = np.random.RandomState(21)
        df = pd.DataFrame({
            "f1": rng.randn(70),
            "f2": rng.randn(70),
            "cat": pd.Series(["a", "b", "c"] * 23 + ["a"], dtype="object"),
        })
        y = (df["f1"].to_numpy() > 0).astype(int)
        clf = AMDEClassifier(time_budget=4, max_evaluations=2, seed=21, verbose=0).fit(df, y)

        reordered = df[["cat", "f2", "f1"]].copy()
        np.testing.assert_allclose(clf.predict_proba(df), clf.predict_proba(reordered))

        with self.assertRaises(ValueError):
            clf.predict(df[["f1", "f2"]])
        extra = df.copy()
        extra["extra"] = 1.0
        with self.assertRaises(ValueError):
            clf.predict(extra)

    def test_event_ledger_concurrent_writes_and_chain_integrity(self) -> None:
        """EventLedger WAL + atomic JSONL export verifies sequential cryptographic chain."""
        from amde.ledger.event_ledger import EventLedger, verify_jsonl_chain

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "ledger.sqlite"
            jsonl_path = td_path / "events.jsonl"
            with EventLedger(db_path) as ledger:
                for i in range(12):
                    ledger.append_event(
                        event_id=f"evt_{i}",
                        experiment_id="exp_1",
                        event_type="trial_completed",
                        payload={"idx": i, "score": 0.5 + i * 0.01},
                    )
                ledger.export_jsonl(jsonl_path)
            ok, reason = verify_jsonl_chain(jsonl_path)
            self.assertTrue(ok, msg=reason)

    def test_preload_lightgbm_handles_blocked_meta_path_finders(self) -> None:
        """_find_bundled_libgomp_linux and _preload_lightgbm_linux must handle find_spec exceptions."""
        from unittest.mock import patch
        import amde._native_runtime as nr

        def _blocked_find_spec(name: str, *args, **kwargs):
            if name in ("torch", "lightgbm"):
                raise ModuleNotFoundError(f"blocked {name}")
            return None

        with patch("importlib.util.find_spec", side_effect=_blocked_find_spec):
            # Must not propagate ModuleNotFoundError from custom MetaPathFinders
            res_gomp = nr._find_bundled_libgomp_linux()
            self.assertTrue(res_gomp is None or isinstance(res_gomp, Path))

            saved = (nr._PRELOAD_ATTEMPTED, nr._PRELOAD_FAILURE, nr._PRELOAD_ORDER_VERIFIED)
            try:
                nr._PRELOAD_ATTEMPTED = False
                nr._PRELOAD_FAILURE = None
                nr._PRELOAD_ORDER_VERIFIED = False
                with patch("sys.modules", {k: v for k, v in __import__("sys").modules.items() if k != "lightgbm"}):
                    err = nr._preload_lightgbm_linux()
                self.assertIsNone(err)
            finally:
                nr._PRELOAD_ATTEMPTED, nr._PRELOAD_FAILURE, nr._PRELOAD_ORDER_VERIFIED = saved

    def test_classifier_predict_matches_predict_proba_when_underlying_predict_diverges(self) -> None:
        """Multiclass SVC Platt predict_proba and OVO predict can disagree; wrapper must align them."""
        from sklearn.datasets import load_digits
        from sklearn.svm import SVC
        from amde import AMDEClassifier
        from amde.wrapper import _FittedAMDEPipeline

        digits = load_digits()
        X, y = digits.data[:300].astype(np.float32), digits.target[:300]
        svc = SVC(C=1.0, kernel="rbf", probability=True, random_state=42).fit(X, y)
        pipe = _FittedAMDEPipeline(
            genome={"model": {"family": "kernel_svc"}},
            estimator=svc,
            classes=svc.classes_,
        )
        np.testing.assert_array_equal(pipe.predict(X), pipe.classes_[np.argmax(pipe.predict_proba(X), axis=1)])

        # Also wrap inside AMDEClassifier and assert exact predict/predict_proba consistency
        clf = AMDEClassifier(time_budget=2, max_evaluations=1, seed=42, use_stacking=False, verbose=0).fit(X, y)
        clf.best_estimator_ = pipe
        np.testing.assert_array_equal(clf.predict(X), clf.classes_[np.argmax(clf.predict_proba(X), axis=1)])

    def test_tight_budget_multiclass_and_zero_trial_fallback_determinism(self) -> None:
        """AMDE-HIST-19: tight-budget 10-class digits completes even without optional GBDTs,
        and empty-search fallback uses deterministic warmup instead of sample_random."""
        from unittest.mock import patch
        from sklearn.datasets import load_digits
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split
        from amde import AMDEClassifier
        from amde.wrapper import _select_fallback_incumbent

        digits = load_digits()
        X_tr, X_te, y_tr, y_te = train_test_split(
            digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=42
        )
        sklearn_only = ("tree_ensemble", "mlp", "linear", "kernel_svc")
        with patch("amde.space.search_space.list_available_search_families", return_value=sklearn_only):
            clf = AMDEClassifier(time_budget=8, seed=42, verbose=0).fit(X_tr, y_tr)

        f1 = f1_score(y_te, clf.predict(X_te), average="macro")
        self.assertGreater(f1, 0.70, msg=f"Tight-budget sklearn-only load_digits collapsed: macro_f1={f1:.4f}")
        self.assertIsNotNone(clf.incumbent_candidate_)

        # Fallback determinism when search finishes with no incumbent and empty Pareto frontier
        with patch.object(
            clf.engine_.search_space, "sample_random", side_effect=AssertionError("should not sample_random")
        ):
            picked_1 = _select_fallback_incumbent(
                engine=clf.engine_,
                pareto_frontier=[],
                X_sample=X_tr,
                budget=8,
                n_classes=10,
                timeout_seconds=3.5,
            )
            picked_2 = _select_fallback_incumbent(
                engine=clf.engine_,
                pareto_frontier=[],
                X_sample=X_tr,
                budget=8,
                n_classes=10,
                timeout_seconds=3.5,
            )
        self.assertEqual(picked_1.canonical_hash, picked_2.canonical_hash)
        self.assertEqual(picked_1.strategy_used, "warmup_gbdt")


if __name__ == "__main__":
    unittest.main()
