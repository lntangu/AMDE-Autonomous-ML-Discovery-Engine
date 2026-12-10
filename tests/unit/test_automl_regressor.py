"""Unit and integration tests for AMDERegressor, DynamicStackingRegressor, and AMDEClassifier parity."""

from __future__ import annotations

import pickle
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes, make_regression
from sklearn.model_selection import train_test_split

from amde import AMDEClassifier, AMDERegressor, DynamicStackingRegressor, EventLedger


class TestAutoMLRegressorAndClassifier(unittest.TestCase):
    def test_amde_regressor_diabetes_and_stacking_and_ledger(self) -> None:
        X, y = load_diabetes(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
        with tempfile.TemporaryDirectory() as td:
            ledger_file = Path(td) / "reg_ledger.sqlite3"
            reg = AMDERegressor(
                time_budget=8,
                max_evaluations=12,
                random_state=42,
                use_stacking=True,
                stacking_k=3,
                ledger_path=ledger_file,
                holdout_size=0.15,
            )
            reg.fit(X_tr, y_tr)
            self.assertTrue(reg.is_fitted_)
            self.assertEqual(reg._estimator_type, "regressor")
            self.assertTrue(reg.finalization_completed_)
            self.assertTrue(reg.is_stacking_active_)
            self.assertIsInstance(reg.best_estimator_, DynamicStackingRegressor)

            preds = reg.predict(X_te)
            self.assertEqual(preds.shape, (len(X_te),))
            self.assertTrue(np.all(np.isfinite(preds)))

            r2_val = reg.score(X_te, y_te)
            self.assertGreater(r2_val, 0.25, f"Expected meaningful diabetes R2, got {r2_val}")
            self.assertAlmostEqual(r2_val, reg.score_metric(X_te, y_te, "r2"), places=6)
            rmse_val = reg.score_metric(X_te, y_te, "rmse")
            neg_rmse = reg.score_metric(X_te, y_te, "neg_rmse")
            self.assertAlmostEqual(rmse_val, -neg_rmse, places=6)

            # Single-use holdout guard works cleanly
            h_score = reg.evaluate_holdout()
            self.assertTrue(np.isfinite(h_score))
            with self.assertRaises(RuntimeError):
                reg.evaluate_holdout()

            # Ledger verification
            ledger = EventLedger(ledger_file)
            ok, msg = ledger.verify_chain()
            ledger.close()
            self.assertTrue(ok, msg)

            # Pickle & sklearn clone compatibility
            raw = pickle.dumps(reg)
            unpickled = pickle.loads(raw)
            np.testing.assert_allclose(preds, unpickled.predict(X_te), rtol=1e-6, atol=1e-6)
            cloned = clone(reg)
            self.assertIsInstance(cloned, AMDERegressor)
            self.assertEqual(cloned.max_evaluations, 12)

    def test_amde_regressor_dataframe_nans_categories_and_neg_rmse_metric(self) -> None:
        X_num, y = make_regression(n_samples=160, n_features=6, noise=8.0, random_state=17)
        df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(6)])
        df["cat_a"] = ["alpha" if i % 3 == 0 else ("beta" if i % 3 == 1 else "gamma") for i in range(len(df))]
        df.loc[0:5, "f0"] = np.nan
        df.loc[3:7, "cat_a"] = None
        # Add duplicate rows so duplicate-aware split isolation is exercised for regression
        df_dup = pd.concat([df, df.iloc[:4]], ignore_index=True)
        y_dup = np.concatenate([y, y[:4]])

        X_tr, X_te, y_tr, y_te = train_test_split(df_dup, y_dup, test_size=0.20, random_state=17)
        reg = AMDERegressor(time_budget=6, max_evaluations=8, seed=17, metric="neg_rmse", use_stacking=True)
        reg.fit(X_tr, y_tr)
        # Negative finite scores (neg_rmse) must be stored in incumbent/frontier!
        self.assertLess(reg.best_val_score_, 0.0)
        self.assertGreater(len(reg.pareto_frontier_), 0)
        self.assertEqual(reg.validation_split_info_["cross_partition_overlap_count"], 0)
        preds = reg.predict(X_te)
        self.assertEqual(preds.shape, (len(X_te),))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertGreater(reg.score(X_te, y_te), 0.30)

    def test_amde_classifier_remains_intact(self) -> None:
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)
        clf = AMDEClassifier(time_budget=6, max_evaluations=8, random_state=42, use_stacking=True)
        clf.fit(X_tr, y_tr)
        acc = clf.score(X_te, y_te)
        self.assertGreater(acc, 0.88)
        proba = clf.predict_proba(X_te)
        self.assertEqual(proba.shape, (len(X_te), 2))


if __name__ == "__main__":
    unittest.main()
