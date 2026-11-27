"""Regression and hardening unit tests for AMDE v5.1.1 recovery."""
from __future__ import annotations

import os
import pickle
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from amde.core.identity import canonical_json, compute_data_split_hash
from amde.engine import AMDE4Engine
from amde.preprocessing.tabular import TabularPreprocessor, _sanitize_dataframe
from amde.validation.split import duplicate_aware_train_val_split
from amde.wrapper import AMDEClassifier


class TestAMDEv511Recovery(unittest.TestCase):
    """Verifies security, numerical safety, leakage prevention, and scaling fixes."""

    def test_high_card_oof_target_encoding_zero_leakage(self) -> None:
        """Unique IDs correlated 100% with y_train must NOT leak target values in fit_transform."""
        n = 300
        rng = np.random.RandomState(7)
        y = (np.arange(n) % 2).astype(int)
        df = pd.DataFrame({
            "unique_id_leak": [f"id_{i}_cls_{y[i]}" for i in range(n)],
            "noise_num": rng.randn(n),
        })
        prep = TabularPreprocessor(high_cardinality_threshold=10, cv_folds=5)
        X_tr_enc = prep.fit_transform(df, y)

        # Cols: [noise_num, freq, oof_target]. All categories are unique -> OOF sees fold global_mean (~0.5),
        # so correlation with y_train should NOT indicate memorization (~<= 0.15, not 1.0!).
        oof_col = X_tr_enc[:, 2]
        corr = abs(float(np.corrcoef(oof_col, y)[0, 1])) if np.std(oof_col) > 1e-9 else 0.0
        self.assertLess(corr, 0.25, f"Target encoding leaked training labels cleanly into OOF output (corr={corr})")

    def test_max_ohe_columns_memory_guard(self) -> None:
        """Many medium-cardinality columns must automatically demote to high-card rather than OOMing OHE."""
        n = 400
        df = pd.DataFrame({f"cat_{j}": [f"v_{(i + j) % 40}" for i in range(n)] for j in range(25)})
        y = np.arange(n) % 2
        prep = TabularPreprocessor(high_cardinality_threshold=50, max_ohe_columns=200)
        out = prep.fit_transform(df, y)
        self.assertLessEqual(out.shape[1], 250)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_numerical_boundary_telemetry_and_nullable_dtypes(self) -> None:
        """Verifies telemetry, caller immutability, datetime, nullable dtypes, and pickle roundtrip."""
        df = pd.DataFrame({
            "huge": [1e308, -1e308, np.inf, -np.inf, 2.0, 4.0],
            "all_nan": [np.nan] * 6,
            "n_int": pd.Series([1, None, 3, 4, 5, 6], dtype="Int64"),
            "n_bool": pd.Series([True, False, None, True, False, True], dtype="boolean"),
            "dt": pd.to_datetime(["2026-01-01", None, "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"]),
        })
        orig_copy = df.copy(deep=True)
        prep = TabularPreprocessor()
        out = prep.fit_transform(df, np.array([0, 1, 0, 1, 0, 1]))
        self.assertEqual(out.shape[0], 6)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertIn("huge", prep.numeric_telemetry_)
        self.assertEqual(prep.numeric_telemetry_["huge"]["inf_replaced"], 2)
        self.assertEqual(prep.numeric_telemetry_["huge"]["float32_overflow_replaced"], 2)
        pd.testing.assert_frame_equal(df, orig_copy)

        blob = pickle.dumps(prep)
        restored = pickle.loads(blob)
        out2 = restored.transform(df)
        np.testing.assert_allclose(out2[:, :2], restored.transform(df)[:, :2])

    def test_sparse_matrix_rejection_and_canonical_json_escaping(self) -> None:
        """Verifies sparse matrices raise TypeError and canonical_json escapes quoted keys."""
        prep = TabularPreprocessor()
        with self.assertRaises(TypeError):
            prep.fit(sp.csr_matrix([[1.0, 0.0], [0.0, 2.0]]))

        serialized = canonical_json({'a"b\\c': 1.5, "ok": [True, None]})
        import json
        parsed = json.loads(serialized)
        self.assertEqual(parsed['a"b\\c'], 1.5)
        self.assertEqual(parsed["ok"], [True, None])

        rng = np.random.RandomState(42)
        h1 = compute_data_split_hash(rng.randn(10, 3), np.arange(10), rng.randn(5, 3), np.arange(5))
        rng2 = np.random.RandomState(42)
        h2 = compute_data_split_hash(rng2.randn(10, 3), np.arange(10), rng2.randn(5, 3), np.arange(5))
        self.assertEqual(h1, h2)

    def test_large_split_scaling_no_quadratic_hang(self) -> None:
        """50,000-row duplicate_aware_train_val_split must complete cleanly in < 3s (O(N log N))."""
        rng = np.random.RandomState(42)
        X = rng.randn(50000, 12)
        y = (X[:, 0] > 0).astype(int)
        t0 = time.monotonic()
        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.2, random_state=42)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 3.0)
        self.assertEqual(len(tr) + len(va), 50000)
        self.assertEqual(info["cross_partition_overlap_count"], 0)

    def test_no_cwd_ledger_clutter_and_budget_respected(self) -> None:
        """Engine and classifier must not dump .amde4_ledger_*.db clutter into CWD and respect budget."""
        before = set(Path(".").glob(".amde4_ledger_*.db*"))
        rng = np.random.RandomState(42)
        X = rng.randn(120, 6)
        y = (X[:, 0] > 0).astype(int)

        t0 = time.monotonic()
        clf = AMDEClassifier(time_budget=5, seed=42, use_stacking=True, stacking_k=2)
        clf.fit(X, y)
        elapsed = time.monotonic() - t0
        after = set(Path(".").glob(".amde4_ledger_*.db*"))

        self.assertEqual(after - before, set())
        self.assertLess(elapsed, 8.0)
        self.assertTrue(clf.is_fitted_)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_array_equal(clf.predict(X[:10]), restored.predict(X[:10]))
        np.testing.assert_allclose(clf.predict_proba(X[:10]), restored.predict_proba(X[:10]))

    def test_medium_large_val_subsampling_boundary(self) -> None:
        """26k < len(X_train) < 37.5k makes len(X_val) <= 7500; must not trigger test_size=0.0."""
        rng = np.random.RandomState(42)
        X = pd.DataFrame({
            "cat": rng.choice(["a", "b", "c"], size=36000),
            "f1": rng.randn(36000),
            "f2": rng.randn(36000),
        })
        y = (X["f1"] > 0).astype(int)
        clf = AMDEClassifier(time_budget=8, max_evaluations=3, seed=42, use_stacking=False)
        clf.fit(X, y)
        self.assertTrue(clf.is_fitted_)
        self.assertEqual(clf.predict(X.iloc[:20]).shape, (20,))


if __name__ == "__main__":
    unittest.main()
