"""Black-box acceptance tests for AMDE 7.1.1 core estimators & numerical reliability (R2 / M1)."""

from __future__ import annotations

import io
import pickle
import unittest

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import check_estimator

from amde.wrapper import AMDEClassifier, AMDERegressor


def _rare_multiclass_dataset(seed: int = 42):
    """D11-like 15-class imbalanced dataset where rarest classes have <5 training samples."""
    rng = np.random.RandomState(seed)
    counts = [30, 28, 25, 22, 20, 18, 15, 12, 10, 8, 6, 4, 3, 2, 2]
    X_parts, y_parts = [], []
    for cls_idx, count in enumerate(counts):
        center = np.zeros(8, dtype=np.float64)
        center[cls_idx % 8] = 3.0 * (1 + cls_idx // 8)
        X_parts.append(center + 0.35 * rng.randn(count, 8))
        y_parts.append(np.full(count, cls_idx, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


@pytest.mark.parametrize(
    "estimator_factory",
    [
        lambda: AMDEClassifier(time_budget=15, max_evaluations=5, seed=42, use_stacking=False, verbose=0),
        lambda: AMDERegressor(time_budget=15, max_evaluations=5, seed=42, use_stacking=False, verbose=0),
    ],
    ids=["AMDEClassifier", "AMDERegressor"],
)
def test_sklearn_check_estimator_suite(estimator_factory) -> None:
    """Verify full sklearn check_estimator compliance without xfail waivers."""
    check_estimator(estimator_factory())


class V711EstimatorContractsTests(unittest.TestCase):
    def test_b2_digits_multiclass_macro_f1_and_shapes(self) -> None:
        digits = load_digits()
        X = digits.data.astype(np.float64)
        y = digits.target
        split = int(0.75 * len(X))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        clf = AMDEClassifier(time_budget=8, seed=42, verbose=0)
        clf.fit(X_tr, y_tr)

        preds = clf.predict(X_te)
        proba = clf.predict_proba(X_te)

        self.assertEqual(preds.ndim, 1)
        self.assertEqual(preds.shape, (len(X_te),))
        self.assertEqual(proba.shape, (len(X_te), len(clf.classes_)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
        np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])
        macro_f1 = f1_score(y_te, preds, average="macro")
        self.assertGreater(macro_f1, 0.50, f"B2 digits Macro-F1 collapsed: {macro_f1:.4f}")

    def test_d11_rare_15class_alignment_and_non_collapse(self) -> None:
        X, y = _rare_multiclass_dataset(seed=7)
        split = int(0.75 * len(X))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        clf = AMDEClassifier(time_budget=6, seed=7, verbose=0)
        clf.fit(X_tr, y_tr)

        preds = clf.predict(X_te)
        proba = clf.predict_proba(X_te)

        self.assertEqual(preds.ndim, 1)
        self.assertEqual(preds.shape, (len(X_te),))
        self.assertEqual(proba.shape, (len(X_te), len(clf.classes_)))
        self.assertTrue(np.all(np.isfinite(proba)))
        np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])
        self.assertGreaterEqual(len(np.unique(preds)), 5, "D11 predictions collapsed to too few classes")
        macro_f1 = f1_score(y_te, preds, average="macro", zero_division=0)
        self.assertGreater(macro_f1, 0.25, f"D11 rare multiclass Macro-F1 collapsed: {macro_f1:.4f}")

    def test_d06_extreme_outliers_regression_bounded_finite(self) -> None:
        rng = np.random.RandomState(42)
        n_train, n_test, n_features = 160, 60, 8
        X_tr = rng.randn(n_train, n_features)
        X_te = rng.randn(n_test, n_features)
        y_tr = 2.5 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + 0.1 * rng.randn(n_train)
        y_te = 2.5 * X_te[:, 0] - 1.5 * X_te[:, 1] + 0.1 * rng.randn(n_test)

        # Inject 1e16 extreme outliers in features (OMEGA D06 failure mode)
        X_tr[0, 2] = 1e16
        X_tr[1, 3] = -1e16
        X_te[0, 2] = 1e16
        X_te[5, 4] = -1e16

        reg = AMDERegressor(time_budget=6, seed=42, verbose=0)
        reg.fit(X_tr, y_tr)
        preds = reg.predict(X_te)

        self.assertEqual(preds.shape, (n_test,))
        self.assertTrue(np.all(np.isfinite(preds)), "D06 predictions contain NaN/Inf")
        self.assertLess(np.max(np.abs(preds)), 1e8, "D06 predictions exploded")
        score = r2_score(y_te, preds)
        self.assertGreater(score, -5.0, f"D06 R2 exploded negatively: {score}")

    def test_constant_targets_supported_cleanly(self) -> None:
        rng = np.random.RandomState(11)
        X = rng.randn(50, 4)

        y_const_cls = np.full(50, 3, dtype=np.int64)
        clf = AMDEClassifier(time_budget=3, seed=11, verbose=0)
        clf.fit(X, y_const_cls)
        self.assertEqual(len(clf.classes_), 1)
        self.assertEqual(clf.classes_[0], 3)
        preds_cls = clf.predict(X[:10])
        proba_cls = clf.predict_proba(X[:10])
        self.assertEqual(preds_cls.shape, (10,))
        np.testing.assert_array_equal(preds_cls, np.full(10, 3))
        self.assertEqual(proba_cls.shape, (10, 1))
        np.testing.assert_allclose(proba_cls, np.ones((10, 1)))

        y_const_reg = np.full(50, 42.5, dtype=np.float64)
        reg = AMDERegressor(time_budget=3, seed=11, verbose=0)
        reg.fit(X, y_const_reg)
        preds_reg = reg.predict(X[:10])
        self.assertEqual(preds_reg.shape, (10,))
        np.testing.assert_allclose(preds_reg, np.full(10, 42.5), atol=1e-6)

    def test_non_finite_target_rejected(self) -> None:
        rng = np.random.RandomState(5)
        X = rng.randn(40, 4)
        for bad_val in (np.nan, np.inf, -np.inf):
            y_cls = np.array([0, 1] * 20, dtype=np.float64)
            y_cls[0] = bad_val
            with self.assertRaises(ValueError):
                AMDEClassifier(time_budget=2, seed=5, verbose=0).fit(X, y_cls)

            y_reg = rng.randn(40)
            y_reg[0] = bad_val
            with self.assertRaises(ValueError):
                AMDERegressor(time_budget=2, seed=5, verbose=0).fit(X, y_reg)

    def test_pipeline_cross_val_score_serialization_and_determinism(self) -> None:
        rng = np.random.RandomState(19)
        X = rng.randn(80, 5)
        y_cls = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
        y_reg = 1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.1 * rng.randn(80)

        pipe_cls = Pipeline([("scaler", StandardScaler()), ("amde", AMDEClassifier(time_budget=3, seed=19, verbose=0))])
        scores = cross_val_score(pipe_cls, X, y_cls, cv=2)
        self.assertEqual(len(scores), 2)
        self.assertTrue(np.all(np.isfinite(scores)))

        # Determinism & pickle/joblib round-trip
        c1 = AMDEClassifier(time_budget=10, max_evaluations=5, seed=19, use_stacking=False, verbose=0).fit(X, y_cls)
        c2 = clone(c1).fit(X, y_cls)
        np.testing.assert_allclose(c1.predict_proba(X[:15]), c2.predict_proba(X[:15]), atol=1e-6)

        c_pickle = pickle.loads(pickle.dumps(c1))
        np.testing.assert_array_equal(c1.predict(X[:15]), c_pickle.predict(X[:15]))

        buf = io.BytesIO()
        reg = AMDERegressor(time_budget=10, max_evaluations=5, seed=19, use_stacking=False, verbose=0).fit(X, y_reg)
        joblib.dump(reg, buf)
        buf.seek(0)
        reg_loaded = joblib.load(buf)
        np.testing.assert_allclose(reg.predict(X[:15]), reg_loaded.predict(X[:15]), atol=1e-6)

    def test_n_jobs_parameter_supported_for_1_and_2(self) -> None:
        rng = np.random.RandomState(23)
        X = rng.randn(90, 5)
        y_cls = (X[:, 0] - X[:, 1] > 0).astype(int)
        y_reg = 2.0 * X[:, 0] + 0.2 * rng.randn(90)

        clf1 = AMDEClassifier(time_budget=4, seed=23, n_jobs=1, verbose=0).fit(X, y_cls)
        clf2 = AMDEClassifier(time_budget=4, seed=23, n_jobs=2, verbose=0).fit(X, y_cls)
        self.assertTrue(clf1.is_fitted_ and clf2.is_fitted_)
        self.assertEqual(clf2.predict(X[:10]).shape, (10,))

        reg2 = AMDERegressor(time_budget=4, seed=23, n_jobs=2, verbose=0).fit(X, y_reg)
        self.assertTrue(reg2.is_fitted_)
        self.assertEqual(reg2.predict(X[:10]).shape, (10,))


if __name__ == "__main__":
    unittest.main()
