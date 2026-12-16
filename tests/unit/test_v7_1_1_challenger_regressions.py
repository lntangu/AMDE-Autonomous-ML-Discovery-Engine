"""Gate 2 Challenger adversarial regression tests for AMDE 7.1.1."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

from amde.errors import InfrastructureError
from amde.storage.artifacts import ArtifactStore


class TestChallengerDataAndNumericalContracts(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed in this environment")
        if pd is None:
            self.skipTest("pandas not installed in this environment")
        if pd is None:
            self.skipTest("pandas not installed in this environment")

    def test_caller_inputs_not_mutated_during_fit(self) -> None:
        from amde import AMDEClassifier, AMDERegressor

        rng = np.random.RandomState(42)
        X = rng.randn(60, 5).astype(np.float64)
        X[0, 0] = np.nan
        X[1, 1] = np.inf
        X[2, 2] = 1e40
        y = np.array([0, 1] * 30, dtype=np.int64)
        X_bytes = X.tobytes()
        y_bytes = y.tobytes()

        clf = AMDEClassifier(time_budget=5, max_evaluations=3, seed=42)
        clf.fit(X, y)
        self.assertEqual(X.tobytes(), X_bytes)
        self.assertEqual(y.tobytes(), y_bytes)

        df = pd.DataFrame({
            "num": rng.randn(60),
            "cat": pd.Series(["a", "b", None] * 20, dtype="object"),
        })
        df_orig = df.copy(deep=True)
        y_s = pd.Series(rng.randn(60))
        y_s_orig = y_s.copy(deep=True)
        reg = AMDERegressor(time_budget=5, max_evaluations=3, seed=42)
        reg.fit(df, y_s)
        self.assertTrue(df.equals(df_orig))
        self.assertTrue(y_s.equals(y_s_orig))

    def test_d06_extreme_features_and_outliers_stay_bounded(self) -> None:
        from amde import AMDERegressor

        rng = np.random.RandomState(7)
        X = rng.randn(120, 6)
        X[:4, 0] = 1e16
        X[4:8, 1] = -1e16
        y = X[:, 2] * 2.5 + rng.randn(120) * 0.1
        y[0] = 1e12
        y[1] = -1e12
        reg = AMDERegressor(time_budget=6, max_evaluations=4, seed=42)
        reg.fit(X, y)
        preds = reg.predict(X)
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertLess(float(np.max(np.abs(preds))), 1e20)

    def test_multiclass_20_with_single_sample_rare_class(self) -> None:
        from amde import AMDEClassifier

        rng = np.random.RandomState(11)
        X = rng.randn(200, 6)
        y = np.concatenate([np.repeat(np.arange(19), 10), np.full(9, 0), np.array([19])])
        clf = AMDEClassifier(time_budget=6, max_evaluations=4, seed=42)
        clf.fit(X, y)
        preds = clf.predict(X[:20])
        proba = clf.predict_proba(X[:20])
        self.assertEqual(len(clf.classes_), 20)
        self.assertEqual(preds.shape, (20,))
        self.assertEqual(proba.shape, (20, 20))
        self.assertTrue(np.all(np.isfinite(proba)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])

    def test_repeated_fit_expired_deadline_preserves_is_fitted_state(self) -> None:
        """BUG-CHAL-04: Pre-fit TimeoutError must not clobber is_fitted_ on a fitted estimator."""
        from amde import AMDEClassifier

        rng = np.random.RandomState(42)
        X = rng.randn(50, 4)
        y = (X[:, 0] > 0).astype(int)
        clf = AMDEClassifier(time_budget=4, max_evaluations=2, seed=42)
        clf.fit(X, y)
        preds_before = clf.predict(X[:5])
        clf.set_params(external_deadline_s=time.monotonic() - 1.0)
        with self.assertRaises(TimeoutError):
            clf.fit(X, y)
        self.assertTrue(clf.is_fitted_)
        np.testing.assert_array_equal(clf.predict(X[:5]), preds_before)


class TestChallengerHardwareAndBudgetHonesty(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed in this environment")
        if pd is None:
            self.skipTest("pandas not installed in this environment")

    def test_device_gpu_with_disable_gpu_must_fail_explicitly(self) -> None:
        """BUG-CHAL-01: Requesting device='gpu' with AMDE_DISABLE_GPU=1 must fail, not silently run on CPU."""
        code = textwrap.dedent("""
            import os, numpy as np
            os.environ["AMDE_DISABLE_GPU"] = "1"
            from amde import AMDEClassifier
            if __name__ == "__main__":
                X = np.random.RandomState(42).randn(80, 6)
                y = (X[:, 0] > 0).astype(int)
                clf = AMDEClassifier(time_budget=5, max_evaluations=3, seed=42, device="gpu")
                clf.fit(X, y)
        """)
        env = os.environ.copy()
        env["AMDE_DISABLE_GPU"] = "1"
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(
            proc.returncode,
            0,
            f"Expected explicit failure when device='gpu' with AMDE_DISABLE_GPU=1, got rc=0: {proc.stdout}",
        )

    def test_engine_short_timeout_respects_wallclock_and_cleans_workers(self) -> None:
        """BUG-CHAL-02: AMDE4Engine with n_jobs=3 and short timeout must respect wall-clock budget."""
        from amde.engine import AMDE4Engine

        rng = np.random.RandomState(42)
        X = rng.randn(3000, 30).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        eng = AMDE4Engine(n_features=30, is_classification=True, seed=42, n_jobs=3, max_memory_mb=1024.0)
        t0 = time.monotonic()
        try:
            eng.search(
                X_train=X[:2400],
                y_train=y[:2400],
                X_val=X[2400:],
                y_val=y[2400:],
                budget=50,
                timeout_seconds=1.5,
            )
        finally:
            eng.close()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.5, f"AMDE4Engine exceeded 3x wallclock timeout: {elapsed:.2f}s vs 1.5s")


class TestChallengerPolyglotAndSecurity(unittest.TestCase):
    def test_split_grouping_does_not_collide_nan_with_finite_sentinel(self) -> None:
        """BUG-CHAL-03: split.compute_duplicate_groups must not map NaN to finite 1.23456789012345e300."""
        try:
            from amde.validation.split import compute_duplicate_groups
        except ImportError:
            self.skipTest("amde.validation.split dependencies not installed in this environment")

        sub_min = np.nextafter(0.0, 1.0)
        X = np.array([
            [0.0, np.nan, np.inf, sub_min],
            [-0.0, np.nan, np.inf, sub_min],
            [0.0, 1.23456789012345e300, np.inf, sub_min],
        ], dtype=np.float64)
        groups = compute_duplicate_groups(X)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2], "NaN collided with finite sentinel 1.23456789012345e300")

    def test_c99_sanitize_clip_f64_boundary_contracts(self) -> None:
        try:
            from amde.v6 import _algir_native
        except ImportError:
            self.skipTest("_algir_native C99 extension not built in this Python environment")

        in_valid = np.array([1.0, np.nan, np.inf, -np.inf, 1e40, 5.0, -5.0, 0.0], dtype=np.float64)
        out_valid = np.empty_like(in_valid)

        with self.assertRaises(ValueError):
            _algir_native.sanitize_clip_f64(np.arange(16, dtype=np.float64)[::2], out_valid, 3.4e38, -2.0, 2.0)

        ro_out = np.empty_like(in_valid)
        ro_out.flags.writeable = False
        with self.assertRaises(ValueError):
            _algir_native.sanitize_clip_f64(in_valid, ro_out, 3.4e38, -2.0, 2.0)

        backing = np.arange(16, dtype=np.float64)
        with self.assertRaises(ValueError):
            _algir_native.sanitize_clip_f64(backing[0:8], backing[4:12], 3.4e38, -2.0, 2.0)

        with self.assertRaises(ValueError):
            _algir_native.sanitize_clip_f64(in_valid, out_valid, 3.4e38, 5.0, -5.0)

        inplace = in_valid.copy()
        nc, ic, cc = _algir_native.sanitize_clip_f64(inplace, inplace, 3.4e38, -2.0, 2.0)
        self.assertEqual((nc, ic, cc), (1, 3, 2))
        np.testing.assert_allclose(inplace, [1.0, np.nan, np.nan, np.nan, np.nan, 2.0, -2.0, 0.0], equal_nan=True)

    def test_artifact_store_blocks_traversal_symlinks_and_nul(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            outside = td_path / "secret.txt"
            outside.write_text("SECRET")
            store = ArtifactStore(td_path / "store")
            for bad in ("../secret.txt", "..\\secret.txt", "aa/bb\x00.txt", str(outside)):
                with self.assertRaises(InfrastructureError):
                    store.read_bytes(bad)
            (td_path / "store" / "ab").mkdir(parents=True, exist_ok=True)
            (td_path / "store" / "ab" / "sym.txt").symlink_to(outside)
            with self.assertRaises(InfrastructureError):
                store.read_bytes("ab/sym.txt")


if __name__ == "__main__":
    unittest.main()
