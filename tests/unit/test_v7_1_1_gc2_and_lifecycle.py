"""Black-box acceptance tests for AMDE 7.1.1 GC2 compatibility & lifecycle contracts (R1-R4)."""

from __future__ import annotations

import os
import string
import subprocess
import sys
import textwrap
import time
import unittest
from unittest.mock import patch

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


def _bits_to_f64(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint64).view(np.float64)[0])


def _canonical_partition(groups: np.ndarray) -> tuple[int, ...]:
    mapping: dict[int, int] = {}
    out: list[int] = []
    for g in groups.tolist():
        gid = mapping.get(g)
        if gid is None:
            gid = len(mapping)
            mapping[g] = gid
        out.append(gid)
    return tuple(out)


class TestGC2AndLifecycleContracts(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed in this environment")
        if pd is None:
            self.skipTest("pandas not installed in this environment")

    def test_bug_chal_01_regressor_device_gpu_with_disable_gpu_fails_explicitly(self) -> None:
        """BUG-CHAL-01: AMDERegressor(device='gpu') with AMDE_DISABLE_GPU=1 must fail explicitly."""
        for label, y_expr in (
            ("continuous", "X[:, 0] * 2.0 + 0.5"),
            ("constant", "np.full(len(X), 3.25, dtype=np.float64)"),
        ):
            with self.subTest(target=label):
                code = textwrap.dedent(f"""
                    import os, numpy as np
                    os.environ["AMDE_DISABLE_GPU"] = "1"
                    from amde import AMDERegressor
                    if __name__ == "__main__":
                        X = np.random.RandomState(42).randn(80, 6)
                        y = {y_expr}
                        reg = AMDERegressor(time_budget=5, max_evaluations=3, seed=42, device="gpu")
                        reg.fit(X, y)
                """)
                env = os.environ.copy()
                env["AMDE_DISABLE_GPU"] = "1"
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    check=False,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertNotEqual(
                    proc.returncode,
                    0,
                    f"Expected explicit failure for AMDERegressor(device='gpu') ({label}) "
                    f"with AMDE_DISABLE_GPU=1, got rc=0: {proc.stdout}",
                )

    def test_bug_chal_03_nan_bit_patterns_and_fallback_parity(self) -> None:
        """BUG-CHAL-03: Signed zero, all NaN bit-patterns, and sentinel floats across ndarray & mixed DataFrame."""
        from amde.validation.split import (
            compute_duplicate_groups,
            get_split_native_telemetry,
        )

        subnormal = float(np.nextafter(0.0, 1.0))
        qnan = float(np.nan)
        neg_qnan = float(-np.nan)
        snan = _bits_to_f64(0x7FF0000000000001)
        payload_neg_qnan = _bits_to_f64(0xFFF8000000000042)

        # Build rows where column 0 varies across edge floats while column 1 is constant.
        values = [
            0.0,                   # 0: +0.0
            -0.0,                  # 1: -0.0  (must match row 0)
            qnan,                  # 2: quiet NaN
            neg_qnan,              # 3: negative NaN (must match row 2)
            snan,                  # 4: signaling NaN 0x7ff0000000000001 (must match row 2)
            payload_neg_qnan,      # 5: negative payloaded NaN 0xfff8000000000042 (must match row 2)
            1.23456789012345e300,  # 6: former finite sentinel (must NOT collide with NaN)
            1.23456789012345e-300, # 7: tiny normal float
            subnormal,             # 8: min positive subnormal
            float(np.inf),         # 9: +inf
            float(-np.inf),        # 10: -inf
        ]

        # Build ndarray directly in uint64 bit space for NaNs so bit-patterns are preserved verbatim.
        bit_patterns = [
            np.float64(0.0).view(np.uint64),
            np.float64(-0.0).view(np.uint64),
            np.uint64(0x7FF8000000000000),
            np.uint64(0xFFF8000000000000),
            np.uint64(0x7FF0000000000001),
            np.uint64(0xFFF8000000000042),
            np.float64(1.23456789012345e300).view(np.uint64),
            np.float64(1.23456789012345e-300).view(np.uint64),
            np.float64(subnormal).view(np.uint64),
            np.float64(np.inf).view(np.uint64),
            np.float64(-np.inf).view(np.uint64),
        ]
        X_u64 = np.column_stack([
            np.array(bit_patterns, dtype=np.uint64),
            np.full(len(bit_patterns), np.float64(1.0).view(np.uint64), dtype=np.uint64),
        ])
        X_nd = X_u64.view(np.float64)

        df_mixed = pd.DataFrame({
            "num": pd.Series(X_nd[:, 0], dtype=np.float64),
            "cat": pd.Series(["alpha"] * len(values), dtype="string"),
        })

        def _assert_expected_groups(groups: np.ndarray, context: str) -> None:
            self.assertEqual(groups.shape, (len(values),), msg=context)
            # -0.0 == +0.0
            self.assertEqual(groups[0], groups[1], msg=f"{context}: -0.0 != +0.0")
            # All NaN bit-patterns share one group
            nan_groups = {int(groups[i]) for i in (2, 3, 4, 5)}
            self.assertEqual(len(nan_groups), 1, msg=f"{context}: NaN bit-patterns diverged: {groups[2:6]}")
            nan_gid = int(groups[2])
            # None of the distinct non-NaN edge values collide with NaN or each other
            distinct_non_nan = [0, 6, 7, 8, 9, 10]
            seen = {nan_gid}
            for idx in distinct_non_nan:
                gid = int(groups[idx])
                self.assertNotEqual(gid, nan_gid, msg=f"{context}: row {idx} ({values[idx]!r}) collided with NaN")
                self.assertNotIn(gid, seen, msg=f"{context}: row {idx} collided with another distinct value")
                seen.add(gid)

        # 1) Default path (Rust native when available, else Python)
        g_nd_default = compute_duplicate_groups(X_nd)
        _assert_expected_groups(g_nd_default, "ndarray default")

        g_df_default = compute_duplicate_groups(df_mixed)
        _assert_expected_groups(g_df_default, "mixed DataFrame default")

        # 2) Explicit Python fallback path (bypassing Rust native module)
        tel_before = get_split_native_telemetry()
        with patch("amde.validation.split._get_split_native_mod", return_value=None):
            g_nd_py = compute_duplicate_groups(X_nd)
            g_df_py = compute_duplicate_groups(df_mixed)
        tel_after = get_split_native_telemetry()

        self.assertGreaterEqual(
            tel_after.get("python_fallback_calls", 0) - tel_before.get("python_fallback_calls", 0),
            2,
        )
        _assert_expected_groups(g_nd_py, "ndarray python fallback")
        _assert_expected_groups(g_df_py, "mixed DataFrame python fallback")

        self.assertEqual(_canonical_partition(g_nd_default), _canonical_partition(g_nd_py))
        self.assertEqual(_canonical_partition(g_df_default), _canonical_partition(g_df_py))
        self.assertEqual(_canonical_partition(g_nd_default), _canonical_partition(g_df_default))

    def test_bug_chal_04_repeated_fit_failures_preserve_fitted_state(self) -> None:
        """BUG-CHAL-04: Expired deadline and Phase 2/3 ValueErrors must preserve fitted state."""
        from amde import AMDEClassifier, AMDERegressor

        rng = np.random.RandomState(42)
        X = rng.randn(60, 4)
        y_cls = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(int)
        y_reg = 2.0 * X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.randn(60)
        X_probe = X[:8].copy()

        for kind, est, y in (
            ("classifier", AMDEClassifier(time_budget=4, max_evaluations=3, seed=42, verbose=0), y_cls),
            ("regressor", AMDERegressor(time_budget=4, max_evaluations=3, seed=42, verbose=0), y_reg),
        ):
            with self.subTest(estimator=kind):
                est.fit(X, y)
                self.assertTrue(est.is_fitted_)
                preds_before = est.predict(X_probe)
                ledger_before = dict(est.budget_ledger_)
                sha_before = est.ledger_sha256_
                classes_before = est.classes_.copy() if kind == "classifier" else None
                proba_before = est.predict_proba(X_probe) if kind == "classifier" else None

                # 1) Expired external_deadline_s -> TimeoutError
                est.set_params(external_deadline_s=time.monotonic() - 1.0)
                with self.assertRaises(TimeoutError):
                    est.fit(X, y)
                self.assertTrue(est.is_fitted_)
                np.testing.assert_array_equal(est.predict(X_probe), preds_before)
                if kind == "classifier":
                    np.testing.assert_array_equal(est.classes_, classes_before)
                    np.testing.assert_allclose(est.predict_proba(X_probe), proba_before)
                self.assertEqual(est.budget_ledger_, ledger_before)
                self.assertEqual(est.ledger_sha256_, sha_before)

                # 2) Clear deadline, trigger Phase 2/3 ValueError (NaN in y, wrong X length, empty X)
                est.set_params(external_deadline_s=None)

                y_nan = y.astype(np.float64, copy=True)
                y_nan[0] = np.nan
                bad_inputs = (
                    ("nan_in_y", X, y_nan),
                    ("shape_mismatch", X[:10], y),
                    ("empty_X", np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=y.dtype)),
                )
                for err_case, X_bad, y_bad in bad_inputs:
                    with self.subTest(estimator=kind, error_case=err_case):
                        with self.assertRaises(ValueError):
                            est.fit(X_bad, y_bad)
                        self.assertTrue(est.is_fitted_)
                        np.testing.assert_array_equal(est.predict(X_probe), preds_before)
                        if kind == "classifier":
                            np.testing.assert_array_equal(est.classes_, classes_before)
                            np.testing.assert_allclose(est.predict_proba(X_probe), proba_before)
                        self.assertEqual(est.budget_ledger_, ledger_before)
                        self.assertEqual(est.ledger_sha256_, sha_before)

    def test_gc2_mixed_dataframe_contract_and_telemetry(self) -> None:
        """GC2 compatibility: mixed DataFrame, holdout_size=0, ledger_sha256_, classes_, predict_proba."""
        from amde import AMDEClassifier, AMDERegressor

        rng = np.random.RandomState(42)
        n = 90
        num1 = rng.randn(n)
        num1[[3, 17, 44]] = np.nan
        num2 = rng.randn(n) * 10.0
        cat_obj = pd.Series(
            rng.choice(["red", "green", "blue", None], size=n, p=[0.35, 0.3, 0.25, 0.1]),
            dtype="object",
        )
        cat_str = pd.Series(
            rng.choice(["x1", "x2", pd.NA], size=n, p=[0.45, 0.45, 0.1]),
            dtype=pd.StringDtype(),
        )
        df = pd.DataFrame({
            "num1": num1,
            "num2": num2,
            "cat_obj": cat_obj,
            "cat_str": cat_str,
        })
        df_orig = df.copy(deep=True)

        y_cls = pd.Series(np.where(num2 > 0.0, "pos", "neg"), dtype="object")
        y_cls_orig = y_cls.copy(deep=True)

        clf = AMDEClassifier(time_budget=5, max_evaluations=4, seed=42, holdout_size=0, verbose=0)
        clf.fit(df, y_cls)
        self.assertTrue(df.equals(df_orig), "AMDEClassifier.fit mutated caller DataFrame")
        self.assertTrue(y_cls.equals(y_cls_orig), "AMDEClassifier.fit mutated caller y Series")
        self.assertIsNone(clf._holdout_data_)
        self.assertTrue(hasattr(clf, "classes_"))
        self.assertEqual(set(clf.classes_.tolist()), {"neg", "pos"})

        preds_cls = clf.predict(df)
        proba_cls = clf.predict_proba(df)
        self.assertTrue(df.equals(df_orig), "AMDEClassifier.predict/predict_proba mutated caller DataFrame")
        self.assertEqual(preds_cls.shape, (n,))
        self.assertEqual(proba_cls.shape, (n, len(clf.classes_)))
        self.assertTrue(np.all(np.isfinite(proba_cls)))
        np.testing.assert_allclose(proba_cls.sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(preds_cls, clf.classes_[np.argmax(proba_cls, axis=1)])
        self.assertIsInstance(clf.budget_ledger_, dict)
        self.assertGreater(len(clf.budget_ledger_), 0)
        self.assertIsInstance(clf.ledger_sha256_, str)
        self.assertEqual(len(clf.ledger_sha256_), 64)
        self.assertTrue(all(ch in string.hexdigits for ch in clf.ledger_sha256_))

        y_reg = pd.Series(2.0 * num2 + rng.randn(n) * 0.5, dtype=np.float64)
        y_reg_orig = y_reg.copy(deep=True)

        reg = AMDERegressor(time_budget=5, max_evaluations=4, seed=42, holdout_size=0, verbose=0)
        reg.fit(df, y_reg)
        self.assertTrue(df.equals(df_orig), "AMDERegressor.fit mutated caller DataFrame")
        self.assertTrue(y_reg.equals(y_reg_orig), "AMDERegressor.fit mutated caller y Series")
        self.assertIsNone(reg._holdout_data_)

        preds_reg = reg.predict(df)
        self.assertTrue(df.equals(df_orig), "AMDERegressor.predict mutated caller DataFrame")
        self.assertEqual(preds_reg.shape, (n,))
        self.assertTrue(np.all(np.isfinite(preds_reg)))
        self.assertIsInstance(reg.budget_ledger_, dict)
        self.assertGreater(len(reg.budget_ledger_), 0)
        self.assertIsInstance(reg.ledger_sha256_, str)
        self.assertEqual(len(reg.ledger_sha256_), 64)
        self.assertTrue(all(ch in string.hexdigits for ch in reg.ledger_sha256_))

    def test_gc2_scoped_thread_limits_bounds_and_restores_env(self) -> None:
        """GC2 compatibility: scoped_thread_limits(max_workers) bounds thread env vars and restores on exit/error."""
        from amde.v6.scheduler import scoped_thread_limits

        env_vars = (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
        saved = {k: os.environ.get(k) for k in env_vars}
        try:
            # Mix of pre-set and unset variables to verify exact restoration
            os.environ["OMP_NUM_THREADS"] = "7"
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
            os.environ["MKL_NUM_THREADS"] = "5"
            os.environ.pop("NUMEXPR_NUM_THREADS", None)

            with scoped_thread_limits(2):
                for var in env_vars:
                    self.assertEqual(os.environ.get(var), "2", msg=f"{var} not bounded inside scope")

            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "7")
            self.assertNotIn("OPENBLAS_NUM_THREADS", os.environ)
            self.assertEqual(os.environ.get("MKL_NUM_THREADS"), "5")
            self.assertNotIn("NUMEXPR_NUM_THREADS", os.environ)

            with self.assertRaises(RuntimeError), scoped_thread_limits(2):
                for var in env_vars:
                    self.assertEqual(os.environ.get(var), "2")
                raise RuntimeError("boom inside scoped_thread_limits")

            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "7")
            self.assertNotIn("OPENBLAS_NUM_THREADS", os.environ)
            self.assertEqual(os.environ.get("MKL_NUM_THREADS"), "5")
            self.assertNotIn("NUMEXPR_NUM_THREADS", os.environ)
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old


if __name__ == "__main__":
    unittest.main()
