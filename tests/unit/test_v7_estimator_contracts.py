"""V7 red-team regression tests for scikit-learn estimator and preprocessor contracts.

Covers HIGH-02 and HIGH-03 from `docs/v7/INDEPENDENT_RED_TEAM_REPORT.md`:
- constructor params stored verbatim and alias synchronization in `set_params`
- `fit()` consumes updated alias parameters
- raw `n_features_in_` with a separate post-OHE `n_encoded_features_`
- continuous-target rejection in `AMDEClassifier`
- duplicate-isolated `AMDERegressor` holdout
- `budget_ledger_` parity when the external deadline is already expired
- `TabularPreprocessor` schema/ndim/width validation
"""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone

from amde.preprocessing.tabular import TabularPreprocessor
from amde.wrapper import AMDEClassifier, AMDERegressor, _FittedAMDEPipeline


class _AbortFit(Exception):
    """Sentinel raised by the capturing engine to stop fit after parameter capture."""


def _mixed_fixture() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(60, 4), columns=["f0", "f1", "f2", "f3"])
    X["cat"] = pd.Categorical(rng.choice(["a", "b", "c", "d"], size=60))
    y_bin = (X["f0"].to_numpy() + X["f1"].to_numpy() > 0).astype(int)
    y_reg = rng.randn(60)
    return X, y_bin, y_reg


def _fit_with_capturing_engine(estimator, X, y, captured):
    class _CapturingEngine:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def search(self, **kwargs):
            captured["search"] = kwargs
            raise _AbortFit()

    with patch("amde.wrapper.AMDE4Engine", _CapturingEngine):
        with unittest.TestCase().assertRaises(_AbortFit):
            estimator.fit(X, y)


class EstimatorContractRegressionTests(unittest.TestCase):
    def test_constructor_params_are_stored_verbatim_and_cloneable(self) -> None:
        for cls in (AMDEClassifier, AMDERegressor):
            with self.subTest(estimator=cls.__name__):
                est = cls(time_budget=10, seed=1)
                self.assertEqual(est.time_budget, 10)
                self.assertIsNone(est.time_budget_s)
                self.assertEqual(est.seed, 1)
                self.assertIsNone(est.random_state)

                cloned = clone(est)
                self.assertEqual(cloned.get_params(), est.get_params())

    def test_classifier_legacy_constructor_alias_fallbacks_are_preserved(self) -> None:
        clf = AMDEClassifier(time_budget_s=5, random_state=42)
        self.assertEqual(clf.time_budget, 5)
        self.assertEqual(clf.time_budget_s, 5)
        self.assertEqual(clf.seed, 42)
        self.assertEqual(clf.random_state, 42)

        cloned = clone(clf)
        self.assertEqual(cloned.get_params(), clf.get_params())

    def test_set_params_synchronizes_legacy_and_canonical_aliases(self) -> None:
        for cls in (AMDEClassifier, AMDERegressor):
            with self.subTest(estimator=cls.__name__):
                est = cls(time_budget=10, seed=1)
                est.set_params(time_budget_s=25, random_state=99)
                self.assertEqual(est.time_budget, 25)
                self.assertEqual(est.time_budget_s, 25)
                self.assertEqual(est.seed, 99)
                self.assertEqual(est.random_state, 99)

                est.set_params(time_budget=7, seed=3)
                self.assertEqual(est.time_budget, 7)
                self.assertEqual(est.time_budget_s, 7)
                self.assertEqual(est.seed, 3)
                self.assertEqual(est.random_state, 3)

    def test_fit_consumes_updated_alias_parameters(self) -> None:
        X, y_bin, y_reg = _mixed_fixture()
        for cls, y in ((AMDEClassifier, y_bin), (AMDERegressor, y_reg)):
            with self.subTest(estimator=cls.__name__):
                captured: dict = {}
                est = cls(time_budget=10, seed=1, use_stacking=False)
                est.set_params(time_budget_s=25, random_state=99)
                _fit_with_capturing_engine(est, X, y, captured)

                self.assertEqual(captured["init"]["seed"], 99)
                self.assertEqual(captured["search"]["budget"], 125)
                self.assertGreater(captured["search"]["timeout_seconds"], 10.0)

    def test_completed_fits_preserve_convergence_diagnostics_and_close_engine(self) -> None:
        X, y_bin, y_reg = _mixed_fixture()
        for cls, y in ((AMDEClassifier, y_bin), (AMDERegressor, y_reg)):
            with self.subTest(estimator=cls.__name__):
                candidate = SimpleNamespace(
                    genome={"model": {"family": "linear"}, "preprocessing": {}},
                    canonical_hash="candidate-1",
                )
                trial = {
                    "trial_id": 1,
                    "candidate_hash": "candidate-1",
                    "diagnostics": {
                        "model_family": "mlp",
                        "converged": False,
                        "convergence_warnings": ["iteration limit reached"],
                        "n_iter": 50,
                        "max_iter": 50,
                    },
                }
                engines = []

                class _SuccessfulEngine:
                    def __init__(self, **kwargs):
                        self.pareto_archive = SimpleNamespace(frontier=[])
                        self.trial_history = [trial]
                        self.incumbent_candidate = candidate
                        self.incumbent_score = 0.5
                        self.failure_history = []
                        self.closed = False
                        engines.append(self)

                    def search(self, **kwargs):
                        return {"ledger_sha256": "a" * 64, "evaluations_completed": 1}

                    def get_failure_summary(self):
                        return {}

                    def close(self):
                        self.closed = True

                fitted = _FittedAMDEPipeline(
                    genome=candidate.genome,
                    estimator=object(),
                    convergence_info={
                        "family": "mlp",
                        "converged": False,
                        "warnings": ["iteration limit reached"],
                        "n_iter": 50,
                        "max_iter": 50,
                    },
                )
                with patch("amde.wrapper.AMDE4Engine", _SuccessfulEngine), patch(
                    "amde.wrapper._build_and_fit_single_pipeline", return_value=fitted
                ):
                    est = cls(
                        time_budget=1,
                        max_evaluations=1,
                        seed=4,
                        use_stacking=False,
                        holdout_size=0,
                    )
                    est.fit(X, y)

                self.assertTrue(engines[0].closed)
                self.assertFalse(est.best_model_converged_)
                self.assertEqual(est.convergence_diagnostics_["final_model"]["status"], "not_converged")
                self.assertEqual(est.convergence_diagnostics_["search_trials"][0]["trial_id"], 1)

    def test_n_features_in_is_raw_and_encoded_dimension_is_separate(self) -> None:
        X, y_bin, y_reg = _mixed_fixture()
        for cls, y in ((AMDEClassifier, y_bin), (AMDERegressor, y_reg)):
            with self.subTest(estimator=cls.__name__):
                captured: dict = {}
                est = cls(time_budget=3, max_evaluations=2, seed=7, use_stacking=False)
                _fit_with_capturing_engine(est, X, y, captured)

                self.assertEqual(est.n_features_in_, X.shape[1])
                self.assertEqual(len(est.feature_names_in_), X.shape[1])
                self.assertEqual(est.n_encoded_features_, 8)
                self.assertEqual(captured["init"]["n_features"], 8)

    def test_classifier_rejects_continuous_target(self) -> None:
        X, _, _ = _mixed_fixture()
        y_continuous = np.repeat([0.15, 0.45, 0.85], 20)
        clf = AMDEClassifier(time_budget=1, max_evaluations=1, seed=3)
        with self.assertRaisesRegex(ValueError, "continuous"):
            clf.fit(X, y_continuous)

    def test_regressor_holdout_is_duplicate_isolated(self) -> None:
        rng = np.random.RandomState(11)
        unique_rows = rng.randn(20, 3)
        duplicated = np.repeat(unique_rows, 2, axis=0)
        duplicated = duplicated[rng.permutation(len(duplicated))]
        X = pd.DataFrame(duplicated, columns=["a", "b", "c"])
        X.index = np.arange(1000, 1000 + len(X))
        y = np.arange(len(X), dtype=np.float64)

        captured: dict = {}
        reg = AMDERegressor(
            time_budget=3, max_evaluations=1, seed=5, holdout_size=0.25, use_stacking=False
        )
        _fit_with_capturing_engine(reg, X, y, captured)

        self.assertIsNotNone(reg._holdout_data_)
        holdout_index = set(reg._holdout_data_[0].index)
        self.assertGreater(len(holdout_index), 0)

        key_to_indices: dict[tuple, list[int]] = {}
        for idx, row in zip(X.index, X.to_numpy(dtype=np.float64)):
            key_to_indices.setdefault(tuple(row), []).append(idx)

        crossing = 0
        for idx in holdout_index:
            key = tuple(X.loc[idx].to_numpy(dtype=np.float64))
            if any(other not in holdout_index for other in key_to_indices[key]):
                crossing += 1
        self.assertEqual(crossing, 0, "duplicate rows crossed into the sealed holdout")

    def test_regressor_expired_deadline_sets_budget_ledger(self) -> None:
        X, _, y_reg = _mixed_fixture()
        reg = AMDERegressor(external_deadline_s=time.monotonic() - 1.0)
        with self.assertRaises(TimeoutError):
            reg.fit(X, y_reg)

        self.assertFalse(reg.is_fitted_)
        self.assertEqual(
            reg.budget_ledger_["abort_reason"], "external_deadline_already_expired"
        )
        self.assertTrue(reg.budget_ledger_["budget_exceeded"])


class TabularPreprocessorSchemaRegressionTests(unittest.TestCase):
    def test_categorical_only_dataframe_rejects_raw_numeric_array(self) -> None:
        df = pd.DataFrame(
            {"c1": ["x", "y", "x", "y"], "c2": ["u", "u", "v", "v"]}
        )
        prep = TabularPreprocessor().fit(df)
        with self.assertRaisesRegex(ValueError, "features"):
            prep.transform(np.array([[1.0], [2.0]], dtype=np.float64))

    def test_mixed_dataframe_rejects_raw_numeric_array_with_explicit_error(self) -> None:
        df = pd.DataFrame(
            {"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "a", "b"]}
        )
        prep = TabularPreprocessor().fit(df)
        with self.assertRaisesRegex(ValueError, "categorical columns"):
            prep.transform(np.array([[1.5, 2.5]], dtype=np.float64))

    def test_transform_rejects_missing_fit_time_dataframe_columns(self) -> None:
        df = pd.DataFrame({"n1": [1.0, 2.0, 3.0], "n2": [4.0, 5.0, 6.0]})
        prep = TabularPreprocessor().fit(df)
        with self.assertRaisesRegex(ValueError, "Missing required feature columns.*n2"):
            prep.transform(pd.DataFrame({"n1": [7.0, 8.0]}))

    def test_transform_rejects_extra_fit_time_dataframe_columns(self) -> None:
        df = pd.DataFrame({"n1": [1.0, 2.0, 3.0], "n2": [4.0, 5.0, 6.0]})
        prep = TabularPreprocessor().fit(df)
        with self.assertRaisesRegex(ValueError, "Unexpected feature columns.*n3"):
            prep.transform(pd.DataFrame({"n1": [7.0], "n2": [8.0], "n3": [9.0]}))

    def test_numeric_transform_validates_ndim_and_feature_count(self) -> None:
        df = pd.DataFrame({"n1": [1.0, 2.0, 3.0], "n2": [4.0, 5.0, 6.0]})
        prep = TabularPreprocessor().fit(df)
        with self.assertRaisesRegex(ValueError, "2-D array"):
            prep.transform(np.array([1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "3 features"):
            prep.transform(np.array([[1.0, 2.0, 3.0]]))

    def test_valid_numeric_transform_still_works(self) -> None:
        df = pd.DataFrame({"n1": [1.0, 2.0, 3.0], "n2": [4.0, 5.0, 6.0]})
        prep = TabularPreprocessor().fit(df)
        out = prep.transform(np.array([[7.0, 8.0], [9.0, 10.0]]))
        self.assertEqual(out.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
