"""Regression tests for leak-free OOF-weighted Caruana regression ensemble."""

from __future__ import annotations

import math

import numpy as np
import pytest

from amde_v75.core import ValidationError
from amde_v8.algorithm_ecosystem import (
    run_oof_weighted_regression_ensemble,
    run_voting_ensemble_eval,
)


def test_oof_caruana_drops_bad_linear_member_on_nonlinear_data() -> None:
    rng = np.random.default_rng(42)
    X = rng.uniform(-3.0, 3.0, size=(240, 4))
    y = np.sin(X[:, 0] * 1.8) + 0.5 * (X[:, 1] ** 2) - 0.3 * np.abs(X[:, 2]) + rng.normal(0.0, 0.08, size=240)
    Xtr, Xte, ytr, yte = X[:170], X[170:], y[:170], y[170:]

    unw = run_voting_ensemble_eval(
        ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"],
        "regression",
        Xtr,
        ytr,
        Xte,
        yte,
        seed=42,
    )
    oof = run_oof_weighted_regression_ensemble(
        ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"],
        Xtr,
        ytr,
        Xte,
        yte,
        n_splits=4,
        seed=42,
    )
    assert math.isclose(sum(oof["weights"].values()), 1.0, abs_tol=1e-4)
    # Ridge performs far worse than trees on pure nonlinear target and must not dominate.
    assert oof["weights"]["ridge"] < 0.25
    assert oof["rmse"] < unw["rmse"]


def test_oof_caruana_determinism_and_outlier_robustness() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 5))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.2, size=120)
    y[3] += 15.0  # training outlier
    r1 = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X[:90], y[:90], X[90:], y[90:], n_splits=3, seed=11)
    r2 = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X[:90], y[:90], X[90:], y[90:], n_splits=3, seed=11)
    assert r1["weights"] == r2["weights"]
    assert r1["rmse"] == r2["rmse"]
    assert math.isfinite(r1["mae"]) and math.isfinite(r1["r2"])


def test_oof_caruana_validation_guards() -> None:
    X = np.zeros((3, 2))
    y = np.zeros(3)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge"], X, y, X, y)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge", "random_forest"], X, y, X, y)
