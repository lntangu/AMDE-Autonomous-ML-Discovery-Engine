"""Regression tests for leak-free, resource-aware Caruana OOF regression ensemble."""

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
    assert oof["status"] == "COMPLETED"
    assert oof["budget_exhausted"] is False
    assert math.isclose(sum(oof["weights"].values()), 1.0, abs_tol=1e-4)
    assert oof["weights"]["ridge"] < 0.25
    assert oof["rmse"] < unw["rmse"]


def test_oof_caruana_determinism_and_outlier_robustness() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 5))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.2, size=120)
    y[3] += 15.0  # training outlier
    r1 = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X[:90], y[:90], X[90:], y[90:], n_splits=3, seed=11, n_jobs=1)
    r2 = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X[:90], y[:90], X[90:], y[90:], n_splits=3, seed=11, n_jobs=1)
    assert r1["weights"] == r2["weights"]
    assert r1["rmse"] == r2["rmse"]
    assert r1["status"] == "COMPLETED"
    assert math.isfinite(r1["mae"]) and math.isfinite(r1["r2"])


def test_oof_caruana_deterministic_subsampling_training_only() -> None:
    rng = np.random.default_rng(99)
    Xtr = rng.normal(size=(300, 4))
    ytr = np.sin(Xtr[:, 0]) + 0.3 * Xtr[:, 1] ** 2 + rng.normal(0.0, 0.05, size=300)
    Xte = rng.normal(size=(60, 4))
    yte = np.sin(Xte[:, 0]) + 0.3 * Xte[:, 1] ** 2
    r1 = run_oof_weighted_regression_ensemble(
        ["ridge", "extra_trees", "random_forest"],
        Xtr,
        ytr,
        Xte,
        yte,
        n_splits=3,
        max_oof_samples=120,
        max_estimators=20,
        n_jobs=1,
        seed=17,
    )
    # Perturb ONLY test labels to prove zero test-label leakage into weights / OOF / subsampling
    r2 = run_oof_weighted_regression_ensemble(
        ["ridge", "extra_trees", "random_forest"],
        Xtr,
        ytr,
        Xte,
        yte + 1000.0,
        n_splits=3,
        max_oof_samples=120,
        max_estimators=20,
        n_jobs=1,
        seed=17,
    )
    assert r1["oof_subsampled"] is True
    assert r1["oof_sample_count"] == 120
    assert r1["final_fit_sample_count"] == 300
    assert r1["weights"] == r2["weights"]
    assert r1["oof_rmse_by_member"] == r2["oof_rmse_by_member"]


def test_oof_caruana_budget_expiration_and_partial_status() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 5))
    y = X[:, 0] ** 2 - X[:, 1] + rng.normal(0.0, 0.1, size=200)
    # Very tight budget forces cooperative partial/fallback path (never silently COMPLETED)
    res = run_oof_weighted_regression_ensemble(
        ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"],
        X[:150],
        y[:150],
        X[150:],
        y[150:],
        n_splits=3,
        time_budget_s=1e-6,
        n_jobs=1,
        seed=42,
    )
    assert res["budget_exhausted"] is True
    assert res["status"] in ("FALLBACK_RIDGE_BUDGET_EXHAUSTED", "PARTIAL_OOF_BUDGET_EXHAUSTED", "FINAL_FIT_INCOMPLETE")
    assert res["deadline_checks"] >= 1
    assert math.isfinite(res["rmse"])


def test_oof_caruana_validation_guards() -> None:
    X = np.zeros((3, 2))
    y = np.zeros(3)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge"], X, y, X, y)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge", "random_forest"], X, y, X, y)
    X4 = np.zeros((10, 2))
    y4 = np.zeros(10)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge", "random_forest"], X4, y4, X4, y4, time_budget_s=0.0)
    with pytest.raises(ValidationError):
        run_oof_weighted_regression_ensemble(["ridge", "random_forest"], X4, y4, X4, y4, max_oof_samples=2)
