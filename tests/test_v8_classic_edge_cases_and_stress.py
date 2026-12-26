"""Workstream B: Classic edge-case robustness & adaptive resource-policy regression tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from amde_v8.algorithm_ecosystem import (
    run_oof_weighted_regression_ensemble,
    run_supervised_eval,
    select_adaptive_caruana_budget,
)


def test_adaptive_caruana_policy_uses_rows_features_memory_and_budget() -> None:
    small = select_adaptive_caruana_budget(150, 8, time_budget_s=8.0, memory_limit_mb=512.0)
    high_dim = select_adaptive_caruana_budget(400, 120, time_budget_s=8.0, memory_limit_mb=512.0)
    large = select_adaptive_caruana_budget(12000, 20, time_budget_s=8.0, memory_limit_mb=512.0)
    tight_budget = select_adaptive_caruana_budget(1000, 10, time_budget_s=2.0, memory_limit_mb=512.0)
    tiny_mem = select_adaptive_caruana_budget(5000, 200, time_budget_s=10.0, memory_limit_mb=64.0)

    assert small["regime"] == "small" and small["n_splits"] == 5 and small["max_oof_samples"] is None
    assert high_dim["regime"] == "medium_or_high_dim" and high_dim["n_splits"] == 4
    assert large["regime"] == "constrained_or_large" and large["max_oof_samples"] == 2000
    assert tight_budget["regime"] == "constrained_or_large"
    assert tiny_mem["max_oof_samples"] is not None and tiny_mem["max_oof_samples"] <= 2000
    # Deterministic
    assert large == select_adaptive_caruana_budget(12000, 20, time_budget_s=8.0, memory_limit_mb=512.0)


def test_classic_constant_features_tiny_dataset_and_high_dim() -> None:
    rng = np.random.default_rng(13)
    # Constant feature column + tiny dataset (n=8)
    X_tiny = np.column_stack([np.ones(8), rng.normal(size=(8, 2))])
    y_tiny = 2.0 * X_tiny[:, 1] + 0.1 * rng.normal(size=8)
    res_tiny = run_oof_weighted_regression_ensemble(["ridge", "extra_trees"], X_tiny[:6], y_tiny[:6], X_tiny[6:], y_tiny[6:], n_splits=2, seed=13)
    assert res_tiny["status"] == "COMPLETED" and math.isfinite(res_tiny["rmse"])

    # High-dimensional p > n
    X_hd = rng.normal(size=(50, 80))
    y_hd = X_hd[:, 0] - 0.5 * X_hd[:, 1] + rng.normal(0.0, 0.2, size=50)
    res_hd = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X_hd[:35], y_hd[:35], X_hd[35:], y_hd[35:], n_splits=3, max_estimators=20, seed=13)
    assert res_hd["status"] == "COMPLETED" and math.isfinite(res_hd["rmse"])


def test_classic_imbalanced_clf_and_noisy_reg_outlier() -> None:
    rng = np.random.default_rng(21)
    X = rng.normal(size=(120, 6))
    y_imb = np.array([0] * 105 + [1] * 15)
    X[105:, 0] += 3.0
    perm = rng.permutation(120)
    X_s, y_s = X[perm], y_imb[perm]
    clf_res = run_supervised_eval("logistic_regression", "classification", X_s[:90], y_s[:90], X_s[90:], y_s[90:], seed=21)
    assert math.isfinite(clf_res["accuracy"]) and math.isfinite(clf_res["f1_macro"])

    y_noisy = 3.0 * X[:, 0] + rng.normal(0.0, 2.0, size=120)
    y_noisy[0] = 50.0  # strong training outlier
    reg_res = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees"], X[:90], y_noisy[:90], X[90:], y_noisy[90:], n_splits=3, max_estimators=20, seed=21)
    assert reg_res["status"] == "COMPLETED" and math.isfinite(reg_res["rmse"]) and math.isfinite(reg_res["mae"])


def test_classic_nan_input_rejected_cleanly() -> None:
    X = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0], [10.0, 11.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    with pytest.raises(ValueError):
        run_oof_weighted_regression_ensemble(["ridge", "extra_trees"], X[:4], y[:4], X[4:], y[4:], n_splits=2)
