"""Tests for Phase AB5 (train-only objective geometry) and Phase AB6 (objective-aware selector + abstention)."""

from __future__ import annotations

import numpy as np

from amde_v8.geometry import estimate_feature_conditioning, estimate_objective_geometry
from amde_v8.optimizer_selector import ObjectiveAwareSelector


def test_geometry_exact_quadratic_has_near_zero_nonlinearity_and_correct_lambda_max() -> None:
    rng = np.random.default_rng(0)
    scales = np.array([1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    X = rng.standard_normal((40, 4))

    def quad(w):
        wa = np.asarray(w, dtype=np.float64)
        return float(0.5 * np.dot(scales * wa, wa)), (scales * wa).tolist()

    g = estimate_objective_geometry(quad, X, 4, objective_family="quadratic_test", power_iters=25)
    assert g["uses_heldout"] is False
    assert g["metrics"]["nonlinearity_ratio"]["value"] < 1e-4
    assert 9.5 <= g["metrics"]["hessian_lambda_max_est"]["value"] <= 10.5
    cond = estimate_feature_conditioning(X)
    assert cond.uses_heldout is False and cond.value >= 1.0


def test_geometry_nonquadratic_logistic_has_positive_nonlinearity() -> None:
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 6))
    y = np.where((X @ np.ones(6)) > 0, 1.0, -1.0)

    def logreg(w):
        wa = np.asarray(w, dtype=np.float64)
        z = y * (X @ wa)
        loss = float(np.mean(np.logaddexp(0.0, -z)))
        grad = (X.T @ (-y / (1.0 + np.exp(np.clip(z, -30.0, 30.0))))) / len(y)
        return loss, grad.tolist()

    g = estimate_objective_geometry(logreg, X, 6, objective_family="logistic_test")
    assert g["metrics"]["nonlinearity_ratio"]["value"] > 0.01


def test_selector_fits_separable_clusters_and_abstains_when_uncertain() -> None:
    def fake_geom(nl: float) -> dict:
        return {"metrics": {
            "nonlinearity_ratio": {"value": nl},
            "curvature_anisotropy_ratio": {"value": 2.0},
            "gradient_norm": {"value": 1.0},
            "feature_condition_ratio": {"value": 5.0},
        }}

    sel = ObjectiveAwareSelector()
    # Unfitted -> must abstain safely
    assert sel.select(fake_geom(0.1)).status == "UNCERTAIN"
    # Fit on separable tasks
    sel.fit([
        {"geometry": fake_geom(0.0), "adaptive_gain_vs_fallback": -0.002},
        {"geometry": fake_geom(0.0), "adaptive_gain_vs_fallback": 0.0},
        {"geometry": fake_geom(0.20), "adaptive_gain_vs_fallback": 0.03},
        {"geometry": fake_geom(0.24), "adaptive_gain_vs_fallback": 0.04},
    ])
    d_low = sel.select(fake_geom(0.0))
    d_high = sel.select(fake_geom(0.22))
    d_mid = sel.select(fake_geom(0.11))  # boundary abstention zone!
    assert d_low.status == "NO_SAFE_ADVANTAGE" and d_low.chosen_optimizer == "sgd_base"
    assert d_high.status == "SELECTED" and d_high.chosen_optimizer == "norm_mom_rms"
    assert d_mid.status == "UNCERTAIN" and d_mid.chosen_optimizer == "sgd_base"
