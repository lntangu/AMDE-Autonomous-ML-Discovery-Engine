"""Tests for Phase AC5 revised geometry diagnostics & multi-feature LCB selector."""

from __future__ import annotations

import numpy as np

from amde_v8.geometry import estimate_objective_geometry
from amde_v8.optimizer_selector import RevisedObjectiveAwareSelector


def test_geometry_grad_variance_ratio_split_halves() -> None:
    rng = np.random.default_rng(7)
    X = rng.standard_normal((60, 4))

    def quad(w):
        wa = np.asarray(w, dtype=np.float64)
        return float(0.5 * np.dot(wa, wa)), (wa + np.ones(4)).tolist()

    def noisy_h1(w):
        wa = np.asarray(w, dtype=np.float64)
        return 0.0, (wa + np.array([2.0, 0.0, 2.0, 0.0])).tolist()

    def noisy_h2(w):
        wa = np.asarray(w, dtype=np.float64)
        return 0.0, (wa + np.array([0.0, 2.0, 0.0, 2.0])).tolist()

    g_zero = estimate_objective_geometry(quad, X, 4, half_grad_fns=(quad, quad))
    g_var = estimate_objective_geometry(quad, X, 4, half_grad_fns=(noisy_h1, noisy_h2))
    assert g_zero["uses_heldout"] is False
    assert g_zero["metrics"]["grad_variance_ratio"]["value"] == 0.0
    assert g_var["metrics"]["grad_variance_ratio"]["value"] > 0.5


def test_revised_selector_abstains_and_uses_lcb_band() -> None:
    def mk(nl: float, cond: float, aniso: float = 2.0, spread: float = 1.5, gn: float = 1.0, gv: float = 0.2) -> dict:
        return {"metrics": {
            "nonlinearity_ratio": {"value": nl},
            "feature_condition_ratio": {"value": cond},
            "curvature_anisotropy_ratio": {"value": aniso},
            "gradient_coord_spread": {"value": spread},
            "gradient_norm": {"value": gn},
            "grad_variance_ratio": {"value": gv},
        }}

    sel = RevisedObjectiveAwareSelector(ridge_alpha=5.0, z_crit=0.5)
    assert sel.select(mk(0.1, 10.0)).status == "UNCERTAIN"

    # 10 cleanly separated train tasks -> positive, negative, and boundary UNCERTAIN states all exercised
    recs = [
        {"geometry": mk(0.0, 1.2), "adaptive_gain_vs_fallback": -0.020},
        {"geometry": mk(0.0, 1.5), "adaptive_gain_vs_fallback": -0.018},
        {"geometry": mk(0.0, 1.8), "adaptive_gain_vs_fallback": -0.019},
        {"geometry": mk(0.0, 2.0), "adaptive_gain_vs_fallback": -0.017},
        {"geometry": mk(0.0, 2.2), "adaptive_gain_vs_fallback": -0.016},
        {"geometry": mk(0.40, 100.0), "adaptive_gain_vs_fallback": 0.032},
        {"geometry": mk(0.42, 120.0), "adaptive_gain_vs_fallback": 0.034},
        {"geometry": mk(0.45, 140.0), "adaptive_gain_vs_fallback": 0.035},
        {"geometry": mk(0.48, 160.0), "adaptive_gain_vs_fallback": 0.036},
        {"geometry": mk(0.50, 180.0), "adaptive_gain_vs_fallback": 0.038},
    ]
    sel.fit(recs)
    d_pos = sel.select(mk(0.50, 220.0))
    d_neg = sel.select(mk(0.0, 1.1))
    d_mid = sel.select(mk(0.11, 6.0))
    assert d_pos.status == "SELECTED" and d_pos.chosen_optimizer == "norm_mom_rms"
    assert d_neg.status == "NO_SAFE_ADVANTAGE" and d_neg.chosen_optimizer == "sgd_base"
    assert d_mid.status == "UNCERTAIN" and d_mid.chosen_optimizer == "sgd_base"
    assert "inner_loocv_rmse" in d_pos.diagnostics_used
