"""Tests for Phase AD2 asymmetric downside-risk selectors."""

from __future__ import annotations

from amde_v8.optimizer_selector import (
    AsymmetricCVaRSelector,
    AsymmetricMADSelector,
    AsymmetricRiskSelector,
    RevisedObjectiveAwareSelector,
)


def _mk(nl: float, cond: float, aniso: float = 2.0, spread: float = 1.5, gn: float = 1.0, gv: float = 0.2) -> dict:
    return {"metrics": {
        "nonlinearity_ratio": {"value": nl},
        "feature_condition_ratio": {"value": cond},
        "curvature_anisotropy_ratio": {"value": aniso},
        "gradient_coord_spread": {"value": spread},
        "gradient_norm": {"value": gn},
        "grad_variance_ratio": {"value": gv},
    }}


def test_upside_outliers_do_not_force_false_abstention_in_asymmetric_selectors() -> None:
    recs = [
        {"geometry": _mk(0.10, 5.0), "adaptive_gain_vs_fallback": 0.015},
        {"geometry": _mk(0.12, 6.0), "adaptive_gain_vs_fallback": 0.018},
        {"geometry": _mk(0.20, 10.0), "adaptive_gain_vs_fallback": 0.020},
        {"geometry": _mk(0.22, 12.0), "adaptive_gain_vs_fallback": 0.022},
        {"geometry": _mk(0.25, 15.0), "adaptive_gain_vs_fallback": 0.019},
        {"geometry": _mk(0.30, 18.0), "adaptive_gain_vs_fallback": 0.021},
        # Two huge upside outliers (mirroring banknote +0.156 and elevators +0.147!)
        {"geometry": _mk(0.15, 8.0), "adaptive_gain_vs_fallback": 0.155},
        {"geometry": _mk(0.16, 9.0), "adaptive_gain_vs_fallback": 0.148},
    ]
    old = RevisedObjectiveAwareSelector(ridge_alpha=5.0, z_crit=0.5)
    lpm2 = AsymmetricRiskSelector(ridge_alpha=5.0, z_down=1.0)
    mad = AsymmetricMADSelector(ridge_alpha=5.0, z_mad=0.5)
    cvar = AsymmetricCVaRSelector(ridge_alpha=5.0)
    for s in (old, lpm2, mad, cvar):
        s.fit(recs)
    q = _mk(0.18, 10.0)
    # Asymmetric LPM2 & MAD stay confident while tracking sigma_down separately;
    # CVaR_10% on LOOCV residuals reflects worst single negative miss relative to the outlier-pulled mean.
    assert lpm2.select(q).status == "SELECTED"
    assert mad.select(q).status == "SELECTED"
    assert cvar.select(q).status in ("SELECTED", "UNCERTAIN")
    assert lpm2.select(q).diagnostics_used["sigma_down"] < old.select(q).diagnostics_used["inner_loocv_rmse"]


def test_downside_losses_trigger_abstention_or_no_safe_advantage() -> None:
    recs = [
        {"geometry": _mk(0.0, 2.0), "adaptive_gain_vs_fallback": -0.020},
        {"geometry": _mk(0.05, 3.0), "adaptive_gain_vs_fallback": -0.018},
        {"geometry": _mk(0.10, 4.0), "adaptive_gain_vs_fallback": -0.015},
        {"geometry": _mk(0.40, 80.0), "adaptive_gain_vs_fallback": 0.010},
        {"geometry": _mk(0.45, 90.0), "adaptive_gain_vs_fallback": 0.012},
        {"geometry": _mk(0.50, 100.0), "adaptive_gain_vs_fallback": 0.015},
    ]
    lpm2 = AsymmetricRiskSelector(ridge_alpha=5.0, z_down=1.0)
    lpm2.fit(recs)
    assert lpm2.select(_mk(0.0, 1.5)).status == "NO_SAFE_ADVANTAGE"
    assert lpm2.select(_mk(0.22, 20.0)).status in ("UNCERTAIN", "NO_SAFE_ADVANTAGE")
