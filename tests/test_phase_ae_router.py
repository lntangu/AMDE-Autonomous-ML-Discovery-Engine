"""Tests for Phase AE optimization regime classifier, optional L-BFGS-B provider, and router."""

from __future__ import annotations

import sys

import numpy as np

from amde_v8.optimizer_router import (
    REGIME_A,
    REGIME_B,
    REGIME_C,
    REGIME_D,
    RegimeAwareOptimizerRouter,
    WorkloadProfile,
    classify_optimization_regime,
    run_lbfgsb_optional,
)


def _geom(
    *,
    cond: float = 5.0,
    gnorm: float = 1.0,
    aniso: float = 2.0,
    nonlin: float = 0.0,
    gvar: float = 0.2,
    curv: float = 1.0,
    uses_heldout: bool = False,
) -> dict:
    return {
        "uses_heldout": uses_heldout,
        "runtime_ms": 0.5,
        "metrics": {
            "feature_condition_ratio": {"value": cond, "method": "svd", "approximation_limit": "none"},
            "gradient_norm": {"value": gnorm, "method": "l2", "approximation_limit": "local"},
            "curvature_anisotropy_ratio": {"value": aniso, "method": "fd", "approximation_limit": "proxy"},
            "nonlinearity_ratio": {"value": nonlin, "method": "fd", "approximation_limit": "proxy"},
            "grad_variance_ratio": {"value": gvar, "method": "half", "approximation_limit": "proxy"},
            "curvature_along_grad": {"value": curv, "method": "fd", "approximation_limit": "local"},
            "gradient_coord_spread": {"value": 1.5, "method": "max/med", "approximation_limit": "local"},
        },
    }


def test_regime_classification_routes_all_four_regimes() -> None:
    router = RegimeAwareOptimizerRouter()
    # Fit risk selector on simple positive records so Regime B makes a real decision
    router.fit_risk_selector([
        {"geometry": _geom(cond=10.0, gvar=2.0), "adaptive_gain_vs_fallback": 0.02},
        {"geometry": _geom(cond=12.0, gvar=2.2), "adaptive_gain_vs_fallback": 0.022},
        {"geometry": _geom(cond=15.0, gvar=2.5), "adaptive_gain_vs_fallback": 0.025},
        {"geometry": _geom(cond=20.0, gvar=3.0), "adaptive_gain_vs_fallback": 0.028},
    ])

    d_a = router.route(_geom(), WorkloadProfile(is_full_batch=True, is_deterministic=True, scipy_available=True))
    assert d_a.regime == REGIME_A and d_a.status == "SELECTED" and d_a.chosen_optimizer == "lbfgs_matched"

    d_b = router.route(_geom(gvar=2.4), WorkloadProfile(is_full_batch=False, is_deterministic=False))
    assert d_b.regime == REGIME_B and d_b.chosen_optimizer in ("norm_mom_rms", "adam_tuned")

    d_c = router.route(_geom(cond=1e8), WorkloadProfile(is_full_batch=True, is_deterministic=True))
    assert d_c.regime == REGIME_C and d_c.status == "NO_SAFE_ADVANTAGE"
    d_c_nf = router.route(_geom(), WorkloadProfile(nonfinite_or_overflow_risk=True))
    assert d_c_nf.regime == REGIME_C and d_c_nf.status == "UNCERTAIN"

    d_d = router.route(None, WorkloadProfile(remaining_budget_ms=50.0))
    assert d_d.regime == REGIME_D and d_d.status == "UNCERTAIN" and d_d.pilot_plan is not None
    assert d_d.calibration_status == "UNCALIBRATED"


def test_router_rejects_heldout_geometry() -> None:
    try:
        classify_optimization_regime(_geom(uses_heldout=True), WorkloadProfile())
        raise AssertionError("Expected ValueError for uses_heldout=True")
    except ValueError:
        pass


def test_router_module_has_no_eager_heavy_ml_imports() -> None:
    # Verify our module itself does not bind numpy/scipy at top level
    import amde_v8.optimizer_router as mod

    assert "numpy" not in mod.__dict__ and "scipy" not in mod.__dict__
    assert mod.REGIME_A != mod.REGIME_B and isinstance(sys.modules, dict)


def test_lbfgsb_optional_provider_accounting_and_nonfinite_guard() -> None:
    scales = np.array([1.0, 5.0, 10.0])

    def quad(w):
        wa = np.asarray(w, dtype=np.float64) - np.array([1.0, -2.0, 0.5])
        return float(0.5 * np.dot(scales * wa, wa)), (scales * wa).tolist()

    rec = run_lbfgsb_optional(quad, 3, max_evals=40)
    assert rec.backend == "scipy_lbfgsb"
    assert rec.converged and rec.nfev > 0 and rec.njev > 0 and not rec.nonfinite_fallback_triggered
    assert np.allclose(rec.params, [1.0, -2.0, 0.5], atol=1e-4)

    def bad_nan(w):
        return float("nan"), [0.0, 0.0, 0.0]

    rec_bad = run_lbfgsb_optional(bad_nan, 3, max_evals=10)
    assert not rec_bad.converged and rec_bad.nonfinite_fallback_triggered
