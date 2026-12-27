"""Phase AE — Optimization Regime Classifier, Lazy Optional L-BFGS-B Provider,
and Integrated `RegimeAwareOptimizerRouter`.

Architecture:
  PROBLEM CHARACTERIZATION -> OPTIMIZER CANDIDATES -> RISK-AWARE ROUTING
  -> BOUNDED EXECUTION -> INDEPENDENT VERIFICATION -> EVIDENCE UPDATE

Design invariants:
- Zero eager `numpy` or `scipy` imports at module import time (preserves clean core startup).
- Zero hard-coded dataset names or objective-string shortcuts.
- All legacy Phase AB/AC/AD selectors preserved unchanged for comparison and rollback.
- Never reports uncalibrated heuristic VOI scores as calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Mapping, Sequence

from amde_v8.optimizer_selector import AsymmetricMADSelector, SelectionDecision
from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine

REGIME_A = "REGIME_A_SMOOTH_FULL_BATCH"
REGIME_B = "REGIME_B_FIRST_ORDER_OR_STOCHASTIC"
REGIME_C = "REGIME_C_NUMERICAL_OR_CONDITIONING_RISK"
REGIME_D = "REGIME_D_UNCERTAIN"


@dataclass(frozen=True)
class WorkloadProfile:
    """Measurable workload/evaluation metadata available strictly before final evaluation."""

    is_full_batch: bool = True
    is_deterministic: bool = True
    has_exact_gradients: bool = True
    has_box_constraints: bool = False
    dim: int = 1
    n_samples: int = 1
    batch_size: int | None = None
    budget_evals: int = 40
    remaining_budget_ms: float = 500.0
    nonfinite_or_overflow_risk: bool = False
    scipy_available: bool | None = None
    native_core_available: bool | None = None


@dataclass(frozen=True)
class RegimeProperty:
    name: str
    value: Any
    method: str
    provenance: str
    limit: str
    runtime_ms: float
    uncertainty_note: str = "local_train_only_estimate"


@dataclass(frozen=True)
class RegimeClassification:
    regime: str
    properties: dict[str, dict[str, Any]]
    rationale: str
    caveats: list[str]
    runtime_ms: float
    uses_heldout: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutingDecision:
    status: str  # "SELECTED" | "UNCERTAIN" | "NO_SAFE_ADVANTAGE"
    regime: str
    chosen_optimizer: str
    safe_fallback: str
    rationale: str
    diagnostics_used: dict[str, Any]
    rejected_candidates: dict[str, str]
    remaining_risks: list[str]
    pilot_plan: dict[str, Any] | None = None
    calibration_status: str = "UNCALIBRATED"
    routing_latency_ms: float = 0.0
    evidence_refs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionReceipt:
    optimizer: str
    backend: str
    params: list[float]
    train_loss: float
    nfev: int
    njev: int
    nit: int
    wall_clock_ms: float
    converged: bool
    message: str
    nonfinite_fallback_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_scipy_available() -> bool:
    try:
        import scipy.optimize  # noqa: F401

        return True
    except ImportError:
        return False


def classify_optimization_regime(
    geom_report: Mapping[str, Any] | None,
    profile: WorkloadProfile,
) -> RegimeClassification:
    """Classify optimization regime purely from train-only geometry + measurable workload metadata."""
    t0 = time.perf_counter()
    scipy_ok = _check_scipy_available() if profile.scipy_available is None else profile.scipy_available
    props: dict[str, dict[str, Any]] = {}
    caveats: list[str] = []

    def _add(p: RegimeProperty) -> None:
        props[p.name] = asdict(p)

    _add(RegimeProperty("is_full_batch", profile.is_full_batch, "workload_profile", "caller_declared_pre_eval", "Must accurately reflect evaluator noise.", 0.0, "exact_config"))
    _add(RegimeProperty("is_deterministic", profile.is_deterministic, "workload_profile", "caller_declared_pre_eval", "Assumes fixed objective evaluation.", 0.0, "exact_config"))
    _add(RegimeProperty("has_exact_gradients", profile.has_exact_gradients, "workload_profile", "caller_declared_pre_eval", "Finite-diff gradients increase line-search noise.", 0.0, "exact_config"))
    _add(RegimeProperty("dim", profile.dim, "workload_profile", "design_matrix_shape", "Memory of L-BFGS scales O(m*d).", 0.0, "exact_config"))
    _add(RegimeProperty("scipy_available", scipy_ok, "lazy_import_probe", "runtime_env", "Optional dependency; never required for core.", 0.0, "exact_env"))

    if not geom_report or "metrics" not in geom_report:
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        caveats.append("Missing train-only geometry diagnostics; cannot verify conditioning or curvature.")
        return RegimeClassification(REGIME_D, props, "missing_geometry_diagnostics", caveats, ms)

    m = geom_report["metrics"]
    if geom_report.get("uses_heldout") is True:
        raise ValueError("Regime classification rejected geometry report that accessed held-out data.")

    required_diag = ("feature_condition_ratio", "gradient_norm", "curvature_anisotropy_ratio", "curvature_along_grad")
    missing_diag = [k for k in required_diag if k not in m or "value" not in m.get(k, {})]
    if missing_diag:
        caveats.append(f"Missing required geometry diagnostics: {missing_diag}; routing conservatively to {REGIME_D}.")
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RegimeClassification(REGIME_D, props, f"missing_diagnostics:{','.join(missing_diag)}", caveats, ms)

    def _val(key: str, default: float = 0.0) -> float:
        raw = m.get(key, {}).get("value", default)
        return float(raw)

    cond = _val("feature_condition_ratio", 1.0)
    gnorm = _val("gradient_norm", 0.0)
    aniso = _val("curvature_anisotropy_ratio", 1.0)
    nonlin = _val("nonlinearity_ratio", 0.0)
    gvar = _val("grad_variance_ratio", 0.0)
    curv = _val("curvature_along_grad", 0.0)
    g_ms = float(geom_report.get("runtime_ms", 0.0))

    for k in ("feature_condition_ratio", "gradient_norm", "curvature_anisotropy_ratio", "nonlinearity_ratio", "grad_variance_ratio", "curvature_along_grad"):
        if k in m:
            info = m[k]
            _add(RegimeProperty(k, info["value"], info["method"], "train_only_geometry", info["approximation_limit"], g_ms))

    all_finite = all(math.isfinite(v) for v in (cond, gnorm, aniso, nonlin, gvar, curv))
    if not all_finite or profile.nonfinite_or_overflow_risk or not profile.has_exact_gradients or cond >= 1e5 or gnorm >= 1e4 or aniso >= 1e4:
        reasons = []
        if not all_finite or profile.nonfinite_or_overflow_risk:
            reasons.append("nonfinite_or_overflow_risk")
        if not profile.has_exact_gradients:
            reasons.append("no_exact_gradients")
        if cond >= 1e5:
            reasons.append(f"extreme_conditioning(kappa={cond:.2e})")
        if gnorm >= 1e4:
            reasons.append(f"large_gradient_norm({gnorm:.2e})")
        if aniso >= 1e4:
            reasons.append(f"extreme_curvature_anisotropy({aniso:.2e})")
        caveats.append("Local probe cannot guarantee global stability; conservative fallback/scaling required.")
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RegimeClassification(REGIME_C, props, "numerical_or_conditioning_risk:" + ",".join(reasons), caveats, ms)

    if not profile.is_full_batch or not profile.is_deterministic or gvar >= 1.5 or profile.dim > 2000:
        reasons = []
        if not profile.is_full_batch:
            reasons.append("minibatch_or_online")
        if not profile.is_deterministic:
            reasons.append("stochastic_objective")
        if gvar >= 1.5:
            reasons.append(f"high_grad_variance_ratio({gvar:.3f})")
        if profile.dim > 2000:
            reasons.append(f"high_dim({profile.dim})")
        caveats.append("Noisy or high-dimensional gradients degrade quasi-Newton line search; prefer first-order adaptive methods.")
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RegimeClassification(REGIME_B, props, "first_order_or_stochastic:" + ",".join(reasons), caveats, ms)

    if scipy_ok and curv >= 0.0:
        caveats.append("Local positive curvature does not prove global convexity; L-BFGS-B can overfit separable low-reg objectives.")
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RegimeClassification(REGIME_A, props, "smooth_deterministic_full_batch_with_exact_grad_and_scipy", caveats, ms)

    caveats.append("SciPy unavailable for quasi-Newton backend or local curvature negative/indefinite.")
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return RegimeClassification(REGIME_D, props, "uncertain_regime_missing_backend_or_indefinite_curvature", caveats, ms)


def run_lbfgsb_optional(
    loss_grad_fn: Callable[[Sequence[float]], tuple[float, Sequence[float]]],
    dim: int,
    *,
    w0: Sequence[float] | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    max_evals: int = 40,
    ftol: float = 1e-9,
    gtol: float = 1e-6,
) -> ExecutionReceipt:
    """Lazy optional SciPy L-BFGS-B execution with full evaluation accounting and fail-closed guards."""
    t0 = time.perf_counter()
    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError as exc:
        return ExecutionReceipt(
            "lbfgs_matched", "unavailable", list(w0) if w0 is not None else [0.0] * dim,
            float("nan"), 0, 0, 0, round((time.perf_counter() - t0) * 1000.0, 3),
            False, f"optional_scipy_unavailable:{exc}", True,
        )

    init = np.zeros(dim, dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    nfev = 0
    njev = 0
    nonfinite = False

    def _wrap(w_arr: Any) -> tuple[float, Any]:
        nonlocal nfev, njev, nonfinite
        nfev += 1
        njev += 1
        loss, grad = loss_grad_fn(w_arr.tolist())
        g_arr = np.asarray(grad, dtype=np.float64)
        if not math.isfinite(float(loss)) or not bool(np.all(np.isfinite(g_arr))):
            nonfinite = True
            return 1e12, np.zeros(dim, dtype=np.float64)
        return float(loss), g_arr

    try:
        res = minimize(
            _wrap,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_evals, "maxfun": max_evals, "ftol": ftol, "gtol": gtol},
        )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        w_out = res.x
        if nonfinite or not bool(np.all(np.isfinite(w_out))) or not math.isfinite(float(res.fun)):
            return ExecutionReceipt(
                "lbfgs_matched", "scipy_lbfgsb", init.tolist(), float("nan"),
                nfev, njev, int(getattr(res, "nit", 0)), elapsed,
                False, "nonfinite_objective_or_gradient_fallback_to_w0", True,
            )
        return ExecutionReceipt(
            "lbfgs_matched", "scipy_lbfgsb", w_out.tolist(), float(res.fun),
            int(getattr(res, "nfev", nfev)), int(getattr(res, "njev", njev)),
            int(getattr(res, "nit", 0)), elapsed, bool(res.success), str(res.message), False,
        )
    except Exception as exc:
        return ExecutionReceipt(
            "lbfgs_matched", "scipy_lbfgsb", init.tolist(), float("nan"),
            nfev, njev, 0, round((time.perf_counter() - t0) * 1000.0, 3),
            False, f"lbfgsb_exception_fallback:{type(exc).__name__}:{exc}", True,
        )


class RegimeAwareOptimizerRouter:
    """Integrated problem-characterization, risk-aware routing, and VOI pilot planner."""

    def __init__(
        self,
        *,
        risk_selector: Any | None = None,
        safe_fallback: str = "adam_tuned",
        adaptive_candidate: str = "norm_mom_rms",
        voi_engine: ValueOfInformationEngine | None = None,
    ) -> None:
        self.safe_fallback = safe_fallback
        self.adaptive_candidate = adaptive_candidate
        self.risk_selector = risk_selector if risk_selector is not None else AsymmetricMADSelector(
            safe_fallback=safe_fallback, adaptive_candidate=adaptive_candidate, ridge_alpha=5.0, z_mad=0.5
        )
        self.voi_engine = voi_engine if voi_engine is not None else ValueOfInformationEngine(cost_penalty_per_ms=0.001)

    def fit_risk_selector(self, inner_records: Sequence[Mapping[str, Any]]) -> None:
        self.risk_selector.fit(inner_records)

    def route(
        self,
        geom_report: Mapping[str, Any] | None,
        profile: WorkloadProfile,
        *,
        evidence_refs: Sequence[str] | None = None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        reg = classify_optimization_regime(geom_report, profile)
        refs = list(evidence_refs or [])

        if reg.regime == REGIME_A:
            rejected = {
                "sgd_fixed": "dominated_by_quasi_newton_on_smooth_full_batch",
                "sgd_tuned": "slower_linear_convergence_than_lbfgsb",
                "adam_tuned": "slower_than_lbfgsb_on_low_dim_smooth_deterministic_convex",
                self.adaptive_candidate: "first_order_primitive_trails_lbfgsb_on_smooth_full_batch_convex",
            }
            return RoutingDecision(
                status="SELECTED",
                regime=reg.regime,
                chosen_optimizer="lbfgs_matched",
                safe_fallback=self.safe_fallback,
                rationale=reg.rationale,
                diagnostics_used={"regime_properties": reg.properties},
                rejected_candidates=rejected,
                remaining_risks=list(reg.caveats) + ["Verify L-BFGS-B convergence & nonfinite fallback receipt post-run."],
                calibration_status="UNCALIBRATED",
                routing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                evidence_refs=refs,
            )

        if reg.regime == REGIME_B:
            dec: SelectionDecision = self.risk_selector.select(geom_report or {"metrics": {}})
            rejected = {
                "lbfgs_matched": "unreliable_line_search_under_stochastic_high_variance_or_high_dim_gradients",
                "sgd_fixed": "sensitive_to_unscaled_learning_rate",
            }
            other = self.safe_fallback if dec.chosen_optimizer == self.adaptive_candidate else self.adaptive_candidate
            rejected[other] = f"risk_selector_decision_{dec.status}"
            return RoutingDecision(
                status=dec.status,
                regime=reg.regime,
                chosen_optimizer=dec.chosen_optimizer,
                safe_fallback=dec.safe_fallback,
                rationale=f"{reg.rationale} | {dec.rationale}",
                diagnostics_used={"risk_selector": dec.diagnostics_used, "confidence_note": dec.confidence_note},
                rejected_candidates=rejected,
                remaining_risks=list(reg.caveats) + ["First-order variance can cause step-to-step oscillation; verify val loss."],
                calibration_status="UNCALIBRATED",
                routing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                evidence_refs=refs,
            )

        if reg.regime == REGIME_C:
            is_nonfinite = profile.nonfinite_or_overflow_risk or "nonfinite_or_overflow_risk" in reg.rationale
            status = "UNCERTAIN" if is_nonfinite else "NO_SAFE_ADVANTAGE"
            chosen = self.safe_fallback if is_nonfinite else self.adaptive_candidate
            rejected = {
                "lbfgs_matched": "line_search_unstable_under_extreme_conditioning_or_nonfinite_values",
                "sgd_fixed": "diverges_under_large_gradient_or_ill_conditioning",
            }
            return RoutingDecision(
                status=status,
                regime=reg.regime,
                chosen_optimizer=chosen,
                safe_fallback=self.safe_fallback,
                rationale=reg.rationale,
                diagnostics_used={"regime_properties": reg.properties},
                rejected_candidates=rejected,
                remaining_risks=list(reg.caveats) + ["Explicitly check overflow guards and finite objective/gradient receipts."],
                calibration_status="UNCALIBRATED",
                routing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                evidence_refs=refs,
            )

        # REGIME_D: Plan inexpensive pilots using existing VOI engine (uncalibrated heuristic scores)
        pilot_candidates = [
            ExperimentCandidateVOI(f"pilot:{self.adaptive_candidate}", "H-pilot-adaptive", "regime_d_router", 0.5, False, 0.02, 1.0, 15.0),
            ExperimentCandidateVOI(f"pilot:{self.safe_fallback}", "H-pilot-fallback", "regime_d_router", 0.5, False, 0.02, 1.0, 20.0),
        ]
        pilot_plan = self.voi_engine.select_next(pilot_candidates, remaining_budget_ms=profile.remaining_budget_ms)
        return RoutingDecision(
            status="UNCERTAIN",
            regime=reg.regime,
            chosen_optimizer=self.safe_fallback,
            safe_fallback=self.safe_fallback,
            rationale=f"{reg.rationale} | voi_pilot_selected={pilot_plan.get('selected')}",
            diagnostics_used={"regime_properties": reg.properties},
            rejected_candidates={"lbfgs_matched": "unverified_regime_or_unavailable_optional_scipy"},
            remaining_risks=list(reg.caveats) + ["VOI pilot scores are uncalibrated heuristics (INSUFFICIENT_EVIDENCE_UNCALIBRATED)."],
            pilot_plan=pilot_plan,
            calibration_status="UNCALIBRATED",
            routing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            evidence_refs=refs,
        )
