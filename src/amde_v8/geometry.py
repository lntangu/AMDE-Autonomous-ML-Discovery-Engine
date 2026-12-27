"""Phase AB5 — Train-Only Objective Geometry & Conditioning Diagnostics.

Every diagnostic strictly operates on training split `(X_tr, y_tr)` ONLY (zero held-out access)
and returns explicit approximation limits, method name, applicable objective families, and runtime cost.
Zero eager `numpy`/`sklearn` imports at module import time (`PR-010`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class DiagnosticMetric:
    name: str
    value: float
    method: str
    approximation_limit: str
    runtime_ms: float
    applicable_families: list[str]
    uses_heldout: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject_booleans_recursive(obj: Any) -> None:
    if isinstance(obj, bool):
        raise ValueError("X_tr must not contain booleans")
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_booleans_recursive(item)
        return
    if hasattr(obj, "dtype"):
        kind = getattr(getattr(obj, "dtype", None), "kind", None)
        if kind == "b":
            raise ValueError("X_tr must not contain booleans")
        if kind == "O":
            for item in obj.flat:
                _reject_booleans_recursive(item)


def estimate_feature_conditioning(X_tr: Sequence[Sequence[float]]) -> DiagnosticMetric:
    """Estimate training design-matrix spectral condition ratio kappa = sigma_max / sigma_min."""
    import numpy as np

    t0 = time.perf_counter()
    _reject_booleans_recursive(X_tr)
    raw_arr = np.asarray(X_tr)
    if raw_arr.dtype.kind == "b":
        raise ValueError("X_tr must not contain booleans")
    X = np.asarray(X_tr, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X_tr must be a 2D array with >=2 rows and >=1 column")
    if not bool(np.isfinite(X).all()):
        raise ValueError("X_tr must contain only finite values (NaN/Inf rejected)")
    Xc = X - np.mean(X, axis=0, keepdims=True)
    if Xc.shape[1] <= 128:
        sv = np.linalg.svd(Xc, compute_uv=False)
        s_max = float(sv[0])
        s_min = 0.0 if Xc.shape[0] < Xc.shape[1] else (float(sv[-1]) if len(sv) > 0 else 0.0)
        method = "exact_centered_svd"
        limit = "Sensitive to near-collinear constant columns; floored at 1e-12."
    else:
        # Power iteration on X^T X for large d
        rng = np.random.default_rng(42)
        v = rng.standard_normal(Xc.shape[1])
        v /= max(float(np.linalg.norm(v)), 1e-12)
        for _ in range(15):
            v = Xc.T @ (Xc @ v)
            v /= max(float(np.linalg.norm(v)), 1e-12)
        s_max = float(np.linalg.norm(Xc @ v))
        # Rough diagonal variance spread proxy for lower bound
        col_std = np.std(Xc, axis=0)
        s_min = max(float(np.min(col_std)), 1e-12)
        method = "power_iter_max_sv_over_min_col_std"
        limit = "Upper/lower proxy for d>128; avoids O(d^3) SVD."
    kappa = s_max / max(s_min, 1e-12)
    return DiagnosticMetric(
        name="feature_condition_ratio",
        value=round(min(kappa, 1e12), 4),
        method=method,
        approximation_limit=limit,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        applicable_families=["linear_regression", "ridge", "logistic_regression", "smooth_convex"],
    )


def estimate_objective_geometry(
    loss_grad_fn: Callable[[Sequence[float]], tuple[float, Sequence[float]]],
    X_tr: Sequence[Sequence[float]],
    dim: int,
    *,
    w0: Sequence[float] | None = None,
    objective_family: str = "generic_smooth",
    eps_fd: float = 1e-4,
    power_iters: int = 10,
    half_grad_fns: tuple[
        Callable[[Sequence[float]], tuple[float, Sequence[float]]],
        Callable[[Sequence[float]], tuple[float, Sequence[float]]],
    ] | None = None,
) -> dict[str, Any]:
    """Compute train-only curvature, Lipschitz proxy, gradient norm, and gradient-scale spread."""
    import numpy as np

    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
        raise ValueError("dim must be a non-bool integer >= 0")
    if isinstance(eps_fd, bool) or not math.isfinite(float(eps_fd)) or float(eps_fd) <= 0.0:
        raise ValueError("eps_fd must be finite and > 0")
    if isinstance(power_iters, bool) or not isinstance(power_iters, int) or power_iters < 0:
        raise ValueError("power_iters must be a non-bool integer >= 0")
    t0 = time.perf_counter()
    w = np.zeros(dim, dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    loss0, g0_raw = loss_grad_fn(w.tolist())
    g0 = np.asarray(g0_raw, dtype=np.float64)
    g_norm = float(np.linalg.norm(g0))
    g_abs = np.abs(g0)
    g_spread = float(np.max(g_abs) / max(float(np.median(g_abs)), 1e-12)) if dim > 0 else 1.0

    # Directional finite-difference Hessian-vector product along normalized gradient + 1 step curvature
    if g_norm > 1e-12:
        dir_g = g0 / g_norm
        _, g_plus_raw = loss_grad_fn((w + eps_fd * dir_g).tolist())
        _, g_minus_raw = loss_grad_fn((w - eps_fd * dir_g).tolist())
        hv_g = (np.asarray(g_plus_raw, dtype=np.float64) - np.asarray(g_minus_raw, dtype=np.float64)) / (2.0 * eps_fd)
        curv_along_g = float(np.dot(dir_g, hv_g))
        # Nonlinearity proxy: relative change of directional Hessian across a 0.5 step radius
        _, g_far_raw = loss_grad_fn((w - 0.5 * dir_g).tolist())
        g_far = np.asarray(g_far_raw, dtype=np.float64)
        lin_pred = g0 - 0.5 * hv_g
        nonlinearity_ratio = float(np.linalg.norm(g_far - lin_pred) / max(float(np.linalg.norm(g_far - g0)), 1e-12))
    else:
        curv_along_g = 0.0
        nonlinearity_ratio = 0.0

    # Hessian-free dominant eigenvalue lambda_max via deterministic finite-difference power iteration
    rng = np.random.default_rng(7)
    u = rng.standard_normal(dim)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    lam_max = 0.0
    for _ in range(power_iters):
        _, gp = loss_grad_fn((w + eps_fd * u).tolist())
        _, gm = loss_grad_fn((w - eps_fd * u).tolist())
        hv = (np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps_fd)
        norm_hv = float(np.linalg.norm(hv))
        if norm_hv < 1e-12:
            lam_max = 0.0
            break
        lam_max = float(np.dot(u, hv))
        u = hv / norm_hv

    # Optional train-only split gradient variance ratio: ||g_h1 - g_h2|| / (||g0|| + eps)
    if half_grad_fns is not None and g_norm > 1e-12:
        _, g1_raw = half_grad_fns[0](w.tolist())
        _, g2_raw = half_grad_fns[1](w.tolist())
        g1 = np.asarray(g1_raw, dtype=np.float64)
        g2 = np.asarray(g2_raw, dtype=np.float64)
        grad_var_ratio = float(np.linalg.norm(g1 - g2) / max(g_norm, 1e-12))
        gv_method = "split_half_train_grad_rel_diff"
    else:
        grad_var_ratio = 0.0
        gv_method = "unavailable_no_half_fns"

    # Estimate relative curvature ratio: lambda_max / max(|curv_along_g|, 1e-6)
    curv_anisotropy = abs(lam_max) / max(abs(curv_along_g), 1e-6) if abs(lam_max) > 0 else 1.0
    feat_cond = estimate_feature_conditioning(X_tr)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Diagonal quadraticity check: second-order step residual is ~0 for pure Ridge/MSE and >0 for logistic/curved losses
    return {
        "objective_family": objective_family,
        "uses_heldout": False,
        "loss_at_w0": round(float(loss0), 6),
        "runtime_ms": elapsed_ms,
        "metrics": {
            "gradient_norm": DiagnosticMetric(
                "gradient_norm", round(g_norm, 6), "l2_norm_of_train_grad_at_w0",
                "Local to w0; zero at exact stationary point.", elapsed_ms, [objective_family],
            ).to_dict(),
            "gradient_coord_spread": DiagnosticMetric(
                "gradient_coord_spread", round(min(g_spread, 1e9), 4), "max_abs_grad_over_median_abs_grad",
                "Sensitive to near-zero median coordinates.", elapsed_ms, [objective_family],
            ).to_dict(),
            "curvature_along_grad": DiagnosticMetric(
                "curvature_along_grad", round(curv_along_g, 6), "central_fd_rayleigh_quotient_eps_1e-4",
                "Finite-difference truncation error O(eps^2) + cancellation.", elapsed_ms, ["smooth_twice_diff"],
            ).to_dict(),
            "hessian_lambda_max_est": DiagnosticMetric(
                "hessian_lambda_max_est", round(lam_max, 6), f"fd_power_iteration_{power_iters}_steps",
                "Underestimates lambda_max if power iterations have not converged or spectral gap is tiny.", elapsed_ms, ["smooth_twice_diff"],
            ).to_dict(),
            "curvature_anisotropy_ratio": DiagnosticMetric(
                "curvature_anisotropy_ratio", round(min(curv_anisotropy, 1e9), 4), "abs_lambda_max_over_curv_along_grad",
                "Proxy ratio; not full exact Hessian kappa.", elapsed_ms, ["smooth_twice_diff"],
            ).to_dict(),
            "nonlinearity_ratio": DiagnosticMetric(
                "nonlinearity_ratio", round(min(nonlinearity_ratio, 10.0), 6), "grad_linearization_residual_at_step_0.5",
                "Approximates 0.0 for quadratic MSE/Ridge; >0 for logistic/non-quadratic losses.", elapsed_ms, ["smooth_twice_diff"],
            ).to_dict(),
            "grad_variance_ratio": DiagnosticMetric(
                "grad_variance_ratio", round(min(grad_var_ratio, 1e6), 6), gv_method,
                "Single deterministic 2-half training split; lower bound proxy for minibatch gradient variance.", elapsed_ms, [objective_family],
            ).to_dict(),
            "feature_condition_ratio": feat_cond.to_dict(),
        },
    }
