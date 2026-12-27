"""Survival & Event-Time Intelligence Domain Pack (`survival_analysis`).

Handles right-censored time-to-event data correctly instead of coercing censored
observations into naive regression labels. Zero new dependencies (pure lazy NumPy/SciPy
per PR-010).

Important scientific boundary:
- Predictive metrics (Harrell's C, Uno's IPCW C, IPCW Integrated Brier Score) do NOT
  constitute clinical validity or medical advice (`medical_validity_claim: False`).
- Cohort-aware / Leave-One-Cohort-Out (LOCO) evaluation reports each cohort separately
  so abundant cohorts cannot mask poor unseen-population generalization.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import numbers
from pathlib import Path
from typing import Any, Sequence

from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)


def _is_bool_scalar(val: Any) -> bool:
    """Detect Python `bool` AND NumPy `np.bool_` (1.x `bool_` / 2.x `bool`) without eager NumPy import (`PR-010`)."""
    if isinstance(val, bool):
        return True
    t = type(val)
    return t.__name__ in ("bool", "bool_") and t.__module__ == "numpy"


def _validate_binary_event_value(raw: Any, *, idx: int | None = None) -> int:
    loc = f" at index {idx}" if idx is not None else ""
    if _is_bool_scalar(raw):
        raise ValidationError(f"Boolean event value rejected{loc}: expected binary 0 or 1")
    if isinstance(raw, (str, bytes)) or raw is None:
        raise ValidationError(f"Invalid event type/value{loc}: {raw!r} (expected binary 0 or 1)")
    if isinstance(raw, numbers.Integral):
        iv = int(raw)
        if iv in (0, 1):
            return iv
        raise ValidationError(f"Non-binary event value{loc}: {iv} (expected 0 or 1)")
    if isinstance(raw, numbers.Real):
        fv = float(raw)
        if not math.isfinite(fv):
            raise ValidationError(f"Non-finite event value{loc}: {raw!r}")
        if fv == 0.0:
            return 0
        if fv == 1.0:
            return 1
        raise ValidationError(f"Fractional or non-binary event value{loc}: {raw!r} (expected 0 or 1)")
    raise ValidationError(f"Unsupported event value type{loc}: {type(raw).__name__}")


def _validate_binary_event_sequence(events: Sequence[Any]) -> list[int]:
    try:
        import numpy as np

        # Fast-path ONLY genuine ndarrays (Python lists may mix bool and int, which np.asarray silently coerces!).
        if isinstance(events, np.ndarray) and events.ndim == 1:
            if events.dtype.kind in ("i", "u"):
                if np.any((events != 0) & (events != 1)):
                    raise ValidationError("Non-binary event value in events (expected 0 or 1)")
                return events.astype(np.int64).tolist()
            if events.dtype.kind == "f":
                if not np.all(np.isfinite(events)) or np.any((events != 0.0) & (events != 1.0)):
                    raise ValidationError("Non-binary or non-finite event value in events (expected 0 or 1)")
                return events.astype(np.int64).tolist()
    except ImportError:
        pass
    return [_validate_binary_event_value(val, idx=i) for i, val in enumerate(events)]


def _validate_non_bool_float_array(raw: Any, name: str, *, allow_empty: bool = False, ndim: int | None = None) -> Any:
    """Validate numeric array/sequence rejecting bool, np.bool_, strings, None, and ragged values."""
    import numpy as np

    if raw is None:
        raise ValidationError(f"{name} must not be None")
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind == "b":
            raise ValidationError(f"Boolean array rejected for {name}")
        if raw.dtype.kind in ("U", "S", "V"):
            raise ValidationError(f"Non-numeric dtype {raw.dtype} rejected for {name}")
        if raw.dtype == object:
            flat = raw.ravel().tolist()
            for idx, v in enumerate(flat):
                if isinstance(v, (bool, np.bool_)) or isinstance(v, (str, bytes)) or v is None:
                    raise ValidationError(f"Invalid value {v!r} at index {idx} in {name} (bool/str/None rejected)")
    else:
        if isinstance(raw, (str, bytes)):
            raise ValidationError(f"String/bytes rejected for {name}")
        try:
            seq = list(raw)
        except TypeError as exc:
            raise ValidationError(f"Expected sequence or array for {name}, got {type(raw).__name__}") from exc
        for idx, item in enumerate(seq):
            if isinstance(item, (bool, np.bool_, str, bytes)) or item is None:
                raise ValidationError(f"Invalid value {item!r} at index {idx} in {name} (bool/str/None rejected)")
            if isinstance(item, (list, tuple)):
                for jdx, sub in enumerate(item):
                    if isinstance(sub, (bool, np.bool_, str, bytes)) or sub is None:
                        raise ValidationError(
                            f"Invalid value {sub!r} at ({idx}, {jdx}) in {name} (bool/str/None rejected)"
                        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Could not convert {name} to float64: {exc}") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValidationError(f"{name} must be {ndim}D, got {arr.ndim}D")
    if not allow_empty and arr.size == 0 and (ndim is None or arr.ndim == 1):
        raise ValidationError(f"{name} must not be empty")
    return arr


def _validate_survival_arrays(
    X: Any,
    times: Sequence[float],
    events: Sequence[int],
    cohorts: Sequence[str] | None = None,
    groups: Sequence[Any] | None = None,
) -> tuple[Any, Any, Any]:
    import numpy as np

    X_arr = _validate_non_bool_float_array(X, "X", allow_empty=True, ndim=2)
    t_arr = _validate_non_bool_float_array(times, "times", allow_empty=False, ndim=1)
    if X_arr.shape[0] < 6:
        raise ValidationError("Survival features X must be 2D with >= 6 rows")
    if len(t_arr) != X_arr.shape[0] or len(events) != X_arr.shape[0]:
        raise ValidationError("times and events length must match X rows")
    if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        raise ValidationError("All event/censoring times must be finite and strictly > 0")
    e_clean = _validate_binary_event_sequence(list(events))
    e_arr = np.asarray(e_clean, dtype=np.int64)
    if cohorts is not None and len(cohorts) != X_arr.shape[0]:
        raise ValidationError("cohorts length must match X rows")
    if groups is not None and len(groups) != X_arr.shape[0]:
        raise ValidationError("groups length must match X rows")
    return X_arr, t_arr, e_arr


def _fit_median_scaler_audited(X_tr: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Warning-free fold-local median imputer + z-scaler with explicit degeneracy audit."""
    import numpy as np

    n_rows, n_cols = int(X_tr.shape[0]), int(X_tr.shape[1])
    medians = np.zeros(n_cols, dtype=np.float64)
    means = np.zeros(n_cols, dtype=np.float64)
    stds = np.ones(n_cols, dtype=np.float64)
    n_all_nonfinite = 0
    n_inf_replaced = 0
    n_constant = 0
    n_zero_var = 0
    n_valid = 0
    per_feature: list[dict[str, Any]] = []

    for j in range(n_cols):
        col = X_tr[:, j]
        inf_cnt = int(np.sum(np.isinf(col)))
        n_inf_replaced += inf_cnt
        fin_mask = np.isfinite(col)
        fin_cnt = int(np.sum(fin_mask))
        if fin_cnt == 0:
            n_all_nonfinite += 1
            n_zero_var += 1
            per_feature.append({"col": j, "status": "all_nonfinite", "finite_count": 0, "inf_count": inf_cnt})
            continue
        fin_vals = col[fin_mask]
        med = float(np.median(fin_vals))
        medians[j] = med
        filled = np.where(fin_mask, col, med)
        mu = float(np.mean(filled))
        sd = float(np.std(filled))
        means[j] = mu
        if sd <= 1e-8:
            stds[j] = 1.0
            n_constant += 1
            n_zero_var += 1
            per_feature.append({"col": j, "status": "constant_or_zero_var", "finite_count": fin_cnt, "inf_count": inf_cnt})
        else:
            stds[j] = sd
            n_valid += 1
            per_feature.append({"col": j, "status": "valid", "finite_count": fin_cnt, "inf_count": inf_cnt})

    audit = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_all_nonfinite_cols": n_all_nonfinite,
        "n_inf_replaced": n_inf_replaced,
        "n_constant_cols": n_constant,
        "n_zero_var_cols": n_zero_var,
        "n_valid_cols": n_valid,
        "degenerate": n_cols == 0 or n_valid == 0,
        "per_feature_audit": per_feature[:64],
    }
    return medians, means, stds, audit


def _fit_median_scaler(X_tr: Any) -> tuple[Any, Any, Any]:
    med, mu, sd, _ = _fit_median_scaler_audited(X_tr)
    return med, mu, sd


def _apply_median_scaler(X: Any, medians: Any, mean: Any, std: Any) -> Any:
    import numpy as np

    filled = np.where(np.isfinite(X), X, medians)
    return (filled - mean) / std


class KaplanMeierEstimator:
    """Exact product-limit survival curve estimator (also used for censoring G(t))."""

    def __init__(self) -> None:
        self.times_: list[float] = []
        self.survival_: list[float] = []

    def fit(self, times: Sequence[float], events: Sequence[int]) -> "KaplanMeierEstimator":
        import numpy as np

        t = _validate_non_bool_float_array(times, "KaplanMeier times", allow_empty=False, ndim=1)
        if len(t) == 0 or len(t) != len(events):
            raise ValidationError("KaplanMeier requires non-empty equal-length times and events")
        if not np.all(np.isfinite(t)):
            raise ValidationError("KaplanMeier times must be finite")
        e = np.asarray(_validate_binary_event_sequence(list(events)), dtype=np.int64)
        # O(n log n) vectorized Kaplan-Meier via unique counts + reverse cumsum.
        uniq_t, inv = np.unique(t, return_inverse=True)
        n_at_t = np.bincount(inv)
        d_at_t = np.bincount(inv, weights=e).astype(np.int64)
        at_risk = np.cumsum(n_at_t[::-1])[::-1]
        mask = (at_risk > 0) & (d_at_t > 0)
        if not np.any(mask):
            self.times_ = []
            self.survival_ = []
            return self
        factors = 1.0 - (d_at_t[mask] / at_risk[mask])
        sv = np.clip(np.cumprod(factors), 0.0, 1.0)
        self.times_ = [float(v) for v in uniq_t[mask]]
        self.survival_ = [float(v) for v in sv]
        return self

    def predict_at(self, query_times: Sequence[float], *, min_prob: float = 0.0) -> Any:
        import numpy as np

        q = np.asarray(query_times, dtype=np.float64)
        if not np.all(np.isfinite(q)):
            raise ValidationError("KaplanMeier query_times must be finite")
        if not self.times_:
            return np.full(q.shape, max(min_prob, 1.0), dtype=np.float64)
        ut = np.asarray(self.times_, dtype=np.float64)
        sv = np.asarray(self.survival_, dtype=np.float64)
        # Right-continuous step function S(t) = S(t_k) where t_k <= t < t_{k+1}.
        idx = np.searchsorted(ut, q, side="right") - 1
        probs = np.where(idx < 0, 1.0, sv[np.clip(idx, 0, len(sv) - 1)])
        return np.clip(probs, min_prob, 1.0)

    def predict_at_left(self, query_times: Sequence[float], *, min_prob: float = 0.0) -> Any:
        """Left-continuous step function S(t-) for exact IPCW censoring weights."""
        import numpy as np

        q = np.asarray(query_times, dtype=np.float64)
        if not np.all(np.isfinite(q)):
            raise ValidationError("KaplanMeier query_times must be finite")
        if not self.times_:
            return np.full(q.shape, max(min_prob, 1.0), dtype=np.float64)
        ut = np.asarray(self.times_, dtype=np.float64)
        sv = np.asarray(self.survival_, dtype=np.float64)
        idx = np.searchsorted(ut, q, side="left") - 1
        probs = np.where(idx < 0, 1.0, sv[np.clip(idx, 0, len(sv) - 1)])
        return np.clip(probs, min_prob, 1.0)

    def predict_survival(self, n_samples: int, time_grid: Sequence[float]) -> Any:
        import numpy as np

        curve = self.predict_at(time_grid)
        return np.tile(curve, (int(n_samples), 1))


class RegularizedCoxPH:
    """L2-penalized Cox Proportional Hazards (Breslow partial likelihood + baseline H0)."""

    def __init__(self, *, l2: float = 0.5) -> None:
        if isinstance(l2, bool) or not isinstance(l2, (int, float)) or not math.isfinite(float(l2)) or float(l2) < 0.0:
            raise ValidationError(f"RegularizedCoxPH l2 must be finite and >= 0, got {l2!r}")
        self.l2 = float(l2)
        self.beta_: Any = None
        self.medians_: Any = None
        self.mean_: Any = None
        self.std_: Any = None
        self.base_times_: Any = None
        self.base_cum_hazard_: Any = None
        self.feature_audit_: dict[str, Any] | None = None
        self.optimizer_converged_: bool = False

    def fit(
        self,
        X: Any,
        times: Sequence[float],
        events: Sequence[int],
        *,
        reject_degenerate_features: bool = False,
    ) -> "RegularizedCoxPH":
        import numpy as np
        from scipy.optimize import minimize

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events)
        if int(np.sum(e_arr)) < 2:
            raise ValidationError("RegularizedCoxPH requires >= 2 uncensored events")
        self.medians_, self.mean_, self.std_, self.feature_audit_ = _fit_median_scaler_audited(X_arr)
        if reject_degenerate_features and self.feature_audit_["degenerate"]:
            raise ValidationError(
                f"Degenerate feature matrix rejected for RegularizedCoxPH: {self.feature_audit_}"
            )
        Z = _apply_median_scaler(X_arr, self.medians_, self.mean_, self.std_)
        n, p = Z.shape

        # Sort descending by time for O(n*p) cumulative risk-set sums!
        order = np.argsort(-t_arr, kind="mergesort")
        Zs = Z[order]
        ts = t_arr[order]
        es = e_arr[order]

        # Group indices for Breslow ties.
        uniq_desc, first_idx, counts = np.unique(-ts, return_index=True, return_counts=True)
        uniq_desc = -uniq_desc  # descending unique times
        tie_slices: list[tuple[int, int, int]] = []
        for idx0, cnt in zip(first_idx, counts, strict=True):
            i0 = int(idx0)
            i1 = i0 + int(cnt)
            d_k = int(np.sum(es[i0:i1]))
            if d_k > 0:
                tie_slices.append((i0, i1, d_k))

        inv_n = 1.0 / max(1, n)
        ev_mask_all = es == 1
        ev_z_sum = np.sum(Zs[ev_mask_all], axis=0)
        risk_ends = np.asarray([i1 - 1 for _, i1, _ in tie_slices], dtype=np.int64)
        d_k_arr = np.asarray([float(d_k) for _, _, d_k in tie_slices], dtype=np.float64)

        def neg_log_lik_and_grad(beta: Any) -> tuple[float, Any]:
            # Fully vectorized exact max-shift Breslow partial likelihood & gradient.
            raw_eta = Zs @ beta
            eta = raw_eta - float(np.max(raw_eta))
            w = np.exp(eta)
            cum_w = np.cumsum(w)
            cum_wz = np.cumsum(Zs * w[:, None], axis=0)
            denoms = np.maximum(1e-300, cum_w[risk_ends])
            ll = float(np.sum(eta[ev_mask_all]) - np.dot(d_k_arr, np.log(denoms)))
            grad = ev_z_sum - (d_k_arr / denoms) @ cum_wz[risk_ends]
            pen = 0.5 * self.l2 * float(np.dot(beta, beta))
            nll = -(ll * inv_n) + pen
            ngrad = -(grad * inv_n) + self.l2 * beta
            return float(nll), ngrad

        if p == 0:
            self.beta_ = np.zeros(0, dtype=np.float64)
            self.optimizer_converged_ = True
        else:
            res = minimize(
                neg_log_lik_and_grad,
                np.zeros(p, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 250, "ftol": 1e-10},
            )
            beta_hat = np.asarray(res.x, dtype=np.float64)
            if not bool(np.all(np.isfinite(beta_hat))):
                raise ValidationError("RegularizedCoxPH optimizer produced non-finite coefficients")
            self.beta_ = beta_hat
            self.optimizer_converged_ = bool(res.success)

        # Exact Breslow baseline cumulative hazard H0(t) in ascending time order.
        eta_all = np.clip(Zs @ self.beta_, -30.0, 30.0)
        cum_w_all = np.cumsum(np.exp(eta_all))
        asc_times: list[float] = []
        asc_dh: list[float] = []
        for i0, i1, d_k in reversed(tie_slices):
            asc_times.append(float(ts[i0]))
            asc_dh.append(d_k / max(1e-12, float(cum_w_all[i1 - 1])))
        self.base_times_ = np.asarray(asc_times, dtype=np.float64)
        self.base_cum_hazard_ = np.cumsum(np.asarray(asc_dh, dtype=np.float64))
        return self

    def predict_risk(self, X: Any) -> Any:
        import numpy as np

        X_arr = _validate_non_bool_float_array(X, "X", allow_empty=True, ndim=2)
        if self.beta_ is None:
            raise ValidationError("RegularizedCoxPH must be fit before predict_risk")
        if X_arr.shape[1] != len(self.beta_):
            raise ValidationError(f"Feature width mismatch: expected {len(self.beta_)}, got {X_arr.shape[1]}")
        if len(self.beta_) == 0:
            return np.ones(X_arr.shape[0], dtype=np.float64)
        Z = _apply_median_scaler(X_arr, self.medians_, self.mean_, self.std_)
        return np.exp(np.clip(Z @ self.beta_, -30.0, 30.0))

    def predict_survival(self, X: Any, time_grid: Sequence[float]) -> Any:
        import numpy as np

        risk = self.predict_risk(X)
        q = np.asarray(time_grid, dtype=np.float64)
        idx = np.searchsorted(self.base_times_, q, side="right") - 1
        h0 = np.where(idx < 0, 0.0, self.base_cum_hazard_[np.clip(idx, 0, len(self.base_cum_hazard_) - 1)])
        return np.exp(-np.outer(risk, h0))


class WeibullAFT:
    """L2-penalized exact right-censored Weibull Accelerated Failure Time MLE."""

    def __init__(self, *, l2: float = 0.5) -> None:
        if isinstance(l2, bool) or not isinstance(l2, (int, float)) or not math.isfinite(float(l2)) or float(l2) < 0.0:
            raise ValidationError(f"WeibullAFT l2 must be finite and >= 0, got {l2!r}")
        self.l2 = float(l2)
        self.beta_: Any = None
        self.intercept_: float = 0.0
        self.sigma_: float = 1.0
        self.medians_: Any = None
        self.mean_: Any = None
        self.std_: Any = None
        self.feature_audit_: dict[str, Any] | None = None
        self.optimizer_converged_: bool = False

    def fit(
        self,
        X: Any,
        times: Sequence[float],
        events: Sequence[int],
        *,
        reject_degenerate_features: bool = False,
    ) -> "WeibullAFT":
        import numpy as np
        from scipy.optimize import minimize

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events)
        if int(np.sum(e_arr)) < 2:
            raise ValidationError("WeibullAFT requires >= 2 uncensored events")
        self.medians_, self.mean_, self.std_, self.feature_audit_ = _fit_median_scaler_audited(X_arr)
        if reject_degenerate_features and self.feature_audit_["degenerate"]:
            raise ValidationError(
                f"Degenerate feature matrix rejected for WeibullAFT: {self.feature_audit_}"
            )
        Z = _apply_median_scaler(X_arr, self.medians_, self.mean_, self.std_)
        n, p = Z.shape
        log_t = np.log(t_arr)
        inv_n = 1.0 / max(1, n)

        def nll_and_grad(params: Any) -> tuple[float, Any]:
            beta0 = float(params[0])
            beta = params[1 : 1 + p]
            log_sig = float(params[1 + p])
            sigma = math.exp(log_sig)
            mu = beta0 + Z @ beta
            u_raw = (log_t - mu) / sigma
            in_bounds = (u_raw >= -25.0) & (u_raw <= 25.0)
            u = np.clip(u_raw, -25.0, 25.0)
            exp_u = np.exp(u)
            # Log-likelihood: e*(u - log_sig) - exp(u); zero derivative wrt u outside clip bounds!
            ll = np.sum(e_arr * (u - log_sig) - exp_u)
            d_u = np.where(in_bounds, (exp_u - e_arr) * inv_n, 0.0)
            g_beta0 = float(-np.sum(d_u) / sigma)
            g_beta = -(Z.T @ d_u) / sigma + self.l2 * beta
            g_log_sig = float(np.sum(-d_u * u + e_arr * inv_n))
            pen = 0.5 * self.l2 * float(np.dot(beta, beta))
            nll = -(float(ll) * inv_n) + pen
            grad = np.concatenate([[g_beta0], g_beta, [g_log_sig]])
            return float(nll), grad

        init = np.zeros(p + 2, dtype=np.float64)
        init[0] = float(np.median(log_t))
        bounds = [(None, None)] * (p + 1) + [(-3.0, 3.0)]
        res = minimize(nll_and_grad, init, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300, "ftol": 1e-10})
        if not bool(np.all(np.isfinite(res.x))):
            raise ValidationError("WeibullAFT optimizer produced non-finite parameters")
        self.intercept_ = float(res.x[0])
        self.beta_ = np.asarray(res.x[1 : 1 + p], dtype=np.float64)
        self.sigma_ = math.exp(float(np.clip(res.x[1 + p], -3.0, 3.0)))
        self.optimizer_converged_ = bool(res.success)
        return self

    def predict_risk(self, X: Any) -> Any:
        import numpy as np

        X_arr = _validate_non_bool_float_array(X, "X", allow_empty=True, ndim=2)
        if self.beta_ is None:
            raise ValidationError("WeibullAFT must be fit before predict_risk")
        if X_arr.shape[1] != len(self.beta_):
            raise ValidationError(f"Feature width mismatch: expected {len(self.beta_)}, got {X_arr.shape[1]}")
        if len(self.beta_) == 0:
            return np.full(X_arr.shape[0], math.exp(-max(-30.0, min(30.0, self.intercept_))), dtype=np.float64)
        Z = _apply_median_scaler(X_arr, self.medians_, self.mean_, self.std_)
        # Shorter predicted survival time => higher risk score.
        mu = self.intercept_ + Z @ self.beta_
        return np.exp(-np.clip(mu, -30.0, 30.0))

    def predict_survival(self, X: Any, time_grid: Sequence[float]) -> Any:
        import numpy as np

        X_arr = _validate_non_bool_float_array(X, "X", allow_empty=True, ndim=2)
        if self.beta_ is None:
            raise ValidationError("WeibullAFT must be fit before predict_survival")
        if X_arr.shape[1] != len(self.beta_):
            raise ValidationError(f"Feature width mismatch: expected {len(self.beta_)}, got {X_arr.shape[1]}")
        if len(self.beta_) == 0:
            mu = np.full(X_arr.shape[0], self.intercept_, dtype=np.float64)
        else:
            Z = _apply_median_scaler(X_arr, self.medians_, self.mean_, self.std_)
            mu = self.intercept_ + Z @ self.beta_
        log_q = np.log(np.maximum(1e-12, np.asarray(time_grid, dtype=np.float64)))
        u = np.clip((log_q[None, :] - mu[:, None]) / self.sigma_, -30.0, 30.0)
        return np.exp(-np.exp(u))


def _concordance_fenwick(
    times: Any,
    events: Any,
    risk_scores: Any,
    weights: Any | None = None,
    cutoff: float | None = None,
) -> tuple[float, float, int]:
    """Exact O(n log n) Fenwick-tree concordance over (t_i < t_j) or (t_i == t_j and e_j == 0)."""
    import numpy as np

    n = len(times)
    if n == 0:
        return 0.0, 0.0, 0
    uniq_r, r_inv = np.unique(risk_scores, return_inverse=True)
    m = len(uniq_r)
    bit = [0] * (m + 1)

    def _add(idx1: int) -> None:
        while idx1 <= m:
            bit[idx1] += 1
            idx1 += idx1 & -idx1

    def _prefix(idx1: int) -> int:
        acc = 0
        while idx1 > 0:
            acc += bit[idx1]
            idx1 -= idx1 & -idx1
        return acc

    # Sort ascending time; walk backwards in equal-time batches:
    # insert censored (e=0) first, query events (e=1), then insert events (e=1).
    order = np.argsort(times, kind="mergesort")
    num = 0.0
    den = 0.0
    pairs = 0
    total_in_bit = 0
    pos = n - 1
    while pos >= 0:
        t_cur = times[order[pos]]
        start = pos
        while start >= 0 and times[order[start]] == t_cur:
            start -= 1
        ev_idxs = []
        for k in range(start + 1, pos + 1):
            idx = int(order[k])
            if events[idx] == 0:
                _add(int(r_inv[idx]) + 1)
                total_in_bit += 1
            else:
                ev_idxs.append(idx)
        for idx in ev_idxs:
            if cutoff is None or times[idx] < cutoff:
                r1 = int(r_inv[idx]) + 1
                less = _prefix(r1 - 1)
                le = _prefix(r1)
                ties = le - less
                w = 1.0 if weights is None else float(weights[idx])
                num += w * (less + 0.5 * ties)
                den += w * total_in_bit
                pairs += total_in_bit
        for idx in ev_idxs:
            _add(int(r_inv[idx]) + 1)
            total_in_bit += 1
        pos = start
    return num, den, pairs


def harrell_c_index_detailed(
    times: Sequence[float],
    events: Sequence[int],
    risk_scores: Sequence[float],
) -> dict[str, Any]:
    """Detailed O(n log n) Harrell's C diagnostics exposing degenerate/zero-pair cases."""
    import numpy as np

    t = _validate_non_bool_float_array(times, "times", allow_empty=True, ndim=1)
    r = _validate_non_bool_float_array(risk_scores, "risk_scores", allow_empty=True, ndim=1)
    if len(t) != len(events) or len(t) != len(r):
        raise ValidationError("times, events, and risk_scores must have equal length")
    if len(t) == 0:
        return {
            "harrell_c_index": 0.5,
            "comparable_pairs": 0,
            "concordant_weight": 0.0,
            "total_weight": 0.0,
            "risk_score_std": 0.0,
            "unique_risk_scores": 0,
            "constant_risk_score": True,
            "status": "NO_COMPARABLE_PAIRS",
        }
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise ValidationError("times and risk_scores must be finite")
    e = np.asarray(_validate_binary_event_sequence(list(events)), dtype=np.int64)
    num, den, pairs = _concordance_fenwick(t, e, r)
    r_std = float(np.std(r))
    n_uniq = int(len(np.unique(r)))
    is_const = n_uniq <= 1 or r_std <= 1e-12
    if den <= 0.0 or pairs == 0:
        status = "NO_COMPARABLE_PAIRS"
        c_val = 0.5
    elif is_const:
        status = "CONSTANT_RISK_SCORE"
        c_val = float(num / den)
    else:
        status = "OK"
        c_val = float(num / den)
    return {
        "harrell_c_index": c_val,
        "comparable_pairs": int(pairs),
        "concordant_weight": float(num),
        "total_weight": float(den),
        "risk_score_std": r_std,
        "unique_risk_scores": n_uniq,
        "constant_risk_score": bool(is_const),
        "status": status,
    }


def harrell_c_index(times: Sequence[float], events: Sequence[int], risk_scores: Sequence[float]) -> float:
    """Exact O(n log n) Harrell's concordance index (higher risk => earlier event).

    Returns 0.5 for empty/zero-comparable-pair inputs for backward compatibility;
    call `harrell_c_index_detailed` when inspecting degeneracy/pair counts.
    """
    return float(harrell_c_index_detailed(times, events, risk_scores)["harrell_c_index"])


def uno_ipcw_c_index(
    train_times: Sequence[float],
    train_events: Sequence[int],
    test_times: Sequence[float],
    test_events: Sequence[int],
    risk_scores: Sequence[float],
    *,
    tau: float | None = None,
    min_g: float = 0.05,
) -> dict[str, Any]:
    """Uno's O(n log n) IPCW C-index using training-only left-continuous G(t-)."""
    import numpy as np

    tr_t = _validate_non_bool_float_array(train_times, "train_times", allow_empty=False, ndim=1)
    if not np.all(np.isfinite(tr_t)):
        raise ValidationError("train_times must be finite")
    tr_e = np.asarray(_validate_binary_event_sequence(train_events), dtype=np.int64)
    tr_c = 1 - tr_e
    km_c = KaplanMeierEstimator().fit(tr_t, tr_c)
    t = _validate_non_bool_float_array(test_times, "test_times", allow_empty=True, ndim=1)
    r = _validate_non_bool_float_array(risk_scores, "risk_scores", allow_empty=True, ndim=1)
    if len(t) != len(test_events) or len(t) != len(r):
        raise ValidationError("test_times, test_events, and risk_scores must have equal length")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise ValidationError("test_times and risk_scores must be finite")
    e = np.asarray(_validate_binary_event_sequence(test_events), dtype=np.int64)
    if isinstance(min_g, bool) or not isinstance(min_g, (int, float)) or not math.isfinite(float(min_g)) or not (0.0 < float(min_g) < 1.0):
        raise ValidationError(f"min_g must be finite in (0, 1), got {min_g!r}")
    if tau is not None and (isinstance(tau, bool) or not math.isfinite(float(tau)) or float(tau) <= 0.0):
        raise ValidationError(f"tau must be finite and > 0, got {tau!r}")
    cutoff = float(np.quantile(tr_t, 0.90)) if tau is None else float(tau)
    tau_exceeds = bool(cutoff > float(np.max(tr_t)))
    # Textbook left-continuous G(t-) avoids upward IPCW bias on tied event/censoring times.
    g_raw = km_c.predict_at_left(t, min_prob=0.0)
    g_vals = np.maximum(g_raw, min_g)
    weights = 1.0 / (g_vals ** 2)
    # Compute clipping & ESS strictly over contributing event rows (e == 1 and t < cutoff).
    contrib_mask = (e == 1) & (t < cutoff)
    g_clipped_count = int(np.sum(g_raw[contrib_mask] < min_g))
    w_c = weights[contrib_mask]
    w_sum = float(np.sum(w_c))
    w_sq_sum = float(np.sum(w_c ** 2))
    weight_ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0
    num, den, pairs = _concordance_fenwick(t, e, r, weights=weights, cutoff=cutoff)
    is_const = bool(len(r) == 0 or len(np.unique(r)) <= 1 or float(np.std(r)) <= 1e-12)
    status = "NO_COMPARABLE_PAIRS" if (den <= 0.0 or pairs == 0) else ("CONSTANT_RISK_SCORE" if is_const else "OK")
    c_val = float(num / den) if den > 0.0 else 0.5
    return {
        "uno_c_index": round(c_val, 6),
        "pairs_evaluated": pairs,
        "tau": round(cutoff, 6),
        "min_g_clip": min_g,
        "g_clipped_count": g_clipped_count,
        "weight_ess": round(weight_ess, 4),
        "tau_exceeds_train_max": tau_exceeds,
        "constant_risk_score": is_const,
        "status": status,
    }


def integrated_brier_score_ipcw(
    train_times: Sequence[float],
    train_events: Sequence[int],
    test_times: Sequence[float],
    test_events: Sequence[int],
    surv_probs: Any,
    time_grid: Sequence[float],
    *,
    min_g: float = 0.05,
    strict_prob_bounds: bool = False,
) -> dict[str, Any]:
    """IPCW-weighted Integrated Brier Score via trapezoidal rule (training-only G(t-))."""
    import numpy as np

    tr_t = _validate_non_bool_float_array(train_times, "train_times", allow_empty=False, ndim=1)
    if not np.all(np.isfinite(tr_t)) or np.any(tr_t <= 0.0):
        raise ValidationError("train_times must be finite and > 0")
    tr_e = np.asarray(_validate_binary_event_sequence(train_events), dtype=np.int64)
    tr_c = 1 - tr_e
    km_c = KaplanMeierEstimator().fit(tr_t, tr_c)

    te_t = _validate_non_bool_float_array(test_times, "test_times", allow_empty=False, ndim=1)
    if len(te_t) != len(test_events):
        raise ValidationError("test_times and test_events must have equal length")
    if not np.all(np.isfinite(te_t)) or np.any(te_t <= 0.0):
        raise ValidationError("test_times must be finite and > 0")
    te_e = np.asarray(_validate_binary_event_sequence(test_events), dtype=np.int64)
    if isinstance(min_g, bool) or not isinstance(min_g, (int, float)) or not math.isfinite(float(min_g)) or not (0.0 < float(min_g) < 1.0):
        raise ValidationError(f"min_g must be finite in (0, 1), got {min_g!r}")
    S = _validate_non_bool_float_array(surv_probs, "surv_probs", allow_empty=False, ndim=2)
    tg = _validate_non_bool_float_array(time_grid, "time_grid", allow_empty=False, ndim=1)
    if S.shape != (len(te_t), len(tg)) or len(tg) < 2:
        raise ValidationError("surv_probs must have shape (n_test, len(time_grid)) with >= 2 grid points")
    if not np.all(np.isfinite(S)):
        raise ValidationError("surv_probs must contain only finite probabilities")
    if not np.all(np.isfinite(tg)) or np.any(tg <= 0.0) or not np.all(np.diff(tg) > 0.0):
        raise ValidationError("time_grid must be finite, strictly > 0, and strictly increasing")
    out_of_range = (S < 0.0) | (S > 1.0)
    n_clipped_probs = int(np.sum(out_of_range))
    if strict_prob_bounds and bool(np.any((S < -1e-6) | (S > 1.0 + 1e-6))):
        raise ValidationError(f"surv_probs out of [0, 1] bounds ({n_clipped_probs} entries)")

    g_grid_raw = km_c.predict_at(tg, min_prob=0.0)
    g_obs_raw = km_c.predict_at_left(te_t, min_prob=0.0)
    n_g_clipped_grid = int(np.sum(g_grid_raw < min_g))
    n_g_clipped_obs = int(np.sum(g_obs_raw < min_g))
    g_at_grid = np.maximum(g_grid_raw, min_g)
    g_at_obs = np.maximum(g_obs_raw, min_g)
    extrapolated_tail = bool(float(tg[-1]) > float(np.max(tr_t)))

    bs_curve: list[float] = []
    for k, tk in enumerate(tg):
        sk = np.clip(S[:, k], 0.0, 1.0)
        m1 = (te_t <= tk) & (te_e == 1)
        m2 = te_t > tk
        contrib = np.zeros(len(te_t), dtype=np.float64)
        contrib[m1] = (sk[m1] ** 2) / g_at_obs[m1]
        contrib[m2] = ((1.0 - sk[m2]) ** 2) / g_at_grid[k]
        bs_curve.append(float(np.mean(contrib)))

    bs_arr = np.asarray(bs_curve, dtype=np.float64)
    span = float(tg[-1] - tg[0])
    ibs = float(np.trapezoid(bs_arr, tg) / span) if hasattr(np, "trapezoid") else float(np.trapz(bs_arr, tg) / span)
    return {
        "ibs": round(ibs, 6),
        "brier_curve": [round(v, 6) for v in bs_curve],
        "time_grid": [round(float(v), 6) for v in tg],
        "min_g_clip": min_g,
        "n_g_clipped_grid": n_g_clipped_grid,
        "n_g_clipped_obs": n_g_clipped_obs,
        "extrapolated_tail": extrapolated_tail,
        "n_clipped_probs": n_clipped_probs,
    }


def _safe_time_grid(train_times: Any, train_events: Any, *, n_points: int = 12) -> Any:
    import numpy as np

    ev_times = train_times[train_events == 1]
    base = ev_times if len(ev_times) >= 4 else train_times
    lo = float(np.quantile(base, 0.15))
    hi = float(np.quantile(base, 0.85))
    if hi <= lo:
        lo, hi = float(np.min(base)), float(np.max(base))
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, n_points)


def _stratified_event_folds(events: Any, *, n_splits: int, seed: int) -> list[tuple[Any, Any]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(events)
    idx0 = rng.permutation(np.where(events == 0)[0])
    idx1 = rng.permutation(np.where(events == 1)[0])
    k = max(2, min(int(n_splits), max(2, len(idx1))))
    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(idx1):
        buckets[i % k].append(int(idx))
    for i, idx in enumerate(idx0):
        buckets[i % k].append(int(idx))
    all_idx = set(range(n))
    folds: list[tuple[Any, Any]] = []
    for b in buckets:
        va = np.asarray(sorted(b), dtype=np.int64)
        tr = np.asarray(sorted(all_idx - set(b)), dtype=np.int64)
        if len(tr) >= 6 and int(np.sum(events[tr])) >= 2 and len(va) >= 2:
            folds.append((tr, va))
    return folds


def _grouped_stratified_event_folds(
    events: Any,
    groups: Sequence[Any],
    *,
    n_splits: int,
    seed: int,
) -> list[tuple[Any, Any]]:
    """Group-aware event-stratified folds ensuring zero repeated-subject leakage across splits."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_g: dict[Any, list[int]] = {}
    for i, g in enumerate(groups):
        if _is_bool_scalar(g) or g is None:
            raise ValidationError(f"Invalid group identifier at index {i}: {g!r}")
        by_g.setdefault(g, []).append(i)
    ev_groups = [g for g, idxs in by_g.items() if any(events[idx] == 1 for idx in idxs)]
    no_ev_groups = [g for g, idxs in by_g.items() if not any(events[idx] == 1 for idx in idxs)]
    if len(ev_groups) < 2:
        raise ValidationError(f"Insufficient event groups ({len(ev_groups)} < 2) for grouped survival CV")
    rng.shuffle(ev_groups)
    rng.shuffle(no_ev_groups)
    k = max(2, min(int(n_splits), max(2, len(ev_groups))))
    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, g in enumerate(ev_groups):
        buckets[i % k].extend(by_g[g])
    for i, g in enumerate(no_ev_groups):
        buckets[i % k].extend(by_g[g])
    all_idx = set(range(len(events)))
    folds: list[tuple[Any, Any]] = []
    for b in buckets:
        va = np.asarray(sorted(b), dtype=np.int64)
        tr = np.asarray(sorted(all_idx - set(b)), dtype=np.int64)
        if len(tr) >= 6 and int(np.sum(events[tr])) >= 2 and len(va) >= 2:
            folds.append((tr, va))
    return folds


@dataclass(frozen=True)
class SurvivalRunReport:
    run_id: str
    status: str
    censoring_rate: float
    selected_model: str
    cv_metrics: dict[str, Any]
    cohort_metrics: dict[str, Any]
    loco_ood_metrics: dict[str, Any]
    medical_validity_claim: bool
    resource_report: dict[str, Any]
    report_artifact_sha256: str
    ledger_head_seq: int
    verification_status: str = "EVALUATED_UNVERIFIED"
    verification_reason: str = "unverified"
    replay_spec: dict[str, Any] | None = None
    verification_receipt: dict[str, Any] | None = None
    discrimination_status: str = "PREDICTIVE_SIGNAL_ESTABLISHED"
    medical_validity_status: str = "NOT_ESTABLISHED"
    data_quality_summary: dict[str, Any] | None = None
    loco_baselines: dict[str, Any] | None = None
    loco_skipped_cohorts: list[dict[str, Any]] | None = None
    oof_coverage_frac: float = 1.0
    folds_dropped: int = 0
    all_optimizers_converged: bool = True
    discrimination_evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "censoring_rate": self.censoring_rate,
            "selected_model": self.selected_model,
            "cv_metrics": self.cv_metrics,
            "cohort_metrics": self.cohort_metrics,
            "loco_ood_metrics": self.loco_ood_metrics,
            "loco_baselines": self.loco_baselines,
            "loco_skipped_cohorts": self.loco_skipped_cohorts,
            "medical_validity_claim": self.medical_validity_claim,
            "medical_validity_status": self.medical_validity_status,
            "discrimination_status": self.discrimination_status,
            "discrimination_evidence": self.discrimination_evidence,
            "data_quality_summary": self.data_quality_summary,
            "oof_coverage_frac": self.oof_coverage_frac,
            "folds_dropped": self.folds_dropped,
            "all_optimizers_converged": self.all_optimizers_converged,
            "resource_report": self.resource_report,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "verification_status": self.verification_status,
            "verification_reason": self.verification_reason,
            "replay_spec": self.replay_spec,
            "verification_receipt": self.verification_receipt,
        }


class SurvivalDiscoveryWorkflow:
    """Canonical survival workflow: event-stratified/grouped CV + cohort & LOCO OOD + V7.5 provenance."""

    def __init__(self, workspace_dir: str | Path, *, resource_profile: ResourceProfile | None = None) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))

    def run(
        self,
        X: Any,
        times: Sequence[float],
        events: Sequence[int],
        *,
        cohorts: Sequence[str] | None = None,
        groups: Sequence[Any] | None = None,
        run_id: str = "survival-run-001",
        dataset_id: str = "survival_dataset",
        n_splits: int = 4,
        l2: float = 0.5,
        seed: int = 42,
        reject_degenerate_features: bool = False,
    ) -> SurvivalRunReport:
        import numpy as np

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events, cohorts=cohorts, groups=groups)
        if isinstance(l2, bool) or not math.isfinite(float(l2)) or float(l2) < 0.0:
            raise ValidationError(f"l2 must be finite and >= 0, got {l2!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValidationError(f"seed must be an integer, got {seed!r}")
        _, _, _, dq_audit = _fit_median_scaler_audited(X_arr)
        if reject_degenerate_features and dq_audit["degenerate"]:
            raise ValidationError(f"Degenerate survival feature matrix rejected: {dq_audit}")
        n = int(X_arr.shape[0])
        censor_rate = round(float(1.0 - np.mean(e_arr)), 6)
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        folds = (
            _grouped_stratified_event_folds(e_arr, groups, n_splits=n_splits, seed=seed)
            if groups is not None
            else _stratified_event_folds(e_arr, n_splits=n_splits, seed=seed)
        )
        if not folds:
            raise ValidationError("Insufficient data/events to construct survival CV folds (need train>=6 rows & >=2 events)")
        folds_dropped = max(0, int(n_splits) - len(folds))
        all_converged = True

        models = ("kaplan_meier", "cox_ph_l2", "weibull_aft")
        oof_risk: dict[str, Any] = {m: np.zeros(n, dtype=np.float64) for m in (*models, "cox_aft_blend")}
        oof_seen = np.zeros(n, dtype=bool)
        uno_fold_scores: dict[str, list[float]] = {m: [] for m in (*models, "cox_aft_blend")}
        ibs_fold_scores: dict[str, list[float]] = {m: [] for m in (*models, "cox_aft_blend")}

        for tr, va in folds:
            oof_seen[va] = True
            # Fold-local training-only IBS grid eliminates transductive leakage (F-08).
            fold_grid = _safe_time_grid(t_arr[tr], e_arr[tr])
            km = KaplanMeierEstimator().fit(t_arr[tr], e_arr[tr])
            cox = RegularizedCoxPH(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
            aft = WeibullAFT(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
            all_converged = all_converged and bool(cox.optimizer_converged_) and bool(aft.optimizer_converged_)
            cox_r_va = cox.predict_risk(X_arr[va])
            aft_r_va = aft.predict_risk(X_arr[va])
            cox_tr_med = max(1e-9, float(np.median(cox.predict_risk(X_arr[tr]))))
            aft_tr_med = max(1e-9, float(np.median(aft.predict_risk(X_arr[tr]))))
            cox_s_va = cox.predict_survival(X_arr[va], fold_grid)
            aft_s_va = aft.predict_survival(X_arr[va], fold_grid)
            preds_r = {
                "kaplan_meier": np.ones(len(va)),
                "cox_ph_l2": cox_r_va,
                "weibull_aft": aft_r_va,
                "cox_aft_blend": 0.5 * (cox_r_va / cox_tr_med) + 0.5 * (aft_r_va / aft_tr_med),
            }
            preds_s = {
                "kaplan_meier": km.predict_survival(len(va), fold_grid),
                "cox_ph_l2": cox_s_va,
                "weibull_aft": aft_s_va,
                "cox_aft_blend": 0.5 * cox_s_va + 0.5 * aft_s_va,
            }
            for m in (*models, "cox_aft_blend"):
                oof_risk[m][va] = preds_r[m]
                uno_fold_scores[m].append(uno_ipcw_c_index(t_arr[tr], e_arr[tr], t_arr[va], e_arr[va], preds_r[m])["uno_c_index"])
                ibs_fold_scores[m].append(integrated_brier_score_ipcw(t_arr[tr], e_arr[tr], t_arr[va], e_arr[va], preds_s[m], fold_grid)["ibs"])

        raw_hc: dict[str, float] = {}
        raw_uc: dict[str, float] = {}
        raw_ibs: dict[str, float] = {}
        hc_det: dict[str, dict[str, Any]] = {}
        cv_metrics: dict[str, Any] = {}
        for m in (*models, "cox_aft_blend"):
            det = harrell_c_index_detailed(t_arr[oof_seen], e_arr[oof_seen], oof_risk[m][oof_seen])
            hc_det[m] = det
            raw_hc[m] = float(harrell_c_index(t_arr[oof_seen], e_arr[oof_seen], oof_risk[m][oof_seen]))
            raw_uc[m] = sum(uno_fold_scores[m]) / len(uno_fold_scores[m])
            raw_ibs[m] = sum(ibs_fold_scores[m]) / len(ibs_fold_scores[m])
            cv_metrics[m] = {
                "harrell_c_index": round(raw_hc[m], 6),
                "comparable_pairs": det["comparable_pairs"],
                "constant_risk_score": det["constant_risk_score"],
                "metric_status": det["status"],
                "mean_fold_uno_c_index": round(raw_uc[m], 6),
                "mean_fold_ipcw_ibs": round(raw_ibs[m], 6),
            }

        best_single = max(("cox_ph_l2", "weibull_aft"), key=lambda m: (raw_hc[m], -raw_ibs[m]))
        if raw_hc["cox_aft_blend"] >= raw_hc[best_single] and raw_ibs["cox_aft_blend"] <= raw_ibs[best_single]:
            selected_model = "cox_aft_blend"
        else:
            selected_model = best_single

        # Separate predictive signal evidence from computational verification receipt!
        # Account for model selection across the 3 competing risk models (cox, aft, blend)
        # via Bonferroni-adjusted one-sided lower percentile bootstrap (alpha_fw=0.05 => alpha_adj=0.05/3)
        # plus a minimum information floor (n_events >= 15, comparable_pairs >= 50).
        oof_coverage_frac = round(float(np.mean(oof_seen)), 6)
        sel_det = hc_det[selected_model]
        n_events_oof = int(np.sum(e_arr[oof_seen]))
        n_valid_cols = int(dq_audit.get("n_valid_cols", 0))
        epv = (n_events_oof / n_valid_cols) if n_valid_cols > 0 else 0.0
        n_models_compared = 3
        alpha_fw = 0.05
        alpha_adj = alpha_fw / n_models_compared
        boot_n = 240
        discrimination_evidence: dict[str, Any] = {
            "n_events_oof": n_events_oof,
            "n_valid_cols": n_valid_cols,
            "events_per_variable": round(epv, 3),
            "comparable_pairs": int(sel_det["comparable_pairs"]),
            "n_models_compared": n_models_compared,
            "multiplicity_method": "bonferroni_percentile_bootstrap",
            "alpha_familywise": alpha_fw,
            "alpha_adjusted": round(alpha_adj, 6),
            "boot_n": 0,
            "boot_ci_lower": None,
            "min_events_floor": 15,
            "min_pairs_floor": 50,
            "min_epv_floor": 5.0,
            "external_validation_status": "NOT_ESTABLISHED",
            "clinical_validity_status": "NOT_ESTABLISHED",
        }
        if dq_audit["degenerate"]:
            discrimination_status = "DEGENERATE_INPUT"
        elif sel_det["comparable_pairs"] < 50 or n_events_oof < 15:
            discrimination_status = "INSUFFICIENT_PAIRS"
        elif sel_det["constant_risk_score"] or raw_hc[selected_model] < 0.55:
            discrimination_status = "NO_DEMONSTRABLE_DISCRIMINATION"
        else:
            t_ev = t_arr[oof_seen]
            e_ev = e_arr[oof_seen]
            r_ev = oof_risk[selected_model][oof_seen]
            b_rng = np.random.default_rng(int(seed) + 991)
            b_scores: list[float] = []
            for _ in range(boot_n):
                b_idx = b_rng.integers(0, len(t_ev), size=len(t_ev))
                b_det = harrell_c_index_detailed(t_ev[b_idx], e_ev[b_idx], r_ev[b_idx])
                if b_det["comparable_pairs"] > 0:
                    b_scores.append(float(b_det["harrell_c_index"]))
            boot_low = float(np.quantile(np.asarray(b_scores, dtype=np.float64), alpha_adj)) if b_scores else 0.5
            discrimination_evidence["boot_n"] = len(b_scores)
            discrimination_evidence["boot_ci_lower"] = round(boot_low, 6)
            if boot_low <= 0.50:
                discrimination_status = "UNCERTAIN_SIGNAL_CI_SPANS_CHANCE"
            elif epv < 5.0:
                discrimination_status = "UNCERTAIN_LOW_EPV"
            else:
                discrimination_status = "PREDICTIVE_SIGNAL_ESTABLISHED"

        # Independent per-cohort OOF metrics + Leave-One-Cohort-Out (LOCO) OOD evaluation (fit only needed model(s)!).
        cohort_metrics: dict[str, Any] = {}
        loco_metrics: dict[str, Any] = {}
        loco_baselines: dict[str, Any] = {}
        loco_skipped: list[dict[str, Any]] = []
        if cohorts is not None:
            coh_arr = np.asarray([str(c) for c in cohorts], dtype=object)
            uniq_c = sorted({str(c) for c in cohorts})
            for cname in uniq_c:
                mask = (coh_arr == cname) & oof_seen
                if int(np.sum(mask)) >= 4 and int(np.sum(e_arr[mask])) >= 1:
                    cohort_metrics[cname] = {
                        "n": int(np.sum(mask)),
                        "censoring_rate": round(float(1.0 - np.mean(e_arr[mask])), 6),
                        "harrell_c_index": round(harrell_c_index(t_arr[mask], e_arr[mask], oof_risk[selected_model][mask]), 6),
                    }
            if len(uniq_c) >= 2:
                for held_out in uniq_c:
                    va_m = coh_arr == held_out
                    tr_m = ~va_m
                    if int(np.sum(tr_m)) < 6 or int(np.sum(e_arr[tr_m])) < 2 or int(np.sum(e_arr[va_m])) < 1 or int(np.sum(va_m)) < 4:
                        loco_skipped.append(
                            {
                                "cohort": held_out,
                                "train_n": int(np.sum(tr_m)),
                                "train_events": int(np.sum(e_arr[tr_m])),
                                "test_n": int(np.sum(va_m)),
                                "test_events": int(np.sum(e_arr[va_m])),
                                "reason": "insufficient_rows_or_events",
                            }
                        )
                        continue
                    loco_grid = _safe_time_grid(t_arr[tr_m], e_arr[tr_m])
                    km_loco = KaplanMeierEstimator().fit(t_arr[tr_m], e_arr[tr_m])
                    loco_baselines[held_out] = {
                        "kaplan_meier_harrell_c": 0.5,
                        "kaplan_meier_ipcw_ibs": integrated_brier_score_ipcw(
                            t_arr[tr_m], e_arr[tr_m], t_arr[va_m], e_arr[va_m], km_loco.predict_survival(int(np.sum(va_m)), loco_grid), loco_grid
                        )["ibs"],
                    }
                    if selected_model == "cox_ph_l2":
                        c_fit = RegularizedCoxPH(l2=l2).fit(X_arr[tr_m], t_arr[tr_m], e_arr[tr_m])
                        r_va = c_fit.predict_risk(X_arr[va_m])
                        s_va = c_fit.predict_survival(X_arr[va_m], loco_grid)
                    elif selected_model == "weibull_aft":
                        a_fit = WeibullAFT(l2=l2).fit(X_arr[tr_m], t_arr[tr_m], e_arr[tr_m])
                        r_va = a_fit.predict_risk(X_arr[va_m])
                        s_va = a_fit.predict_survival(X_arr[va_m], loco_grid)
                    else:
                        c_fit = RegularizedCoxPH(l2=l2).fit(X_arr[tr_m], t_arr[tr_m], e_arr[tr_m])
                        a_fit = WeibullAFT(l2=l2).fit(X_arr[tr_m], t_arr[tr_m], e_arr[tr_m])
                        c_med = max(1e-9, float(np.median(c_fit.predict_risk(X_arr[tr_m]))))
                        a_med = max(1e-9, float(np.median(a_fit.predict_risk(X_arr[tr_m]))))
                        r_va = 0.5 * (c_fit.predict_risk(X_arr[va_m]) / c_med) + 0.5 * (a_fit.predict_risk(X_arr[va_m]) / a_med)
                        s_va = 0.5 * c_fit.predict_survival(X_arr[va_m], loco_grid) + 0.5 * a_fit.predict_survival(X_arr[va_m], loco_grid)
                    loco_metrics[held_out] = {
                        "train_n": int(np.sum(tr_m)),
                        "test_n": int(np.sum(va_m)),
                        "harrell_c_index": round(harrell_c_index(t_arr[va_m], e_arr[va_m], r_va), 6),
                        "uno_c_index": uno_ipcw_c_index(t_arr[tr_m], e_arr[tr_m], t_arr[va_m], e_arr[va_m], r_va)["uno_c_index"],
                        "ipcw_ibs": integrated_brier_score_ipcw(t_arr[tr_m], e_arr[tr_m], t_arr[va_m], e_arr[va_m], s_va, loco_grid)["ibs"],
                    }

        ds_sha = canonical_digest_sha256(
            {
                "shape": [n, int(X_arr.shape[1])],
                "dtype": str(X_arr.dtype),
                "X_sha": sha256_bytes(X_arr.tobytes()),
                "t_sha": sha256_bytes(t_arr.tobytes()),
                "e_sha": sha256_bytes(e_arr.tobytes()),
                "cohorts": None if cohorts is None else [str(c) for c in cohorts],
                "groups": None if groups is None else [str(g) for g in groups],
            }
        )
        tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
        split_method = "GroupEventStratifiedKFold" if groups is not None else "EventStratifiedKFold"
        replay_spec = TaskReplaySpec(
            orchestrator_id="survival_discovery_workflow",
            task_id=run_id,
            objective="harrell_c_index",
            adapter_id="amde_v8.survival",
            adapter_version="1.1.0",
            input_digest_sha256=ds_sha,
            preprocessing_spec={"imputer": "fold_median", "scaler": "fold_zscore"},
            split_spec={"method": split_method, "n_splits": int(len(folds)), "requested_n_splits": int(n_splits)},
            seed=int(seed),
            resource_budget={"max_threads": int(self.resources.profile.max_threads)},
            search_space={"models": ["kaplan_meier", "cox_ph_l2", "weibull_aft", "cox_aft_blend"], "l2": float(l2)},
            constraints={"right_censoring_aware": True, "medical_validity_claim": False, "train_only_ipcw_km": True, "fold_local_ibs_grid": True},
            environment_fingerprint=default_environment_fingerprint(),
            output_contract={"metric_id": "harrell_c_index", "direction": "maximize"},
            tolerance_policy=tol_policy,
        )
        cand_digest = canonical_digest_sha256({"selected_model": selected_model, "l2": float(l2)})

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        plan_doc = {
            "run_id": run_id,
            "dataset_sha256": ds_sha,
            "selected_model": selected_model,
            "l2": float(l2),
            "spec_sha256": replay_spec.spec_sha256(),
            "cv_metrics": cv_metrics,
        }
        plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))

        # Fresh independent replay of winning model over rebuilt folds (zero shared oof_risk cache).
        receipt = None
        replay_err = False
        try:
            rp_folds = (
                _grouped_stratified_event_folds(e_arr, groups, n_splits=n_splits, seed=seed)
                if groups is not None
                else _stratified_event_folds(e_arr, n_splits=n_splits, seed=seed)
            )
            rp_risk = np.zeros(n, dtype=np.float64)
            rp_seen = np.zeros(n, dtype=bool)
            rp_uno: list[float] = []
            rp_ibs: list[float] = []
            for tr, va in rp_folds:
                rp_seen[va] = True
                rp_grid = _safe_time_grid(t_arr[tr], e_arr[tr])
                if selected_model == "cox_ph_l2":
                    cf = RegularizedCoxPH(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    rp_r_va = cf.predict_risk(X_arr[va])
                    rp_s_va = cf.predict_survival(X_arr[va], rp_grid)
                elif selected_model == "weibull_aft":
                    af = WeibullAFT(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    rp_r_va = af.predict_risk(X_arr[va])
                    rp_s_va = af.predict_survival(X_arr[va], rp_grid)
                else:
                    cf = RegularizedCoxPH(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    af = WeibullAFT(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    cm = max(1e-9, float(np.median(cf.predict_risk(X_arr[tr]))))
                    am = max(1e-9, float(np.median(af.predict_risk(X_arr[tr]))))
                    rp_r_va = 0.5 * (cf.predict_risk(X_arr[va]) / cm) + 0.5 * (af.predict_risk(X_arr[va]) / am)
                    rp_s_va = 0.5 * cf.predict_survival(X_arr[va], rp_grid) + 0.5 * af.predict_survival(X_arr[va], rp_grid)
                rp_risk[va] = rp_r_va
                rp_uno.append(uno_ipcw_c_index(t_arr[tr], e_arr[tr], t_arr[va], e_arr[va], rp_r_va)["uno_c_index"])
                rp_ibs.append(integrated_brier_score_ipcw(t_arr[tr], e_arr[tr], t_arr[va], e_arr[va], rp_s_va, rp_grid)["ibs"])
            rep_hc = harrell_c_index(t_arr[rp_seen], e_arr[rp_seen], rp_risk[rp_seen])
            rep_uc = sum(rp_uno) / len(rp_uno)
            rep_ibs_m = sum(rp_ibs) / len(rp_ibs)
            within, abs_diff = compare_metric_with_tolerance(raw_hc[selected_model], rep_hc, tol_policy)
            uno_ok = abs(raw_uc[selected_model] - rep_uc) <= 1e-6
            ibs_ok = abs(raw_ibs[selected_model] - rep_ibs_m) <= 1e-6
            checks = [
                {"check": "plan_cas_integrity", "ok": bool(registry.get_bytes(plan_sha))},
                {"check": "event_stratified_deterministic_replay", "ok": bool(within), "reported": raw_hc[selected_model], "replayed": rep_hc, "abs_diff": abs_diff},
                {"check": "uno_ipcw_c_replay_parity", "ok": bool(uno_ok), "reported": raw_uc[selected_model], "replayed": rep_uc},
                {"check": "ipcw_ibs_replay_parity", "ok": bool(ibs_ok), "reported": raw_ibs[selected_model], "replayed": rep_ibs_m},
                {"check": "medical_validity_disclaimer", "ok": True},
            ]
            all_ok = all(bool(c["ok"]) for c in checks)
            receipt = make_verification_receipt(
                receipt_id=f"sv:{plan_sha[:12]}:{selected_model}",
                spec=replay_spec,
                candidate_id=selected_model,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=plan_sha,
                verifier_id="survival-replay-verifier-v8",
                verifier_version="1.0.0",
                verdict="VERIFIED" if all_ok else "REJECTED",
                reported_metric=raw_hc[selected_model],
                replayed_metric=rep_hc,
                abs_diff=abs_diff,
                within_tolerance=within,
                checks=checks,
                reason="verified" if all_ok else "replay_mismatch",
                source_role="VERIFIER",
                isolated_replay=False,
            )
        except Exception:
            replay_err = True

        ver_status_enum, ver_reason = resolve_truthful_status(
            eval_ok=True,
            receipt=receipt,
            expected_spec=replay_spec,
            expected_candidate_digest=cand_digest,
            expected_artifact_digest=plan_sha,
            error=replay_err,
        )
        ver_status = ver_status_enum.value
        receipt_dict = receipt.to_dict() if receipt is not None else None

        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "survival-v1", (n, int(X_arr.shape[1])), "float64", tuple(f"f{i}" for i in range(int(X_arr.shape[1]))), ds_sha))
            store.record_experiment(
                f"{run_id}:{selected_model}",
                dataset_id,
                selected_model,
                "harrell_c_index",
                raw_hc[selected_model],
                seed,
                {"censoring_rate": censor_rate, "medical_validity_claim": False, "ipcw_ibs": cv_metrics[selected_model]["mean_fold_ipcw_ibs"], "verification_status": ver_status},
            )
            rep_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "dataset_sha256": ds_sha,
                "plan_artifact_sha256": plan_sha,
                "censoring_rate": censor_rate,
                "selected_model": selected_model,
                "cv_metrics": cv_metrics,
                "cohort_metrics": cohort_metrics,
                "loco_ood_metrics": loco_metrics,
                "loco_baselines": loco_baselines,
                "loco_skipped_cohorts": loco_skipped,
                "discrimination_status": discrimination_status,
                "discrimination_evidence": discrimination_evidence,
                "medical_validity_claim": False,
                "medical_validity_status": "NOT_ESTABLISHED",
                "data_quality_summary": dq_audit,
                "resource_report": mem_rep,
                "verification_status": ver_status,
                "verification_reason": ver_reason,
                "replay_spec": replay_spec.to_dict(),
                "verification_receipt": receipt_dict,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
            ledger.append(
                f"{run_id}:done",
                "SURVIVAL_DISCOVERY_COMPLETED",
                {
                    "report_sha256": rep_sha,
                    "plan_artifact_sha256": plan_sha,
                    "selected_model": selected_model,
                    "discrimination_status": discrimination_status,
                    "medical_validity_claim": False,
                    "medical_validity_status": "NOT_ESTABLISHED",
                    "verification_status": ver_status,
                    "spec_sha256": replay_spec.spec_sha256(),
                    "receipt_sha256": receipt.receipt_sha256 if receipt is not None else None,
                },
                actor="amde_v8.survival",
            )
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return SurvivalRunReport(
            run_id=run_id,
            status="COMPLETED",
            censoring_rate=censor_rate,
            selected_model=selected_model,
            cv_metrics=cv_metrics,
            cohort_metrics=cohort_metrics,
            loco_ood_metrics=loco_metrics,
            medical_validity_claim=False,
            resource_report=mem_rep,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            verification_status=ver_status,
            verification_reason=ver_reason,
            replay_spec=replay_spec.to_dict(),
            verification_receipt=receipt_dict,
            discrimination_status=discrimination_status,
            medical_validity_status="NOT_ESTABLISHED",
            data_quality_summary=dq_audit,
            loco_baselines=loco_baselines,
            loco_skipped_cohorts=loco_skipped,
            oof_coverage_frac=oof_coverage_frac,
            folds_dropped=folds_dropped,
            all_optimizers_converged=all_converged,
            discrimination_evidence=discrimination_evidence,
        )


def validate_longitudinal_feature_times(
    feature_timestamps: Sequence[float],
    *,
    landmark_time: float,
    feature_names: Sequence[str] | None = None,
) -> None:
    """Fail-closed guard forbidding ANY post-landmark feature measurement timestamp."""
    if _is_bool_scalar(landmark_time) or landmark_time is None or not math.isfinite(float(landmark_time)) or float(landmark_time) < 0.0:
        raise ValidationError("landmark_time must be finite and >= 0 (bool rejected)")
    cutoff = float(landmark_time)
    for idx, ts in enumerate(feature_timestamps):
        label = feature_names[idx] if (feature_names and idx < len(feature_names)) else f"col_{idx}"
        if _is_bool_scalar(ts) or ts is None:
            raise ValidationError(f"Invalid measurement timestamp for feature {label!r}: {ts!r}")
        fv = float(ts)
        if not math.isfinite(fv):
            raise ValidationError(f"Non-finite measurement timestamp for feature {label!r}")
        if fv > cutoff:
            raise ValidationError(
                f"Post-landmark feature leakage rejected for {label!r}: timestamp={fv} > landmark_time={cutoff}"
            )


VALID_LONGITUDINAL_DYNAMICS = (
    "first",
    "last",
    "count",
    "delta",
    "slope",
    "min",
    "max",
    "mean",
    "median",
    "std",
    "interval_mean",
    "time_since_last",
    "missing_flag",
)
VALID_DUPLICATE_POLICIES = ("keep", "last", "first", "mean", "median", "error")
VALID_VALUE_MISSING_POLICIES = ("skip", "error")


def _typed_patient_key(pid: Any, *, strict_type: bool) -> Any:
    if _is_bool_scalar(pid) or pid is None:
        raise ValidationError(f"Invalid patient_id: {pid!r} (bool/None rejected)")
    try:
        hash(pid)
    except TypeError as exc:
        raise ValidationError(f"Unhashable patient_id rejected: {type(pid).__name__}") from exc
    if strict_type:
        return (type(pid).__name__, pid)
    return pid


def _resolve_duplicate_timestamp_values(
    pts: list[tuple[float, float]],
    *,
    policy: str,
) -> list[tuple[float, float]]:
    if policy == "keep" or len(pts) <= 1:
        return pts
    grouped: dict[float, list[float]] = {}
    for rt, val in pts:
        grouped.setdefault(rt, []).append(val)
    resolved: list[tuple[float, float]] = []
    for rt in sorted(grouped.keys()):
        vs = grouped[rt]
        if len(vs) == 1:
            resolved.append((rt, vs[0]))
            continue
        if policy == "error":
            raise ValidationError(f"Duplicate timestamp {rt} encountered under duplicate_timestamp_policy='error'")
        if policy == "first":
            resolved.append((rt, vs[0]))
        elif policy == "last":
            resolved.append((rt, vs[-1]))
        elif policy == "mean":
            resolved.append((rt, sum(vs) / len(vs)))
        elif policy == "median":
            sv = sorted(vs)
            m = len(sv) // 2
            resolved.append((rt, sv[m] if len(sv) % 2 == 1 else 0.5 * (sv[m - 1] + sv[m])))
    return resolved


def _compute_longitudinal_dynamic(stat: str, pts: list[tuple[float, float]], *, cutoff: float) -> float:
    if stat == "count":
        return float(len(pts))
    if stat == "missing_flag":
        return 1.0 if not pts else 0.0
    if not pts:
        return float("nan")
    vals = [v for _, v in pts]
    ts = [t for t, _ in pts]
    if stat == "first":
        return vals[0]
    if stat == "last":
        return vals[-1]
    if stat == "delta":
        return (vals[-1] - vals[0]) if len(vals) >= 2 else float("nan")
    if stat == "min":
        return min(vals)
    if stat == "max":
        return max(vals)
    if stat == "mean":
        return sum(vals) / len(vals)
    if stat == "median":
        sv = sorted(vals)
        m = len(sv) // 2
        return sv[m] if len(sv) % 2 == 1 else 0.5 * (sv[m - 1] + sv[m])
    if stat == "std":
        if len(vals) < 2:
            return float("nan")
        mu = sum(vals) / len(vals)
        return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
    if stat == "slope":
        if len(pts) < 2:
            return float("nan")
        tm = sum(ts) / len(ts)
        vm = sum(vals) / len(vals)
        denom = sum((t - tm) ** 2 for t in ts)
        if denom <= 1e-12:
            return float("nan")
        return sum((t - tm) * (v - vm) for t, v in pts) / denom
    if stat == "interval_mean":
        if len(ts) < 2:
            return float("nan")
        diffs = [ts[k + 1] - ts[k] for k in range(len(ts) - 1)]
        return sum(diffs) / len(diffs)
    if stat == "time_since_last":
        return float(cutoff - ts[-1])
    raise ValidationError(f"Unsupported longitudinal dynamic: {stat!r}")


def records_from_wide(
    rows: Sequence[Mapping[str, Any]],
    *,
    patient_id_col: str,
    time_col: str,
    feature_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """Convert declared wide-format rows into canonical long-format `values` records."""
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValidationError(f"Wide row {idx} must be a mapping")
        if patient_id_col not in row or time_col not in row:
            raise ValidationError(f"Wide row {idx} missing {patient_id_col!r} or {time_col!r}")
        vals = {col: row.get(col) for col in feature_cols if col in row}
        records.append({"patient_id": row[patient_id_col], "time": row[time_col], "values": vals})
    return records


def build_landmark_cohort(
    patient_ids: Sequence[Any],
    event_or_censor_times: Sequence[float],
    events: Sequence[int],
    longitudinal_records: Sequence[dict[str, Any]],
    *,
    landmark_time: float,
    feature_keys: Sequence[str],
    cohorts: Sequence[str] | None = None,
    reject_post_landmark_input: bool = False,
    require_values_key: bool = True,
    reject_negative_times: bool = True,
    strict_patient_id_type: bool = True,
    duplicate_timestamp_policy: str = "keep",
    include_boundary: bool = True,
    value_missing_policy: str = "skip",
    dynamics: Sequence[str] = ("last", "count"),
    feature_types: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a strictly causal landmark survival cohort for subjects alive/at-risk past `landmark_time`.

    Each entry in `longitudinal_records` must provide `{"patient_id": ..., "time": ..., "values": {k: v}}`.
    - Subjects with `event_or_censor_time <= landmark_time` are excluded from the landmark risk set.
    - Residual survival time is shifted strictly to `residual_time = time - landmark_time > 0`.
    - Feature measurements strictly past cutoff (`time > landmark_time`, or `>=` when
      `include_boundary=False`) are either rejected (`reject_post_landmark_input=True`) or dropped
      with explicit counts and NEVER enter features.
    - `require_values_key=True` (default) refuses records missing `"values"` or passing `"values": None`.
    - `dynamics` defaults to `("last", "count")` for backward compatibility and supports
      `first, last, count, delta, slope, min, max, mean, median, std, interval_mean,
      time_since_last, missing_flag`.
    - Numerical `slope` is rejected for columns declared categorical/binary in `feature_types`.
    - Sets `medical_validity_claim: False` and `medical_validity_status: "NOT_ESTABLISHED"`.
    """
    if duplicate_timestamp_policy not in VALID_DUPLICATE_POLICIES:
        raise ValidationError(f"Unsupported duplicate_timestamp_policy: {duplicate_timestamp_policy!r}")
    if value_missing_policy not in VALID_VALUE_MISSING_POLICIES:
        raise ValidationError(f"Unsupported value_missing_policy: {value_missing_policy!r}")
    dyn_tuple = tuple(dynamics)
    if not dyn_tuple or any(d not in VALID_LONGITUDINAL_DYNAMICS for d in dyn_tuple):
        raise ValidationError(f"Invalid dynamics {dyn_tuple!r}; allowed={VALID_LONGITUDINAL_DYNAMICS}")
    if feature_types is not None:
        numeric_only_stats = ("slope", "delta", "mean", "median", "std")
        bad_dyn = [d for d in dyn_tuple if d in numeric_only_stats]
        if bad_dyn:
            bad_cols = [fk for fk in feature_keys if str(feature_types.get(fk, "numeric")).lower() in ("categorical", "binary", "nominal", "ordinal")]
            if bad_cols:
                raise ValidationError(f"Cannot compute numerical dynamics {bad_dyn} for categorical/binary feature(s): {bad_cols}")

    n = len(patient_ids)
    if not (n == len(event_or_censor_times) == len(events)) or (cohorts is not None and len(cohorts) != n):
        raise ValidationError("patient_ids, event_or_censor_times, events, and optional cohorts must align")
    typed_pids = [_typed_patient_key(pid, strict_type=strict_patient_id_type) for pid in patient_ids]
    if len(set(typed_pids)) != n:
        raise ValidationError("patient_ids must be unique per subject in landmark risk-set table")
    # Also detect cross-type collisions such as 1 vs 1.0 even under strict typing.
    if strict_patient_id_type and len(set(patient_ids)) != n:
        raise ValidationError("Ambiguous cross-type duplicate patient_id collision (e.g., 1 vs 1.0)")
    known_pids = set(typed_pids)

    if _is_bool_scalar(landmark_time) or landmark_time is None:
        raise ValidationError("landmark_time must be finite and >= 0 (bool rejected)")
    cutoff = float(landmark_time)
    if not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValidationError("landmark_time must be finite and >= 0")

    # Validate ALL raw binary event indicators strictly BEFORE integer conversion.
    validated_events = _validate_binary_event_sequence(list(events))

    by_patient: dict[Any, list[tuple[float, dict[str, Any]]]] = {}
    post_cutoff_dropped = 0
    unknown_pid_dropped = 0
    missing_or_invalid_values_skipped = 0
    for rec_idx, rec in enumerate(longitudinal_records):
        if not isinstance(rec, Mapping):
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: expected mapping")
        if "patient_id" not in rec or "time" not in rec:
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: missing patient_id or time")
        if require_values_key and "values" not in rec:
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: missing required 'values' mapping")
        if "values" in rec and rec["values"] is None:
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: 'values' must not be None")
        pid_raw = rec["patient_id"]
        pid_key = _typed_patient_key(pid_raw, strict_type=strict_patient_id_type)
        raw_time = rec["time"]
        if _is_bool_scalar(raw_time) or raw_time is None:
            raise ValidationError(f"Invalid longitudinal timestamp for patient {pid_raw!r}: {raw_time!r}")
        try:
            rt = float(raw_time)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Non-numeric longitudinal timestamp for patient {pid_raw!r}: {raw_time!r}") from exc
        if not math.isfinite(rt):
            raise ValidationError(f"Non-finite longitudinal timestamp for patient {pid_raw!r}")
        if reject_negative_times and rt < 0.0:
            raise ValidationError(f"Negative longitudinal timestamp rejected for patient {pid_raw!r}: {rt}")
        vals_raw = rec["values"] if "values" in rec else {}
        if not isinstance(vals_raw, Mapping):
            raise ValidationError(f"Malformed values mapping at record index {rec_idx} for patient {pid_raw!r}")
        if pid_key not in known_pids:
            unknown_pid_dropped += 1
            continue
        is_post = (rt > cutoff) if include_boundary else (rt >= cutoff)
        if is_post:
            if reject_post_landmark_input:
                op = ">" if include_boundary else ">="
                raise ValidationError(
                    f"Post-landmark measurement leaked for patient {pid_raw!r}: time={rt} {op} landmark_time={cutoff}"
                )
            post_cutoff_dropped += 1
            continue
        by_patient.setdefault(pid_key, []).append((rt, dict(vals_raw)))

    kept_pids: list[Any] = []
    kept_residual_times: list[float] = []
    kept_events: list[int] = []
    kept_cohorts: list[str] = []
    X_rows: list[list[float]] = []
    excluded_at_or_before = 0
    dup_ts_count = 0
    for i in range(n):
        raw_ti = event_or_censor_times[i]
        if _is_bool_scalar(raw_ti) or raw_ti is None:
            raise ValidationError(f"Invalid event/censoring time at index {i}: {raw_ti!r}")
        t_i = float(raw_ti)
        e_i = validated_events[i]
        if not math.isfinite(t_i) or t_i <= 0.0:
            raise ValidationError("event_or_censor_times must be finite and > 0")
        if t_i <= cutoff:
            excluded_at_or_before += 1
            continue
        residual_t = t_i - cutoff
        if not (residual_t > 0.0 and math.isfinite(residual_t)):
            raise ValidationError(f"Non-positive residual survival time after landmark shift at index {i}")
        pid = patient_ids[i]
        pid_key = typed_pids[i]
        # Stable sort preserves input order for ties at identical timestamps.
        hist = sorted(by_patient.get(pid_key, []), key=lambda pair: pair[0])
        row: list[float] = []
        for fk in feature_keys:
            pts_raw: list[tuple[float, float]] = []
            for rt, vals in hist:
                if fk not in vals:
                    continue
                raw_v = vals[fk]
                if raw_v is None or _is_bool_scalar(raw_v):
                    if value_missing_policy == "error":
                        raise ValidationError(f"Invalid value {raw_v!r} for feature {fk!r} patient {pid!r} at t={rt}")
                    missing_or_invalid_values_skipped += 1
                    continue
                try:
                    fv = float(raw_v)
                except (TypeError, ValueError) as exc:
                    if value_missing_policy == "error":
                        raise ValidationError(f"Non-numeric value {raw_v!r} for feature {fk!r} patient {pid!r} at t={rt}") from exc
                    missing_or_invalid_values_skipped += 1
                    continue
                if not math.isfinite(fv):
                    if value_missing_policy == "error":
                        raise ValidationError(f"Non-finite value {raw_v!r} for feature {fk!r} patient {pid!r} at t={rt}")
                    missing_or_invalid_values_skipped += 1
                    continue
                pts_raw.append((rt, fv))
            if len({rt for rt, _ in pts_raw}) < len(pts_raw):
                dup_ts_count += len(pts_raw) - len({rt for rt, _ in pts_raw})
            pts = _resolve_duplicate_timestamp_values(pts_raw, policy=duplicate_timestamp_policy)
            for stat in dyn_tuple:
                row.append(_compute_longitudinal_dynamic(stat, pts, cutoff=cutoff))
        kept_pids.append(pid)
        kept_residual_times.append(residual_t)
        kept_events.append(e_i)
        if cohorts is not None:
            kept_cohorts.append(str(cohorts[i]))
        X_rows.append(row)

    op_tag = "le" if include_boundary else "lt"
    out_cols = [col for fk in feature_keys for col in [f"{fk}_{stat}_{op_tag}_{cutoff:g}" for stat in dyn_tuple]]
    return {
        "schema": "amde-v8-landmark-survival-cohort/1.1.0",
        "landmark_time": cutoff,
        "include_boundary": include_boundary,
        "dynamics": list(dyn_tuple),
        "duplicate_timestamp_policy": duplicate_timestamp_policy,
        "duplicate_timestamp_count": dup_ts_count,
        "subjects_total": n,
        "subjects_excluded_at_or_before_landmark": excluded_at_or_before,
        "subjects_at_risk": len(kept_pids),
        "post_landmark_records_dropped": post_cutoff_dropped,
        "unknown_patient_records_dropped": unknown_pid_dropped,
        "missing_or_invalid_values_skipped": missing_or_invalid_values_skipped,
        "reject_post_landmark_input": reject_post_landmark_input,
        "patient_ids": kept_pids,
        "residual_times": kept_residual_times,
        "events": kept_events,
        "cohorts": kept_cohorts if cohorts is not None else None,
        "feature_columns": out_cols,
        "features": X_rows,
        "medical_validity_claim": False,
        "medical_validity_status": "NOT_ESTABLISHED",
        "patient_group_unique": len(set(kept_pids)) == len(kept_pids),
    }


def build_landmark_cohort_from_wide(
    patient_ids: Sequence[Any],
    event_or_censor_times: Sequence[float],
    events: Sequence[int],
    wide_rows: Sequence[Mapping[str, Any]],
    *,
    patient_id_col: str,
    time_col: str,
    feature_keys: Sequence[str],
    landmark_time: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Normalize wide longitudinal rows and delegate to canonical `build_landmark_cohort`."""
    long_recs = records_from_wide(
        wide_rows,
        patient_id_col=patient_id_col,
        time_col=time_col,
        feature_cols=feature_keys,
    )
    return build_landmark_cohort(
        patient_ids,
        event_or_censor_times,
        events,
        long_recs,
        landmark_time=landmark_time,
        feature_keys=feature_keys,
        **kwargs,
    )


__all__ = [
    "KaplanMeierEstimator",
    "RegularizedCoxPH",
    "SurvivalDiscoveryWorkflow",
    "SurvivalRunReport",
    "VALID_DUPLICATE_POLICIES",
    "VALID_LONGITUDINAL_DYNAMICS",
    "WeibullAFT",
    "build_landmark_cohort",
    "build_landmark_cohort_from_wide",
    "harrell_c_index",
    "harrell_c_index_detailed",
    "integrated_brier_score_ipcw",
    "records_from_wide",
    "uno_ipcw_c_index",
    "validate_longitudinal_feature_times",
]
