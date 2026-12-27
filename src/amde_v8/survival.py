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


def _validate_binary_event_value(raw: Any, *, idx: int | None = None) -> int:
    loc = f" at index {idx}" if idx is not None else ""
    if isinstance(raw, bool):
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


def _validate_survival_arrays(
    X: Any,
    times: Sequence[float],
    events: Sequence[int],
    cohorts: Sequence[str] | None = None,
) -> tuple[Any, Any, Any]:
    import numpy as np

    X_arr = np.asarray(X, dtype=np.float64)
    t_arr = np.asarray(times, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 6:
        raise ValidationError("Survival features X must be 2D with >= 6 rows")
    if len(t_arr) != X_arr.shape[0] or len(events) != X_arr.shape[0]:
        raise ValidationError("times and events length must match X rows")
    if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        raise ValidationError("All event/censoring times must be finite and strictly > 0")
    e_clean = _validate_binary_event_sequence(list(events))
    e_arr = np.asarray(e_clean, dtype=np.int64)
    if cohorts is not None and len(cohorts) != X_arr.shape[0]:
        raise ValidationError("cohorts length must match X rows")
    return X_arr, t_arr, e_arr


def _fit_median_scaler(X_tr: Any) -> tuple[Any, Any, Any]:
    import numpy as np

    medians = np.nanmedian(X_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(X_tr), X_tr, medians)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return medians, mean, std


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

        t = np.asarray(times, dtype=np.float64)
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
        self.l2 = float(l2)
        self.beta_: Any = None
        self.medians_: Any = None
        self.mean_: Any = None
        self.std_: Any = None
        self.base_times_: Any = None
        self.base_cum_hazard_: Any = None

    def fit(self, X: Any, times: Sequence[float], events: Sequence[int]) -> "RegularizedCoxPH":
        import numpy as np
        from scipy.optimize import minimize

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events)
        if int(np.sum(e_arr)) < 2:
            raise ValidationError("RegularizedCoxPH requires >= 2 uncensored events")
        self.medians_, self.mean_, self.std_ = _fit_median_scaler(X_arr)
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

        res = minimize(
            neg_log_lik_and_grad,
            np.zeros(p, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 250, "ftol": 1e-10},
        )
        self.beta_ = np.asarray(res.x, dtype=np.float64)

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

        Z = _apply_median_scaler(np.asarray(X, dtype=np.float64), self.medians_, self.mean_, self.std_)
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
        self.l2 = float(l2)
        self.beta_: Any = None
        self.intercept_: float = 0.0
        self.sigma_: float = 1.0
        self.medians_: Any = None
        self.mean_: Any = None
        self.std_: Any = None

    def fit(self, X: Any, times: Sequence[float], events: Sequence[int]) -> "WeibullAFT":
        import numpy as np
        from scipy.optimize import minimize

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events)
        if int(np.sum(e_arr)) < 2:
            raise ValidationError("WeibullAFT requires >= 2 uncensored events")
        self.medians_, self.mean_, self.std_ = _fit_median_scaler(X_arr)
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
        self.intercept_ = float(res.x[0])
        self.beta_ = np.asarray(res.x[1 : 1 + p], dtype=np.float64)
        self.sigma_ = math.exp(float(np.clip(res.x[1 + p], -3.0, 3.0)))
        return self

    def predict_risk(self, X: Any) -> Any:
        import numpy as np

        Z = _apply_median_scaler(np.asarray(X, dtype=np.float64), self.medians_, self.mean_, self.std_)
        # Shorter predicted survival time => higher risk score.
        mu = self.intercept_ + Z @ self.beta_
        return np.exp(-np.clip(mu, -30.0, 30.0))

    def predict_survival(self, X: Any, time_grid: Sequence[float]) -> Any:
        import numpy as np

        Z = _apply_median_scaler(np.asarray(X, dtype=np.float64), self.medians_, self.mean_, self.std_)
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


def harrell_c_index(times: Sequence[float], events: Sequence[int], risk_scores: Sequence[float]) -> float:
    """Exact O(n log n) Harrell's concordance index (higher risk => earlier event)."""
    import numpy as np

    raw_t = np.asarray(times)
    raw_r = np.asarray(risk_scores)
    if (
        raw_t.dtype.kind == "b"
        or raw_r.dtype.kind == "b"
        or any(isinstance(x, (bool, np.bool_)) for x in times)
        or any(isinstance(x, (bool, np.bool_)) for x in risk_scores)
    ):
        raise ValidationError("Boolean values rejected in times/risk_scores")
    t = np.asarray(raw_t, dtype=np.float64)
    r = np.asarray(raw_r, dtype=np.float64)
    if len(t) != len(events) or len(t) != len(r):
        raise ValidationError("times, events, and risk_scores must have equal length")
    if len(t) == 0:
        return 0.5
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise ValidationError("times and risk_scores must be finite")
    e = np.asarray(_validate_binary_event_sequence(list(events)), dtype=np.int64)
    num, den, _ = _concordance_fenwick(t, e, r)
    return float(num / den) if den > 0.0 else 0.5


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

    raw_tr_t = np.asarray(train_times)
    if raw_tr_t.dtype.kind == "b" or any(isinstance(x, (bool, np.bool_)) for x in train_times):
        raise ValidationError("Boolean values rejected in train_times")
    tr_t = np.asarray(raw_tr_t, dtype=np.float64)
    tr_e = np.asarray(_validate_binary_event_sequence(train_events), dtype=np.int64)
    tr_c = 1 - tr_e
    km_c = KaplanMeierEstimator().fit(tr_t, tr_c)
    raw_t = np.asarray(test_times)
    raw_r = np.asarray(risk_scores)
    if (
        raw_t.dtype.kind == "b"
        or raw_r.dtype.kind == "b"
        or any(isinstance(x, (bool, np.bool_)) for x in test_times)
        or any(isinstance(x, (bool, np.bool_)) for x in risk_scores)
    ):
        raise ValidationError("Boolean values rejected in test_times/risk_scores")
    t = np.asarray(raw_t, dtype=np.float64)
    r = np.asarray(raw_r, dtype=np.float64)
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
    # Textbook left-continuous G(t-) avoids upward IPCW bias on tied event/censoring times.
    g_vals = km_c.predict_at_left(t, min_prob=min_g)
    weights = 1.0 / (g_vals ** 2)
    num, den, pairs = _concordance_fenwick(t, e, r, weights=weights, cutoff=cutoff)
    c_val = float(num / den) if den > 0.0 else 0.5
    return {"uno_c_index": round(c_val, 6), "pairs_evaluated": pairs, "tau": round(cutoff, 6), "min_g_clip": min_g}


def integrated_brier_score_ipcw(
    train_times: Sequence[float],
    train_events: Sequence[int],
    test_times: Sequence[float],
    test_events: Sequence[int],
    surv_probs: Any,
    time_grid: Sequence[float],
    *,
    min_g: float = 0.05,
) -> dict[str, Any]:
    """IPCW-weighted Integrated Brier Score via trapezoidal rule (training-only G(t-))."""
    import numpy as np

    tr_t = np.asarray(train_times, dtype=np.float64)
    tr_e = np.asarray(_validate_binary_event_sequence(train_events), dtype=np.int64)
    tr_c = 1 - tr_e
    km_c = KaplanMeierEstimator().fit(tr_t, tr_c)

    te_t = np.asarray(test_times, dtype=np.float64)
    if len(te_t) != len(test_events):
        raise ValidationError("test_times and test_events must have equal length")
    te_e = np.asarray(_validate_binary_event_sequence(test_events), dtype=np.int64)
    if isinstance(min_g, bool) or not isinstance(min_g, (int, float)) or not math.isfinite(float(min_g)) or not (0.0 < float(min_g) < 1.0):
        raise ValidationError(f"min_g must be finite in (0, 1), got {min_g!r}")
    S = np.asarray(surv_probs, dtype=np.float64)
    tg = np.asarray(time_grid, dtype=np.float64)
    if S.shape != (len(te_t), len(tg)) or len(tg) < 2:
        raise ValidationError("surv_probs must have shape (n_test, len(time_grid)) with >= 2 grid points")
    if not np.all(np.isfinite(S)):
        raise ValidationError("surv_probs must contain only finite probabilities")
    if not np.all(np.isfinite(tg)) or not np.all(np.diff(tg) > 0.0):
        raise ValidationError("time_grid must be finite and strictly increasing")

    g_at_grid = km_c.predict_at(tg, min_prob=min_g)
    g_at_obs = km_c.predict_at_left(te_t, min_prob=min_g)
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "censoring_rate": self.censoring_rate,
            "selected_model": self.selected_model,
            "cv_metrics": self.cv_metrics,
            "cohort_metrics": self.cohort_metrics,
            "loco_ood_metrics": self.loco_ood_metrics,
            "medical_validity_claim": self.medical_validity_claim,
            "resource_report": self.resource_report,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "verification_status": self.verification_status,
            "verification_reason": self.verification_reason,
            "replay_spec": self.replay_spec,
            "verification_receipt": self.verification_receipt,
        }


class SurvivalDiscoveryWorkflow:
    """Canonical survival workflow: event-stratified CV + cohort & LOCO OOD evaluation + V7.5 provenance."""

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
        run_id: str = "survival-run-001",
        dataset_id: str = "survival_dataset",
        n_splits: int = 4,
        l2: float = 0.5,
        seed: int = 42,
    ) -> SurvivalRunReport:
        import numpy as np

        X_arr, t_arr, e_arr = _validate_survival_arrays(X, times, events, cohorts=cohorts)
        if isinstance(l2, bool) or not math.isfinite(float(l2)) or float(l2) < 0.0:
            raise ValidationError(f"l2 must be finite and >= 0, got {l2!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValidationError(f"seed must be an integer, got {seed!r}")
        n = int(X_arr.shape[0])
        censor_rate = round(float(1.0 - np.mean(e_arr)), 6)
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        folds = _stratified_event_folds(e_arr, n_splits=n_splits, seed=seed)
        if not folds:
            raise ValidationError("Insufficient data/events to construct survival CV folds (need train>=6 rows & >=2 events)")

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
        cv_metrics: dict[str, Any] = {}
        for m in (*models, "cox_aft_blend"):
            raw_hc[m] = harrell_c_index(t_arr[oof_seen], e_arr[oof_seen], oof_risk[m][oof_seen])
            raw_uc[m] = sum(uno_fold_scores[m]) / len(uno_fold_scores[m])
            raw_ibs[m] = sum(ibs_fold_scores[m]) / len(ibs_fold_scores[m])
            cv_metrics[m] = {
                "harrell_c_index": round(raw_hc[m], 6),
                "mean_fold_uno_c_index": round(raw_uc[m], 6),
                "mean_fold_ipcw_ibs": round(raw_ibs[m], 6),
            }

        best_single = max(("cox_ph_l2", "weibull_aft"), key=lambda m: (raw_hc[m], -raw_ibs[m]))
        if raw_hc["cox_aft_blend"] >= raw_hc[best_single] and raw_ibs["cox_aft_blend"] <= raw_ibs[best_single]:
            selected_model = "cox_aft_blend"
        else:
            selected_model = best_single

        # Independent per-cohort OOF metrics + Leave-One-Cohort-Out (LOCO) OOD evaluation (fit only needed model(s)!).
        cohort_metrics: dict[str, Any] = {}
        loco_metrics: dict[str, Any] = {}
        if cohorts is not None:
            coh_arr = np.asarray([str(c) for c in cohorts], dtype=object)
            uniq_c = sorted(set(str(c) for c in cohorts))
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
                        continue
                    loco_grid = _safe_time_grid(t_arr[tr_m], e_arr[tr_m])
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
            }
        )
        tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
        replay_spec = TaskReplaySpec(
            orchestrator_id="survival_discovery_workflow",
            task_id=run_id,
            objective="harrell_c_index",
            adapter_id="amde_v8.survival",
            adapter_version="1.0.0",
            input_digest_sha256=ds_sha,
            preprocessing_spec={"imputer": "fold_median", "scaler": "fold_zscore"},
            split_spec={"method": "EventStratifiedKFold", "n_splits": int(len(folds)), "requested_n_splits": int(n_splits)},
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
            rp_folds = _stratified_event_folds(e_arr, n_splits=n_splits, seed=seed)
            rp_risk = np.zeros(n, dtype=np.float64)
            rp_seen = np.zeros(n, dtype=bool)
            for tr, va in rp_folds:
                rp_seen[va] = True
                if selected_model == "cox_ph_l2":
                    rp_risk[va] = RegularizedCoxPH(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr]).predict_risk(X_arr[va])
                elif selected_model == "weibull_aft":
                    rp_risk[va] = WeibullAFT(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr]).predict_risk(X_arr[va])
                else:
                    cf = RegularizedCoxPH(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    af = WeibullAFT(l2=l2).fit(X_arr[tr], t_arr[tr], e_arr[tr])
                    cm = max(1e-9, float(np.median(cf.predict_risk(X_arr[tr]))))
                    am = max(1e-9, float(np.median(af.predict_risk(X_arr[tr]))))
                    rp_risk[va] = 0.5 * (cf.predict_risk(X_arr[va]) / cm) + 0.5 * (af.predict_risk(X_arr[va]) / am)
            rep_hc = harrell_c_index(t_arr[rp_seen], e_arr[rp_seen], rp_risk[rp_seen])
            within, abs_diff = compare_metric_with_tolerance(raw_hc[selected_model], rep_hc, tol_policy)
            checks = [
                {"check": "plan_cas_integrity", "ok": bool(registry.get_bytes(plan_sha))},
                {"check": "event_stratified_deterministic_replay", "ok": bool(within), "reported": raw_hc[selected_model], "replayed": rep_hc, "abs_diff": abs_diff},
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
                "medical_validity_claim": False,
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
                    "medical_validity_claim": False,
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
        )


def validate_longitudinal_feature_times(
    feature_timestamps: Sequence[float],
    *,
    landmark_time: float,
    feature_names: Sequence[str] | None = None,
) -> None:
    """Fail-closed guard forbidding ANY post-landmark feature measurement timestamp."""
    if isinstance(landmark_time, bool) or landmark_time is None or not math.isfinite(float(landmark_time)) or float(landmark_time) < 0.0:
        raise ValidationError("landmark_time must be finite and >= 0 (bool rejected)")
    cutoff = float(landmark_time)
    for idx, ts in enumerate(feature_timestamps):
        label = feature_names[idx] if (feature_names and idx < len(feature_names)) else f"col_{idx}"
        if isinstance(ts, bool) or ts is None:
            raise ValidationError(f"Invalid measurement timestamp for feature {label!r}: {ts!r}")
        fv = float(ts)
        if not math.isfinite(fv):
            raise ValidationError(f"Non-finite measurement timestamp for feature {label!r}")
        if fv > cutoff:
            raise ValidationError(
                f"Post-landmark feature leakage rejected for {label!r}: timestamp={fv} > landmark_time={cutoff}"
            )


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
) -> dict[str, Any]:
    """Build a strictly causal landmark survival cohort for subjects alive/at-risk past `landmark_time`.

    Each entry in `longitudinal_records` must provide `{"patient_id": ..., "time": ..., "values": {k: v}}`.
    - Subjects with `event_or_censor_time <= landmark_time` are excluded from the landmark risk set.
    - Residual survival time is shifted strictly to `residual_time = time - landmark_time > 0`.
    - Feature measurements with `time > landmark_time` are either strictly rejected
      (`reject_post_landmark_input=True`, recommended for strict audits) or excluded and counted.
    - Aggregates per-patient causal `last_value` and `count` strictly from `time <= landmark_time`.
    - Sets `medical_validity_claim: False` explicitly.
    """
    n = len(patient_ids)
    if not (n == len(event_or_censor_times) == len(events)) or (cohorts is not None and len(cohorts) != n):
        raise ValidationError("patient_ids, event_or_censor_times, events, and optional cohorts must align")
    if len(set(patient_ids)) != n:
        raise ValidationError("patient_ids must be unique per subject in landmark risk-set table")
    if isinstance(landmark_time, bool) or landmark_time is None:
        raise ValidationError("landmark_time must be finite and >= 0 (bool rejected)")
    cutoff = float(landmark_time)
    if not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValidationError("landmark_time must be finite and >= 0")

    # Validate ALL raw binary event indicators strictly BEFORE integer conversion.
    validated_events = _validate_binary_event_sequence(list(events))

    by_patient: dict[Any, list[tuple[float, dict[str, Any]]]] = {}
    post_cutoff_dropped = 0
    for rec_idx, rec in enumerate(longitudinal_records):
        if not isinstance(rec, Mapping):
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: expected mapping")
        if "patient_id" not in rec or "time" not in rec:
            raise ValidationError(f"Malformed longitudinal record at index {rec_idx}: missing patient_id or time")
        pid = rec["patient_id"]
        raw_time = rec["time"]
        if isinstance(raw_time, bool) or raw_time is None:
            raise ValidationError(f"Invalid longitudinal timestamp for patient {pid!r}: {raw_time!r}")
        try:
            rt = float(raw_time)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Non-numeric longitudinal timestamp for patient {pid!r}: {raw_time!r}") from exc
        if not math.isfinite(rt):
            raise ValidationError(f"Non-finite longitudinal timestamp for patient {pid!r}")
        vals_raw = rec.get("values", {})
        if vals_raw is None:
            vals_raw = {}
        if not isinstance(vals_raw, Mapping):
            raise ValidationError(f"Malformed values mapping at record index {rec_idx} for patient {pid!r}")
        if rt > cutoff:
            if reject_post_landmark_input:
                raise ValidationError(
                    f"Post-landmark measurement leaked for patient {pid!r}: time={rt} > landmark_time={cutoff}"
                )
            post_cutoff_dropped += 1
            continue
        by_patient.setdefault(pid, []).append((rt, dict(vals_raw)))

    kept_pids: list[Any] = []
    kept_residual_times: list[float] = []
    kept_events: list[int] = []
    kept_cohorts: list[str] = []
    X_rows: list[list[float]] = []
    excluded_at_or_before = 0
    for i in range(n):
        raw_ti = event_or_censor_times[i]
        if isinstance(raw_ti, bool) or raw_ti is None:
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
        # Stable sort preserves input order for ties at identical timestamps.
        hist = sorted(by_patient.get(pid, []), key=lambda pair: pair[0])
        row: list[float] = []
        for fk in feature_keys:
            last_val = float("nan")
            obs_cnt = 0
            for _rt, vals in hist:
                if fk in vals and vals[fk] is not None and not isinstance(vals[fk], bool):
                    try:
                        fv = float(vals[fk])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        last_val = fv
                        obs_cnt += 1
            row.append(last_val)
            row.append(float(obs_cnt))
        kept_pids.append(pid)
        kept_residual_times.append(residual_t)
        kept_events.append(e_i)
        if cohorts is not None:
            kept_cohorts.append(str(cohorts[i]))
        X_rows.append(row)

    out_cols = [col for fk in feature_keys for col in (f"{fk}_last_le_{cutoff:g}", f"{fk}_count_le_{cutoff:g}")]
    return {
        "schema": "amde-v8-landmark-survival-cohort/1.0.0",
        "landmark_time": cutoff,
        "subjects_total": n,
        "subjects_excluded_at_or_before_landmark": excluded_at_or_before,
        "subjects_at_risk": len(kept_pids),
        "post_landmark_records_dropped": post_cutoff_dropped,
        "reject_post_landmark_input": reject_post_landmark_input,
        "patient_ids": kept_pids,
        "residual_times": kept_residual_times,
        "events": kept_events,
        "cohorts": kept_cohorts if cohorts is not None else None,
        "feature_columns": out_cols,
        "features": X_rows,
        "medical_validity_claim": False,
        "patient_group_unique": len(set(kept_pids)) == len(kept_pids),
    }


__all__ = [
    "KaplanMeierEstimator",
    "RegularizedCoxPH",
    "SurvivalDiscoveryWorkflow",
    "SurvivalRunReport",
    "WeibullAFT",
    "build_landmark_cohort",
    "harrell_c_index",
    "integrated_brier_score_ipcw",
    "uno_ipcw_c_index",
    "validate_longitudinal_feature_times",
]
