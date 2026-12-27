"""Time-Series Forecasting, Conformal Intervals & Causal Anomaly Domain Pack.

Extends `amde_v8.modalities.timeseries` (zero duplication) with:
- Explicit `TemporalTaskContract` + `NDTensorContract` validation
- Strictly causal missing-value imputation (`ffill_causal` / `reject`)
- Drift, multivariate/exogenous lag-ridge, and optional lazy sklearn `HistGradientBoosting`
- Per-horizon finite-sample split-conformal prediction intervals (chronological cal split)
  with Pinball loss, empirical coverage, and mean interval width
- Strictly causal rolling-MAD robust anomaly detection (zero future lookahead; optional P/R/F1)
- Rolling-origin / expanding-window CV with embargo `gap >= 0` (zero random shuffling)
- Canonical V7.5 persistence (`ArtifactRegistry`, `ExperimentStore`, `WalEventLedger`,
  `ResourceControllerV2`).

Zero eager heavy-ML imports at module load (`PR-010`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import heapq
from itertools import accumulate
import math
from pathlib import Path
import random
from typing import Any, Sequence

from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.modalities.timeseries import (
    _error_metrics,
    _solve_linear_system,
    forecast_holt_linear,
    forecast_lag_ridge,
    forecast_moving_average,
    forecast_naive,
    forecast_seasonal_naive,
)
from amde_v8.nd_data import NDTensorContract
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)


@dataclass(frozen=True)
class TemporalTaskContract:
    target_name: str
    horizon: int = 4
    context_window: int = 16
    frequency: str = "unit_step"
    season: int = 7
    gap: int = 0
    alpha: float = 0.10
    missing_policy: str = "ffill_causal"
    exogenous_names: tuple[str, ...] = ()
    time_unit: str = "step"

    def validate(self, n_steps: int) -> None:
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or isinstance(self.context_window, bool)
            or not isinstance(self.context_window, int)
            or isinstance(self.gap, bool)
            or not isinstance(self.gap, int)
            or isinstance(self.season, bool)
            or not isinstance(self.season, int)
            or isinstance(n_steps, bool)
            or not isinstance(n_steps, int)
        ):
            raise ValidationError("horizon/context_window/gap/season/n_steps must be non-bool integers")
        if self.horizon < 1 or self.context_window < 4 or self.gap < 0 or self.season < 1:
            raise ValidationError("Invalid horizon/context_window/gap/season in TemporalTaskContract")
        if isinstance(self.alpha, bool) or not math.isfinite(float(self.alpha)) or not (0.01 <= float(self.alpha) <= 0.50):
            raise ValidationError("alpha must be finite in [0.01, 0.50]")
        if self.missing_policy not in ("ffill_causal", "reject"):
            raise ValidationError(f"Unsupported causal missing_policy: {self.missing_policy!r}")
        if n_steps < self.context_window + self.gap + self.horizon:
            raise ValidationError(f"Series length {n_steps} insufficient for context={self.context_window} + gap={self.gap} + horizon={self.horizon}")
        n_feats = 1 + len(self.exogenous_names)
        NDTensorContract(
            modality="time_series",
            shape=(n_steps, n_feats),
            axis_roles=("T", "F"),
            dtype="float64",
            time_semantics=self.time_unit,
            metadata={"time_unit": self.time_unit, "sampling_policy": self.frequency},
        ).validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def causal_impute_series(values: Sequence[float], *, policy: str = "ffill_causal") -> tuple[list[float], int]:
    """Impute non-finite/missing values strictly forward in time (zero future leakage)."""
    out: list[float] = []
    imputed = 0
    last_valid: float | None = None
    for v in values:
        if isinstance(v, bool):
            raise ValidationError(f"Boolean value rejected in time series: {v!r}")
        fv = float(v) if v is not None else float("nan")
        if math.isfinite(fv):
            out.append(fv)
            last_valid = fv
        else:
            if policy == "reject":
                raise ValidationError("Non-finite observation rejected under missing_policy='reject'")
            if last_valid is None:
                raise ValidationError("Leading missing value has no causal past observation to carry forward")
            out.append(last_valid)
            imputed += 1
    return out, imputed


def forecast_drift(train: Sequence[float], horizon: int) -> list[float]:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_drift requires integer horizon >= 1")
    if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in train):
        raise ValidationError("forecast_drift requires finite non-bool train values")
    if len(train) < 2:
        return forecast_naive(train, horizon)
    slope = (float(train[-1]) - float(train[0])) / float(len(train) - 1)
    return [float(train[-1]) + (h + 1) * slope for h in range(horizon)]


def forecast_exog_lag_ridge(
    train_y: Sequence[float],
    train_exog: Sequence[Sequence[float]],
    future_exog: Sequence[Sequence[float]],
    horizon: int,
    *,
    lags: int = 4,
    alpha: float = 0.05,
) -> list[float]:
    """Causal multivariate lag-ridge using past target lags + lagged exogenous covariates."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_exog_lag_ridge requires integer horizon >= 1")
    if isinstance(lags, bool) or not isinstance(lags, int) or lags < 1:
        raise ValidationError("forecast_exog_lag_ridge requires integer lags >= 1")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValidationError("forecast_exog_lag_ridge requires finite alpha >= 0")
    if len(train_y) <= lags + 2 or not train_exog or len(train_exog) != len(train_y):
        return forecast_lag_ridge(train_y, horizon, lags=lags)
    k_ex = len(train_exog[0])
    d = lags + k_ex + 1  # target lags + exogenous[t-1] + bias
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for t in range(lags, len(train_y)):
        row = [float(train_y[t - j - 1]) for j in range(lags)] + [float(train_exog[t - 1][m]) for m in range(k_ex)] + [1.0]
        yt = float(train_y[t])
        for i in range(d):
            xty[i] += row[i] * yt
            for j in range(d):
                xtx[i][j] += row[i] * row[j]
    for i in range(d - 1):
        xtx[i][i] += alpha
    w = _solve_linear_system(xtx, xty)
    hist_y = [float(v) for v in train_y]
    prev_ex = [float(v) for v in train_exog[-1]]
    preds: list[float] = []
    for h in range(horizon):
        ex_vec = prev_ex if h == 0 else ([float(v) for v in future_exog[h - 1]] if h - 1 < len(future_exog) else prev_ex)
        row = [hist_y[-j - 1] for j in range(lags)] + ex_vec + [1.0]
        yhat = sum(wi * ri for wi, ri in zip(w, row, strict=True))
        preds.append(yhat)
        hist_y.append(yhat)
    return preds


def forecast_tree_lag_gbdt(
    train_y: Sequence[float],
    horizon: int,
    *,
    lags: int = 6,
    _precomputed: tuple[Any, Any] | None = None,
    _omp_managed: bool = False,
) -> list[float] | None:
    """Optional lazy sklearn HistGradientBoosting recursive lag forecaster (returns None if unavailable)."""
    n_tr = len(train_y)
    if n_tr <= lags + 8:
        return None
    try:
        from contextlib import nullcontext
        import numpy as np
        from sklearn import config_context
        from sklearn.ensemble import HistGradientBoostingRegressor
    except (ImportError, OSError):
        return None
    if _precomputed is not None:
        X_all, y_all = _precomputed
        X_fit = X_all[: n_tr - lags]
        y_fit = y_all[: n_tr - lags]
    else:
        y_arr = np.asarray(train_y, dtype=np.float64)
        X_fit = np.column_stack([y_arr[lags - j - 1 : n_tr - j - 1] for j in range(lags)])
        y_fit = y_arr[lags:]
    all_fin = bool(np.isfinite(X_fit).all() and np.isfinite(y_fit).all())
    # Avoid OpenMP thread-barrier overhead on small time series (< 1024 rows) without altering predictions.
    omp_ctx: Any = nullcontext()
    if n_tr < 1024 and not _omp_managed:
        try:
            from threadpoolctl import threadpool_limits

            omp_ctx = threadpool_limits(limits=1, user_api="openmp")
        except (ImportError, OSError):
            pass
    est = HistGradientBoostingRegressor(max_iter=40, max_depth=4, random_state=42)
    with omp_ctx, config_context(assume_finite=all_fin):
        est.fit(X_fit, y_fit)
        hist = np.array([[float(train_y[n_tr - j - 1]) for j in range(lags)]], dtype=np.float64)
        preds: list[float] = []
        for _ in range(horizon):
            yhat = float(est.predict(hist)[0])
            preds.append(yhat)
            if lags > 1:
                hist[0, 1:] = hist[0, :-1]
            hist[0, 0] = yhat
    return preds


def pinball_loss(y_true: Sequence[float], q_pred: Sequence[float], q: float) -> float:
    if not y_true or len(y_true) != len(q_pred):
        raise ValidationError("Invalid inputs to pinball_loss")
    if isinstance(q, bool) or not math.isfinite(float(q)) or not (0.0 < float(q) < 1.0):
        raise ValidationError("pinball_loss quantile q must be finite in (0, 1)")
    acc = 0.0
    for y, p in zip(y_true, q_pred, strict=True):
        if isinstance(y, bool) or isinstance(p, bool):
            raise ValidationError("Boolean values rejected in pinball_loss")
        yv, pv = float(y), float(p)
        if not (math.isfinite(yv) and math.isfinite(pv)):
            raise ValidationError("Non-finite values rejected in pinball_loss")
        diff = yv - pv
        acc += max(float(q) * diff, (float(q) - 1.0) * diff)
    return acc / len(y_true)


def conformal_quantile(abs_residuals: Sequence[float], alpha: float) -> float:
    """Exact finite-sample split-conformal quantile at rank ceil((n+1)*(1-alpha))."""
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValidationError("conformal_quantile alpha must be finite in (0, 1)")
    if not abs_residuals:
        return 0.0
    if any(isinstance(r, bool) for r in abs_residuals):
        raise ValidationError("Boolean values rejected in conformal_quantile")
    vals = sorted(abs(float(r)) for r in abs_residuals if math.isfinite(float(r)))
    if not vals:
        return 0.0
    n = len(vals)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, rank - 1))
    return float(vals[idx])


@dataclass(frozen=True)
class ConformalIntervalStep:
    origin_idx: int
    target_idx: int
    horizon_step: int
    point_pred: float
    lower: float
    upper: float
    q_used: float
    scale_used: float
    alpha_t: float
    observed_y: float | None
    covered: bool | None
    feedback_available_at: int


def _winkler_score(y_true: Sequence[float], lows: Sequence[float], highs: Sequence[float], alpha: float) -> float:
    inv_a = 2.0 / max(1e-6, alpha)
    acc = 0.0
    for y, lo, hi in zip(y_true, lows, highs, strict=True):
        width = hi - lo
        if y < lo:
            acc += width + inv_a * (lo - y)
        elif y > hi:
            acc += width + inv_a * (y - hi)
        else:
            acc += width
    return acc / max(1, len(y_true))


def _conformal_quantile_nonneg(vals_iter: Sequence[float], alpha: float) -> float:
    if not vals_iter:
        return 0.0
    vals = sorted(vals_iter)
    n = len(vals)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, rank - 1))
    return float(vals[idx])


def _block_bootstrap_ci(
    values: Sequence[float],
    *,
    block_len: int = 7,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """Circular moving-block bootstrap CI using centered O(n) prefix sums (no cancellation)."""
    if isinstance(n_boot, bool) or n_boot < 1:
        raise ValidationError("n_boot must be an integer >= 1")
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    fvals = [float(v) for v in values]
    mu = math.fsum(fvals) / n
    if n < 4:
        return (round(mu, 6), round(mu, 6))
    bl = max(1, min(block_len, n))
    n_blocks = int(math.ceil(n / bl))
    rem = n - (n_blocks - 1) * bl
    # Shift by mean before accumulate to prevent catastrophic cancellation under extreme outliers!
    centered = [v - mu for v in fvals]
    doubled = centered + centered
    if n_boot * n >= 2000:
        try:
            import numpy as np

            c_arr = np.asarray(doubled, dtype=np.float64)
            prefix_np = np.empty(len(c_arr) + 1, dtype=np.float64)
            prefix_np[0] = 0.0
            np.cumsum(c_arr, out=prefix_np[1:])
            full_np = prefix_np[bl : bl + n] - prefix_np[:n]
            tail_np = full_np if rem == bl else (prefix_np[rem : rem + n] - prefix_np[:n])
            rng_np = np.random.default_rng(seed)
            last_b = n_blocks - 1
            if last_b > 0:
                idx_f = rng_np.integers(0, n, size=(n_boot, last_b))
                totals = full_np[idx_f].sum(axis=1)
            else:
                totals = np.zeros(n_boot, dtype=np.float64)
            idx_t = rng_np.integers(0, n, size=n_boot)
            totals = totals + tail_np[idx_t]
            means_np = np.sort(mu + totals / float(n))
            lo_idx = max(0, int(0.025 * (n_boot - 1)))
            hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
            return (round(float(means_np[lo_idx]), 6), round(float(means_np[hi_idx]), 6))
        except ImportError:
            pass
    prefix = list(accumulate(doubled, initial=0.0))
    full_sums = [prefix[i + bl] - prefix[i] for i in range(n)]
    tail_sums = full_sums if rem == bl else [prefix[i + rem] - prefix[i] for i in range(n)]
    inv_n = 1.0 / n
    rand = random.Random(seed).random
    last_b = n_blocks - 1
    means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        for _b in range(last_b):
            total += full_sums[int(rand() * n)]
        total += tail_sums[int(rand() * n)]
        means.append(mu + total * inv_n)
    means.sort()
    lo_idx = max(0, int(0.025 * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return (round(means[lo_idx], 6), round(means[hi_idx], 6))


def _quantile_window_coverages(covered_flags: Sequence[bool], n_windows: int = 4) -> list[dict[str, Any]]:
    n = len(covered_flags)
    if n == 0:
        return []
    k = min(n_windows, n)
    windows: list[dict[str, Any]] = []
    for w in range(k):
        lo = (w * n) // k
        hi = ((w + 1) * n) // k
        seg = covered_flags[lo:hi]
        if seg:
            windows.append(
                {
                    "window_index": w,
                    "n_points": len(seg),
                    "coverage": round(sum(1 for c in seg if c) / len(seg), 6),
                }
            )
    return windows


def _compute_adaptation_delay(
    origin_coverages: Sequence[float | None],
    nominal: float,
    *,
    roll_k: int = 5,
    tol: float = 0.05,
    drop_tol: float = 0.10,
) -> int | None:
    """Measure origins elapsed from the first rolling under-coverage dip (>drop_tol) until recovery."""
    series = [c for c in origin_coverages if c is not None]
    if len(series) < roll_k + 2:
        return None
    roll: list[float] = []
    for i in range(len(series)):
        seg = series[max(0, i - roll_k + 1) : i + 1]
        roll.append(sum(seg) / len(seg))
    dip_idx = next((i for i, v in enumerate(roll) if v < nominal - drop_tol), None)
    if dip_idx is None:
        return 0
    rec_idx = next((j for j in range(dip_idx + 1, len(roll)) if abs(roll[j] - nominal) <= tol), None)
    if rec_idx is None:
        return None
    return int(rec_idx - dip_idx)


SUPPORTED_CALIBRATION_POLICIES = ("split_conformal", "rolling_conformal", "aci", "aci_scaled")


def online_conformal_calibrate(
    cal_abs_residuals_by_h: Sequence[Sequence[float]],
    stream_origins: Sequence[int],
    stream_preds: Sequence[Sequence[float]],
    stream_trues: Sequence[Sequence[float | None]],
    *,
    horizon: int,
    gap: int,
    alpha: float,
    policy: str = "split_conformal",
    gamma: float = 0.05,
    rolling_window: int = 40,
    feedback_delay: int = 0,
    alpha_min: float = 0.005,
    alpha_max: float = 0.99,
    scale_decay: float = 0.20,
    scale_floor: float = 1e-6,
    bootstrap_block_len: int | None = None,
    return_trace: bool = False,
) -> dict[str, Any]:
    """Strictly causal horizon-specific conformal calibration with delayed-feedback support.

    Zero future leakage invariant: predictions and state updates at origin `s` consume ONLY
    outcomes whose `feedback_available_at = target_idx + 1 + feedback_delay <= s`.
    Missing/non-finite outcomes are skipped without updating `alpha_t` or buffers.
    """
    if policy not in SUPPORTED_CALIBRATION_POLICIES:
        raise ValidationError(f"Unsupported calibration policy: {policy!r}")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.01 <= alpha <= 0.50):
        raise ValidationError("alpha must be finite in [0.01, 0.50]")
    if isinstance(gamma, bool) or not math.isfinite(float(gamma)) or not (0.0 < gamma <= 0.50):
        raise ValidationError("gamma must be finite in (0, 0.50]")
    if isinstance(rolling_window, bool) or not isinstance(rolling_window, int) or rolling_window < 5:
        raise ValidationError("rolling_window must be an integer >= 5")
    if isinstance(feedback_delay, bool) or not isinstance(feedback_delay, int) or feedback_delay < 0:
        raise ValidationError("feedback_delay must be an integer >= 0")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("horizon must be an integer >= 1")
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValidationError("gap must be an integer >= 0")
    if (
        isinstance(alpha_min, bool)
        or isinstance(alpha_max, bool)
        or not (math.isfinite(float(alpha_min)) and math.isfinite(float(alpha_max)))
        or not (0.0 < float(alpha_min) < float(alpha_max) < 1.0)
    ):
        raise ValidationError("alpha_min/alpha_max must be finite and satisfy 0 < alpha_min < alpha_max < 1")
    if (
        isinstance(scale_decay, bool)
        or isinstance(scale_floor, bool)
        or not (math.isfinite(float(scale_decay)) and math.isfinite(float(scale_floor)))
        or not (0.0 < float(scale_decay) <= 1.0)
        or float(scale_floor) <= 0.0
    ):
        raise ValidationError("Invalid scale_decay or scale_floor")
    if len(cal_abs_residuals_by_h) != horizon:
        raise ValidationError("cal_abs_residuals_by_h length must equal horizon")
    if not (len(stream_origins) == len(stream_preds) == len(stream_trues)):
        raise ValidationError("stream_origins, stream_preds, and stream_trues must have equal length")
    for i in range(1, len(stream_origins)):
        if int(stream_origins[i]) < int(stream_origins[i - 1]):
            raise ValidationError("stream_origins must be monotonically non-decreasing")

    fixed_q = [conformal_quantile(cal_abs_residuals_by_h[h], alpha) for h in range(horizon)]
    res_buf: list[deque[float]] = [deque(maxlen=rolling_window) for _ in range(horizon)]
    norm_buf: list[deque[float]] = [deque(maxlen=rolling_window) for _ in range(horizon)]
    ewma_scale: list[float] = []
    for h in range(horizon):
        init_r = [abs(float(r)) for r in cal_abs_residuals_by_h[h] if math.isfinite(float(r))]
        base_s = (sum(init_r) / len(init_r)) if init_r else 1.0
        base_s = max(scale_floor, base_s)
        ewma_scale.append(base_s)
        for r in init_r[-rolling_window:]:
            res_buf[h].append(r)
            norm_buf[h].append(r / base_s)

    alpha_t = [float(alpha) for _ in range(horizon)]
    alpha_hist: list[float] = list(alpha_t)
    clip_low = 0
    clip_high = 0
    updates_applied = 0
    skipped_missing = 0
    # Pending feedback min-heap keyed by (feedback_at, h, obs_y, lo, hi, abs_err, scale_at_pred)
    pending: list[tuple[int, int, float | None, float, float, float | None, float]] = []

    def _flush(current_origin: int) -> None:
        nonlocal clip_low, clip_high, updates_applied, skipped_missing
        while pending and pending[0][0] <= current_origin:
            _fb, h, obs_y, lo, hi, abs_err, s_prev = heapq.heappop(pending)
            if obs_y is None or abs_err is None or not math.isfinite(obs_y) or not math.isfinite(abs_err):
                skipped_missing += 1
                continue
            updates_applied += 1
            err_ind = 0.0 if (lo <= obs_y <= hi) else 1.0
            if policy in ("rolling_conformal", "aci", "aci_scaled"):
                res_buf[h].append(abs_err)
            if policy == "aci_scaled":
                norm_buf[h].append(abs_err / max(scale_floor, s_prev))
                ewma_scale[h] = (1.0 - scale_decay) * ewma_scale[h] + scale_decay * max(scale_floor, abs_err)
            if policy in ("aci", "aci_scaled"):
                raw_next = alpha_t[h] + gamma * (alpha - err_ind)
                if raw_next < alpha_min:
                    clip_low += 1
                    alpha_t[h] = alpha_min
                elif raw_next > alpha_max:
                    clip_high += 1
                    alpha_t[h] = alpha_max
                else:
                    alpha_t[h] = raw_next
                alpha_hist.append(alpha_t[h])

    trace_dicts: list[dict[str, Any]] = []
    ev_y: list[float] = []
    ev_lo: list[float] = []
    ev_hi: list[float] = []
    ev_cov: list[bool] = []
    ev_widths: list[float] = []
    origin_covs: list[float | None] = []
    last_q = list(fixed_q)

    for idx, s in enumerate(stream_origins):
        _flush(int(s))
        o_hits = 0
        o_tot = 0
        for h in range(horizon):
            raw_pt = stream_preds[idx][h]
            if isinstance(raw_pt, bool) or not isinstance(raw_pt, (int, float)) or not math.isfinite(float(raw_pt)):
                raise ValidationError(f"Non-finite or bool prediction in stream_preds at origin={s}, h={h}")
            pt = float(raw_pt)
            target_idx = int(s) + gap + h
            # Target y[target_idx] is NOT known when tr=clean_y[:target_idx]; earliest causal availability is target_idx + 1 (F-01).
            fb_at = target_idx + 1 + feedback_delay
            s_used = 1.0
            if policy == "split_conformal":
                q_h = fixed_q[h]
                a_used = alpha
            elif policy == "rolling_conformal":
                q_h = _conformal_quantile_nonneg(res_buf[h], alpha)
                a_used = alpha
            elif policy == "aci":
                a_used = alpha_t[h]
                q_h = _conformal_quantile_nonneg(res_buf[h], a_used)
            else:  # aci_scaled
                a_used = alpha_t[h]
                s_used = max(scale_floor, ewma_scale[h])
                q_h = s_used * _conformal_quantile_nonneg(norm_buf[h], a_used)
            last_q[h] = q_h
            lo = pt - q_h
            hi = pt + q_h

            raw_y = stream_trues[idx][h]
            if isinstance(raw_y, bool):
                raise ValidationError(f"Boolean value rejected in stream_trues at origin={s}, h={h}")
            obs_y = float(raw_y) if (raw_y is not None and math.isfinite(float(raw_y))) else None
            covered = (lo <= obs_y <= hi) if obs_y is not None else None
            abs_err = abs(obs_y - pt) if obs_y is not None else None
            heapq.heappush(pending, (fb_at, h, obs_y, lo, hi, abs_err, s_used))

            if obs_y is not None and covered is not None:
                ev_y.append(obs_y)
                ev_lo.append(lo)
                ev_hi.append(hi)
                ev_cov.append(covered)
                ev_widths.append(hi - lo)
                o_tot += 1
                if covered:
                    o_hits += 1
            trace_dicts.append(
                {
                    "origin_idx": int(s),
                    "target_idx": target_idx,
                    "horizon_step": h + 1,
                    "point_pred": round(pt, 6),
                    "lower": round(lo, 6),
                    "upper": round(hi, 6),
                    "q_used": round(q_h, 6),
                    "scale_used": round(s_used, 6),
                    "alpha_t": round(a_used, 6),
                    "observed_y": round(obs_y, 6) if obs_y is not None else None,
                    "covered": covered,
                    "feedback_available_at": fb_at,
                }
            )
        origin_covs.append((o_hits / o_tot) if o_tot else None)

    nominal = round(1.0 - alpha, 4)
    emp_cov: float | None = (sum(1 for c in ev_cov if c) / len(ev_cov)) if ev_cov else None
    sorted_w = sorted(ev_widths) if ev_widths else [0.0]
    med_w = sorted_w[len(sorted_w) // 2] if len(sorted_w) % 2 == 1 else 0.5 * (sorted_w[len(sorted_w) // 2 - 1] + sorted_w[len(sorted_w) // 2])
    if bootstrap_block_len is not None and (
        isinstance(bootstrap_block_len, bool) or not isinstance(bootstrap_block_len, int) or bootstrap_block_len < 1
    ):
        raise ValidationError("bootstrap_block_len must be an integer >= 1 when provided")
    block_len = int(bootstrap_block_len) if bootstrap_block_len is not None else max(horizon, 7)
    cov_ci = _block_bootstrap_ci([1.0 if c else 0.0 for c in ev_cov], block_len=block_len)
    width_ci = _block_bootstrap_ci(ev_widths, block_len=block_len)
    trace_payload = strict_json_dumps(trace_dicts).encode("utf-8")
    method_label = "horizon_specific_split_conformal" if policy == "split_conformal" else f"online_{policy}"
    out: dict[str, Any] = {
        "method": method_label,
        "policy": policy,
        "alpha": alpha,
        "nominal_coverage": nominal,
        "empirical_coverage": round(emp_cov, 6) if emp_cov is not None else None,
        "coverage_gap_pp": round((emp_cov - nominal) * 100.0, 2) if emp_cov is not None else None,
        "coverage_ci95_block": list(cov_ci),
        "window_coverages": _quantile_window_coverages(ev_cov, n_windows=4),
        "mean_interval_width": round(sum(ev_widths) / len(ev_widths), 6) if ev_widths else 0.0,
        "median_interval_width": round(med_w, 6),
        "width_ci95_block": list(width_ci),
        "mean_winkler_score": round(_winkler_score(ev_y, ev_lo, ev_hi, alpha), 6) if ev_y else 0.0,
        "pinball_loss_lower": round(pinball_loss(ev_y, ev_lo, alpha / 2.0), 6) if ev_y else 0.0,
        "pinball_loss_upper": round(pinball_loss(ev_y, ev_hi, 1.0 - alpha / 2.0), 6) if ev_y else 0.0,
        "q_by_horizon": [round(q, 6) for q in last_q],
        "gamma": gamma,
        "rolling_window": rolling_window,
        "feedback_delay": feedback_delay,
        "alpha_bounds": [alpha_min, alpha_max],
        "alpha_t_min": round(min(alpha_hist), 6),
        "alpha_t_max": round(max(alpha_hist), 6),
        "alpha_t_final_by_horizon": [round(a, 6) for a in alpha_t],
        "alpha_clip_hits_low": clip_low,
        "alpha_clip_hits_high": clip_high,
        "feedback_updates_applied": updates_applied,
        "skipped_missing_feedback": skipped_missing,
        "pending_feedback_at_end": len(pending),
        "adaptation_delay_origins": _compute_adaptation_delay(origin_covs, nominal),
        "calibration_origins": len(cal_abs_residuals_by_h[0]) if horizon > 0 else 0,
        "eval_origins": len(stream_origins),
        "gap_embargo": gap,
        "replay_trace_sha256": sha256_bytes(trace_payload),
        "note": (
            "Chronological split-conformal coverage assumes approximate local exchangeability of residuals; monitor drift under non-stationarity."
            if policy == "split_conformal"
            else "Clipped online calibration updates strictly after feedback_available_at <= origin; bounded alpha_t prevents infinite intervals under extreme shifts but does not guarantee exact finite-sample coverage on arbitrary sequences."
        ),
    }
    if return_trace:
        out["trace"] = trace_dicts
    return out


def detect_causal_anomalies(
    series: Sequence[float],
    *,
    window: int = 12,
    z_threshold: float = 3.5,
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Strictly causal rolling-median/MAD anomaly detector (uses ONLY indices < t)."""
    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or window < 4
        or isinstance(z_threshold, bool)
        or not math.isfinite(float(z_threshold))
        or float(z_threshold) <= 0.0
    ):
        raise ValidationError("window must be an integer >= 4 and z_threshold finite > 0")
    if any(isinstance(v, bool) for v in series):
        raise ValidationError("Boolean values rejected in detect_causal_anomalies series")
    if labels is not None and len(labels) != len(series):
        raise ValidationError("labels length must match series length")
    if labels is not None and any(isinstance(y, bool) or y not in (0, 1) for y in labels):
        raise ValidationError("anomaly labels must be binary 0/1 integers (bool rejected)")
    flags: list[int] = [0] * len(series)
    scores: list[float] = [0.0] * len(series)
    for t in range(window, len(series)):
        cur_v = float(series[t])
        if not math.isfinite(cur_v):
            scores[t] = 0.0
            flags[t] = 0
            continue
        hist = sorted(float(series[i]) for i in range(t - window, t) if math.isfinite(float(series[i])))
        if len(hist) < 2:
            continue
        mid = len(hist) // 2
        med = hist[mid] if len(hist) % 2 == 1 else 0.5 * (hist[mid - 1] + hist[mid])
        devs = sorted(abs(v - med) for v in hist)
        mad = devs[mid] if len(devs) % 2 == 1 else 0.5 * (devs[mid - 1] + devs[mid])
        scale = 1.4826 * mad
        if scale < 1e-12:
            # Fallback to causal rolling std when window is mostly flat (avoid div-by-zero).
            mu = sum(hist) / len(hist)
            scale = math.sqrt(sum((v - mu) ** 2 for v in hist) / len(hist))
        if scale < 1e-12:
            z = 0.0 if abs(cur_v - med) < 1e-12 else z_threshold + 1.0
        else:
            z = abs(cur_v - med) / scale
        scores[t] = round(z, 6)
        if z > z_threshold:
            flags[t] = 1

    out: dict[str, Any] = {
        "anomaly_indices": [i for i, f in enumerate(flags) if f == 1],
        "anomaly_count": sum(flags),
        "window": window,
        "z_threshold": z_threshold,
        "causal_lookahead_zero": True,
        "flags": flags,
        "scores": scores,
    }
    if labels is not None:
        tp = sum(1 for f, y in zip(flags, labels, strict=True) if f == 1 and int(y) == 1)
        fp = sum(1 for f, y in zip(flags, labels, strict=True) if f == 1 and int(y) == 0)
        fn = sum(1 for f, y in zip(flags, labels, strict=True) if f == 0 and int(y) == 1)
        prec = tp / max(1, tp + fp) if (tp + fp) else 0.0
        rec = tp / max(1, tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        out["metrics"] = {"precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6), "tp": tp, "fp": fp, "fn": fn}
    return out


@dataclass(frozen=True)
class TimeSeriesRunReport:
    run_id: str
    status: str
    best_model: str
    imputed_count: int
    model_metrics: dict[str, Any]
    conformal_intervals: dict[str, Any]
    anomaly_summary: dict[str, Any]
    resource_report: dict[str, Any]
    report_artifact_sha256: str
    ledger_head_seq: int
    verification_status: str = "EVALUATED_UNVERIFIED"
    verification_reason: str = "unverified"
    replay_spec: dict[str, Any] | None = None
    verification_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TimeSeriesDiscoveryWorkflow:
    """Canonical expanding-window forecasting + conformal interval + causal anomaly workflow."""

    def __init__(self, workspace_dir: str | Path, *, resource_profile: ResourceProfile | None = None) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))

    def run(
        self,
        series: Sequence[float],
        contract: TemporalTaskContract,
        *,
        exogenous: Sequence[Sequence[float]] | None = None,
        anomaly_labels: Sequence[int] | None = None,
        enable_tree_lag: bool = True,
        calibration_policy: str = "split_conformal",
        aci_gamma: float = 0.05,
        rolling_window: int = 40,
        feedback_delay: int = 0,
        run_id: str = "ts-run-001",
        dataset_id: str = "timeseries_dataset",
    ) -> TimeSeriesRunReport:
        clean_y, n_imp = causal_impute_series(series, policy=contract.missing_policy)
        contract.validate(len(clean_y))
        if exogenous is not None:
            if len(exogenous) != len(clean_y):
                raise ValidationError("exogenous length must match series length")
            expected_w = len(contract.exogenous_names) if contract.exogenous_names else None
            for t_i, row in enumerate(exogenous):
                if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                    raise ValidationError(f"exogenous[{t_i}] must be a numeric sequence")
                if expected_w is None:
                    expected_w = len(row)
                if len(row) != expected_w or expected_w == 0:
                    raise ValidationError(f"exogenous[{t_i}] width {len(row)} != expected {expected_w}")
                for xv in row:
                    if isinstance(xv, bool) or not isinstance(xv, (int, float)) or not math.isfinite(float(xv)):
                        raise ValidationError(f"Non-finite or bool value in exogenous[{t_i}]: {xv!r}")
        H = contract.horizon
        gap = contract.gap
        min_tr = contract.context_window
        lags = min(6, max(2, min_tr // 3))

        # Collect expanding-window origins with explicit embargo gap >= 0.
        origins = list(range(min_tr, len(clean_y) - gap - H + 1, H))
        if len(origins) < 2:
            origins = list(range(min_tr, len(clean_y) - gap - H + 1))
        if not origins:
            raise ValidationError("Insufficient origins for rolling-origin CV with given context/gap/horizon")

        H_tot = gap + H
        model_fns: dict[str, Any] = {
            "naive": lambda tr, ex_tr, ex_fu: forecast_naive(tr, H_tot)[gap : H_tot],
            "drift": lambda tr, ex_tr, ex_fu: forecast_drift(tr, H_tot)[gap : H_tot],
            "seasonal_naive": lambda tr, ex_tr, ex_fu: forecast_seasonal_naive(tr, H_tot, contract.season)[gap : H_tot],
            "moving_average": lambda tr, ex_tr, ex_fu: forecast_moving_average(tr, H_tot, 4)[gap : H_tot],
            "holt_linear": lambda tr, ex_tr, ex_fu: forecast_holt_linear(tr, H_tot)[gap : H_tot],
            "lag_ridge": lambda tr, ex_tr, ex_fu: forecast_lag_ridge(tr, H_tot, lags=lags)[gap : H_tot],
        }
        if exogenous is not None:
            model_fns["exog_lag_ridge"] = lambda tr, ex_tr, ex_fu: forecast_exog_lag_ridge(tr, ex_tr, ex_fu, H_tot, lags=lags)[gap : H_tot]
        _omp_ctrl: Any = None
        if enable_tree_lag:
            _lag_pre: tuple[Any, Any] | None = None
            try:
                import numpy as _np

                _yc = _np.asarray(clean_y, dtype=_np.float64)
                if len(_yc) > lags + 8:
                    _lag_pre = (_np.column_stack([_yc[lags - j - 1 : len(_yc) - j - 1] for j in range(lags)]), _yc[lags:])
            except (ImportError, OSError):
                _lag_pre = None

            def _gbdt_fn(tr: Sequence[float], ex_tr: Any, ex_fu: Any, _lp: Any = _lag_pre) -> list[float] | None:
                nonlocal _omp_ctrl
                if len(tr) < 1024 and _omp_ctrl is None:
                    try:
                        from threadpoolctl import threadpool_limits

                        _omp_ctrl = threadpool_limits(limits=1, user_api="openmp")
                        _omp_ctrl.__enter__()
                    except (ImportError, OSError):
                        _omp_ctrl = False
                p = forecast_tree_lag_gbdt(tr, H_tot, lags=lags, _precomputed=_lp, _omp_managed=bool(_omp_ctrl))
                return p[gap : H_tot] if p is not None else None

            model_fns["tree_lag_gbdt"] = _gbdt_fn

        try:
            # Split origins chronologically: first half -> model selection & conformal calibration;
            # second half -> untouched temporal test evaluation of point & interval metrics!
            if len(origins) < 2:
                raise ValidationError("TimeSeriesDiscoveryWorkflow requires >= 2 rolling origins for disjoint cal/eval split")
            split_idx = len(origins) // 2
            cal_origins = origins[:split_idx]
            eval_origins = origins[split_idx:]

            active_models = list(model_fns.keys())
            cal_preds: dict[str, list[list[float]]] = {m: [] for m in active_models}
            cal_trues: list[list[float]] = []
            for s in cal_origins:
                tr = clean_y[:s]
                te = clean_y[s + gap : s + gap + H]
                ex_tr = exogenous[:s] if exogenous is not None else []
                ex_fu = exogenous[s : s + gap + H] if exogenous is not None else []
                cal_trues.append(te)
                for m in active_models:
                    pr = model_fns[m](tr, ex_tr, ex_fu)
                    if pr is not None:
                        cal_preds[m].append(pr)

            # Drop optional models that returned None (e.g., sklearn unavailable).
            active_models = [m for m in active_models if len(cal_preds[m]) == len(cal_origins)]
            naive_scale = sum(abs(clean_y[i] - clean_y[i - 1]) for i in range(1, min_tr)) / max(1, min_tr - 1)
            flat_cal_true = [v for row in cal_trues for v in row]
            cal_scores = {m: _error_metrics(flat_cal_true, [v for row in cal_preds[m] for v in row], naive_scale) for m in active_models}
            best_model = min(active_models, key=lambda m: (cal_scores[m]["rmse"], cal_scores[m]["mae"]))

            # Horizon-specific initial calibration residuals strictly on cal_origins.
            cal_abs_by_h = [
                [abs(cal_trues[i][h] - cal_preds[best_model][i][h]) for i in range(len(cal_origins))]
                for h in range(H)
            ]

            # Untouched chronological test evaluation of all models + causal conformal calibration.
            eval_trues: list[list[float]] = []
            eval_preds: dict[str, list[list[float]]] = {m: [] for m in active_models}
            for s in eval_origins:
                tr = clean_y[:s]
                te = clean_y[s + gap : s + gap + H]
                ex_tr = exogenous[:s] if exogenous is not None else []
                ex_fu = exogenous[s : s + gap + H] if exogenous is not None else []
                eval_trues.append(te)
                for m in active_models:
                    eval_preds[m].append(model_fns[m](tr, ex_tr, ex_fu))
        finally:
            if _omp_ctrl not in (None, False):
                _omp_ctrl.__exit__(None, None, None)
            _omp_ctrl = None

        flat_ev_true = [v for row in eval_trues for v in row]
        model_metrics = {m: _error_metrics(flat_ev_true, [v for row in eval_preds[m] for v in row], naive_scale) for m in active_models}
        conformal = online_conformal_calibrate(
            cal_abs_by_h,
            eval_origins,
            eval_preds[best_model],
            eval_trues,
            horizon=H,
            gap=gap,
            alpha=contract.alpha,
            policy=calibration_policy,
            gamma=aci_gamma,
            rolling_window=rolling_window,
            feedback_delay=feedback_delay,
        )

        anom = detect_causal_anomalies(clean_y, window=min(12, max(4, min_tr // 2)), labels=anomaly_labels)
        anom_summary = {k: v for k, v in anom.items() if k not in ("flags", "scores")}
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        def _encode_raw_obs(v: Any) -> Any:
            if v is None:
                return ["none"]
            if isinstance(v, bool):
                raise ValidationError(f"Boolean value rejected in time series: {v!r}")
            fv = float(v)
            if math.isnan(fv):
                return ["nan"]
            if math.isinf(fv):
                return ["pos_inf" if fv > 0 else "neg_inf"]
            return 0.0 if fv == 0.0 else fv

        raw_series_norm = [_encode_raw_obs(v) for v in series]
        ds_sha = canonical_digest_sha256(
            {
                "raw_series": raw_series_norm,
                "raw_series_len": len(series),
                "exogenous": None if exogenous is None else [[float(x) for x in r] for r in exogenous],
                "anomaly_labels": None if anomaly_labels is None else [int(v) for v in anomaly_labels],
                "contract": contract.to_dict(),
            }
        )
        raw_best_rmse = math.sqrt(
            sum((y_t - y_p) ** 2 for y_t, y_p in zip(flat_ev_true, [v for row in eval_preds[best_model] for v in row], strict=True))
            / max(1, len(flat_ev_true))
        )
        tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
        replay_spec = TaskReplaySpec(
            orchestrator_id="timeseries_discovery_workflow",
            task_id=run_id,
            objective="rmse",
            adapter_id="amde_v8.time_series_pack",
            adapter_version="1.0.0",
            input_digest_sha256=ds_sha,
            preprocessing_spec={"missing_policy": contract.missing_policy, "imputed_count": int(n_imp)},
            split_spec={
                "method": "ExpandingWindowWithGap",
                "n_splits": int(len(origins)),
                "cal_origins": int(len(cal_origins)),
                "eval_origins": int(len(eval_origins)),
                "context_window": int(contract.context_window),
                "gap": int(gap),
                "horizon": int(H),
            },
            seed=42,
            resource_budget={"max_threads": int(self.resources.profile.max_threads)},
            search_space={"enable_tree_lag": bool(enable_tree_lag), "calibration_policy": calibration_policy, "season": int(contract.season), "lags": int(lags)},
            constraints={
                "strict_temporal_order": True,
                "aci_gamma": float(aci_gamma),
                "rolling_window": int(rolling_window),
                "feedback_delay": int(feedback_delay),
                "alpha": float(contract.alpha),
            },
            environment_fingerprint=default_environment_fingerprint(),
            output_contract={"metric_id": "rmse", "direction": "minimize"},
            tolerance_policy=tol_policy,
        )
        cand_digest = canonical_digest_sha256({"best_model": best_model, "calibration_policy": calibration_policy, "horizon": int(H), "gap": int(gap)})

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        plan_doc = {
            "run_id": run_id,
            "dataset_sha256": ds_sha,
            "best_model": best_model,
            "contract": contract.to_dict(),
            "spec_sha256": replay_spec.spec_sha256(),
            "model_metrics": model_metrics,
        }
        plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))

        # Fresh independent replay from RAW series (no shared eval_preds/conformal state).
        receipt = None
        replay_err = False
        try:
            rp_clean_y, _ = causal_impute_series(series, policy=contract.missing_policy)
            rp_origins = list(range(min_tr, len(rp_clean_y) - gap - H + 1, H))
            if len(rp_origins) < 2:
                rp_origins = list(range(min_tr, len(rp_clean_y) - gap - H + 1))
            rp_split = len(rp_origins) // 2
            rp_cal = rp_origins[:rp_split]
            rp_ev = rp_origins[rp_split:]
            rp_cal_abs = [[] for _ in range(H)]
            try:
                for s in rp_cal:
                    tr = rp_clean_y[:s]
                    te = rp_clean_y[s + gap : s + gap + H]
                    ex_tr = exogenous[:s] if exogenous is not None else []
                    ex_fu = exogenous[s : s + gap + H] if exogenous is not None else []
                    pr = model_fns[best_model](tr, ex_tr, ex_fu)
                    for h in range(H):
                        rp_cal_abs[h].append(abs(te[h] - pr[h]))
                rp_ev_trues: list[list[float]] = []
                rp_ev_preds: list[list[float]] = []
                for s in rp_ev:
                    tr = rp_clean_y[:s]
                    te = rp_clean_y[s + gap : s + gap + H]
                    ex_tr = exogenous[:s] if exogenous is not None else []
                    ex_fu = exogenous[s : s + gap + H] if exogenous is not None else []
                    rp_ev_trues.append(te)
                    rp_ev_preds.append(model_fns[best_model](tr, ex_tr, ex_fu))
            finally:
                if _omp_ctrl not in (None, False):
                    _omp_ctrl.__exit__(None, None, None)
                _omp_ctrl = None
            rp_flat_t = [v for row in rp_ev_trues for v in row]
            rp_flat_p = [v for row in rp_ev_preds for v in row]
            rep_rmse = math.sqrt(sum((y_t - y_p) ** 2 for y_t, y_p in zip(rp_flat_t, rp_flat_p, strict=True)) / max(1, len(rp_flat_t)))
            rp_conf = online_conformal_calibrate(
                rp_cal_abs,
                rp_ev,
                rp_ev_preds,
                rp_ev_trues,
                horizon=H,
                gap=gap,
                alpha=contract.alpha,
                policy=calibration_policy,
                gamma=aci_gamma,
                rolling_window=rolling_window,
                feedback_delay=feedback_delay,
            )
            within, abs_diff = compare_metric_with_tolerance(raw_best_rmse, rep_rmse, tol_policy)
            trace_ok = rp_conf.get("replay_trace_sha256") == conformal.get("replay_trace_sha256")
            checks = [
                {"check": "plan_cas_integrity", "ok": bool(registry.get_bytes(plan_sha))},
                {"check": "temporal_embargo_deterministic_replay", "ok": bool(within), "reported": raw_best_rmse, "replayed": rep_rmse, "abs_diff": abs_diff},
                {"check": "conformal_trace_sha256_match", "ok": bool(trace_ok)},
            ]
            all_ok = all(bool(c["ok"]) for c in checks)
            receipt = make_verification_receipt(
                receipt_id=f"ts:{plan_sha[:12]}:{best_model}",
                spec=replay_spec,
                candidate_id=best_model,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=plan_sha,
                verifier_id="timeseries-replay-verifier-v8",
                verifier_version="1.0.0",
                verdict="VERIFIED" if all_ok else "REJECTED",
                reported_metric=raw_best_rmse,
                replayed_metric=rep_rmse,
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
            store.register_dataset(DatasetSpec(dataset_id, "timeseries-v1", (len(clean_y), 1 + len(contract.exogenous_names)), "float64", (contract.target_name,) + contract.exogenous_names, ds_sha))
            store.record_experiment(f"{run_id}:{best_model}", dataset_id, best_model, "rmse", raw_best_rmse, 0, {"horizon": H, "gap": gap, "mase": model_metrics[best_model]["mase"], "coverage": conformal["empirical_coverage"], "verification_status": ver_status})
            rep_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "dataset_sha256": ds_sha,
                "plan_artifact_sha256": plan_sha,
                "contract": contract.to_dict(),
                "best_model": best_model,
                "imputed_count": n_imp,
                "model_metrics": model_metrics,
                "conformal_intervals": conformal,
                "anomaly_summary": anom_summary,
                "resource_report": mem_rep,
                "verification_status": ver_status,
                "verification_reason": ver_reason,
                "replay_spec": replay_spec.to_dict(),
                "verification_receipt": receipt_dict,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
            ledger.append(
                f"{run_id}:done",
                "TIMESERIES_DISCOVERY_COMPLETED",
                {
                    "report_sha256": rep_sha,
                    "plan_artifact_sha256": plan_sha,
                    "best_model": best_model,
                    "verification_status": ver_status,
                    "spec_sha256": replay_spec.spec_sha256(),
                    "receipt_sha256": receipt.receipt_sha256 if receipt is not None else None,
                },
                actor="amde_v8.time_series_pack",
            )
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return TimeSeriesRunReport(
            run_id=run_id,
            status="COMPLETED",
            best_model=best_model,
            imputed_count=n_imp,
            model_metrics=model_metrics,
            conformal_intervals=conformal,
            anomaly_summary=anom_summary,
            resource_report=mem_rep,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            verification_status=ver_status,
            verification_reason=ver_reason,
            replay_spec=replay_spec.to_dict(),
            verification_receipt=receipt_dict,
        )


__all__ = [
    "ConformalIntervalStep",
    "SUPPORTED_CALIBRATION_POLICIES",
    "TemporalTaskContract",
    "TimeSeriesDiscoveryWorkflow",
    "TimeSeriesRunReport",
    "causal_impute_series",
    "conformal_quantile",
    "detect_causal_anomalies",
    "forecast_drift",
    "forecast_exog_lag_ridge",
    "forecast_tree_lag_gbdt",
    "online_conformal_calibrate",
    "pinball_loss",
]
