"""Phase AI.5: Time-Series Forecasting, Temporal CV & Change-Point Detection.

Zero future leakage: all backtests use strict expanding-window temporal splits.
Baselines & forecasters: Naive, SeasonalNaive, MovingAverage, HoltLinear (ETS), LagRidge.
"""

from __future__ import annotations

import math
from typing import Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import ModalityResult


def forecast_naive(train: Sequence[float], horizon: int) -> list[float]:
    if not train or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_naive requires non-empty train and integer horizon >= 1")
    if isinstance(train[-1], bool) or not math.isfinite(float(train[-1])):
        raise ValidationError("forecast_naive requires finite non-bool last observation")
    return [float(train[-1])] * horizon


def forecast_seasonal_naive(train: Sequence[float], horizon: int, season: int) -> list[float]:
    if isinstance(season, bool) or not isinstance(season, int):
        raise ValidationError("season must be a non-bool integer")
    if season < 1 or len(train) < season:
        return forecast_naive(train, horizon)
    tail = [float(x) for x in train[-season:]]
    if any(isinstance(x, bool) for x in train[-season:]) or any(not math.isfinite(x) for x in tail):
        raise ValidationError("forecast_seasonal_naive requires finite non-bool values")
    return [tail[i % season] for i in range(horizon)]


def forecast_moving_average(train: Sequence[float], horizon: int, window: int = 4) -> list[float]:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_moving_average requires integer horizon >= 1")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValidationError("forecast_moving_average requires integer window >= 1")
    w = min(len(train), window)
    if w == 0 or any(isinstance(x, bool) or not math.isfinite(float(x)) for x in train[-w:]):
        raise ValidationError("forecast_moving_average requires non-empty finite non-bool window")
    val = sum(float(x) for x in train[-w:]) / w
    return [val] * horizon


def forecast_holt_linear(train: Sequence[float], horizon: int, *, alpha: float = 0.4, beta: float = 0.15) -> list[float]:
    if not train or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_holt_linear requires non-empty train and integer horizon >= 1")
    if any(isinstance(x, bool) or not math.isfinite(float(x)) for x in train):
        raise ValidationError("forecast_holt_linear requires finite non-bool train values")
    if (
        isinstance(alpha, bool)
        or isinstance(beta, bool)
        or not (math.isfinite(float(alpha)) and math.isfinite(float(beta)))
        or not (0.0 <= float(alpha) <= 1.0 and 0.0 <= float(beta) <= 1.0)
    ):
        raise ValidationError("alpha and beta must be finite in [0, 1]")
    if len(train) < 2:
        return forecast_naive(train, horizon)
    level = float(train[0])
    trend = float(train[1]) - float(train[0])
    for y in train[1:]:
        yv = float(y)
        prev_level = level
        level = alpha * yv + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
    return [level + (h + 1) * trend for h in range(horizon)]


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """Tiny Gaussian elimination with partial pivoting for lag-ridge (stdlib only)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        if abs(mat[col][col]) < 1e-12:
            continue
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r != col:
                fac = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def forecast_lag_ridge(train: Sequence[float], horizon: int, *, lags: int = 4, alpha: float = 1e-2) -> list[float]:
    if not train or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("forecast_lag_ridge requires non-empty train and integer horizon >= 1")
    if any(isinstance(x, bool) or not math.isfinite(float(x)) for x in train):
        raise ValidationError("forecast_lag_ridge requires finite non-bool train values")
    if isinstance(lags, bool) or not isinstance(lags, int) or lags < 1:
        raise ValidationError("lags must be an integer >= 1")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValidationError("alpha must be finite and >= 0")
    if len(train) <= lags + 2:
        return forecast_holt_linear(train, horizon)
    d = lags + 1  # bias term
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for t in range(lags, len(train)):
        x = [float(train[t - k - 1]) for k in range(lags)] + [1.0]
        y = float(train[t])
        for i in range(d):
            xty[i] += x[i] * y
            for j in range(d):
                xtx[i][j] += x[i] * x[j]
    for i in range(lags):
        xtx[i][i] += alpha
    w = _solve_linear_system(xtx, xty)
    hist = [float(v) for v in train]
    preds: list[float] = []
    for _ in range(horizon):
        x = [hist[-k - 1] for k in range(lags)] + [1.0]
        yhat = sum(wj * xj for wj, xj in zip(w, x, strict=True))
        preds.append(yhat)
        hist.append(yhat)
    return preds


def _error_metrics(y_true: Sequence[float], y_pred: Sequence[float], naive_scale: float) -> dict[str, float]:
    n = len(y_true)
    abs_err = [abs(a - b) for a, b in zip(y_true, y_pred, strict=True)]
    sq_err = [(a - b) ** 2 for a, b in zip(y_true, y_pred, strict=True)]
    mae = sum(abs_err) / n
    rmse = math.sqrt(sum(sq_err) / n)
    smape = sum(2.0 * abs(a - b) / (abs(a) + abs(b) + 1e-12) for a, b in zip(y_true, y_pred, strict=True)) / n * 100.0
    mase = mae / naive_scale if naive_scale > 1e-12 else math.inf
    return {"mae": round(mae, 6), "rmse": round(rmse, 6), "smape": round(smape, 4), "mase": round(mase, 6)}


def evaluate_temporal_cv(
    series: Sequence[float],
    *,
    horizon: int = 4,
    min_train: int = 16,
    season: int = 7,
) -> ModalityResult:
    """Expanding-window temporal CV comparing Naive, SeasonalNaive, MA, Holt, and LagRidge."""
    if len(series) < min_train + horizon:
        raise ValidationError(f"Series length {len(series)} < min_train + horizon ({min_train + horizon})")
    models = {
        "naive": lambda tr: forecast_naive(tr, horizon),
        "seasonal_naive": lambda tr: forecast_seasonal_naive(tr, horizon, season),
        "moving_average": lambda tr: forecast_moving_average(tr, horizon, 4),
        "holt_linear": lambda tr: forecast_holt_linear(tr, horizon),
        "lag_ridge": lambda tr: forecast_lag_ridge(tr, horizon, lags=min(6, max(2, min_train // 3))),
    }
    agg_true: list[float] = []
    agg_preds: dict[str, list[float]] = {k: [] for k in models}
    for split in range(min_train, len(series) - horizon + 1, horizon):
        tr = series[:split]
        te = series[split : split + horizon]
        agg_true.extend(te)
        for name, fn in models.items():
            agg_preds[name].extend(fn(tr))
    naive_scale = sum(abs(series[i] - series[i - 1]) for i in range(1, min_train)) / max(1, min_train - 1)
    model_metrics = {name: _error_metrics(agg_true, ps, naive_scale) for name, ps in agg_preds.items()}
    best_name = min(model_metrics, key=lambda k: model_metrics[k]["rmse"])
    # Residual interval estimate from best model
    resids = sorted(abs(a - b) for a, b in zip(agg_true, agg_preds[best_name], strict=True))
    q90 = resids[min(len(resids) - 1, int(0.9 * len(resids)))]
    return ModalityResult(
        "time_series",
        "forecasting",
        f"amde.v8.ts_temporal_cv:{best_name}",
        {
            "best_model": best_name,
            "horizon": horizon,
            "n_points_evaluated": len(agg_true),
            "residual_abs_q90": round(q90, 6),
            "models": model_metrics,
        },
        agg_preds[best_name],
        1,
    )


def detect_change_points(series: Sequence[float], *, threshold_sigma: float = 3.0) -> list[int]:
    """Two-sided CUSUM mean-shift detector."""
    if len(series) < 6:
        return []
    mu = sum(series) / len(series)
    sd = math.sqrt(sum((x - mu) ** 2 for x in series) / len(series))
    if sd < 1e-12:
        return []
    k = 0.5 * sd
    h = threshold_sigma * sd
    gp = 0.0
    gn = 0.0
    cps: list[int] = []
    for i, x in enumerate(series):
        gp = max(0.0, gp + (x - mu - k))
        gn = max(0.0, gn - (x - mu + k))
        if gp > h or gn > h:
            cps.append(i)
            gp = 0.0
            gn = 0.0
    return cps


__all__ = [
    "detect_change_points",
    "evaluate_temporal_cv",
    "forecast_holt_linear",
    "forecast_lag_ridge",
    "forecast_moving_average",
    "forecast_naive",
    "forecast_seasonal_naive",
]
