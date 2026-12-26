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

from dataclasses import asdict, dataclass
import math
from pathlib import Path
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
        if self.horizon < 1 or self.context_window < 4 or self.gap < 0:
            raise ValidationError("Invalid horizon/context_window/gap in TemporalTaskContract")
        if not (0.01 <= self.alpha <= 0.50):
            raise ValidationError("alpha must be in [0.01, 0.50]")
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


def forecast_tree_lag_gbdt(train_y: Sequence[float], horizon: int, *, lags: int = 6) -> list[float] | None:
    """Optional lazy sklearn HistGradientBoosting recursive lag forecaster (returns None if unavailable)."""
    if len(train_y) <= lags + 8:
        return None
    try:
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor
    except (ImportError, OSError):
        return None
    X_rows = [[float(train_y[t - j - 1]) for j in range(lags)] for t in range(lags, len(train_y))]
    y_rows = [float(train_y[t]) for t in range(lags, len(train_y))]
    est = HistGradientBoostingRegressor(max_iter=40, max_depth=4, random_state=42)
    est.fit(np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.float64))
    hist = [float(v) for v in train_y]
    preds: list[float] = []
    for _ in range(horizon):
        feat = np.asarray([[hist[-j - 1] for j in range(lags)]], dtype=np.float64)
        yhat = float(est.predict(feat)[0])
        preds.append(yhat)
        hist.append(yhat)
    return preds


def pinball_loss(y_true: Sequence[float], q_pred: Sequence[float], q: float) -> float:
    if not y_true or len(y_true) != len(q_pred):
        raise ValidationError("Invalid inputs to pinball_loss")
    acc = 0.0
    for y, p in zip(y_true, q_pred, strict=True):
        diff = float(y) - float(p)
        acc += max(q * diff, (q - 1.0) * diff)
    return acc / len(y_true)


def conformal_quantile(abs_residuals: Sequence[float], alpha: float) -> float:
    """Exact finite-sample split-conformal quantile at rank ceil((n+1)*(1-alpha))."""
    if not abs_residuals:
        return 0.0
    vals = sorted(abs(float(r)) for r in abs_residuals)
    n = len(vals)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, rank - 1))
    return float(vals[idx])


def detect_causal_anomalies(
    series: Sequence[float],
    *,
    window: int = 12,
    z_threshold: float = 3.5,
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Strictly causal rolling-median/MAD anomaly detector (uses ONLY indices < t)."""
    if window < 4 or z_threshold <= 0:
        raise ValidationError("window must be >= 4 and z_threshold > 0")
    if labels is not None and len(labels) != len(series):
        raise ValidationError("labels length must match series length")
    flags: list[int] = [0] * len(series)
    scores: list[float] = [0.0] * len(series)
    for t in range(window, len(series)):
        hist = sorted(float(series[i]) for i in range(t - window, t))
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
            z = 0.0 if abs(float(series[t]) - med) < 1e-12 else z_threshold + 1.0
        else:
            z = abs(float(series[t]) - med) / scale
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
        run_id: str = "ts-run-001",
        dataset_id: str = "timeseries_dataset",
    ) -> TimeSeriesRunReport:
        clean_y, n_imp = causal_impute_series(series, policy=contract.missing_policy)
        contract.validate(len(clean_y))
        if exogenous is not None and len(exogenous) != len(clean_y):
            raise ValidationError("exogenous length must match series length")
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

        model_fns: dict[str, Any] = {
            "naive": lambda tr, ex_tr, ex_fu: forecast_naive(tr, H),
            "drift": lambda tr, ex_tr, ex_fu: forecast_drift(tr, H),
            "seasonal_naive": lambda tr, ex_tr, ex_fu: forecast_seasonal_naive(tr, H, contract.season),
            "moving_average": lambda tr, ex_tr, ex_fu: forecast_moving_average(tr, H, 4),
            "holt_linear": lambda tr, ex_tr, ex_fu: forecast_holt_linear(tr, H),
            "lag_ridge": lambda tr, ex_tr, ex_fu: forecast_lag_ridge(tr, H, lags=lags),
        }
        if exogenous is not None:
            model_fns["exog_lag_ridge"] = lambda tr, ex_tr, ex_fu: forecast_exog_lag_ridge(tr, ex_tr, ex_fu, H, lags=lags)
        if enable_tree_lag:
            model_fns["tree_lag_gbdt"] = lambda tr, ex_tr, ex_fu: forecast_tree_lag_gbdt(tr, H, lags=lags)

        # Split origins chronologically: first half -> model selection & conformal calibration;
        # second half -> untouched temporal test evaluation of point & interval metrics!
        split_idx = max(1, len(origins) // 2)
        cal_origins = origins[:split_idx]
        eval_origins = origins[split_idx:] if split_idx < len(origins) else origins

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

        # Horizon-specific split-conformal quantiles calibrated strictly on cal_origins.
        q_by_h = [
            conformal_quantile([abs(cal_trues[i][h] - cal_preds[best_model][i][h]) for i in range(len(cal_origins))], contract.alpha)
            for h in range(H)
        ]

        # Untouched chronological test evaluation of all models + conformal intervals of best_model.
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

        flat_ev_true = [v for row in eval_trues for v in row]
        model_metrics = {m: _error_metrics(flat_ev_true, [v for row in eval_preds[m] for v in row], naive_scale) for m in active_models}
        lows: list[float] = []
        highs: list[float] = []
        covered = 0
        for i in range(len(eval_origins)):
            for h in range(H):
                pt = eval_preds[best_model][i][h]
                lo = pt - q_by_h[h]
                hi = pt + q_by_h[h]
                lows.append(lo)
                highs.append(hi)
                if lo <= eval_trues[i][h] <= hi:
                    covered += 1
        n_ev_pts = max(1, len(flat_ev_true))
        conformal = {
            "method": "horizon_specific_split_conformal",
            "alpha": contract.alpha,
            "nominal_coverage": round(1.0 - contract.alpha, 4),
            "empirical_coverage": round(covered / n_ev_pts, 6),
            "mean_interval_width": round(sum(hi - lo for lo, hi in zip(lows, highs, strict=True)) / n_ev_pts, 6),
            "pinball_loss_lower": round(pinball_loss(flat_ev_true, lows, contract.alpha / 2.0), 6),
            "pinball_loss_upper": round(pinball_loss(flat_ev_true, highs, 1.0 - contract.alpha / 2.0), 6),
            "q_by_horizon": [round(q, 6) for q in q_by_h],
            "calibration_origins": len(cal_origins),
            "eval_origins": len(eval_origins),
            "gap_embargo": gap,
            "note": "Chronological split-conformal coverage assumes approximate local exchangeability of residuals; monitor drift under non-stationarity.",
        }

        anom = detect_causal_anomalies(clean_y, window=min(12, max(4, min_tr // 2)), labels=anomaly_labels)
        anom_summary = {k: v for k, v in anom.items() if k not in ("flags", "scores")}
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        ds_sha = sha256_bytes(strict_json_dumps({"y": clean_y, "exog": exogenous, "contract": contract.to_dict()}).encode("utf-8"))

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "timeseries-v1", (len(clean_y), 1 + len(contract.exogenous_names)), "float64", (contract.target_name,) + contract.exogenous_names, ds_sha))
            store.record_experiment(f"{run_id}:{best_model}", dataset_id, best_model, "rmse", model_metrics[best_model]["rmse"], 0, {"horizon": H, "gap": gap, "mase": model_metrics[best_model]["mase"], "coverage": conformal["empirical_coverage"]})
            rep_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "dataset_sha256": ds_sha,
                "contract": contract.to_dict(),
                "best_model": best_model,
                "imputed_count": n_imp,
                "model_metrics": model_metrics,
                "conformal_intervals": conformal,
                "anomaly_summary": anom_summary,
                "resource_report": mem_rep,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
            ledger.append(f"{run_id}:done", "TIMESERIES_DISCOVERY_COMPLETED", {"report_sha256": rep_sha, "best_model": best_model}, actor="amde_v8.time_series_pack")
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
        )


__all__ = [
    "TemporalTaskContract",
    "TimeSeriesDiscoveryWorkflow",
    "TimeSeriesRunReport",
    "causal_impute_series",
    "conformal_quantile",
    "detect_causal_anomalies",
    "forecast_drift",
    "forecast_exog_lag_ridge",
    "forecast_tree_lag_gbdt",
    "pinball_loss",
]
