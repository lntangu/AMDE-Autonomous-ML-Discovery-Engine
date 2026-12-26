"""Priority 1 — Adaptive Conformal Inference (ACI) Rolling-Origin Benchmark.

Preserves `evidence/external_timeseries_benchmark_v1.json` untouched.
Compares `split_conformal`, `rolling_conformal`, `aci`, and `aci_scaled` under identical
rolling-origin predictions on:
1. All 4 original real OpenML ordered series (`dailybike:45102`, `realAdExchange3:43060`,
   `SKdailyCOVID19:42770`, `wingstop_stock_prices:42682`).
2. Controlled synthetic abrupt-shift & gradual-drift stress series.
3. Sensitivity grid over `gamma` and `rolling_window`, plus delayed feedback (`delay=7`).
4. Optional additional independent real OpenML series if cleanly licensed & ordered.

Outputs `evidence/external_timeseries_aci_benchmark_v2.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import time
import tracemalloc

import numpy as np
import openml
import pandas as pd

from amde_v8.modalities.timeseries import (
    _error_metrics,
    forecast_holt_linear,
    forecast_lag_ridge,
    forecast_moving_average,
    forecast_naive,
    forecast_seasonal_naive,
)
from amde_v8.time_series_pack import (
    causal_impute_series,
    forecast_drift,
    online_conformal_calibrate,
)

CACHE_DIR = Path("/tmp/amde_openml_cache")
openml.config.set_root_cache_directory(str(CACHE_DIR))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_openml_series(did: int, y_hint: str, max_len: int = 800) -> tuple[list[float], dict]:
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
    meta = {
        "did": did,
        "source": f"openml:{did}",
        "licence": getattr(ds, "licence", None),
        "citation": (getattr(ds, "citation", None) or "")[:240],
    }
    Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
    dt_col = next((c for c in Xdf.columns if any(tok in c.lower() for tok in ("date", "timestamp", "time", "dteday"))), None)
    if dt_col is not None:
        parsed = pd.to_datetime(Xdf[dt_col], errors="coerce")
        if parsed.notna().sum() >= 0.8 * len(Xdf):
            Xdf = Xdf.assign(_sort_dt=parsed).sort_values("_sort_dt").drop(columns=["_sort_dt"]).reset_index(drop=True)
            meta["sorted_by_column"] = str(dt_col)
    cols_l = {c.lower(): c for c in Xdf.columns}
    y_col = cols_l.get(y_hint.lower())
    if y_col is None:
        num_cols = [c for c in Xdf.columns if pd.api.types.is_numeric_dtype(Xdf[c])]
        y_col = num_cols[-1]
    meta["target_column"] = str(y_col)
    y_raw = pd.to_numeric(Xdf[y_col], errors="coerce").to_numpy(dtype=np.float64)
    if len(y_raw) > max_len:
        y_raw = y_raw[-max_len:]
    first_ok = next((i for i, v in enumerate(y_raw) if np.isfinite(v)), 0)
    y_raw = y_raw[first_ok:]
    clean, n_imp = causal_impute_series(y_raw.tolist(), policy="ffill_causal")
    meta["n_steps"] = len(clean)
    meta["imputed_count"] = n_imp
    meta["sha256"] = _sha(np.asarray(clean, dtype=np.float64).tobytes())
    return clean, meta


def _eval_series_all_policies(
    name: str,
    y: list[float],
    meta: dict,
    *,
    horizon: int,
    season: int,
    ctx: int,
    gap: int = 1,
    alpha: float = 0.10,
) -> dict:
    lags = min(6, max(2, ctx // 3))
    origins = list(range(ctx, len(y) - gap - horizon + 1, horizon))
    if len(origins) < 12:
        origins = list(range(ctx, len(y) - gap - horizon + 1, max(1, horizon // 2)))
    split_idx = max(4, len(origins) // 3)
    cal_origins = origins[:split_idx]
    eval_origins = origins[split_idx:]

    model_fns = {
        "naive": lambda tr: forecast_naive(tr, horizon),
        "drift": lambda tr: forecast_drift(tr, horizon),
        "seasonal_naive": lambda tr: forecast_seasonal_naive(tr, horizon, season),
        "moving_average": lambda tr: forecast_moving_average(tr, horizon, 4),
        "holt_linear": lambda tr: forecast_holt_linear(tr, horizon),
        "lag_ridge": lambda tr: forecast_lag_ridge(tr, horizon, lags=lags),
    }

    cal_trues = [y[s + gap : s + gap + horizon] for s in cal_origins]
    cal_preds = {m: [fn(y[:s]) for s in cal_origins] for m, fn in model_fns.items()}
    naive_scale = sum(abs(y[i] - y[i - 1]) for i in range(1, ctx)) / max(1, ctx - 1)
    flat_cal = [v for r in cal_trues for v in r]
    cal_scores = {m: _error_metrics(flat_cal, [v for r in cal_preds[m] for v in r], naive_scale) for m in model_fns}
    best_model = min(model_fns, key=lambda m: (cal_scores[m]["rmse"], cal_scores[m]["mae"]))

    ev_trues = [y[s + gap : s + gap + horizon] for s in eval_origins]
    ev_preds_best = [model_fns[best_model](y[:s]) for s in eval_origins]
    flat_ev = [v for r in ev_trues for v in r]
    point_metrics = _error_metrics(flat_ev, [v for r in ev_preds_best for v in r], naive_scale)
    cal_abs_by_h = [[abs(cal_trues[i][h] - cal_preds[best_model][i][h]) for i in range(len(cal_origins))] for h in range(horizon)]

    # 1. Main policy comparison (identical point predictions!)
    configs = [
        ("split_conformal", "split_conformal", 0.05, 40, 0),
        ("rolling_conformal_w40", "rolling_conformal", 0.05, 40, 0),
        ("aci_g0.05_w40", "aci", 0.05, 40, 0),
        ("aci_scaled_g0.05_w40", "aci_scaled", 0.05, 40, 0),
        ("aci_scaled_g0.05_w40_delay7", "aci_scaled", 0.05, 40, 7),
    ]
    comparisons: dict[str, dict] = {}
    for label, policy, gamma, win, delay in configs:
        tracemalloc.start()
        t0 = time.perf_counter()
        res = online_conformal_calibrate(
            cal_abs_by_h,
            eval_origins,
            ev_preds_best,
            ev_trues,
            horizon=horizon,
            gap=gap,
            alpha=alpha,
            policy=policy,
            gamma=gamma,
            rolling_window=win,
            feedback_delay=delay,
        )
        el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        res["runtime_ms"] = el_ms
        res["peak_tracemalloc_mb"] = round(peak / (1024.0 * 1024.0), 3)
        comparisons[label] = res

    # 2. Compact sensitivity grid for aci and aci_scaled (gamma x rolling_window)
    sensitivity: list[dict] = []
    for policy in ("aci", "aci_scaled"):
        for gamma in (0.005, 0.02, 0.05, 0.10):
            for win in (20, 40, 80):
                r = online_conformal_calibrate(
                    cal_abs_by_h,
                    eval_origins,
                    ev_preds_best,
                    ev_trues,
                    horizon=horizon,
                    gap=gap,
                    alpha=alpha,
                    policy=policy,
                    gamma=gamma,
                    rolling_window=win,
                    feedback_delay=0,
                )
                sensitivity.append(
                    {
                        "policy": policy,
                        "gamma": gamma,
                        "rolling_window": win,
                        "empirical_coverage": r["empirical_coverage"],
                        "coverage_gap_pp": r["coverage_gap_pp"],
                        "mean_interval_width": r["mean_interval_width"],
                        "mean_winkler_score": r["mean_winkler_score"],
                        "adaptation_delay_origins": r["adaptation_delay_origins"],
                        "alpha_clip_hits_low": r["alpha_clip_hits_low"],
                    }
                )

    return {
        "name": name,
        **meta,
        "horizon": horizon,
        "season": season,
        "context_window": ctx,
        "gap": gap,
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "n_cal_origins": len(cal_origins),
        "n_eval_origins": len(eval_origins),
        "selected_model_on_cal": best_model,
        "point_metrics_eval": point_metrics,
        "comparisons": comparisons,
        "sensitivity_grid": sensitivity,
    }


def main() -> int:
    # Original 4 real OpenML series (extended up to 800 steps where available for longer online trajectories)
    real_specs = [
        (45102, "dailybike", "cnt", 7, 7, 60),
        (43060, "realAdExchange3", "value", 6, 12, 80),
        (42770, "SKdailyCOVID19", "daily_confirmed", 7, 7, 35),
        (42682, "wingstop_stock_prices", "Close", 5, 5, 60),
    ]
    results_real: list[dict] = []
    for did, name, y_hint, h, season, ctx in real_specs:
        try:
            y, meta = _load_openml_series(did, y_hint, max_len=800)
            results_real.append(_eval_series_all_policies(name, y, meta, horizon=h, season=season, ctx=ctx))
            print("REAL_OK", name, "n=", meta["n_steps"], {k: v["empirical_coverage"] for k, v in results_real[-1]["comparisons"].items()})
        except Exception as exc:
            results_real.append({"name": name, "did": did, "status": f"ERROR:{type(exc).__name__}:{str(exc)[:160]}"})
            print("REAL_ERR", name, exc)

    # Also test same exact original 400-step slice as v1 for apples-to-apples delta vs v1!
    results_real_400: list[dict] = []
    for did, name, y_hint, h, season, ctx in real_specs:
        try:
            y, meta = _load_openml_series(did, y_hint, max_len=400)
            results_real_400.append(_eval_series_all_policies(f"{name}_400", y, meta, horizon=h, season=season, ctx=ctx))
            print("REAL400_OK", name, {k: (v["empirical_coverage"], v["mean_winkler_score"]) for k, v in results_real_400[-1]["comparisons"].items()})
        except Exception as exc:
            results_real_400.append({"name": f"{name}_400", "did": did, "status": f"ERROR:{type(exc).__name__}:{str(exc)[:160]}"})

    # Controlled synthetic stress suites (abrupt mean/variance shift + gradual volatility drift)
    rng = np.random.default_rng(2026)
    abrupt = [10.0 + (0.6 * rng.standard_normal() if t < 200 else 6.0 + 3.0 * rng.standard_normal()) for t in range(520)]
    drift = [10.0 + 0.04 * t + (0.4 + 0.012 * t) * rng.standard_normal() for t in range(520)]
    stress = [
        _eval_series_all_policies("synthetic_abrupt_shift", abrupt, {"source": "synthetic:seed2026", "licence": "generated"}, horizon=4, season=7, ctx=40),
        _eval_series_all_policies("synthetic_gradual_drift", drift, {"source": "synthetic:seed2026", "licence": "generated"}, horizon=4, season=7, ctx=40),
    ]
    for s in stress:
        print("STRESS_OK", s["name"], {k: (v["empirical_coverage"], v["mean_winkler_score"]) for k, v in s["comparisons"].items()})

    out = {
        "schema": "amde-v8-external-timeseries-aci-benchmark/2.0.0",
        "preserves_historical": "evidence/external_timeseries_benchmark_v1.json",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "nominal_coverage": 0.90,
        "alpha": 0.10,
        "real_datasets_up_to_800": results_real,
        "real_datasets_400_matched": results_real_400,
        "synthetic_stress_suites": stress,
        "qualification_decision": "HELD_AT_INTEGRATION_TESTED_PENDING_REVIEW",
    }
    Path("evidence/external_timeseries_aci_benchmark_v2.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE evidence/external_timeseries_aci_benchmark_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
