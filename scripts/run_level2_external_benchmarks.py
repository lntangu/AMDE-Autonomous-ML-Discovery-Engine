"""Real external domain benchmarks: Time-Series, Ranking/Recommendation & Survival v2 ext.

Preserves all previous evidence JSONs untouched (`external_survival_benchmark_v1.json`,
`v711_vs_v8_breakthrough_bench_v2.json`, etc.). Records exact licenses, citations,
SHA-256 digests, censoring/group/temporal isolation, latency, memory, and failures.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
import tracemalloc

import numpy as np
import openml
import pandas as pd

from amde_v8.ranking import HybridRecommender, RankingDiscoveryWorkflow, evaluate_query_groups
from amde_v8.survival import SurvivalDiscoveryWorkflow
from amde_v8.time_series_pack import TemporalTaskContract, TimeSeriesDiscoveryWorkflow

CACHE_DIR = Path("/tmp/amde_openml_cache")
openml.config.set_root_cache_directory(str(CACHE_DIR))


def _sha_obj(obj_bytes: bytes) -> str:
    return hashlib.sha256(obj_bytes).hexdigest()


def _bench_timeseries() -> list[dict]:
    specs = [
        (45102, "dailybike", "cnt", 7, 7, 60, "daily"),
        (43060, "realAdExchange3", "value", 6, 12, 80, "hourly_irregular"),
        (42770, "SKdailyCOVID19", "daily_confirmed", 7, 7, 35, "daily"),
        (42682, "wingstop_stock_prices", "Close", 5, 5, 60, "business_daily"),
    ]
    out: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="amde_ext_ts_") as td:
        for did, label, y_hint, horizon, season, ctx, freq in specs:
            entry: dict = {"did": did, "name": label, "source": f"openml:{did}", "frequency": freq}
            try:
                ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
                entry["licence"] = getattr(ds, "licence", None)
                entry["citation"] = (getattr(ds, "citation", None) or "")[:240]
                Xdf, yser, _, _ = ds.get_data(target=None, dataset_format="dataframe")
                # Sort by date/timestamp column if present!
                dt_col = next((c for c in Xdf.columns if any(tok in c.lower() for tok in ("date", "timestamp", "time", "dteday"))), None)
                if dt_col is not None:
                    parsed = pd.to_datetime(Xdf[dt_col], errors="coerce")
                    if parsed.notna().sum() >= 0.8 * len(Xdf):
                        Xdf = Xdf.assign(_sort_dt=parsed).sort_values("_sort_dt").drop(columns=["_sort_dt"]).reset_index(drop=True)
                        entry["sorted_by_column"] = str(dt_col)
                cols_l = {c.lower(): c for c in Xdf.columns}
                y_col = cols_l.get(y_hint.lower())
                if y_col is None:
                    # Fallback to last numeric column (explicitly recorded).
                    num_cols = [c for c in Xdf.columns if pd.api.types.is_numeric_dtype(Xdf[c])]
                    y_col = num_cols[-1] if num_cols else None
                if y_col is None:
                    entry["status"] = "SKIPPED_NO_NUMERIC_TARGET"
                    entry["columns"] = list(Xdf.columns)
                    out.append(entry)
                    continue
                y_raw = pd.to_numeric(Xdf[y_col], errors="coerce").to_numpy(dtype=np.float64)
                # Keep at most 400 recent steps so rolling-origin CV stays fast & uniform.
                if len(y_raw) > 400:
                    y_raw = y_raw[-400:]
                missing_count = int(np.sum(~np.isfinite(y_raw)))
                # Trim leading NaNs cleanly (strictly causal — no backfill!).
                first_ok = next((i for i, v in enumerate(y_raw) if np.isfinite(v)), None)
                if first_ok is None or len(y_raw) - first_ok < ctx + 2 + horizon:
                    entry["status"] = "SKIPPED_TOO_SHORT"
                    out.append(entry)
                    continue
                y_raw = y_raw[first_ok:]
                sha = _sha_obj(np.nan_to_num(y_raw, nan=-999999.0).tobytes())
                contract = TemporalTaskContract(
                    target_name=str(y_col),
                    horizon=horizon,
                    context_window=ctx,
                    frequency=freq,
                    season=season,
                    gap=1,
                    alpha=0.10,
                    missing_policy="ffill_causal",
                    time_unit=freq,
                )
                tracemalloc.start()
                t0 = time.perf_counter()
                rep = TimeSeriesDiscoveryWorkflow(Path(td) / label).run(
                    y_raw.tolist(),
                    contract,
                    enable_tree_lag=True,
                    run_id=f"ts-{label}",
                    dataset_id=f"openml_{did}_{label}",
                )
                el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                entry.update(
                    {
                        "status": "EVALUATED",
                        "target_column": str(y_col),
                        "n_steps": int(len(y_raw)),
                        "missing_count_raw": missing_count,
                        "sha256": sha,
                        "best_model": rep.best_model,
                        "model_metrics": rep.model_metrics,
                        "conformal_intervals": rep.conformal_intervals,
                        "anomaly_count": rep.anomaly_summary["anomaly_count"],
                        "elapsed_ms": el_ms,
                        "peak_tracemalloc_mb": round(peak / (1024.0 * 1024.0), 2),
                        "ledger_head_seq": rep.ledger_head_seq,
                    }
                )
            except Exception as exc:
                entry["status"] = f"ERROR:{type(exc).__name__}:{str(exc)[:180]}"
            out.append(entry)
    return out


def _bench_ranking() -> dict:
    entry: dict = {"did": 45734, "name": "sushi", "source": "openml:45734"}
    try:
        ds = openml.datasets.get_dataset(45734, download_data=True, download_qualities=False)
        entry["licence"] = getattr(ds, "licence", None)
        entry["citation"] = (getattr(ds, "citation", None) or "")[:240]
        Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
        entry["raw_shape"] = [int(Xdf.shape[0]), int(Xdf.shape[1])]
        entry["columns_sample"] = list(Xdf.columns[:20])
        sha = _sha_obj(pd.util.hash_pandas_object(Xdf.head(500), index=False).to_numpy().tobytes())
        entry["sample_sha256"] = sha
        # Extract user-item preference matrix from binary/numeric sushi indicator/rank columns if present.
        rank_cols = [c for c in Xdf.columns if c.lower().startswith(("rank", "sushi", "pref", "item", "target")) or "score" in c.lower()]
        num_df = Xdf.select_dtypes(include=["number"])
        entry["n_numeric_cols"] = int(num_df.shape[1])
        entry["rank_cols_sample"] = rank_cols[:15]
        # Convert real SUSHI user rows into query-group ranking instances (200 users x 10 items = 2000 rows max).
        arr = num_df.to_numpy(dtype=np.float64)
        if arr.shape[1] >= 12 and arr.shape[0] >= 100:
            # Build explicit user-item ranking pairs from first 10 item-preference cols vs remaining user/item cols.
            item_mat = arr[:200, :10]
            # Check if values encode rankings or ratings
            valid_item = np.all(np.isfinite(item_mat), axis=1)
            item_mat = item_mat[valid_item][:120]
            user_feats = arr[:200, 10:18][valid_item][:120]
            user_feats = np.nan_to_num(user_feats, nan=0.0)
            # Item one-hot + interaction with first 4 user features => real preference-prediction ranking task
            rows_x, rels, qids, inter = [], [], [], []
            n_u = len(item_mat)
            eye10 = np.eye(10, dtype=np.float64)
            # Test cold-start by withholding last 20 users from HybridRecommender collaborative matrix
            for u in range(n_u):
                vals = item_mat[u]
                # Map ordinal preferences into higher-is-better graded relevance [0..3]
                vmax, vmin = float(np.max(vals)), float(np.min(vals))
                span = max(1e-9, vmax - vmin)
                for it in range(10):
                    rel = round(3.0 * (float(vals[it]) - vmin) / span, 3)
                    feat = np.concatenate([eye10[it], user_feats[u, :4] * (it + 1) / 10.0])
                    rows_x.append(feat)
                    rels.append(rel)
                    qids.append(f"u{u}")
                    if u < n_u - 20 and it < 8:
                        inter.append((f"u{u}", f"i{it}", rel))
            with tempfile.TemporaryDirectory(prefix="amde_ext_rk_") as td:
                t0 = time.perf_counter()
                rep = RankingDiscoveryWorkflow(Path(td) / "sushi").run(
                    np.asarray(rows_x, dtype=np.float64),
                    rels,
                    qids,
                    k=5,
                    n_splits=4,
                    run_id="sushi-ltr",
                    dataset_id="openml_45734_sushi",
                    seed=42,
                )
                el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Warm vs cold-start evaluation for HybridRecommender (items i8, i9 and last 20 users are unseen!)
            item_feats = {f"i{it}": eye10[it].tolist() for it in range(10)}
            rec = HybridRecommender(rank=4, content_alpha=0.25).fit(inter, item_features=item_feats)
            warm_pairs = [(f"u{u}", f"i{it}") for u in range(n_u - 20) for it in (6, 7)]
            cold_item_pairs = [(f"u{u}", f"i{it}") for u in range(n_u - 20) for it in (8, 9)]
            cold_user_pairs = [(f"u{u}", f"i{it}") for u in range(n_u - 20, n_u) for it in range(10)]
            w_out = rec.predict_pairs(warm_pairs)
            ci_out = rec.predict_pairs(cold_item_pairs)
            cu_out = rec.predict_pairs(cold_user_pairs)
            entry.update(
                {
                    "status": "EVALUATED_PROXY_SCHEMA_NOTE",
                    "schema_note": "Used first 10 numeric columns as item preference/indicator matrix + next 8 as user attributes; inspect raw SUSHI schema before interpreting as canonical Kamishima item-ranking benchmark.",
                    "n_users_evaluated": n_u,
                    "selected_model": rep.selected_model,
                    "cv_metrics": rep.cv_metrics,
                    "elapsed_ms": el_ms,
                    "recommender_cold_start": {
                        "warm_cold_count": w_out["cold_start_count"],
                        "cold_item_count": ci_out["cold_start_count"],
                        "cold_user_count": cu_out["cold_start_count"],
                    },
                    "cold_user_ndcg@5": evaluate_query_groups(
                        [u for u, _ in cold_user_pairs],
                        [round(3.0 * (float(item_mat[int(u[1:]), int(it[1:])]) - float(item_mat[int(u[1:])].min())) / max(1e-9, float(item_mat[int(u[1:])].max() - item_mat[int(u[1:])].min())), 3) for u, it in cold_user_pairs],
                        cu_out["scores"],
                        k=5,
                    )["ndcg@5"],
                }
            )
        else:
            entry["status"] = "SKIPPED_INSUFFICIENT_NUMERIC_COLS"
    except Exception as exc:
        entry["status"] = f"ERROR:{type(exc).__name__}:{str(exc)[:180]}"
    return entry


def _bench_survival_extra() -> list[dict]:
    specs = [
        (46163, "mgus", "time", "status", ()),
        (524, "pbc", "number_of_days", "status", ("case_number",)),
        (46130, "aids.id", "time", "status", ()),
        (553, "kidney", "time", "status", ("patient", "frailty")),
    ]
    out: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="amde_ext_surv2_") as td:
        for did, label, t_hint, s_hint, drop_cols in specs:
            entry: dict = {"did": did, "name": label, "source": f"openml:{did}", "medical_validity_claim": False, "dropped_leakage_or_id_cols": list(drop_cols)}
            try:
                ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
                entry["licence"] = getattr(ds, "licence", None)
                entry["citation"] = (getattr(ds, "citation", None) or "")[:240]
                Xdf, yser, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
                full = Xdf.copy()
                if yser is not None and ds.default_target_attribute and ds.default_target_attribute not in full.columns:
                    full[ds.default_target_attribute] = yser
                cols_l = {c.lower(): c for c in full.columns}
                t_col = cols_l.get(t_hint.lower())
                s_col = cols_l.get(s_hint.lower())
                if not t_col or not s_col:
                    entry["status"] = "SKIPPED_MISSING_TIME_OR_EVENT_COL"
                    entry["columns"] = list(full.columns)
                    out.append(entry)
                    continue
                t_raw = pd.to_numeric(full[t_col], errors="coerce").to_numpy(dtype=np.float64)
                s_str = full[s_col].astype(str).str.strip().str.lower().to_numpy()
                uniq_s = sorted(set(s_str))
                entry["raw_status_values"] = uniq_s[:10]
                if set(uniq_s) <= {"0", "1", "2", "0.0", "1.0", "2.0"} and ("2" in uniq_s or "2.0" in uniq_s):
                    # Mayo PBC convention: 0=censored, 1=transplant (competing/censored), 2=death event.
                    e_vals = np.where(np.isin(s_str, ["2", "2.0"]), 1, 0)
                    entry["event_encoding_note"] = "competing_status_2_death_vs_0_1_censored"
                else:
                    e_vals = np.where(np.isin(s_str, ["1", "1.0", "true", "dead", "event", "yes"]), 1, np.where(np.isin(s_str, ["0", "0.0", "false", "alive", "censored", "no"]), 0, -1))
                    entry["event_encoding_note"] = "standard_binary_0_censored_1_event"
                valid = np.isfinite(t_raw) & (t_raw > 0) & (e_vals >= 0)
                rm_cols = [c for c in (t_col, s_col) if c in full.columns] + [cols_l[d.lower()] for d in drop_cols if d.lower() in cols_l]
                feat_df = full.drop(columns=list(dict.fromkeys(rm_cols))).loc[valid]
                arrs, fcols = [], []
                for c in feat_df.columns:
                    s = feat_df[c]
                    if pd.api.types.is_numeric_dtype(s):
                        arrs.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
                        fcols.append(str(c))
                    else:
                        codes = pd.Categorical(s).codes.astype(np.float64)
                        codes[codes < 0] = np.nan
                        arrs.append(codes)
                        fcols.append(f"{c}_cat")
                X = np.column_stack(arrs)
                times = t_raw[valid]
                events = e_vals[valid].astype(np.int64)
                entry["n_rows"] = int(len(times))
                entry["n_features"] = int(X.shape[1])
                entry["event_count"] = int(events.sum())
                entry["censoring_rate"] = round(float(1.0 - events.mean()), 4)
                entry["sha256"] = _sha_obj(X.tobytes() + times.tobytes() + events.tobytes())
                reps = []
                for seed in (11, 22, 33):
                    rep = SurvivalDiscoveryWorkflow(Path(td) / f"{label}_{seed}").run(
                        X, times, events, run_id=f"{label}-{seed}", dataset_id=f"openml_{did}_{label}", n_splits=4, l2=0.5, seed=seed
                    )
                    reps.append({"seed": seed, "selected_model": rep.selected_model, "cv_metrics": rep.cv_metrics})
                entry["status"] = "EVALUATED"
                entry["summary"] = {
                    m: {
                        "mean_harrell_c": round(float(np.mean([r["cv_metrics"][m]["harrell_c_index"] for r in reps])), 6),
                        "mean_uno_c": round(float(np.mean([r["cv_metrics"][m]["mean_fold_uno_c_index"] for r in reps])), 6),
                        "mean_ipcw_ibs": round(float(np.mean([r["cv_metrics"][m]["mean_fold_ipcw_ibs"] for r in reps])), 6),
                    }
                    for m in ("kaplan_meier", "cox_ph_l2", "weibull_aft", "cox_aft_blend")
                }
                entry["note"] = "Separate-dataset evaluation ONLY (NOT cross-cohort LOCO; incompatible feature/endpoint semantics)."
                entry["per_seed"] = reps
            except Exception as exc:
                entry["status"] = f"ERROR:{type(exc).__name__}:{str(exc)[:180]}"
            out.append(entry)
    return out


def main() -> int:
    ts = _bench_timeseries()
    Path("evidence/external_timeseries_benchmark_v1.json").write_text(
        json.dumps({"schema": "amde-v8-external-timeseries-benchmark/1.0.0", "python": sys.version.split()[0], "platform": platform.platform(), "datasets": ts}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rk = _bench_ranking()
    Path("evidence/external_ranking_benchmark_v1.json").write_text(
        json.dumps({"schema": "amde-v8-external-ranking-benchmark/1.0.0", "python": sys.version.split()[0], "platform": platform.platform(), **rk}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sv = _bench_survival_extra()
    Path("evidence/external_survival_benchmark_v2_ext.json").write_text(
        json.dumps({"schema": "amde-v8-external-survival-benchmark-ext/1.0.0", "python": sys.version.split()[0], "platform": platform.platform(), "medical_validity_claim": False, "datasets": sv}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("TS:", json.dumps([{k: d.get(k) for k in ("did", "name", "status", "licence", "n_steps", "best_model", "conformal_intervals")} for d in ts], indent=2))
    print("RK:", json.dumps({k: rk.get(k) for k in ("did", "name", "status", "licence", "raw_shape", "selected_model", "cv_metrics", "recommender_cold_start", "cold_user_ndcg@5")}, indent=2))
    print("SV2:", json.dumps([{k: d.get(k) for k in ("did", "name", "status", "licence", "n_rows", "censoring_rate", "event_encoding_note", "summary")} for d in sv], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
