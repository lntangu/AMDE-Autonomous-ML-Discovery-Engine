"""Round 4 Survival Reconciliation Benchmark v3 (Zero Network, Cached Parquet SHA-256 Verified).

Produces `evidence/external_survival_reconciliation_v3.json` WITHOUT altering immutable
`external_survival_benchmark_v1.json` or `external_survival_benchmark_v2_ext.json`.

Strictly separates:
- Computational receipt validity (`verification_status`)
- Predictive signal evidence (`discrimination_status`)
- External/clinical validity (`medical_validity_status: "NOT_ESTABLISHED"`)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from amde_v75.core import ValidationError
from amde_v8.survival import (
    KaplanMeierEstimator,
    RegularizedCoxPH,
    SurvivalDiscoveryWorkflow,
    WeibullAFT,
    build_landmark_cohort,
    harrell_c_index_detailed,
    integrated_brier_score_ipcw,
)

CACHE_ROOT = Path("/tmp/amde_openml_cache/org/openml/www/datasets")
OUT_PATH = Path("evidence/external_survival_reconciliation_v3.json")
SEEDS = (11, 22, 33)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_c_ci(
    times: np.ndarray,
    events: np.ndarray,
    risk: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    if groups is None:
        n = len(times)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            det = harrell_c_index_detailed(times[idx], events[idx], risk[idx])
            if det["comparable_pairs"] > 0:
                vals.append(float(det["harrell_c_index"]))
    else:
        uniq = np.unique(groups)
        by_g = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_g[g] for g in chosen])
            det = harrell_c_index_detailed(times[idx], events[idx], risk[idx])
            if det["comparable_pairs"] > 0:
                vals.append(float(det["harrell_c_index"]))
    if not vals:
        return {"ci95_low": None, "ci95_high": None, "n_valid_boot": 0}
    lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975])
    return {"ci95_low": round(float(lo), 6), "ci95_high": round(float(hi), 6), "n_valid_boot": len(vals)}


def _encode_onehot(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols: list[str] = []
    arrs: list[np.ndarray] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            arrs.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
            cols.append(str(c))
        else:
            cats = sorted({str(v) for v in s.dropna().unique().tolist()})
            if len(cats) <= 1:
                continue
            # Drop first level as reference to avoid collinear dummy trap.
            str_s = s.astype(str)
            na_mask = s.isna().to_numpy()
            for cat in cats[1:]:
                ind = (str_s == cat).to_numpy(dtype=np.float64)
                ind[na_mask] = np.nan
                arrs.append(ind)
                cols.append(f"{c}=={cat}")
    return np.column_stack(arrs), cols


def _encode_ordinal_legacy(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols: list[str] = []
    arrs: list[np.ndarray] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            arrs.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
            cols.append(str(c))
        else:
            codes = pd.Categorical(s).codes.astype(np.float64)
            codes[codes < 0] = np.nan
            arrs.append(codes)
            cols.append(f"{c}_ord")
    return np.column_stack(arrs), cols


def _eval_workflow_multiseed(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    label: str,
    *,
    groups: np.ndarray | None = None,
    l2: float = 0.5,
    extra_age_col: int | None = None,
    tmp_dir: Path,
) -> dict[str, Any]:
    per_seed = []
    for seed in SEEDS:
        rep = SurvivalDiscoveryWorkflow(tmp_dir / f"{label}_{seed}").run(
            X,
            times,
            events,
            groups=groups.tolist() if groups is not None else None,
            run_id=f"{label}-{seed}",
            dataset_id=label,
            n_splits=4,
            l2=l2,
            seed=seed,
        )
        per_seed.append(
            {
                "seed": seed,
                "selected_model": rep.selected_model,
                "verification_status": rep.verification_status,
                "discrimination_status": rep.discrimination_status,
                "medical_validity_status": rep.medical_validity_status,
                "cv_metrics": rep.cv_metrics,
                "degenerate_input": bool(rep.data_quality_summary["degenerate"]) if rep.data_quality_summary else False,
            }
        )
    models = ("kaplan_meier", "cox_ph_l2", "weibull_aft", "cox_aft_blend")
    summary = {
        m: {
            "mean_harrell_c": round(float(np.mean([r["cv_metrics"][m]["harrell_c_index"] for r in per_seed])), 6),
            "mean_uno_c": round(float(np.mean([r["cv_metrics"][m]["mean_fold_uno_c_index"] for r in per_seed])), 6),
            "mean_ipcw_ibs": round(float(np.mean([r["cv_metrics"][m]["mean_fold_ipcw_ibs"] for r in per_seed])), 6),
            "comparable_pairs_seed11": int(per_seed[0]["cv_metrics"][m]["comparable_pairs"]),
        }
        for m in models
    }
    # Bootstrap CI on seed-11 OOF predictions for Cox L2=0.5 (plus low-L2 & age-only baselines when requested).
    rng = np.random.default_rng(11)
    n = len(times)
    if groups is None:
        idx0 = rng.permutation(np.where(events == 0)[0])
        idx1 = rng.permutation(np.where(events == 1)[0])
        buckets: list[list[int]] = [[] for _ in range(4)]
        for i, ix in enumerate(idx1):
            buckets[i % 4].append(int(ix))
        for i, ix in enumerate(idx0):
            buckets[i % 4].append(int(ix))
    else:
        by_g: dict[Any, list[int]] = {}
        for i, g in enumerate(groups):
            by_g.setdefault(g, []).append(i)
        ev_g = [g for g, idxs in by_g.items() if any(events[k] == 1 for k in idxs)]
        no_g = [g for g, idxs in by_g.items() if not any(events[k] == 1 for k in idxs)]
        rng.shuffle(ev_g)
        rng.shuffle(no_g)
        buckets = [[] for _ in range(4)]
        for i, g in enumerate(ev_g):
            buckets[i % 4].extend(by_g[g])
        for i, g in enumerate(no_g):
            buckets[i % 4].extend(by_g[g])
    all_idx = set(range(n))
    folds = [(np.asarray(sorted(all_idx - set(b)), dtype=np.int64), np.asarray(sorted(b), dtype=np.int64)) for b in buckets]

    oof_cox_reg = np.zeros(n, dtype=np.float64)
    oof_cox_low = np.zeros(n, dtype=np.float64)
    oof_aft = np.zeros(n, dtype=np.float64)
    oof_age = np.zeros(n, dtype=np.float64) if extra_age_col is not None else None
    km_ibs_folds = []
    for tr, va in folds:
        oof_cox_reg[va] = RegularizedCoxPH(l2=0.5).fit(X[tr], times[tr], events[tr]).predict_risk(X[va])
        oof_cox_low[va] = RegularizedCoxPH(l2=0.01).fit(X[tr], times[tr], events[tr]).predict_risk(X[va])
        oof_aft[va] = WeibullAFT(l2=0.5).fit(X[tr], times[tr], events[tr]).predict_risk(X[va])
        if extra_age_col is not None and oof_age is not None:
            oof_age[va] = RegularizedCoxPH(l2=0.01).fit(X[tr, extra_age_col : extra_age_col + 1], times[tr], events[tr]).predict_risk(X[va, extra_age_col : extra_age_col + 1])
        ev_t = times[tr][events[tr] == 1]
        lo, hi = float(np.quantile(ev_t, 0.15)), float(np.quantile(ev_t, 0.85))
        grid = np.linspace(lo, hi, 12)
        km = KaplanMeierEstimator().fit(times[tr], events[tr])
        km_ibs_folds.append(integrated_brier_score_ipcw(times[tr], events[tr], times[va], events[va], km.predict_survival(len(va), grid), grid)["ibs"])

    baselines = {
        "cox_ph_l2_0.5_seed11_ci95": {
            "harrell_c": round(float(harrell_c_index_detailed(times, events, oof_cox_reg)["harrell_c_index"]), 6),
            **_bootstrap_c_ci(times, events, oof_cox_reg, groups=groups, seed=11),
        },
        "cox_ph_l2_0.01_seed11_ci95": {
            "harrell_c": round(float(harrell_c_index_detailed(times, events, oof_cox_low)["harrell_c_index"]), 6),
            **_bootstrap_c_ci(times, events, oof_cox_low, groups=groups, seed=11),
        },
        "weibull_aft_l2_0.5_seed11_ci95": {
            "harrell_c": round(float(harrell_c_index_detailed(times, events, oof_aft)["harrell_c_index"]), 6),
            **_bootstrap_c_ci(times, events, oof_aft, groups=groups, seed=11),
        },
        "kaplan_meier_mean_fold_ipcw_ibs": round(float(np.mean(km_ibs_folds)), 6),
    }
    if oof_age is not None:
        baselines["age_only_cox_seed11_ci95"] = {
            "harrell_c": round(float(harrell_c_index_detailed(times, events, oof_age)["harrell_c_index"]), 6),
            **_bootstrap_c_ci(times, events, oof_age, groups=groups, seed=11),
        }

    return {
        "n_rows": int(n),
        "n_features": int(X.shape[1]),
        "n_events": int(events.sum()),
        "censoring_rate": round(float(1.0 - events.mean()), 6),
        "grouped_cv": groups is not None,
        "summary": summary,
        "seed11_baselines_and_ci": baselines,
        "per_seed": per_seed,
    }


def _synthetic_99d_and_negative_controls(tmp_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261227)
    n = 3200
    pids = [f"syn_{i}" for i in range(n)]
    b0 = rng.normal(0.0, 1.0, size=n)
    slope_true = rng.normal(0.0, 0.015, size=n)
    # True hazard depends heavily on biomarker trajectory slope + current level.
    eta = 0.35 * b0 + 55.0 * slope_true
    event_t = rng.exponential(160.0 * np.exp(-np.clip(eta, -3.0, 3.0))) + 1.0
    censor_t = rng.exponential(220.0, size=n) + 1.0
    obs_t = np.minimum(event_t, censor_t)
    ev = (event_t <= censor_t).astype(np.int64)
    recs: list[dict[str, Any]] = []
    for i in range(n):
        for tp in (0.0, 33.0, 66.0, 99.0):
            val = b0[i] + slope_true[i] * tp + float(rng.normal(0.0, 0.2))
            recs.append({"patient_id": pids[i], "time": tp, "values": {"marker": val}})
        # Post-landmark poison record (must be dropped strictly!).
        recs.append({"patient_id": pids[i], "time": 120.0, "values": {"marker": 99999.0}})

    old_coh = build_landmark_cohort(pids, obs_t.tolist(), ev.tolist(), recs, landmark_time=99.0, feature_keys=["marker"], dynamics=("last", "count"))
    rich_coh = build_landmark_cohort(pids, obs_t.tolist(), ev.tolist(), recs, landmark_time=99.0, feature_keys=["marker"], dynamics=("first", "last", "count", "delta", "slope", "min", "max"))

    X_old = np.asarray(old_coh["features"], dtype=np.float64)
    X_rich = np.asarray(rich_coh["features"], dtype=np.float64)
    t_res = np.asarray(old_coh["residual_times"], dtype=np.float64)
    e_res = np.asarray(old_coh["events"], dtype=np.int64)

    res_old = _eval_workflow_multiseed(X_old, t_res, e_res, "syn99_old_last_count", tmp_dir=tmp_dir)
    res_rich = _eval_workflow_multiseed(X_rich, t_res, e_res, "syn99_rich_dynamics", tmp_dir=tmp_dir)

    # Negative control 1: pure random noise (no signal).
    X_noise = rng.normal(0.0, 1.0, size=(300, 4))
    t_noise = rng.exponential(2.0, size=300) + 0.1
    e_noise = (rng.uniform(size=300) < 0.7).astype(np.int64)
    rep_noise = SurvivalDiscoveryWorkflow(tmp_dir / "ctrl_no_signal").run(X_noise, t_noise, e_noise, run_id="ctrl-no-signal", n_splits=4, seed=42)

    # Negative control 2: all-NaN degenerate feature matrix.
    X_nan = np.full((60, 3), np.nan, dtype=np.float64)
    t_nan = rng.exponential(2.0, size=60) + 0.1
    e_nan = (rng.uniform(size=60) < 0.7).astype(np.int64)
    rep_nan = SurvivalDiscoveryWorkflow(tmp_dir / "ctrl_all_nan").run(X_nan, t_nan, e_nan, run_id="ctrl-all-nan", n_splits=4, seed=42)
    nan_rejected_strict = False
    try:
        SurvivalDiscoveryWorkflow(tmp_dir / "ctrl_all_nan_strict").run(X_nan, t_nan, e_nan, run_id="ctrl-all-nan-strict", reject_degenerate_features=True)
    except ValidationError:
        nan_rejected_strict = True

    return {
        "synthetic": True,
        "medical_validity_claim": False,
        "medical_validity_status": "NOT_ESTABLISHED",
        "post_landmark_records_dropped": old_coh["post_landmark_records_dropped"],
        "subjects_at_risk_gt_99": old_coh["subjects_at_risk"],
        "old_last_count": res_old,
        "rich_dynamics": res_rich,
        "delta_cox_harrell_c_rich_minus_old": round(
            res_rich["summary"]["cox_ph_l2"]["mean_harrell_c"] - res_old["summary"]["cox_ph_l2"]["mean_harrell_c"], 6
        ),
        "negative_controls": {
            "no_signal": {
                "verification_status": rep_noise.verification_status,
                "discrimination_status": rep_noise.discrimination_status,
                "medical_validity_status": rep_noise.medical_validity_status,
                "selected_harrell_c": rep_noise.cv_metrics[rep_noise.selected_model]["harrell_c_index"],
            },
            "all_nan": {
                "verification_status": rep_nan.verification_status,
                "discrimination_status": rep_nan.discrimination_status,
                "medical_validity_status": rep_nan.medical_validity_status,
                "degenerate_flag": rep_nan.data_quality_summary["degenerate"] if rep_nan.data_quality_summary else None,
                "strict_mode_rejected_with_validation_error": nan_rejected_strict,
            },
        },
    }


def _whas_reconciliation(tmp_dir: Path) -> dict[str, Any]:
    pq = CACHE_ROOT / "46169" / "dataset_46169.pq"
    df = pd.read_parquet(pq)
    times = df["time"].to_numpy(dtype=np.float64)
    events = df["status"].to_numpy(dtype=np.int64)
    lenstay = df["lenstay"].to_numpy(dtype=np.float64)
    n_lenstay_gt_time = int(np.sum(lenstay > times))
    n_lenstay_eq_time_death = int(np.sum((lenstay == times) & (events == 1)))
    n_lenstay_eq_time_cens = int(np.sum((lenstay == times) & (events == 0)))

    df_with = df.drop(columns=["time", "status"])
    X_with, cols_with = _encode_onehot(df_with)
    df_no = df.drop(columns=["time", "status", "lenstay"])
    X_no, cols_no = _encode_onehot(df_no)
    age_idx = cols_no.index("age") if "age" in cols_no else None

    mask30 = times > 30.0
    X_d30 = X_no[mask30]
    t_d30 = times[mask30] - 30.0
    e_d30 = events[mask30]

    return {
        "source": "openml:46169",
        "parquet_sha256": _sha256_file(pq),
        "n_rows": int(len(df)),
        "n_events": int(events.sum()),
        "n_censored": int((events == 0).sum()),
        "frozen_121_row_holdout_caveat": "PREVIOUSLY_REVEALED_NOT_FUTURE_BLIND",
        "medical_validity_claim": False,
        "medical_validity_status": "NOT_ESTABLISHED",
        "novartis_transfer_claim": False,
        "lenstay_post_index_audit": {
            "lenstay_gt_time_count": n_lenstay_gt_time,
            "lenstay_eq_time_deaths": n_lenstay_eq_time_death,
            "lenstay_eq_time_deaths_pct": round(100.0 * n_lenstay_eq_time_death / max(1, int(events.sum())), 2),
            "lenstay_eq_time_censored": n_lenstay_eq_time_cens,
            "finding": "POST_INDEX_LEAKAGE_RISK_LENSTAY_IS_DISCHARGE_DURATION_NOT_ADMISSION_BASELINE",
        },
        "protocols": {
            "with_lenstay_post_index_leakage_ablation": {
                "post_index_leakage": True,
                "feature_names": cols_with,
                **_eval_workflow_multiseed(X_with, times, events, "whas_with_lenstay", extra_age_col=cols_with.index("age"), tmp_dir=tmp_dir),
            },
            "admission_time_no_lenstay": {
                "post_index_leakage": False,
                "feature_names": cols_no,
                **_eval_workflow_multiseed(X_no, times, events, "whas_no_lenstay", extra_age_col=age_idx, tmp_dir=tmp_dir),
            },
            "landmark_d30_no_lenstay": {
                "post_index_leakage": False,
                "landmark_time": 30.0,
                "feature_names": cols_no,
                **_eval_workflow_multiseed(X_d30, t_d30, e_d30, "whas_d30_no_lenstay", extra_age_col=age_idx, tmp_dir=tmp_dir),
            },
        },
    }


def _kidney_and_categorical_audit(tmp_dir: Path) -> dict[str, Any]:
    # kidney (553): 76 rows = 38 unique patients!
    pq_k = CACHE_ROOT / "553" / "dataset_553.pq"
    df_k = pd.read_parquet(pq_k)
    t_k = df_k["time"].to_numpy(dtype=np.float64)
    s_str = df_k["status"].astype(str).str.strip().str.lower().to_numpy()
    e_k = np.where(np.isin(s_str, ["1", "1.0", "true", "event"]), 1, 0).astype(np.int64)
    groups_k = df_k["patient"].to_numpy()
    X_k, cols_k = _encode_onehot(df_k.drop(columns=["patient", "time", "status"]))
    valid_k = np.isfinite(t_k) & (t_k > 0)
    k_row = _eval_workflow_multiseed(X_k[valid_k], t_k[valid_k], e_k[valid_k], "kidney_row_cv_leaky", groups=None, tmp_dir=tmp_dir)
    k_grp = _eval_workflow_multiseed(X_k[valid_k], t_k[valid_k], e_k[valid_k], "kidney_patient_grouped_cv", groups=groups_k[valid_k], tmp_dir=tmp_dir)

    # veteran (46166) and lung (46162): ordinal legacy vs one-hot
    cat_cmp = {}
    for did, name in ((46166, "veteran"), (46162, "lung")):
        pq = CACHE_ROOT / str(did) / f"dataset_{did}.pq"
        df = pd.read_parquet(pq)
        t = df["time"].to_numpy(dtype=np.float64)
        sr = df["status"].astype(str).str.strip().to_numpy()
        uniq_s = set(np.unique(sr).tolist())
        if uniq_s <= {"1", "2", "1.0", "2.0"}:
            e = np.where(np.isin(sr, ["2", "2.0"]), 1, 0).astype(np.int64)
        else:
            e = np.where(np.isin(sr, ["1", "1.0", "true", "event"]), 1, 0).astype(np.int64)
        valid = np.isfinite(t) & (t > 0)
        fdf = df.drop(columns=["time", "status"]).loc[valid]
        X_ord, _ = _encode_ordinal_legacy(fdf)
        X_oh, cols_oh = _encode_onehot(fdf)
        cat_cmp[name] = {
            "source": f"openml:{did}",
            "parquet_sha256": _sha256_file(pq),
            "onehot_feature_names": cols_oh,
            "ordinal_legacy": _eval_workflow_multiseed(X_ord, t[valid], e[valid], f"{name}_ord", tmp_dir=tmp_dir),
            "onehot": _eval_workflow_multiseed(X_oh, t[valid], e[valid], f"{name}_onehot", tmp_dir=tmp_dir),
        }

    return {
        "kidney_openml_553": {
            "source": "openml:553",
            "parquet_sha256": _sha256_file(pq_k),
            "n_rows": int(len(df_k)),
            "n_unique_patients": int(len(np.unique(groups_k))),
            "row_level_cv_leaks_patients": k_row,
            "patient_grouped_cv": k_grp,
            "delta_cox_c_grouped_minus_row": round(
                k_grp["summary"]["cox_ph_l2"]["mean_harrell_c"] - k_row["summary"]["cox_ph_l2"]["mean_harrell_c"], 6
            ),
        },
        "categorical_encoding_audit": cat_cmp,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="amde_surv_v3_") as td:
        td_p = Path(td)
        doc = {
            "schema": "amde-v8-external-survival-reconciliation/3.0.0",
            "medical_validity_claim": False,
            "medical_validity_status": "NOT_ESTABLISHED",
            "note": "Does not mutate immutable external_survival_benchmark_v1.json or v2_ext.json. C-index is concordance, NOT classification accuracy.",
            "seeds": list(SEEDS),
            "synthetic_99d_benchmark": _synthetic_99d_and_negative_controls(td_p),
            "whas_46169_reconciliation": _whas_reconciliation(td_p),
            "clustering_and_encoding_audits": _kidney_and_categorical_audit(td_p),
        }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(OUT_PATH),
                "syn99_old_cox": doc["synthetic_99d_benchmark"]["old_last_count"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "syn99_rich_cox": doc["synthetic_99d_benchmark"]["rich_dynamics"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "syn99_neg_ctrl": doc["synthetic_99d_benchmark"]["negative_controls"],
                "whas_audit": doc["whas_46169_reconciliation"]["lenstay_post_index_audit"],
                "whas_cox_with_lenstay": doc["whas_46169_reconciliation"]["protocols"]["with_lenstay_post_index_leakage_ablation"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "whas_cox_no_lenstay": doc["whas_46169_reconciliation"]["protocols"]["admission_time_no_lenstay"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "whas_cox_d30": doc["whas_46169_reconciliation"]["protocols"]["landmark_d30_no_lenstay"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "kidney_row_cox": doc["clustering_and_encoding_audits"]["kidney_openml_553"]["row_level_cv_leaks_patients"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
                "kidney_grp_cox": doc["clustering_and_encoding_audits"]["kidney_openml_553"]["patient_grouped_cv"]["summary"]["cox_ph_l2"]["mean_harrell_c"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
