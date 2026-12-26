#!/usr/bin/env python3
"""AIM Profile: Pre-Registered 104+ Untouched Holdout Prospective VOI & World Model Study v2.

Preserves `evidence/voi_world_model_calibration_v1.json` (47 clusters) completely untouched.
Reuses the EXACT same `23` `CAL` clusters from v1 (zero refitting against holdout!) and
evaluates prospectively on `>= 104` strictly deduplicated untouched `HOLDOUT` families
(existing 24 v1 holdout + 92 brand-new real OpenML generating families from
`/tmp/openml_104_candidates.json`, zero synthetic datasets, zero family overlap).

Also tests the pre-registered root-cause hypothesis for World Model `REG -> REG` failure:
- Original `5`-feature `Ridge(alpha=10.0)` (`p/n = 5/8 = 0.625`, unbounded `cv` extrapolation)
- Pre-registered parsimonious `2`-feature `Ridge(alpha=10.0)` (`log_n`, `base_train_score`,
  predictions clipped to `[-0.2, 0.7]`)
Outliers (including `openml_201` `pol` `gain=+0.6174`) are KEPT intact — never dropped!
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from amde_v8.calibration import CalibratedPredictor
from amde_v8.voi import compute_brier_score, compute_ece

ROOT = Path(__file__).resolve().parents[1]
OPENML_CACHE = "/tmp/amde_openml_cache"
V1_PATH = ROOT / "evidence" / "voi_world_model_calibration_v1.json"
CAND_PATH = Path("/tmp/openml_104_candidates.json")


def _bootstrap_ci95(vals: list[float], seed: int = 42, reps: int = 1000) -> list[float]:
    if len(vals) < 2:
        return [round(vals[0], 5), round(vals[0], 5)] if vals else [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 5), round(means[int(0.975 * reps)], 5)]


def _encode_df(df: Any) -> np.ndarray:
    import pandas as pd

    cols = []
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or str(s.dtype) == "string":
            cols.append(s.astype("category").cat.codes.astype(np.float64).to_numpy())
        else:
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            cols.append(np.where(np.isfinite(v), v, med))
    return np.column_stack(cols)


def _eval_new_openml_cluster(did: int, task: str, name: str, seed: int = 42) -> dict[str, Any]:
    import openml
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    openml.config.set_root_cache_directory(OPENML_CACHE)
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
    X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    X = _encode_df(X_df)
    if task == "classification":
        y = LabelEncoder().fit_transform(y_s.astype(str).to_numpy()).astype(np.int64)
        if len(np.unique(y)) < 2:
            raise ValueError("single_class_target")
    else:
        y = np.asarray(y_s, dtype=np.float64)
        mask = np.isfinite(y)
        X, y = X[mask], y[mask]
        if np.std(y) < 1e-12:
            raise ValueError("constant_regression_target")
    if X.shape[0] > 10000:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(X.shape[0], size=10000, replace=False))
        X, y = X[idx], y[idx]
    sha = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()

    strat = y if (task == "classification" and min(np.bincount(y)) >= 2) else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=strat)
    n_tr, n_feat = Xtr.shape
    log_n = math.log10(max(10, n_tr))
    log_d = math.log10(max(2, n_feat))
    col_vars = np.var(Xtr, axis=0)
    mean_cv = min(50.0, float(np.mean(np.std(Xtr, axis=0) / (np.abs(np.mean(Xtr, axis=0)) + 1e-6))))

    t0 = time.perf_counter()
    if task == "classification":
        import sklearn
        sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
        lr_kw: dict[str, Any] = {"max_iter": 400, "random_state": seed}
        lr_kw["alpha" if sk_ver >= (1, 10) else "C"] = 1.0
        base = make_pipeline(StandardScaler(), LogisticRegression(**lr_kw))
        strong = HistGradientBoostingClassifier(max_iter=60, random_state=seed)
        base.fit(Xtr, ytr)
        base_tr_score = float(accuracy_score(ytr, base.predict(Xtr)))
        base_te_score = float(accuracy_score(yte, base.predict(Xte)))
        strong.fit(Xtr, ytr)
        strong_te_score = float(accuracy_score(yte, strong.predict(Xte)))
        gain = strong_te_score - base_te_score
        outcome = 1 if gain > 0.01 else 0
    else:
        y_std = float(np.std(ytr)) + 1e-9
        base = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        strong = HistGradientBoostingRegressor(max_iter=60, random_state=seed)
        base.fit(Xtr, ytr)
        base_tr_rmse = math.sqrt(float(mean_squared_error(ytr, base.predict(Xtr)))) / y_std
        base_te_rmse = math.sqrt(float(mean_squared_error(yte, base.predict(Xte)))) / y_std
        base_tr_score = 1.0 - min(1.0, base_tr_rmse)
        base_te_score = 1.0 - min(1.0, base_te_rmse)
        strong.fit(Xtr, ytr)
        strong_te_rmse = math.sqrt(float(mean_squared_error(yte, strong.predict(Xte)))) / y_std
        gain = base_te_rmse - strong_te_rmse
        outcome = 1 if gain > 0.05 else 0

    return {
        "cluster_id": f"openml_{did}",
        "name": name,
        "task": task,
        "cohort": "HOLDOUT_V2_NEW",
        "licence_field": ds.licence,
        "sha256": sha,
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "features": {
            "log_n": round(log_n, 4),
            "log_d": round(log_d, 4),
            "zero_var_frac": round(float(np.mean(col_vars < 1e-12)), 4),
            "mean_cv_ratio": round(mean_cv, 4),
            "base_train_score": round(base_tr_score, 4),
        },
        "base_test_score": round(base_te_score, 5),
        "realized_gain": round(gain, 5),
        "voi_positive_outcome": outcome,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> int:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    v1 = json.loads(V1_PATH.read_text(encoding="utf-8"))
    cal_recs = [r for r in v1["per_cluster_summary"] if r["cohort"] == "CAL"]
    v1_hold_recs = [r for r in v1["per_cluster_summary"] if r["cohort"] == "HOLDOUT"]
    candidates = json.loads(CAND_PATH.read_text(encoding="utf-8"))

    prereg = {
        "schema": "amde-v8-voi-preregistration/2.0.0",
        "preserves_v1_artifact": "evidence/voi_world_model_calibration_v1.json",
        "cal_cohort_reused_unchanged": len(cal_recs),
        "existing_v1_holdout_reused_untouched": len(v1_hold_recs),
        "new_prospective_holdout_candidates": len(candidates),
        "classification_outcome_rule": "realized_accuracy_gain(HGB - LogReg) > 0.01",
        "regression_outcome_rule": "realized_norm_rmse_reduction(Ridge - HGB) > 0.05",
        "wm_reg_preregistered_variants": [
            "5-feature Ridge(alpha=10.0) (original v1)",
            "2-feature Ridge(alpha=10.0) (log_n, base_train_score, clipped [-0.2, 0.7])",
        ],
        "precision_distinction": {
            "target_104_holdout_half_width": 0.096,
            "target_385_holdout_half_width": 0.05,
            "note": ">=104 holdout clusters achieves worst-case binomial half-width <= +/-0.096, NOT +/-0.05 (which requires 385).",
        },
        "new_candidate_ids": [c[0] for c in candidates],
    }
    (ROOT / "evidence" / "voi_calibration_preregistration_v2.json").write_text(
        json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    new_recs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for did, task, name, _ni, _nf in candidates:
        try:
            rec = _eval_new_openml_cluster(int(did), str(task), str(name))
            new_recs.append(rec)
            print(f"OK {task[:3]} openml_{did:<6d} {name:26s} gain={rec['realized_gain']:+.4f} y={rec['voi_positive_outcome']}", flush=True)
        except Exception as e:
            failures.append({"cluster_id": f"openml_{did}", "name": name, "error": str(e)[:180]})
            print(f"FAIL openml_{did} ({name}): {e}", flush=True)

    all_hold = v1_hold_recs + new_recs
    cal_ids = {r["cluster_id"] for r in cal_recs}
    hold_ids = {r["cluster_id"] for r in all_hold}
    overlap = len(cal_ids & hold_ids)

    def _f5(r: dict[str, Any]) -> list[float]:
        f = r["features"]
        return [f["log_n"], f["log_d"], f["zero_var_frac"], f["mean_cv_ratio"], f["base_train_score"]]

    def _f2(r: dict[str, Any]) -> list[float]:
        f = r["features"]
        return [f["log_n"], f["base_train_score"]]

    X_cal = np.asarray([_f5(r) for r in cal_recs], dtype=np.float64)
    y_cal = np.asarray([r["voi_positive_outcome"] for r in cal_recs], dtype=np.int64)
    X_hold = np.asarray([_f5(r) for r in all_hold], dtype=np.float64)
    y_hold = np.asarray([r["voi_positive_outcome"] for r in all_hold], dtype=np.int64)

    import sklearn
    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    lr_kw: dict[str, Any] = {"max_iter": 400, "random_state": 42}
    lr_kw["alpha" if sk_ver >= (1, 10) else "C"] = 1.0

    def _factory(sd: int) -> Any:
        kw = dict(lr_kw)
        kw["random_state"] = sd
        return make_pipeline(StandardScaler(), LogisticRegression(**kw))

    cal_pred = CalibratedPredictor(method="platt", min_samples=10, brier_tolerance=0.0, ece_tolerance=0.05)
    cal_pred.fit_oof(X_cal.tolist(), y_cal.tolist(), _factory, n_folds=4, seed=42, source_estimator="voi_meta_logreg")
    base_clf = _factory(42)
    base_clf.fit(X_cal, y_cal)

    raw_p = [float(r[1]) for r in base_clf.predict_proba(X_hold)]
    cal_p = [float(r[1]) for r in cal_pred.calibrate(base_clf.predict_proba(X_hold).tolist())]
    yh = y_hold.tolist()
    p0 = float(np.mean(y_cal))

    const_brier = compute_brier_score([p0] * len(yh), yh)
    raw_brier = compute_brier_score(raw_p, yh)
    cal_brier = compute_brier_score(cal_p, yh)
    brier_ci = _bootstrap_ci95([(p - y) ** 2 for p, y in zip(cal_p, yh, strict=True)])
    raw_ece = compute_ece(raw_p, yh, n_bins=5)
    cal_ece = compute_ece(cal_p, yh, n_bins=5)
    # Also evaluate purely NEW untouched holdout subset separately (strictest prospective check!)
    new_idx = list(range(len(v1_hold_recs), len(all_hold)))
    new_brier = compute_brier_score([cal_p[i] for i in new_idx], [yh[i] for i in new_idx]) if new_idx else None
    new_const_brier = compute_brier_score([p0] * len(new_idx), [yh[i] for i in new_idx]) if new_idx else None
    new_ece = compute_ece([cal_p[i] for i in new_idx], [yh[i] for i in new_idx], n_bins=5) if new_idx else None

    def _eval_wm(tr: list[dict[str, Any]], te: list[dict[str, Any]], fn: Any, clip: tuple[float, float] | None, label: str) -> dict[str, Any]:
        Xtr_w = np.asarray([fn(r) for r in tr], dtype=np.float64)
        ytr_w = np.asarray([r["realized_gain"] for r in tr], dtype=np.float64)
        Xte_w = np.asarray([fn(r) for r in te], dtype=np.float64)
        yte_w = np.asarray([r["realized_gain"] for r in te], dtype=np.float64)
        m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        m.fit(Xtr_w, ytr_w)
        pw = m.predict(Xte_w)
        if clip is not None:
            pw = np.clip(pw, clip[0], clip[1])
        rmse_m = float(np.sqrt(np.mean((pw - yte_w) ** 2)))
        rmse_0 = float(np.sqrt(np.mean((np.mean(ytr_w) - yte_w) ** 2)))
        return {
            "label": label,
            "n_train": len(tr),
            "n_test": len(te),
            "wm_rmse": round(rmse_m, 5),
            "mean_baseline_rmse": round(rmse_0, 5),
            "beats_baseline": rmse_m < rmse_0,
            "abs_residual_ci95": _bootstrap_ci95([abs(float(a - b)) for a, b in zip(pw, yte_w, strict=True)]),
        }

    cal_clf = [r for r in cal_recs if r["task"] == "classification"]
    cal_reg = [r for r in cal_recs if r["task"] == "regression"]
    hold_clf = [r for r in all_hold if r["task"] == "classification"]
    hold_reg = [r for r in all_hold if r["task"] == "regression"]

    wm = {
        "in_domain_clf_5feat": _eval_wm(cal_clf, hold_clf, _f5, None, "CAL_CLF -> ALL_HOLDOUT_CLF (5-feat)"),
        "in_domain_reg_5feat": _eval_wm(cal_reg, hold_reg, _f5, None, "CAL_REG -> ALL_HOLDOUT_REG (5-feat v1)"),
        "in_domain_reg_2feat_clipped": _eval_wm(cal_reg, hold_reg, _f2, (-0.2, 0.7), "CAL_REG -> ALL_HOLDOUT_REG (2-feat clipped)"),
        "out_of_domain_clf_to_reg_5feat": _eval_wm(cal_clf, hold_reg, _f5, None, "CAL_CLF -> ALL_HOLDOUT_REG (5-feat)"),
        "out_of_domain_reg_to_clf_5feat": _eval_wm(cal_reg, hold_clf, _f5, None, "CAL_REG -> ALL_HOLDOUT_CLF (5-feat)"),
    }

    half_w = (brier_ci[1] - brier_ci[0]) / 2.0
    if len(all_hold) >= 104 and half_w <= 0.096:
        status = "PROSPECTIVE_104_TARGET_MET_NOT_385_PRECISION"
    elif len(all_hold) >= 104:
        status = "HOLDOUT_104_COUNT_MET_CI_WIDER_THAN_0_096"
    else:
        status = "BELOW_104_HOLDOUT_TARGET"

    report = {
        "schema": "amde-v8-voi-world-model-calibration/2.0.0",
        "preserves_v1_artifact": "evidence/voi_world_model_calibration_v1.json",
        "cal_cohort_count": len(cal_recs),
        "v1_holdout_count": len(v1_hold_recs),
        "new_holdout_completed": len(new_recs),
        "new_holdout_failed": len(failures),
        "total_holdout_count": len(all_hold),
        "total_unique_families": len(cal_recs) + len(all_hold),
        "cohort_overlap": overlap,
        "overall_status": status,
        "voi_all_holdout": {
            "constant_baseline_brier": round(const_brier, 5),
            "uncalibrated_logreg_brier": round(raw_brier, 5),
            "calibrated_predictor_brier": round(cal_brier, 5),
            "calibrated_brier_ci95": brier_ci,
            "calibrated_brier_ci_half_width": round(half_w, 5),
            "uncalibrated_logreg_ece": round(raw_ece, 5),
            "calibrated_predictor_ece": round(cal_ece, 5),
            "calibrator_applied": cal_pred.calibration_applied,
            "calibrator_reject_reason": cal_pred.reject_reason,
            "beats_constant_baseline": cal_brier < const_brier,
            "holdout_positive_rate": round(float(np.mean(y_hold)), 4),
            "cal_prevalence_p0": round(p0, 4),
        },
        "voi_new_prospective_only": {
            "n_new": len(new_idx),
            "constant_baseline_brier": round(new_const_brier, 5) if new_const_brier is not None else None,
            "calibrated_predictor_brier": round(new_brier, 5) if new_brier is not None else None,
            "ece": round(new_ece, 5) if new_ece is not None else None,
        },
        "world_model_in_vs_out_of_domain": wm,
        "failures": failures,
        "new_clusters_summary": new_recs,
    }
    out = ROOT / "evidence" / "voi_world_model_calibration_v2_104plus.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE v2: {len(all_hold)} holdout ({len(v1_hold_recs)} v1 + {len(new_recs)} new, {len(failures)} failed), overlap={overlap}")
    print(f"VOI ALL holdout: const={const_brier:.4f}, raw={raw_brier:.4f}, cal={cal_brier:.4f} CI={brier_ci} ECE={cal_ece:.4f}")
    print(f"WM REG 5-feat: {wm['in_domain_reg_5feat']['wm_rmse']} vs base {wm['in_domain_reg_5feat']['mean_baseline_rmse']} | 2-feat clipped: {wm['in_domain_reg_2feat_clipped']['wm_rmse']} vs base {wm['in_domain_reg_2feat_clipped']['mean_baseline_rmse']}")
    print(f"Status: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
