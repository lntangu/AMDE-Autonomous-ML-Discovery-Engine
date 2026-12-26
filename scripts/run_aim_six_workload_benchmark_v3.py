"""Six-Workload AIM Closed-Loop Benchmark v3 (Fairness, Alignment & Wave 2 Speedups).

Preserves `evidence/aim_six_workload_benchmark_v1.json` and `v2.json` untouched.
Resolves all Reviewer C benchmark findings:
- W1 (C#2): 6 candidates per dataset; STRICTLY matched evaluation budget (`eval_budget_aim == eval_budget_random4 == 4`,
  averaging 5 random-subset draws for `random4` to reduce variance).
- W2 (C#8): Explicitly records `nominal_rate`, `actual_overall_flip_rate`, and `actual_per_class_flip_rate`
  so binary class-conditional asymmetric flips (e.g. `asym_c0_to_c1_15pct_total`) are never misread as symmetric.
- W3 (C#3): Fixes exact horizon alignment: `forecast_*(tr, gap + H)[gap : gap + H]` with `gap=1`,
  matching target slice `y[s + gap : s + gap + H]`.
- W4 (Wave 2): Uses `RegularizedItemResidualRanker.fit_block_gram`/`predict_block_gram` + `batch_ndcg_at_k`
  + shuffled inner 3-fold CV + vectorized `bootstrap_query_ci` on full `sushi_full_5000`, AND adds a matched
  `prior_shrink=0.0` ablation alongside `prior_shrink=5.0`.
- W5: Post-Round-1 delegated cgroup v2 matrix across 64/256/512 MiB with unit leak check.
- W6: Anti-cycling ablation + changed-condition reconsideration + exception-crash recovery.

Outputs `evidence/aim_six_workload_benchmark_v3.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import openml
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amde.aim_ultra.resource_v2 import ResourceControllerV2 as AimResourceControllerV2, profile_dev_workstation
from amde_v8.aim_integration import (
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    UnifiedScopedExecutor,
)
from amde_v8.modalities.timeseries import forecast_holt_linear, forecast_lag_ridge, forecast_naive
from amde_v8.ranking import (
    ItemPopularityRanker,
    PointwiseRidgeRanker,
    RegularizedItemResidualRanker,
    batch_ndcg_at_k,
    bootstrap_query_ci,
    parse_kamishima_sushi_label_ranking,
)
from amde_v8.time_series_pack import causal_impute_series, forecast_drift, online_conformal_calibrate

openml.config.set_root_cache_directory("/tmp/amde_openml_cache")


def _w1_automl_matched_budget(ws_root: Path) -> dict:
    seeds = (42, 101, 202)
    clf_specs = [
        ("breast_cancer", *load_breast_cancer(return_X_y=True)),
        ("wine", *load_wine(return_X_y=True)),
        ("digits", *load_digits(return_X_y=True)),
    ]
    bc_X, bc_y = load_breast_cancer(return_X_y=True)
    bc_nan = bc_X.astype(np.float64).copy()
    bc_nan[np.random.default_rng(42).random(bc_nan.shape) < 0.05] = np.nan
    clf_specs.append(("breast_cancer_nan5pct", bc_nan, bc_y))

    datasets_out = []
    for name, X, y in clf_specs:
        classes = np.unique(y)
        aim_lls, gbdt_lls, lin_lls, rand_lls = [], [], [], []
        aim_accs, gbdt_accs, lin_accs, rand_accs = [], [], [], []
        aim_ms_list, picked = [], []
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
            cands = {
                "logreg_l2": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500, random_state=_s)),
                "logreg_strong": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=500, random_state=_s)),
                "logreg_loose": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=5.0, max_iter=500, random_state=_s)),
                "extratrees": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=100, random_state=_s)),
                "random_forest": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=80, random_state=_s)),
                "hist_gbdt": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=80, random_state=_s)),
            }
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            cv_cache: dict[str, DiscoveryEvalResult] = {}

            def _cv_eval(c: DiscoveryCandidate, _X=X_tr, _y=y_tr, _skf=skf, _cands=cands, _cl=classes, _cc=cv_cache) -> DiscoveryEvalResult:
                if c.candidate_id in _cc:
                    return _cc[c.candidate_id]
                t0 = time.perf_counter()
                lls = []
                for ti, vi in _skf.split(_X, _y):
                    m = _cands[c.candidate_id]()
                    m.fit(_X[ti], _y[ti])
                    lls.append(log_loss(_y[vi], m.predict_proba(_X[vi]), labels=_cl))
                res = DiscoveryEvalResult(c.candidate_id, True, -float(np.mean(lls)), (time.perf_counter() - t0) * 1000.0)
                _cc[c.candidate_id] = res
                return res

            t_aim0 = time.perf_counter()
            with ClosedLoopDomainDiscoveryController(ws_root / f"w1_{name}_{seed}") as ctrl:
                rep = ctrl.run(
                    CallableDomainAdapter("automl_clf", lambda _h, _cs=cands: [DiscoveryCandidate(k, f"clf {k}", {}) for k in _cs], _cv_eval),
                    run_id=f"w1v3-{name}-{seed}",
                    max_evaluations=4,
                )
            aim_ms_list.append((time.perf_counter() - t_aim0) * 1000.0)
            best_id = rep["best_candidate"]["candidate_id"]
            picked.append(best_id)

            def _score_clf(cid: str, _Xtr=X_tr, _ytr=y_tr, _Xte=X_te, _yte=y_te, _cands=cands, _cl=classes):
                p = _cands[cid]().fit(_Xtr, _ytr).predict_proba(_Xte)
                return float(accuracy_score(_yte, p.argmax(axis=1))), float(log_loss(_yte, p, labels=_cl))

            score_cache = {cid: _score_clf(cid) for cid in cands}
            # STRICTLY matched budget random4 baseline (averaged over 5 deterministic draws of k=4/6).
            r_ac_d, r_ll_d = [], []
            for d_i in range(5):
                sub_ids = random.Random(seed * 31 + d_i).sample(list(cands.keys()), k=4)
                r_best = max(sub_ids, key=lambda cid: float(_cv_eval(DiscoveryCandidate(cid, cid, {})).score or -1e9))
                ra, rl = score_cache[r_best]
                r_ac_d.append(ra); r_ll_d.append(rl)

            a_ac, a_ll = score_cache[best_id]
            g_ac, g_ll = score_cache["hist_gbdt"]
            l_ac, l_ll = score_cache["logreg_l2"]
            aim_accs.append(a_ac); aim_lls.append(a_ll)
            gbdt_accs.append(g_ac); gbdt_lls.append(g_ll)
            lin_accs.append(l_ac); lin_lls.append(l_ll)
            rand_accs.append(float(np.mean(r_ac_d))); rand_lls.append(float(np.mean(r_ll_d)))

        datasets_out.append(
            {
                "dataset": name,
                "task": "classification",
                "n_candidates": 6,
                "n_seeds": len(seeds),
                "eval_budget_aim": 4,
                "eval_budget_random4": 4,
                "random4_draws_per_seed": 5,
                "aim_selected_by_seed": picked,
                "aim_acc_mean": round(float(np.mean(aim_accs)), 6),
                "aim_ll_mean": round(float(np.mean(aim_lls)), 6),
                "aim_ll_range": [round(min(aim_lls), 6), round(max(aim_lls), 6)],
                "fixed_gbdt_acc_mean": round(float(np.mean(gbdt_accs)), 6),
                "fixed_gbdt_ll_mean": round(float(np.mean(gbdt_lls)), 6),
                "fixed_lin_acc_mean": round(float(np.mean(lin_accs)), 6),
                "fixed_lin_ll_mean": round(float(np.mean(lin_lls)), 6),
                "random4_acc_mean": round(float(np.mean(rand_accs)), 6),
                "random4_ll_mean": round(float(np.mean(rand_lls)), 6),
                "aim_elapsed_ms_mean": round(float(np.mean(aim_ms_list)), 1),
            }
        )

    ds507 = openml.datasets.get_dataset(507, download_data=True, download_qualities=False)
    X507, y507, _, _ = ds507.get_data(target=ds507.default_target_attribute, dataset_format="dataframe")
    reg_specs = [
        ("diabetes", *load_diabetes(return_X_y=True)),
        ("openml_space_ga_507", X507.to_numpy(dtype=np.float64), np.asarray(y507, dtype=np.float64)),
    ]
    for name, X, y in reg_specs:
        aim_rm, gb_rm, lin_rm, rnd_rm, aim_ms_list, picked = [], [], [], [], [], []
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
            cands = {
                "ridge_a0.1": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=0.1)),
                "ridge_a1": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)),
                "ridge_a30": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0)),
                "extratrees_reg": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=100, random_state=_s)),
                "hist_gbdt_reg": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=80, random_state=_s)),
                "hist_gbdt_d3": lambda _s=seed: make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=100, max_depth=3, random_state=_s)),
            }
            kf = KFold(n_splits=3, shuffle=True, random_state=seed)
            cv_cache_r: dict[str, DiscoveryEvalResult] = {}

            def _cv_reg(c: DiscoveryCandidate, _X=X_tr, _y=y_tr, _kf=kf, _cands=cands, _cc=cv_cache_r) -> DiscoveryEvalResult:
                if c.candidate_id in _cc:
                    return _cc[c.candidate_id]
                t0 = time.perf_counter()
                rmses = [float(np.sqrt(mean_squared_error(_y[vi], _cands[c.candidate_id]().fit(_X[ti], _y[ti]).predict(_X[vi])))) for ti, vi in _kf.split(_X)]
                res = DiscoveryEvalResult(c.candidate_id, True, -float(np.mean(rmses)), (time.perf_counter() - t0) * 1000.0)
                _cc[c.candidate_id] = res
                return res

            t0 = time.perf_counter()
            with ClosedLoopDomainDiscoveryController(ws_root / f"w1_{name}_{seed}") as ctrl:
                rep = ctrl.run(
                    CallableDomainAdapter("automl_reg", lambda _h, _cs=cands: [DiscoveryCandidate(k, f"reg {k}", {}) for k in _cs], _cv_reg),
                    run_id=f"w1v3-{name}-{seed}",
                    max_evaluations=4,
                )
            aim_ms_list.append((time.perf_counter() - t0) * 1000.0)
            best_id = rep["best_candidate"]["candidate_id"]
            picked.append(best_id)
            score_cache_r = {cid: float(np.sqrt(mean_squared_error(y_te, cands[cid]().fit(X_tr, y_tr).predict(X_te)))) for cid in cands}
            r_draws = []
            for d_i in range(5):
                sub_ids = random.Random(seed * 31 + d_i).sample(list(cands.keys()), k=4)
                r_best = max(sub_ids, key=lambda cid: float(_cv_reg(DiscoveryCandidate(cid, cid, {})).score or -1e9))
                r_draws.append(score_cache_r[r_best])

            aim_rm.append(score_cache_r[best_id]); gb_rm.append(score_cache_r["hist_gbdt_reg"]); lin_rm.append(score_cache_r["ridge_a1"]); rnd_rm.append(float(np.mean(r_draws)))

        datasets_out.append(
            {
                "dataset": name,
                "task": "regression",
                "n_candidates": 6,
                "n_seeds": len(seeds),
                "eval_budget_aim": 4,
                "eval_budget_random4": 4,
                "random4_draws_per_seed": 5,
                "aim_selected_by_seed": picked,
                "aim_rmse_mean": round(float(np.mean(aim_rm)), 6),
                "aim_rmse_range": [round(min(aim_rm), 6), round(max(aim_rm), 6)],
                "fixed_gbdt_rmse_mean": round(float(np.mean(gb_rm)), 6),
                "fixed_lin_rmse_mean": round(float(np.mean(lin_rm)), 6),
                "random4_rmse_mean": round(float(np.mean(rnd_rm)), 6),
                "aim_elapsed_ms_mean": round(float(np.mean(aim_ms_list)), 1),
            }
        )
    return {"workload": "W1_automl_matched_budget", "seeds": list(seeds), "datasets": datasets_out}


def _w2_noisy_labels_disclosed(ws_root: Path) -> dict:
    runs = []
    configs = [(0.0, "clean"), (0.03, "sym"), (0.10, "sym"), (0.15, "sym"), (0.25, "sym"), (0.15, "asym_c0_to_c1_or_cyclic")]
    for name, loader in (("breast_cancer", load_breast_cancer), ("wine", load_wine)):
        X, y = loader(return_X_y=True)
        classes = np.unique(y)
        X_tr, X_te, y_tr_clean, y_te_clean = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
        for rate, mode in configs:
            rng = np.random.default_rng(200 + int(rate * 100) + (7 if mode.startswith("asym") else 0))
            y_tr_noisy = y_tr_clean.copy()
            if rate > 0.0:
                if mode == "sym":
                    flips = rng.choice(len(y_tr_noisy), size=max(1, int(round(rate * len(y_tr_noisy)))), replace=False)
                    for idx in flips:
                        alts = [c for c in classes if c != y_tr_noisy[idx]]
                        y_tr_noisy[idx] = rng.choice(alts)
                else:
                    pool = np.where(y_tr_noisy == classes[0])[0] if len(classes) == 2 else np.arange(len(y_tr_noisy))
                    n_flips = max(1, int(round(rate * len(y_tr_noisy))))
                    flips = rng.choice(pool, size=min(n_flips, len(pool)), replace=False)
                    for idx in flips:
                        pos = int(np.searchsorted(classes, y_tr_noisy[idx]))
                        y_tr_noisy[idx] = classes[(pos + 1) % len(classes)]

            actual_overall = float(np.mean(y_tr_noisy != y_tr_clean))
            per_class_flip = {
                str(int(c)): round(float(np.mean(y_tr_noisy[y_tr_clean == c] != c)), 6)
                for c in classes
            }

            def _fit_pred(arm: str, Xtr, ytr, Xev, _cl=classes):
                sc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
                if arm == "std_logreg":
                    return sc.fit(Xtr, ytr).predict_proba(Xev)
                if arm == "strong_l2_logreg":
                    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=42)).fit(Xtr, ytr).predict_proba(Xev)
                if arm == "bagged_logreg":
                    return make_pipeline(StandardScaler(), BaggingClassifier(estimator=LogisticRegression(C=0.5, max_iter=500), n_estimators=15, random_state=42)).fit(Xtr, ytr).predict_proba(Xev)
                kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
                oof_p = np.zeros((len(Xtr), len(_cl)), dtype=np.float64)
                for ti, vi in kf.split(Xtr, ytr):
                    oof_p[vi] = sc.fit(Xtr[ti], ytr[ti]).predict_proba(Xtr[vi])
                p_obs = np.clip(oof_p[np.arange(len(ytr)), np.searchsorted(_cl, ytr)], 0.05, 1.0)
                ss = StandardScaler().fit(Xtr)
                m = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(ss.transform(Xtr), ytr, sample_weight=p_obs)
                return m.predict_proba(ss.transform(Xev))

            arms = ("std_logreg", "strong_l2_logreg", "bagged_logreg", "oof_weighted_logreg")
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

            def _ev(c: DiscoveryCandidate, _Xt=X_tr, _yt=y_tr_noisy, _skf=skf, _cl=classes) -> DiscoveryEvalResult:
                t0 = time.perf_counter()
                lls = [log_loss(_yt[vi], _fit_pred(c.candidate_id, _Xt[ti], _yt[ti], _Xt[vi]), labels=_cl) for ti, vi in _skf.split(_Xt, _yt)]
                return DiscoveryEvalResult(c.candidate_id, True, -float(np.mean(lls)), (time.perf_counter() - t0) * 1000.0)

            with ClosedLoopDomainDiscoveryController(ws_root / f"w2_{name}_{mode}_{int(rate*100)}") as ctrl:
                rep = ctrl.run(CallableDomainAdapter("noisy_labels", lambda _h, _a=arms: [DiscoveryCandidate(k, f"noise {k}", {}) for k in _a], _ev), run_id=f"w2v3-{name}-{mode}-{int(rate*100)}", max_evaluations=4)
            best_arm = rep["best_candidate"]["candidate_id"]
            p_aim = _fit_pred(best_arm, X_tr, y_tr_noisy, X_te)
            p_std = _fit_pred("std_logreg", X_tr, y_tr_noisy, X_te)
            runs.append(
                {
                    "dataset": name,
                    "noise_mode": mode,
                    "nominal_train_noise_rate": rate,
                    "actual_overall_flip_rate": round(actual_overall, 6),
                    "actual_per_class_flip_rate": per_class_flip,
                    "aim_selected": best_arm,
                    "aim_clean_test_acc": round(float(accuracy_score(y_te_clean, p_aim.argmax(axis=1))), 6),
                    "aim_clean_test_log_loss": round(float(log_loss(y_te_clean, p_aim, labels=classes)), 6),
                    "fixed_std_clean_test_acc": round(float(accuracy_score(y_te_clean, p_std.argmax(axis=1))), 6),
                    "fixed_std_clean_test_log_loss": round(float(log_loss(y_te_clean, p_std, labels=classes)), 6),
                }
            )
    return {"workload": "W2_noisy_label_sweep_disclosed", "runs": runs}


def _w3_timeseries_gap_aligned(ws_root: Path) -> dict:
    gap = 1
    specs = [(45102, "dailybike", "cnt", 7, 60), (43060, "realAdExchange3", "value", 6, 80), (42770, "SKdailyCOVID19", "daily_confirmed", 7, 35), (42682, "wingstop_stock_prices", "Close", 5, 60)]
    out = []
    for did, name, y_hint, H, ctx in specs:
        ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
        Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
        dt_col = next((c for c in Xdf.columns if any(t in c.lower() for t in ("date", "timestamp", "time", "dteday"))), None)
        if dt_col is not None:
            parsed = pd.to_datetime(Xdf[dt_col], errors="coerce")
            if parsed.notna().sum() >= 0.8 * len(Xdf):
                Xdf = Xdf.assign(_dt=parsed).sort_values("_dt").drop(columns=["_dt"]).reset_index(drop=True)
        cols_l = {c.lower(): c for c in Xdf.columns}
        yc = cols_l.get(y_hint.lower(), [c for c in Xdf.columns if pd.api.types.is_numeric_dtype(Xdf[c])][-1])
        raw = pd.to_numeric(Xdf[yc], errors="coerce").to_numpy(dtype=np.float64)[-600:]
        raw = raw[next((i for i, v in enumerate(raw) if np.isfinite(v)), 0) :]
        y, _ = causal_impute_series(raw.tolist(), policy="ffill_causal")
        origins = list(range(ctx, len(y) - gap - H + 1, H))
        c_end = max(4, len(origins) // 3)
        v_end = max(c_end + 4, (2 * len(origins)) // 3)
        cal_o, val_o, te_o = origins[:c_end], origins[c_end:v_end], origins[v_end:]

        # Exact horizon alignment for gap >= 0: predict (gap + H) steps from y[:s], slice [gap : gap + H].
        mfns = {
            "naive": lambda tr, h=H, g=gap: forecast_naive(tr, g + h)[g : g + h],
            "drift": lambda tr, h=H, g=gap: forecast_drift(tr, g + h)[g : g + h],
            "holt_linear": lambda tr, h=H, g=gap: forecast_holt_linear(tr, g + h)[g : g + h],
            "lag_ridge": lambda tr, h=H, g=gap: forecast_lag_ridge(tr, g + h, lags=4)[g : g + h],
        }
        cal_tr = [y[s + gap : s + gap + H] for s in cal_o]
        best_m = min(mfns, key=lambda m: float(np.mean([(a - b) ** 2 for r1, r2 in zip(cal_tr, [mfns[m](y[:s]) for s in cal_o], strict=True) for a, b in zip(r1, r2, strict=True)])))
        cal_p = [mfns[best_m](y[:s]) for s in cal_o]
        cal_abs = [[abs(cal_tr[i][h] - cal_p[i][h]) for i in range(len(cal_o))] for h in range(H)]
        val_p = [mfns[best_m](y[:s]) for s in val_o]
        val_t = [y[s + gap : s + gap + H] for s in val_o]
        te_p = [mfns[best_m](y[:s]) for s in te_o]
        te_t = [y[s + gap : s + gap + H] for s in te_o]

        def _ev_pol(c: DiscoveryCandidate, _ca=cal_abs, _vo=val_o, _vp=val_p, _vt=val_t, _H=H, _g=gap) -> DiscoveryEvalResult:
            t0 = time.perf_counter()
            r = online_conformal_calibrate(_ca, _vo, _vp, _vt, horizon=_H, gap=_g, alpha=0.10, policy=c.candidate_id, gamma=0.05, rolling_window=40)
            return DiscoveryEvalResult(c.candidate_id, True, -float(r["mean_winkler_score"]), (time.perf_counter() - t0) * 1000.0)

        pols = ("split_conformal", "rolling_conformal", "aci", "aci_scaled")
        with ClosedLoopDomainDiscoveryController(ws_root / f"w3_{name}") as ctrl:
            rep = ctrl.run(CallableDomainAdapter("timeseries_aci", lambda _h, _ps=pols: [DiscoveryCandidate(p, f"policy {p}", {}) for p in _ps], _ev_pol), run_id=f"w3v3-{name}", max_evaluations=4)
        sel_p = rep["best_candidate"]["candidate_id"]
        t_eval0 = time.perf_counter()
        te_aim = online_conformal_calibrate(cal_abs, te_o, te_p, te_t, horizon=H, gap=gap, alpha=0.10, policy=sel_p, gamma=0.05, rolling_window=40)
        te_aim_ms = (time.perf_counter() - t_eval0) * 1000.0
        te_fix = online_conformal_calibrate(cal_abs, te_o, te_p, te_t, horizon=H, gap=gap, alpha=0.10, policy="split_conformal", gamma=0.05, rolling_window=40)
        out.append(
            {
                "dataset": name,
                "gap": gap,
                "horizon_aligned": True,
                "model": best_m,
                "aim_selected_policy": sel_p,
                "aim_test_cov": te_aim["empirical_coverage"],
                "aim_test_cov_ci95_block": te_aim["coverage_ci95_block"],
                "aim_test_mean_width": te_aim["mean_interval_width"],
                "aim_test_winkler": te_aim["mean_winkler_score"],
                "aim_adaptation_delay_origins": te_aim["adaptation_delay_origins"],
                "aim_conformal_ms": round(te_aim_ms, 2),
                "fixed_split_test_cov": te_fix["empirical_coverage"],
                "fixed_split_test_cov_ci95_block": te_fix["coverage_ci95_block"],
                "fixed_split_test_mean_width": te_fix["mean_interval_width"],
                "fixed_split_test_winkler": te_fix["mean_winkler_score"],
            }
        )
    return {"workload": "W3_nonstationary_timeseries_v3_gap_aligned", "datasets": out}


def _w4_ranking_block_gram_matched_nested() -> dict:
    # Wave 2 accelerated 3-way (+ prior_shrink=0 ablation) matched nested inner 3-fold CV on sushi_full_5000!
    t_w4 = time.perf_counter()
    ds = openml.datasets.get_dataset(45734, download_data=True, download_qualities=False)
    Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
    parsed = parse_kamishima_sushi_label_ranking(list(Xdf.columns), Xdf.to_numpy().tolist(), max_users=len(Xdf), allow_ties=True)
    U = np.asarray(parsed["user_features"], dtype=np.float64)
    R = np.asarray(parsed["relevances_matrix"], dtype=np.float64)
    n_u, n_items = R.shape
    item_labels = list(parsed["rank_columns"])
    rng = np.random.default_rng(42)
    perm_u = rng.permutation(n_u)
    outer_folds = [perm_u[i::5] for i in range(5)]
    l2_grid = (50.0, 200.0, 500.0, 1000.0, 3000.0)
    k_pca = 16

    def _pca(Utr, Uva, k=k_pca):
        mu = Utr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Utr - mu, full_matrices=False)
        return (Utr - mu) @ vt[:k].T, (Uva - mu) @ vt[:k].T

    def _expand_with_eye(Z):
        X = np.zeros((Z.shape[0] * n_items, n_items * k_pca), dtype=np.float64)
        for j in range(n_items):
            X[j::n_items, j * k_pca : (j + 1) * k_pca] = Z
        return np.hstack([np.tile(np.eye(n_items), (Z.shape[0], 1)), X])

    oof_pop = np.zeros((n_u, n_items))
    oof_gl = np.zeros((n_u, n_items))
    oof_res5 = np.zeros((n_u, n_items))
    oof_res0 = np.zeros((n_u, n_items))
    chosen_gl, chosen_res5, chosen_res0 = [], [], []

    for o_idx, va_u in enumerate(outer_folds):
        va_set = set(int(u) for u in va_u)
        tr_u = np.array([u for u in range(n_u) if u not in va_set], dtype=np.int64)
        va_arr = np.array(sorted(va_set), dtype=np.int64)
        it_tr = [item_labels[j] for _ in tr_u for j in range(n_items)]
        it_va = [item_labels[j] for _ in va_arr for j in range(n_items)]
        y_tr = R[tr_u].reshape(-1)
        q_tr = [f"u{int(u)}" for u in tr_u for _ in range(n_items)]
        q_va = [f"u{int(u)}" for u in va_arr for _ in range(n_items)]

        # Shuffled inner 3-fold CV (resolves Reviewer C#18 strided inner_folds!).
        tr_perm = np.random.default_rng(100 + o_idx).permutation(tr_u)
        inner_folds = [tr_perm[i::3] for i in range(3)]
        inner_data = []
        for iva in inner_folds:
            iva_set = set(int(u) for u in iva)
            itr = np.array([int(u) for u in tr_u if int(u) not in iva_set], dtype=np.int64)
            Zitr, Ziva = _pca(U[itr], U[iva], k=k_pca)
            inner_data.append(
                (
                    itr, iva, Zitr, Ziva,
                    _expand_with_eye(Zitr), _expand_with_eye(Ziva),
                    [f"u{int(u)}" for u in itr for _ in range(n_items)],
                    [f"u{int(u)}" for u in iva for _ in range(n_items)],
                )
            )

        best_gl = (l2_grid[0], -1.0)
        best_r5 = (l2_grid[0], -1.0)
        best_r0 = (l2_grid[0], -1.0)
        for cand_l2 in l2_grid:
            gl_s, r5_s, r0_s = [], [], []
            for itr, iva, Zitr, Ziva, Gtr, Gva, q_itr, q_iva in inner_data:
                p_gl = PointwiseRidgeRanker(l2=cand_l2, normalize="global").fit(Gtr, R[itr].reshape(-1), q_itr).predict(Gva, q_iva).reshape(len(iva), n_items)
                p_r5 = RegularizedItemResidualRanker(l2_residual=cand_l2, prior_shrink=5.0).fit_block_gram(Zitr, R[itr], item_labels).predict_block_gram(Ziva, item_labels)
                p_r0 = RegularizedItemResidualRanker(l2_residual=cand_l2, prior_shrink=0.0).fit_block_gram(Zitr, R[itr], item_labels).predict_block_gram(Ziva, item_labels)
                gl_s.append(float(np.mean(batch_ndcg_at_k(R[iva], p_gl, k=5))))
                r5_s.append(float(np.mean(batch_ndcg_at_k(R[iva], p_r5, k=5))))
                r0_s.append(float(np.mean(batch_ndcg_at_k(R[iva], p_r0, k=5))))
            if float(np.mean(gl_s)) > best_gl[1]:
                best_gl = (cand_l2, float(np.mean(gl_s)))
            if float(np.mean(r5_s)) > best_r5[1]:
                best_r5 = (cand_l2, float(np.mean(r5_s)))
            if float(np.mean(r0_s)) > best_r0[1]:
                best_r0 = (cand_l2, float(np.mean(r0_s)))
        chosen_gl.append(best_gl[0]); chosen_res5.append(best_r5[0]); chosen_res0.append(best_r0[0])

        Ztr, Zva = _pca(U[tr_u], U[va_arr], k=k_pca)
        oof_pop[va_arr] = np.asarray(ItemPopularityRanker().fit(it_tr, y_tr.tolist()).predict(it_va), dtype=np.float64).reshape(len(va_arr), n_items)
        oof_gl[va_arr] = PointwiseRidgeRanker(l2=best_gl[0], normalize="global").fit(_expand_with_eye(Ztr), y_tr, q_tr).predict(_expand_with_eye(Zva), q_va).reshape(len(va_arr), n_items)
        oof_res5[va_arr] = RegularizedItemResidualRanker(l2_residual=best_r5[0], prior_shrink=5.0).fit_block_gram(Ztr, R[tr_u], item_labels).predict_block_gram(Zva, item_labels)
        oof_res0[va_arr] = RegularizedItemResidualRanker(l2_residual=best_r0[0], prior_shrink=0.0).fit_block_gram(Ztr, R[tr_u], item_labels).predict_block_gram(Zva, item_labels)

    p_u = batch_ndcg_at_k(R, oof_pop, k=5)
    g_u = batch_ndcg_at_k(R, oof_gl, k=5)
    r5_u = batch_ndcg_at_k(R, oof_res5, k=5)
    r0_u = batch_ndcg_at_k(R, oof_res0, k=5)
    d_r5p = (r5_u - p_u).tolist()
    d_r0p = (r0_u - p_u).tolist()
    d_gp = (g_u - p_u).tolist()
    d_r5g = (r5_u - g_u).tolist()
    d_r0g = (r0_u - g_u).tolist()
    return {
        "workload": "W4_ranking_matched_nested_cv_block_gram_sushi_5000",
        "k_pca_matched": k_pca,
        "inner_folds_shuffled": True,
        "l2_grid": list(l2_grid),
        "chosen_global_l2_per_fold": chosen_gl,
        "chosen_residual_ps5_l2_per_fold": chosen_res5,
        "chosen_residual_ps0_l2_per_fold": chosen_res0,
        "item_popularity_ndcg@5": round(float(np.mean(p_u)), 6),
        "pointwise_ridge_global_nested_ndcg@5": round(float(np.mean(g_u)), 6),
        "aim_residual_ps5_nested_ndcg@5": round(float(np.mean(r5_u)), 6),
        "aim_residual_ps0_nested_ndcg@5": round(float(np.mean(r0_u)), 6),
        "delta_res_ps5_vs_pop": round(float(np.mean(d_r5p)), 6),
        "ci95_res_ps5_vs_pop": list(bootstrap_query_ci(d_r5p, n_boot=500, seed=42)),
        "delta_res_ps0_vs_pop": round(float(np.mean(d_r0p)), 6),
        "ci95_res_ps0_vs_pop": list(bootstrap_query_ci(d_r0p, n_boot=500, seed=42)),
        "delta_global_vs_pop": round(float(np.mean(d_gp)), 6),
        "ci95_global_vs_pop": list(bootstrap_query_ci(d_gp, n_boot=500, seed=42)),
        "delta_res_ps5_vs_global": round(float(np.mean(d_r5g)), 6),
        "ci95_res_ps5_vs_global": list(bootstrap_query_ci(d_r5g, n_boot=500, seed=42)),
        "delta_res_ps0_vs_global": round(float(np.mean(d_r0g)), 6),
        "ci95_res_ps0_vs_global": list(bootstrap_query_ci(d_r0g, n_boot=500, seed=42)),
        "w4_elapsed_s": round(time.perf_counter() - t_w4, 2),
    }


def _w5_resource_constrained_post_r1() -> dict:
    aim_rc = AimResourceControllerV2(profile_dev_workstation())
    ex = UnifiedScopedExecutor(aim_controller=aim_rc)
    cases = [
        ("ok_64m", [sys.executable, "-c", "print(sum(range(10000)))"], 64, 10.0),
        ("oom_grandchild_64m", [sys.executable, "-c", "import subprocess,sys; sys.exit(subprocess.call([sys.executable,'-c','b=bytearray(160*1024*1024)']))"], 64, 15.0),
        ("external_sigkill_64m", [sys.executable, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGKILL)"], 64, 10.0),
        ("timeout_64m", [sys.executable, "-c", "import time; time.sleep(30)"], 64, 0.7),
        ("nonzero_exit_64m", [sys.executable, "-c", "import sys; sys.exit(13)"], 64, 10.0),
        ("exec_error_64m", ["/nonexistent/amde_no_such_bin"], 64, 10.0),
        ("ok_256m_ml", [sys.executable, "-c", "import numpy as np; a=np.ones((200,200)); print(round(float((a@a).mean()),2))"], 256, 15.0),
        ("ok_512m_ml", [sys.executable, "-c", "import numpy as np; a=np.ones((400,400)); print(round(float((a@a).mean()),2))"], 512, 15.0),
    ]
    runs = []
    for label, cmd, mem_mb, tmo in cases:
        r = ex.execute(cmd, component=label, threads=1, memory_mb=mem_mb, timeout_s=tmo, require_hard_limit=False)
        sr = r["scoped_run"]
        runs.append(
            {
                "case": label,
                "memory_mb": mem_mb,
                "memory_limit_enforced": sr["memory_limit_enforced"],
                "scope_verified": sr["scope_verified"],
                "termination_cause": sr["termination_cause"],
                "oom_killed": sr["oom_killed"],
                "timed_out": sr["timed_out"],
                "systemd_result": sr["systemd_result"],
                "elapsed_ms": sr["elapsed_ms"],
                "parent_survived": True,
            }
        )
    chk = subprocess.run(["systemctl", "--user", "list-units", "--state=failed", "amde-rc-*", "--no-legend"], capture_output=True, text=True, check=False)
    leaked = [ln.strip() for ln in chk.stdout.splitlines() if ln.strip()]
    return {"workload": "W5_resource_constrained_cgroup_v2_post_r1", "runs": runs, "leaked_failed_units": len(leaked)}


def _w6_failure_recovery_and_reconsideration(ws_root: Path) -> dict:
    def _eval(c: DiscoveryCandidate) -> DiscoveryEvalResult:
        if c.candidate_id.startswith("div_"):
            return DiscoveryEvalResult(c.candidate_id, False, None, 1.0, failure_reason="numerical_divergence", failure_state="FAILED_IMPLEMENTATION")
        if c.candidate_id.startswith("tmo_"):
            return DiscoveryEvalResult(c.candidate_id, False, None, 2.0, failure_reason="timeout_budget", failure_state="INSUFFICIENT_EVIDENCE")
        if c.candidate_id.startswith("crash_"):
            raise RuntimeError("simulated_worker_crash")
        return DiscoveryEvalResult(c.candidate_id, True, float(c.params["score"]), 1.5)

    t1 = CallableDomainAdapter(
        "opt_ablation",
        lambda _h: [
            DiscoveryCandidate("div_1", "unclipped aggressive learning rate diverges", {}),
            DiscoveryCandidate("tmo_1", "dense full hessian solver times out", {}),
            DiscoveryCandidate("crash_1", "unstable zero-guard worker crashes", {}),
            DiscoveryCandidate("ok_1", "baseline momentum schedule", {"score": 0.72}),
        ],
        _eval,
        conditions_tag="v1_unclipped",
    )
    t2_same = CallableDomainAdapter(
        "opt_ablation",
        lambda _h: [
            DiscoveryCandidate("div_2", "unclipped aggressive learning rate diverges", {}),
            DiscoveryCandidate("tmo_2", "dense full hessian solver times out", {}),
            DiscoveryCandidate("ok_2", "adaptive clipped adamw schedule", {"score": 0.91}),
        ],
        _eval,
        conditions_tag="v1_unclipped",
    )
    t3_changed = CallableDomainAdapter(
        "opt_ablation",
        lambda _h: [DiscoveryCandidate("re_div_3", "unclipped aggressive learning rate diverges", {"score": 0.95})],
        lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.95, 1.0),
        conditions_tag="v2_gradient_clipped",
    )

    with ClosedLoopDomainDiscoveryController(ws_root / "w6_full") as c_full:
        r1 = c_full.run(t1, run_id="w6v3-full-t1", max_evaluations=4, use_anti_cycling=True)
        r_full = c_full.run(t2_same, run_id="w6v3-full-t2", max_evaluations=2, use_anti_cycling=True)
        r_re = c_full.run(t3_changed, run_id="w6v3-full-t3", max_evaluations=1, use_anti_cycling=True)

    with ClosedLoopDomainDiscoveryController(ws_root / "w6_no_fa") as c_no_fa:
        c_no_fa.run(t1, run_id="w6v3-nofa-t1", max_evaluations=4, use_anti_cycling=False)
        r_no_fa = c_no_fa.run(t2_same, run_id="w6v3-nofa-t2", max_evaluations=2, use_anti_cycling=False)

    return {
        "workload": "W6_failure_driven_recovery_and_reconsideration",
        "t1_crash_contained_failures_recorded": r1["failures_recorded"],
        "same_condition_with_anti_cycling": {"evals_used": r_full["evals_used"], "redundant_skipped": r_full["redundant_experiments_skipped"], "best_score": r_full["best_score"]},
        "same_condition_without_anti_cycling": {"evals_used": r_no_fa["evals_used"], "redundant_skipped": r_no_fa["redundant_experiments_skipped"], "best_score": r_no_fa["best_score"]},
        "changed_condition_reconsideration": {"evals_used": r_re["evals_used"], "redundant_skipped": r_re["redundant_experiments_skipped"], "reconsidered": r_re["reconsidered_on_new_conditions"], "best_score": r_re["best_score"]},
    }


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="amde_aim6_v3_") as td:
        ws = Path(td)
        w1 = _w1_automl_matched_budget(ws)
        print("W1_V3_OK", len(w1["datasets"]), flush=True)
        w2 = _w2_noisy_labels_disclosed(ws)
        print("W2_V3_OK", len(w2["runs"]), flush=True)
        w3 = _w3_timeseries_gap_aligned(ws)
        print("W3_V3_OK", len(w3["datasets"]), flush=True)
        w4 = _w4_ranking_block_gram_matched_nested()
        print("W4_V3_OK", w4, flush=True)
        w5 = _w5_resource_constrained_post_r1()
        print("W5_V3_OK", len(w5["runs"]), "leaked=", w5["leaked_failed_units"], flush=True)
        w6 = _w6_failure_recovery_and_reconsideration(ws)
        print("W6_V3_OK", w6, flush=True)

    out = {
        "schema": "amde-v8-aim-six-workload-benchmark/3.0.0",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "baselines_preserved": [
            "evidence/aim_six_workload_benchmark_v1.json",
            "evidence/aim_six_workload_benchmark_v2.json",
        ],
        "workloads": [w1, w2, w3, w4, w5, w6],
    }
    Path("evidence/aim_six_workload_benchmark_v3.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE evidence/aim_six_workload_benchmark_v3.json in", out["total_elapsed_s"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
