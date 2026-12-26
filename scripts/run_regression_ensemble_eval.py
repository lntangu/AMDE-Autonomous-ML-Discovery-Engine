#!/usr/bin/env python3
"""Workstream A: 10-Dataset Leak-Free Classic Regression Ensemble Benchmark (vs Benchmark v3 gap).

Evaluates on 10 diverse regression datasets x 5 deterministic seeds `[11, 22, 33, 44, 55]`:
- `amde_unweighted_voting_reg`: legacy unweighted `VotingRegressor(Ridge, RF, ET, HGB)` (mean_rank 6.0 in v3)
- `amde_oof_caruana_sklearn`: leak-free Caruana OOF-weighted (`Ridge, RF, ET, HGB`) — zero GBDT deps
- `amde_oof_caruana_full`: leak-free Caruana OOF-weighted (`Ridge, ET, HGB, LGBM, XGB, CatBoost`)
- Baselines: `ridge`, `random_forest`, `hist_gradient_boosting`, `lightgbm`, `xgboost`, `catboost`
- External AutoML: `autogluon_tabular` (`1.6.4` in isolated `/tmp/amde_ag_env`, `4.0s` budget)

Enforces `15.0s` hard wall-clock process-group kill & `2560 MB` process-group `VmRSS` limit.
Zero test leakage: OOF weights & pruning happen strictly inside `X_train` / `y_train`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
OPENML_CACHE = "/tmp/amde_openml_cache"
AG_PYTHON = Path("/tmp/amde_ag_env/bin/python")
TORCH_LIB = "/home/lnta/.local/lib/python3.14/site-packages/torch/lib"
SEEDS = [11, 22, 33, 44, 55]
FIT_BUDGET_S = 4.0
HARD_TIMEOUT_S = 15.0
MAX_RSS_MB = 2560.0

sys.path.insert(0, str(ROOT / "scripts"))
import run_external_benchmark_v3 as b3  # reuse strict watchdog helpers directly!

REG_SPECS = (
    {"id": 43918, "name": "energy_efficiency", "spdx": "CC-BY-4.0"},
    {"id": 507, "name": "space_ga", "spdx": None},
    {"id": 189, "name": "kin8nm", "spdx": None},
    {"id": 223, "name": "stock", "spdx": None},
    {"id": 183, "name": "abalone", "spdx": None},
    {"id": 216, "name": "elevators", "spdx": None},
    {"id": 227, "name": "cpu_small", "spdx": None},
    {"id": 547, "name": "no2", "spdx": None},
    {"id": 44066, "name": "house_sales", "spdx": "CC0-1.0"},
)

AMDE_WORKER = r'''
import json, math, os, resource, shutil, sys, tempfile, time
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from amde_v8.algorithm_ecosystem import run_oof_weighted_regression_ensemble, run_voting_ensemble_eval

t0 = time.perf_counter()
cfg = json.loads(sys.stdin.read())
npz = np.load(cfg["npz_path"], allow_pickle=False)
Xtr, Xte, ytr, yte = npz["Xtr"], npz["Xte"], npz["ytr"], npz["yte"]
algo = cfg["algo"]
seed = int(cfg["seed"])
r0 = resource.getrusage(resource.RUSAGE_SELF)
tmp_dir = tempfile.mkdtemp(prefix="amde_regv4_")
try:
    t_f0 = time.perf_counter()
    if algo == "amde_unweighted_voting_reg":
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ens = VotingRegressor([("r", make_pipeline(StandardScaler(), Ridge(alpha=1.0))), ("rf", RandomForestRegressor(n_estimators=50, random_state=seed)), ("et", ExtraTreesRegressor(n_estimators=50, random_state=seed)), ("hgb", HistGradientBoostingRegressor(max_iter=60, random_state=seed))])
        ens.fit(Xtr, ytr)
        p = ens.predict(Xte)
        rmse, mae, r2 = math.sqrt(float(mean_squared_error(yte, p))), float(mean_absolute_error(yte, p)), float(r2_score(yte, p))
        weights = {"ridge": 0.25, "random_forest": 0.25, "extra_trees": 0.25, "hist_gradient_boosting": 0.25}
    elif algo == "amde_oof_caruana_sklearn":
        res = run_oof_weighted_regression_ensemble(["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"], Xtr, ytr, Xte, yte, n_splits=4, max_steps=16, seed=seed)
        rmse, mae, r2, weights = res["rmse"], res["mae"], res["r2"], res["weights"]
    elif algo == "amde_oof_caruana_full":
        res = run_oof_weighted_regression_ensemble(["ridge", "extra_trees", "hist_gradient_boosting", "lightgbm", "xgboost", "catboost"], Xtr, ytr, Xte, yte, n_splits=4, max_steps=16, seed=seed)
        rmse, mae, r2, weights = res["rmse"], res["mae"], res["r2"], res["weights"]
    else:
        raise ValueError(algo)
    fit_ms = (time.perf_counter() - t_f0) * 1000.0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    print(json.dumps({
        "status": "OK",
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "fit_ms": round(fit_ms, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "peak_rss_mb": round(r1.ru_maxrss / 1024.0, 2),
        "cpu_time_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 4),
        "weights": weights,
    }))
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
'''


def _run_amde_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    import subprocess

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": SRC_DIR,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
    }
    if Path(TORCH_LIB).is_dir():
        env["LD_LIBRARY_PATH"] = TORCH_LIB
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", AMDE_WORKER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(cfg))
    proc.stdin.close()
    peak = 0.0
    while proc.poll() is None:
        rss = b3._pgid_rss_mb(proc.pid)
        peak = max(peak, rss)
        if rss > MAX_RSS_MB:
            b3._kill_process_group(proc)
            return {"status": "OOM_LIMIT", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2), "error": "oom"}
        if (time.perf_counter() - t0) > HARD_TIMEOUT_S:
            b3._kill_process_group(proc)
            return {"status": "TIMEOUT", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2), "error": "timeout"}
        time.sleep(0.4)
    out = proc.stdout.read() if proc.stdout else ""
    err = proc.stderr.read() if proc.stderr else ""
    if proc.returncode != 0 or not out.strip():
        return {"status": "CRASH", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2), "error": err.strip()[-250:]}
    rec = json.loads(out.strip().splitlines()[-1])
    rec["peak_rss_mb"] = round(max(float(rec["peak_rss_mb"]), peak), 2)
    return rec


def _bootstrap_ci95(vals: list[float], seed: int = 42, reps: int = 1000) -> list[float]:
    if len(vals) < 2:
        return [vals[0], vals[0]] if vals else [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 5), round(means[int(0.975 * reps)], 5)]


def _summarize(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "std": None, "ci95": None}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 5),
        "median": round(statistics.median(vals), 5),
        "std": round(statistics.stdev(vals), 5) if len(vals) > 1 else 0.0,
        "ci95": _bootstrap_ci95(vals),
    }


def _load_reg_datasets() -> list[dict[str, Any]]:
    import openml
    from sklearn.datasets import load_diabetes

    openml.config.set_root_cache_directory(OPENML_CACHE)
    out: list[dict[str, Any]] = []
    Xd, yd = load_diabetes(return_X_y=True)
    out.append({
        "name": "sklearn_diabetes_efron2004",
        "spdx": "BSD-3-Clause",
        "n_rows": int(Xd.shape[0]),
        "n_features": int(Xd.shape[1]),
        "sha256": hashlib.sha256(Xd.tobytes() + yd.tobytes()).hexdigest(),
        "X": np.asarray(Xd, dtype=np.float64),
        "y": np.asarray(yd, dtype=np.float64),
    })
    for sp in REG_SPECS:
        ds = openml.datasets.get_dataset(sp["id"], download_data=True, download_qualities=False)
        X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
        X = b3._encode_tabular_df(X_df)
        y = y_s.to_numpy(dtype=np.float64)
        if X.shape[0] > 12000:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(X.shape[0], size=12000, replace=False))
            X, y = X[idx], y[idx]
        out.append({
            "name": f"openml_{sp['id']}_{sp['name']}",
            "spdx": sp["spdx"],
            "n_rows": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
            "X": X,
            "y": y,
        })
    return out


def main() -> int:
    from sklearn.model_selection import train_test_split

    datasets = _load_reg_datasets()
    ag_ok = AG_PYTHON.is_file()
    algos = [
        "amde_unweighted_voting_reg",
        "amde_oof_caruana_sklearn",
        "amde_oof_caruana_full",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "lightgbm",
        "xgboost",
        "catboost",
    ]
    if ag_ok:
        algos.append("autogluon_tabular")

    ranks: dict[str, list[float]] = {}
    wins: dict[str, int] = {}
    results: dict[str, Any] = {
        "schema": "amde-v8-classic-regression-ensemble-eval/1.0.0",
        "platform": platform.platform(),
        "seeds": SEEDS,
        "fit_budget_s": FIT_BUDGET_S,
        "hard_timeout_s": HARD_TIMEOUT_S,
        "max_rss_mb": MAX_RSS_MB,
        "dataset_count": len(datasets),
        "datasets": [],
    }
    amde_set = {"amde_unweighted_voting_reg", "amde_oof_caruana_sklearn", "amde_oof_caruana_full"}

    with tempfile.TemporaryDirectory() as td:
        for ds in datasets:
            per: dict[str, list[dict[str, Any]]] = {a: [] for a in algos}
            jobs = []
            for sd in SEEDS:
                Xtr, Xte, ytr, yte = train_test_split(ds["X"], ds["y"], test_size=0.3, random_state=sd)
                npz_p = Path(td) / f"{ds['name']}_{sd}.npz"
                np.savez(npz_p, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)
                for a in algos:
                    jobs.append((a, sd, str(npz_p)))
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = []
                for a, sd, npz_s in jobs:
                    if a in amde_set:
                        futs.append((a, sd, pool.submit(_run_amde_worker, {"npz_path": npz_s, "algo": a, "seed": sd})))
                    else:
                        py_exe = str(AG_PYTHON) if a == "autogluon_tabular" else sys.executable
                        futs.append((a, sd, pool.submit(b3._run_worker, {"npz_path": npz_s, "algo": a, "task": "regression", "seed": sd, "fit_budget_s": FIT_BUDGET_S}, python_exe=py_exe)))
                for a, _sd, f in futs:
                    per[a].append(f.result())

            summary = {}
            for a, runs in per.items():
                ok = [r for r in runs if r["status"] == "OK"]
                summary[a] = {
                    "ok_count": len(ok),
                    "timeout_count": sum(1 for r in runs if r["status"] == "TIMEOUT"),
                    "oom_count": sum(1 for r in runs if r["status"] == "OOM_LIMIT"),
                    "crash_count": sum(1 for r in runs if r["status"] == "CRASH"),
                    "rmse": _summarize([r["rmse"] for r in ok]),
                    "mae": _summarize([r["mae"] for r in ok]),
                    "r2": _summarize([r["r2"] for r in ok]),
                    "total_ms": _summarize([r["total_ms"] for r in ok]),
                    "peak_rss_mb": _summarize([r["peak_rss_mb"] for r in ok]),
                    "sample_weights": ok[0].get("weights") if ok and "weights" in ok[0] else None,
                }
            complete = sorted([(a, summary[a]["rmse"]["mean"]) for a in algos if summary[a]["ok_count"] == len(SEEDS)], key=lambda p: (p[1], p[0]))
            winner = complete[0][0] if complete else None
            if winner:
                wins[winner] = wins.get(winner, 0) + 1
            for idx, (a, _) in enumerate(complete, start=1):
                ranks.setdefault(a, []).append(float(idx))
            meta = {k: v for k, v in ds.items() if k not in ("X", "y")}
            results["datasets"].append({**meta, "winner_5of5": winner, "summary": summary})
            print(f"DONE {ds['name']:28s} winner={winner} unw={summary['amde_unweighted_voting_reg']['rmse']['mean']} sk_oof={summary['amde_oof_caruana_sklearn']['rmse']['mean']} full_oof={summary['amde_oof_caruana_full']['rmse']['mean']} ag={summary.get('autogluon_tabular',{}).get('rmse',{}).get('mean')}", flush=True)

    results["aggregate"] = {
        "wins_5of5": dict(sorted(wins.items(), key=lambda kv: (-kv[1], kv[0]))),
        "mean_rank": {a: round(statistics.mean(rs), 3) for a, rs in sorted(ranks.items(), key=lambda kv: statistics.mean(kv[1]))},
        "total_runs": sum(s["ok_count"] + s["timeout_count"] + s["oom_count"] + s["crash_count"] for ds in results["datasets"] for s in ds["summary"].values()),
        "total_timeouts": sum(s["timeout_count"] for ds in results["datasets"] for s in ds["summary"].values()),
        "total_oom_kills": sum(s["oom_count"] for ds in results["datasets"] for s in ds["summary"].values()),
        "total_crashes": sum(s["crash_count"] for ds in results["datasets"] for s in ds["summary"].values()),
    }
    out = ROOT / "evidence" / "classic_regression_ensemble_eval_v1.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MEAN_RANK:", results["aggregate"]["mean_rank"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
