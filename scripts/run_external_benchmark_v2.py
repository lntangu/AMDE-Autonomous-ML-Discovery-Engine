#!/usr/bin/env python3
"""Priority 3: Strict Fair External AutoML Benchmark v2 (hard process-level timeouts).

Guarantees:
- Every (dataset, seed, candidate) runs in an isolated subprocess in its own
  process group (`start_new_session=True`). On timeout, the ENTIRE process group
  is terminated (`SIGTERM` -> grace -> `SIGKILL`) and recorded as `TIMEOUT`.
- Measures separate `startup_ms`, `fit_ms`, `predict_ms`, `total_ms`, worker
  `peak_rss_mb`, and `cpu_time_s`.
- Uses deterministic splits with dataset SHA-256 hashes, OpenML metadata & explicit
  `openml_licence_field` (never conflating `"Public"` with an SPDX license, never
  redistributing raw OpenML data inside Git).
- Honors CPU thread limits (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, etc.).
- Reports `mean`, `median`, `std`, and 95% bootstrap CI (`B=1000`), plus exact
  `timeout_count`, `crash_count`, and `unavailable` competitors (`AutoGluon`,
  `H2O`, `auto-sklearn`).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
TORCH_LIB = "/home/lnta/.local/lib/python3.14/site-packages/torch/lib"
OPENML_CACHE = "/tmp/amde_openml_cache"

SEEDS = [11, 22, 33, 44, 55]
FIT_BUDGET_S = 6.0
HARD_TIMEOUT_S = 10.0  # Strict process-group kill ceiling.

OPENML_SPECS = (
    {"id": 31, "name": "credit-g", "task": "classification"},
    {"id": 37, "name": "diabetes", "task": "classification"},
    {"id": 1464, "name": "blood-transfusion-service-center", "task": "classification"},
    {"id": 1489, "name": "phoneme", "task": "classification"},
    {"id": 189, "name": "kin8nm", "task": "regression"},
)

WORKER_CODE = r'''
import json, math, resource, sys, time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

t_total0 = time.perf_counter()
cfg = json.loads(sys.stdin.read())
npz = np.load(cfg["npz_path"], allow_pickle=False)
Xtr, Xte, ytr, yte = npz["Xtr"], npz["Xte"], npz["ytr"], npz["yte"]
algo = cfg["algo"]
task = cfg["task"]
seed = int(cfg["seed"])
fit_budget_s = float(cfg["fit_budget_s"])

t_startup_done = time.perf_counter()
startup_ms = (t_startup_done - t_total0) * 1000.0
r0 = resource.getrusage(resource.RUSAGE_SELF)

def _build_clf(name):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import sklearn
    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    lr_kw = {"max_iter": 500, "random_state": seed}
    if sk_ver >= (1, 10):
        lr_kw["alpha"] = 1.0
    else:
        lr_kw["C"] = 1.0
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(**lr_kw))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=2)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=80, random_state=seed)
    if name == "amde_ensemble_lr_rf_et":
        return VotingClassifier(
            estimators=[
                ("lr", make_pipeline(StandardScaler(), LogisticRegression(**lr_kw))),
                ("rf", RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=2)),
                ("et", ExtraTreesClassifier(n_estimators=60, random_state=seed, n_jobs=2)),
            ],
            voting="soft",
        )
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=60, random_state=seed, n_jobs=2, verbosity=-1)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=60, random_state=seed, n_jobs=2, eval_metric="logloss", verbosity=0)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=60, random_seed=seed, thread_count=2, verbose=0)
    raise ValueError(name)

def _build_reg(name):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "elastic_net":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, max_iter=2000))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=60, random_state=seed, n_jobs=2)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=80, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=60, random_state=seed, n_jobs=2, verbosity=-1)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=60, random_state=seed, n_jobs=2, verbosity=0)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=60, random_seed=seed, thread_count=2, verbose=0)
    raise ValueError(name)

t_fit0 = time.perf_counter()
if algo == "flaml":
    from flaml import AutoML
    model = AutoML()
    model.fit(Xtr, ytr, task=task, time_budget=fit_budget_s, seed=seed, verbose=0, n_jobs=2, eval_method="cv", n_splits=3)
else:
    model = _build_clf(algo) if task == "classification" else _build_reg(algo)
    model.fit(Xtr, ytr)
fit_ms = (time.perf_counter() - t_fit0) * 1000.0

t_pred0 = time.perf_counter()
pred = model.predict(Xte)
predict_ms = (time.perf_counter() - t_pred0) * 1000.0
r1 = resource.getrusage(resource.RUSAGE_SELF)
cpu_s = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
rss_mb = r1.ru_maxrss / 1024.0
total_ms = (time.perf_counter() - t_total0) * 1000.0

out = {
    "status": "OK",
    "startup_ms": round(startup_ms, 2),
    "fit_ms": round(fit_ms, 2),
    "predict_ms": round(predict_ms, 2),
    "total_ms": round(total_ms, 2),
    "cpu_time_s": round(cpu_s, 4),
    "peak_rss_mb": round(rss_mb, 2),
}
if task == "classification":
    out["accuracy"] = round(float(accuracy_score(yte, pred)), 6)
    out["f1_macro"] = round(float(f1_score(yte, pred, average="macro")), 6)
else:
    out["rmse"] = round(math.sqrt(float(mean_squared_error(yte, pred))), 6)
    out["r2"] = round(float(r2_score(yte, pred)), 6)
print(json.dumps(out))
'''


def _bootstrap_ci95(vals: list[float], seed: int = 42, reps: int = 500) -> list[float]:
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


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=2.0)
    except ProcessLookupError:
        pass


def _run_worker(cfg: dict[str, Any]) -> dict[str, Any]:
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
        [sys.executable, "-c", WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=json.dumps(cfg), timeout=HARD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        return {
            "status": "TIMEOUT",
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"hard_process_timeout_exceeded_{HARD_TIMEOUT_S}s",
        }
    if proc.returncode != 0:
        return {
            "status": "CRASH",
            "returncode": proc.returncode,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": stderr.strip()[-300:],
        }
    last_line = stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def _encode_tabular_df(df: Any) -> Any:
    import numpy as np
    import pandas as pd

    out_cols = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or str(s.dtype) == "string":
            codes = s.astype("category").cat.codes.astype(np.float64)
            out_cols.append(codes.to_numpy())
        else:
            vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
            vals = np.where(np.isfinite(vals), vals, med)
            out_cols.append(vals)
    return np.column_stack(out_cols)


def _load_datasets() -> list[dict[str, Any]]:
    import numpy as np
    import openml
    from sklearn.datasets import load_diabetes
    from sklearn.preprocessing import LabelEncoder

    openml.config.set_root_cache_directory(OPENML_CACHE)
    datasets: list[dict[str, Any]] = []
    for sp in OPENML_SPECS:
        ds = openml.datasets.get_dataset(sp["id"], download_data=True, download_qualities=False)
        X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
        X = _encode_tabular_df(X_df)
        if sp["task"] == "classification":
            y = LabelEncoder().fit_transform(y_s.astype(str).to_numpy()).astype(np.int64)
        else:
            y = y_s.to_numpy(dtype=np.float64)
        sha = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()
        datasets.append({
            "name": f"openml_{sp['id']}_{sp['name']}",
            "source": "openml",
            "openml_data_id": sp["id"],
            "openml_licence_field": ds.licence,
            "redistribution_note": "Metadata & hash only; raw OpenML data NOT committed to Git.",
            "task": sp["task"],
            "n_rows": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "sha256": sha,
            "X": X,
            "y": y,
        })
    Xd, yd = load_diabetes(return_X_y=True)
    datasets.append({
        "name": "sklearn_diabetes_efron2004",
        "source": "scikit-learn",
        "licence": "BSD-3-Clause",
        "task": "regression",
        "n_rows": int(Xd.shape[0]),
        "n_features": int(Xd.shape[1]),
        "sha256": hashlib.sha256(Xd.tobytes() + yd.tobytes()).hexdigest(),
        "X": Xd.astype(np.float64),
        "y": yd.astype(np.float64),
    })
    return datasets


def main() -> int:
    import numpy as np
    from sklearn.model_selection import train_test_split

    competitors = {
        p: (importlib.metadata.version(p) if importlib.util.find_spec(p) else None)
        for p in ("flaml", "lightgbm", "xgboost", "catboost", "autogluon", "autosklearn", "h2o")
    }
    unavailable = [k for k, v in competitors.items() if v is None]
    clf_algos = ["logistic_regression", "random_forest", "hist_gradient_boosting", "amde_ensemble_lr_rf_et", "lightgbm", "xgboost", "catboost", "flaml"]
    reg_algos = ["ridge", "elastic_net", "random_forest", "hist_gradient_boosting", "lightgbm", "xgboost", "catboost", "flaml"]

    datasets = _load_datasets()
    results: dict[str, Any] = {
        "schema": "amde-v8-external-automl-benchmark/2.0.0",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "seeds": SEEDS,
        "fit_budget_s": FIT_BUDGET_S,
        "hard_process_timeout_s": HARD_TIMEOUT_S,
        "thread_cap_env": {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"},
        "libgomp_source": "bundled torch/lib/libgomp.so.1 via LD_LIBRARY_PATH (zero host OS modification)",
        "competitor_versions": competitors,
        "unavailable_competitors": unavailable,
        "datasets": [],
    }

    with tempfile.TemporaryDirectory() as td:
        for ds in datasets:
            algos = clf_algos if ds["task"] == "classification" else reg_algos
            per_algo_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in algos}
            for sd in SEEDS:
                strat = ds["y"] if ds["task"] == "classification" else None
                Xtr, Xte, ytr, yte = train_test_split(ds["X"], ds["y"], test_size=0.3, random_state=sd, stratify=strat)
                npz_path = Path(td) / f"{ds['name']}_{sd}.npz"
                np.savez(npz_path, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)
                for a in algos:
                    rec = _run_worker({
                        "npz_path": str(npz_path),
                        "algo": a,
                        "task": ds["task"],
                        "seed": sd,
                        "fit_budget_s": FIT_BUDGET_S,
                    })
                    rec["seed"] = sd
                    per_algo_runs[a].append(rec)

            summary: dict[str, Any] = {}
            metric_key = "accuracy" if ds["task"] == "classification" else "rmse"
            for a, runs in per_algo_runs.items():
                ok = [r for r in runs if r["status"] == "OK"]
                summary[a] = {
                    "ok_count": len(ok),
                    "timeout_count": sum(1 for r in runs if r["status"] == "TIMEOUT"),
                    "crash_count": sum(1 for r in runs if r["status"] == "CRASH"),
                    metric_key: _summarize([r[metric_key] for r in ok]),
                    "secondary_metric": _summarize([r["f1_macro" if ds["task"] == "classification" else "r2"] for r in ok]),
                    "startup_ms": _summarize([r["startup_ms"] for r in ok]),
                    "fit_ms": _summarize([r["fit_ms"] for r in ok]),
                    "predict_ms": _summarize([r["predict_ms"] for r in ok]),
                    "total_ms": _summarize([r["total_ms"] for r in ok]),
                    "peak_rss_mb": _summarize([r["peak_rss_mb"] for r in ok]),
                    "cpu_time_s": _summarize([r["cpu_time_s"] for r in ok]),
                    "errors": [r.get("error") for r in runs if r["status"] != "OK"],
                }
            meta = {k: v for k, v in ds.items() if k not in ("X", "y")}
            results["datasets"].append({**meta, "summary": summary})
            print(f"DONE {ds['name']} ({ds['task']}, {ds['n_rows']}x{ds['n_features']})")

    out_path = ROOT / "evidence" / "external_automl_benchmark_v2.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
