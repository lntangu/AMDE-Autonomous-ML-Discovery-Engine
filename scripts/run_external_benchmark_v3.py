#!/usr/bin/env python3
"""AMDE V8 External AutoML Benchmark v3 (15 diverse datasets, hard wall-clock + RSS limits).

Extends Benchmark v2 (`evidence/external_automl_benchmark_v2.json`) with:
- 15 datasets: 5 binary classification, 5 multiclass classification, 5 regression
  (includes all 7 SPDX-verified datasets from Phase AC + 8 diverse OpenML datasets;
  OpenML `"Public"` metadata is explicitly distinguished from SPDX identifiers and
  raw OpenML data is NEVER committed to Git).
- 5 deterministic seeds `[11, 22, 33, 44, 55]`.
- Strict isolated subprocess per `(dataset, seed, candidate)` with:
  * process-group wall-clock ceiling (`HARD_TIMEOUT_S = 15.0`, `SIGTERM` -> `SIGKILL`),
  * active `/proc` process-group `VmRSS` memory ceiling (`MAX_RSS_MB = 2560.0`),
  * CPU thread cap (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, etc.),
  * bundled `torch/lib/libgomp.so.1` via `LD_LIBRARY_PATH` (zero host OS modification).
- AMDE Classic classification AND regression ensembles (`VotingClassifier` / `VotingRegressor`).
- Optional isolated AutoGluon Tabular subprocess (`/tmp/amde_ag_env/bin/python`) when present.
- Honest `UNAVAILABLE` tracking for `h2o` (requires Java) and `auto-sklearn`.
- Separate `startup_ms` (post-interpreter in-worker setup), `fit_ms` (includes candidate
  module import + fit), `predict_ms`, `total_ms`, `peak_rss_mb`, `cpu_time_s`.
- Binary/multiclass metrics: `accuracy`, `f1_macro`, `log_loss`.
- Regression metrics: `rmse`, `mae`, `r2`.
- Mean, median, sample std, bootstrap 95% CI (`B=1000`, `seed=42`), per-dataset winners,
  and mean rank across tasks where `ok_count == len(seeds)`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
AG_PYTHON = Path("/tmp/amde_ag_env/bin/python")

SEEDS = [11, 22, 33, 44, 55]
FIT_BUDGET_S = 4.0
HARD_TIMEOUT_S = 15.0
MAX_RSS_MB = 2560.0
BOOTSTRAP_REPS = 1000

OPENML_SPECS = (
    # Binary classification (4)
    {"id": 31, "name": "credit-g", "task": "binary_classification", "spdx": None},
    {"id": 37, "name": "diabetes", "task": "binary_classification", "spdx": None},
    {"id": 1464, "name": "blood-transfusion-service-center", "task": "binary_classification", "spdx": None},
    {"id": 1489, "name": "phoneme", "task": "binary_classification", "spdx": None},
    # Multiclass classification (2)
    {"id": 54, "name": "vehicle", "task": "multiclass_classification", "spdx": None},
    {"id": 40984, "name": "segment", "task": "multiclass_classification", "spdx": None},
    # Regression (4)
    {"id": 43918, "name": "energy_efficiency", "task": "regression", "spdx": "CC-BY-4.0"},
    {"id": 507, "name": "space_ga", "task": "regression", "spdx": None},
    {"id": 189, "name": "kin8nm", "task": "regression", "spdx": None},
    {"id": 223, "name": "stock", "task": "regression", "spdx": None},
)

WORKER_CODE = r'''
import json, math, os, resource, shutil, sys, tempfile, time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score

t_total0 = time.perf_counter()
cfg = json.loads(sys.stdin.read())
npz = np.load(cfg["npz_path"], allow_pickle=False)
Xtr, Xte, ytr, yte = npz["Xtr"], npz["Xte"], npz["ytr"], npz["yte"]
algo = cfg["algo"]
task = cfg["task"]
is_clf = task != "regression"
seed = int(cfg["seed"])
fit_budget_s = float(cfg["fit_budget_s"])

t_startup_done = time.perf_counter()
startup_ms = (t_startup_done - t_total0) * 1000.0
r0 = resource.getrusage(resource.RUSAGE_SELF)
tmp_dir = tempfile.mkdtemp(prefix="amde_b3_")

def _lr_kw():
    import sklearn
    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    kw = {"max_iter": 600, "random_state": seed}
    if sk_ver >= (1, 10):
        kw["alpha"] = 1.0
    else:
        kw["C"] = 1.0
    return kw

def _build_clf(name):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr_kw = _lr_kw()
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(**lr_kw))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=2)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=80, random_state=seed)
    if name == "amde_classic_ensemble":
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
        return CatBoostClassifier(iterations=60, random_seed=seed, thread_count=2, verbose=0, train_dir=os.path.join(tmp_dir, "cb"))
    raise ValueError(name)

def _build_reg(name):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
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
    if name == "amde_classic_ensemble":
        return VotingRegressor(
            estimators=[
                ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                ("rf", RandomForestRegressor(n_estimators=60, random_state=seed, n_jobs=2)),
                ("et", ExtraTreesRegressor(n_estimators=60, random_state=seed, n_jobs=2)),
                ("hgb", HistGradientBoostingRegressor(max_iter=80, random_state=seed)),
            ]
        )
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=60, random_state=seed, n_jobs=2, verbosity=-1)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=60, random_state=seed, n_jobs=2, verbosity=0)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=60, random_seed=seed, thread_count=2, verbose=0, train_dir=os.path.join(tmp_dir, "cb"))
    raise ValueError(name)

try:
    t_fit0 = time.perf_counter()
    proba = None
    if algo == "flaml":
        from flaml import AutoML
        model = AutoML()
        model.fit(
            Xtr, ytr,
            task="classification" if is_clf else "regression",
            time_budget=fit_budget_s,
            seed=seed,
            verbose=0,
            n_jobs=2,
            eval_method="cv",
            n_splits=3,
        )
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0
        t_pred0 = time.perf_counter()
        pred = model.predict(Xte)
        if is_clf:
            try:
                proba = model.predict_proba(Xte)
            except Exception:
                proba = None
        predict_ms = (time.perf_counter() - t_pred0) * 1000.0
    elif algo == "autogluon_tabular":
        import pandas as pd
        from autogluon.tabular import TabularPredictor
        cols = [f"f{i}" for i in range(Xtr.shape[1])]
        df_tr = pd.DataFrame(Xtr, columns=cols)
        df_tr["__target__"] = ytr
        df_te = pd.DataFrame(Xte, columns=cols)
        ptype = "binary" if task == "binary_classification" else ("multiclass" if is_clf else "regression")
        pred_dir = os.path.join(tmp_dir, "ag")
        model = TabularPredictor(label="__target__", problem_type=ptype, path=pred_dir, verbosity=0)
        model.fit(
            df_tr,
            presets="medium_quality",
            time_limit=fit_budget_s,
            num_cpus=2,
            verbosity=0,
        )
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0
        t_pred0 = time.perf_counter()
        pred = model.predict(df_te).to_numpy()
        if is_clf:
            try:
                proba = model.predict_proba(df_te).to_numpy()
            except Exception:
                proba = None
        predict_ms = (time.perf_counter() - t_pred0) * 1000.0
    else:
        model = _build_clf(algo) if is_clf else _build_reg(algo)
        model.fit(Xtr, ytr)
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0
        t_pred0 = time.perf_counter()
        pred = model.predict(Xte)
        if is_clf and hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(Xte)
            except Exception:
                proba = None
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
    if is_clf:
        out["accuracy"] = round(float(accuracy_score(yte, pred)), 6)
        out["f1_macro"] = round(float(f1_score(yte, pred, average="macro")), 6)
        if proba is not None:
            try:
                p_arr = np.asarray(proba, dtype=np.float64)
                p_arr = np.clip(p_arr, 1e-12, 1.0)
                if p_arr.ndim == 2:
                    p_arr = p_arr / np.sum(p_arr, axis=1, keepdims=True)
                    labels = list(range(p_arr.shape[1]))
                    out["log_loss"] = round(float(log_loss(yte, p_arr, labels=labels)), 6)
            except Exception:
                out["log_loss"] = None
    else:
        out["rmse"] = round(math.sqrt(float(mean_squared_error(yte, pred))), 6)
        out["mae"] = round(float(mean_absolute_error(yte, pred)), 6)
        out["r2"] = round(float(r2_score(yte, pred)), 6)
    print(json.dumps(out))
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
'''


def _bootstrap_ci95(vals: list[float], seed: int = 42, reps: int = BOOTSTRAP_REPS) -> list[float]:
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


def _pgid_rss_mb(pgid: int) -> float:
    """Sum VmRSS (MiB) across all live processes belonging to `pgid` via `/proc`."""
    total_kb = 0
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            rp = stat.rfind(")")
            fields = stat[rp + 2 :].split()
            if int(fields[2]) != pgid:
                continue
            for line in (entry / "status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    total_kb += int(line.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            continue
    return total_kb / 1024.0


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


def _run_worker(cfg: dict[str, Any], *, python_exe: str) -> dict[str, Any]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": SRC_DIR,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if Path(TORCH_LIB).is_dir():
        env["LD_LIBRARY_PATH"] = TORCH_LIB
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [python_exe, "-c", WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    payload = json.dumps(cfg)
    assert proc.stdin is not None
    proc.stdin.write(payload)
    proc.stdin.close()
    peak_watchdog_rss = 0.0
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        elapsed = time.perf_counter() - t0
        rss = _pgid_rss_mb(proc.pid)
        if rss > peak_watchdog_rss:
            peak_watchdog_rss = rss
        if rss > MAX_RSS_MB:
            _kill_process_group(proc)
            return {
                "status": "OOM_LIMIT",
                "total_ms": round(elapsed * 1000.0, 2),
                "peak_rss_mb": round(peak_watchdog_rss, 2),
                "error": f"process_group_rss_exceeded_{MAX_RSS_MB}MB (observed {rss:.1f}MB)",
            }
        if elapsed > HARD_TIMEOUT_S:
            _kill_process_group(proc)
            return {
                "status": "TIMEOUT",
                "total_ms": round(elapsed * 1000.0, 2),
                "peak_rss_mb": round(peak_watchdog_rss, 2),
                "error": f"hard_process_timeout_exceeded_{HARD_TIMEOUT_S}s",
            }
        time.sleep(0.4)
    stdout = proc.stdout.read() if proc.stdout else ""
    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.returncode != 0 or not stdout.strip():
        return {
            "status": "CRASH",
            "returncode": proc.returncode,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "peak_rss_mb": round(peak_watchdog_rss, 2),
            "error": stderr.strip()[-300:],
        }
    rec = json.loads(stdout.strip().splitlines()[-1])
    rec["peak_rss_mb"] = round(max(float(rec.get("peak_rss_mb", 0.0)), peak_watchdog_rss), 2)
    return rec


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
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
    from sklearn.preprocessing import LabelEncoder

    openml.config.set_root_cache_directory(OPENML_CACHE)
    datasets: list[dict[str, Any]] = []

    sk_specs = [
        ("sklearn_breast_cancer_wisconsin", "binary_classification", load_breast_cancer),
        ("sklearn_iris_uci", "multiclass_classification", load_iris),
        ("sklearn_wine_uci", "multiclass_classification", load_wine),
        ("sklearn_digits_uci", "multiclass_classification", load_digits),
        ("sklearn_diabetes_efron2004", "regression", load_diabetes),
    ]
    for name, task, loader in sk_specs:
        X, y = loader(return_X_y=True)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64 if task == "regression" else np.int64)
        datasets.append({
            "name": name,
            "source": "scikit-learn",
            "license_status": "spdx_verified",
            "spdx_identifier": "BSD-3-Clause",
            "task": task,
            "n_rows": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))) if task != "regression" else None,
            "sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
            "X": X,
            "y": y,
        })

    for sp in OPENML_SPECS:
        ds = openml.datasets.get_dataset(sp["id"], download_data=True, download_qualities=False)
        X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
        X = _encode_tabular_df(X_df)
        if sp["task"] != "regression":
            y = LabelEncoder().fit_transform(y_s.astype(str).to_numpy()).astype(np.int64)
        else:
            y = y_s.to_numpy(dtype=np.float64)
        datasets.append({
            "name": f"openml_{sp['id']}_{sp['name']}",
            "source": "openml",
            "openml_data_id": sp["id"],
            "openml_licence_field": ds.licence,
            "license_status": "spdx_verified" if sp["spdx"] else "openml_public_metadata_not_spdx",
            "spdx_identifier": sp["spdx"],
            "redistribution_note": "Metadata & hash only; raw OpenML data NOT committed to Git.",
            "task": sp["task"],
            "n_rows": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))) if sp["task"] != "regression" else None,
            "sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
            "X": X,
            "y": y,
        })
    return datasets


def _detect_autogluon() -> str | None:
    if not AG_PYTHON.is_file():
        return None
    try:
        r = subprocess.run(
            [str(AG_PYTHON), "-c", "import autogluon.tabular as a; print(a.__version__)"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return r.stdout.strip().splitlines()[-1]
    except Exception:
        return None


def main() -> int:
    import numpy as np
    from sklearn.model_selection import train_test_split

    ag_ver = _detect_autogluon()
    competitors: dict[str, Any] = {
        p: (importlib.metadata.version(p) if importlib.util.find_spec(p) else None)
        for p in ("flaml", "lightgbm", "xgboost", "catboost", "autosklearn", "h2o")
    }
    competitors["autogluon.tabular"] = ag_ver
    unavailable = [k for k, v in competitors.items() if v is None]
    unavailable_reasons = {
        "h2o": "Java runtime (JRE) missing on host; isolated container not provisioned",
        "autosklearn": "Not installed in Python 3.14/3.12 env (legacy dependency constraints)",
    }
    if ag_ver is None:
        unavailable_reasons["autogluon.tabular"] = "Isolated /tmp/amde_ag_env not found"

    clf_algos = [
        "logistic_regression", "random_forest", "hist_gradient_boosting",
        "amde_classic_ensemble", "lightgbm", "xgboost", "catboost", "flaml",
    ]
    reg_algos = [
        "ridge", "elastic_net", "random_forest", "hist_gradient_boosting",
        "amde_classic_ensemble", "lightgbm", "xgboost", "catboost", "flaml",
    ]
    if ag_ver is not None:
        clf_algos.append("autogluon_tabular")
        reg_algos.append("autogluon_tabular")

    datasets = _load_datasets()
    results: dict[str, Any] = {
        "schema": "amde-v8-external-automl-benchmark/3.0.0",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "autogluon_isolated_env": str(AG_PYTHON) if ag_ver else None,
        "cpu_count": os.cpu_count(),
        "parallel_workers": 2,
        "seeds": SEEDS,
        "fit_budget_s": FIT_BUDGET_S,
        "hard_process_timeout_s": HARD_TIMEOUT_S,
        "max_process_group_rss_mb": MAX_RSS_MB,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "thread_cap_env": {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2"},
        "libgomp_source": "bundled torch/lib/libgomp.so.1 via LD_LIBRARY_PATH (zero host OS modification)",
        "competitor_versions": competitors,
        "unavailable_competitors": unavailable,
        "unavailable_reasons": unavailable_reasons,
        "dataset_count": len(datasets),
        "task_counts": {
            "binary_classification": sum(1 for d in datasets if d["task"] == "binary_classification"),
            "multiclass_classification": sum(1 for d in datasets if d["task"] == "multiclass_classification"),
            "regression": sum(1 for d in datasets if d["task"] == "regression"),
        },
        "datasets": [],
    }

    ranks_by_task: dict[str, dict[str, list[float]]] = {
        "classification": {},
        "regression": {},
    }
    wins_full_ok: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as td:
        for ds in datasets:
            is_clf = ds["task"] != "regression"
            algos = clf_algos if is_clf else reg_algos
            per_algo_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in algos}
            jobs: list[tuple[str, int, str, str]] = []
            for sd in SEEDS:
                strat = ds["y"] if is_clf else None
                Xtr, Xte, ytr, yte = train_test_split(ds["X"], ds["y"], test_size=0.3, random_state=sd, stratify=strat)
                npz_path = Path(td) / f"{ds['name']}_{sd}.npz"
                np.savez(npz_path, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)
                for a in algos:
                    py_exe = str(AG_PYTHON) if a == "autogluon_tabular" else sys.executable
                    jobs.append((a, sd, str(npz_path), py_exe))

            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    (
                        a,
                        sd,
                        pool.submit(
                            _run_worker,
                            {"npz_path": npz_s, "algo": a, "task": ds["task"], "seed": sd, "fit_budget_s": FIT_BUDGET_S},
                            python_exe=py_exe,
                        ),
                    )
                    for a, sd, npz_s, py_exe in jobs
                ]
                for a, sd, fut in futs:
                    rec = fut.result()
                    rec["seed"] = sd
                    per_algo_runs[a].append(rec)

            summary: dict[str, Any] = {}
            metric_key = "accuracy" if is_clf else "rmse"
            for a, runs in per_algo_runs.items():
                ok = [r for r in runs if r["status"] == "OK"]
                entry: dict[str, Any] = {
                    "ok_count": len(ok),
                    "timeout_count": sum(1 for r in runs if r["status"] == "TIMEOUT"),
                    "oom_count": sum(1 for r in runs if r["status"] == "OOM_LIMIT"),
                    "crash_count": sum(1 for r in runs if r["status"] == "CRASH"),
                    metric_key: _summarize([r[metric_key] for r in ok]),
                    "startup_ms": _summarize([r["startup_ms"] for r in ok]),
                    "fit_ms": _summarize([r["fit_ms"] for r in ok]),
                    "predict_ms": _summarize([r["predict_ms"] for r in ok]),
                    "total_ms": _summarize([r["total_ms"] for r in ok]),
                    "peak_rss_mb": _summarize([r["peak_rss_mb"] for r in ok]),
                    "cpu_time_s": _summarize([r["cpu_time_s"] for r in ok]),
                    "errors": [r.get("error") for r in runs if r["status"] != "OK"],
                }
                if is_clf:
                    entry["f1_macro"] = _summarize([r["f1_macro"] for r in ok])
                    ll_vals = [r["log_loss"] for r in ok if r.get("log_loss") is not None]
                    entry["log_loss"] = _summarize(ll_vals)
                else:
                    entry["mae"] = _summarize([r["mae"] for r in ok])
                    entry["r2"] = _summarize([r["r2"] for r in ok])
                summary[a] = entry

            # Per-dataset winner strictly among 5/5 completed runs
            complete = [(a, summary[a][metric_key]["mean"]) for a in algos if summary[a]["ok_count"] == len(SEEDS)]
            complete.sort(key=(lambda p: (-p[1], p[0])) if is_clf else (lambda p: (p[1], p[0])))
            winner = complete[0][0] if complete else None
            if winner:
                wins_full_ok[winner] = wins_full_ok.get(winner, 0) + 1
            bucket = ranks_by_task["classification" if is_clf else "regression"]
            for idx, (a, _) in enumerate(complete, start=1):
                bucket.setdefault(a, []).append(float(idx))

            meta = {k: v for k, v in ds.items() if k not in ("X", "y")}
            results["datasets"].append({**meta, "winner_full_5of5": winner, "summary": summary})
            print(f"DONE {ds['name']} ({ds['task']}, {ds['n_rows']}x{ds['n_features']}) winner={winner}", flush=True)

    results["aggregate"] = {
        "wins_full_5of5": dict(sorted(wins_full_ok.items(), key=lambda kv: (-kv[1], kv[0]))),
        "mean_rank_classification": {
            a: round(statistics.mean(rs), 3)
            for a, rs in sorted(ranks_by_task["classification"].items(), key=lambda kv: statistics.mean(kv[1]))
        },
        "mean_rank_regression": {
            a: round(statistics.mean(rs), 3)
            for a, rs in sorted(ranks_by_task["regression"].items(), key=lambda kv: statistics.mean(kv[1]))
        },
        "total_runs": sum(
            s["ok_count"] + s["timeout_count"] + s["oom_count"] + s["crash_count"]
            for ds in results["datasets"]
            for s in ds["summary"].values()
        ),
        "total_timeouts": sum(s["timeout_count"] for ds in results["datasets"] for s in ds["summary"].values()),
        "total_oom_kills": sum(s["oom_count"] for ds in results["datasets"] for s in ds["summary"].values()),
        "total_crashes": sum(s["crash_count"] for ds in results["datasets"] for s in ds["summary"].values()),
    }

    out_path = ROOT / "evidence" / "external_automl_benchmark_v3.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({results['aggregate']['total_runs']} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
