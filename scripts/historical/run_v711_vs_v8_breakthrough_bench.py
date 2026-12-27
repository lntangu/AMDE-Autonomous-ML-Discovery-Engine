"""Fair, reproducible V7.1.1 vs V8 Slice 1 vs V8 AdaptiveDiscoveryEngine benchmark.

Compares identical datasets, identical train/test splits, identical seeds, identical
CPU budget (n_jobs=1, 8.0s wall budget), recording accuracy/f1/log_loss/brier (clf),
rmse/mae/r2 (reg), wall-clock ms, peak RSS delta (MB), and NaN/replay robustness.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from amde.wrapper import AMDEClassifier, AMDERegressor
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine, verify_and_replay_bundle
from amde_v8.pipeline import DiscoveryPipeline

SEEDS = (11, 22, 33)
TIME_BUDGET_S = 8.0


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _load_real_datasets() -> list[dict[str, Any]]:
    ds: list[dict[str, Any]] = []
    X, y = load_breast_cancer(return_X_y=True)
    ds.append({"name": "breast_cancer", "task": "classification", "source": "sklearn/BSD-3-Clause", "X": X.astype(np.float64), "y": y})
    X, y = load_wine(return_X_y=True)
    ds.append({"name": "wine", "task": "classification", "source": "sklearn/BSD-3-Clause", "X": X.astype(np.float64), "y": y})
    X, y = load_digits(return_X_y=True)
    ds.append({"name": "digits", "task": "classification", "source": "sklearn/BSD-3-Clause", "X": X.astype(np.float64), "y": y})
    # Missing-value robustness stress on real breast_cancer (5% MCAR NaN).
    Xn, yn = load_breast_cancer(return_X_y=True)
    Xn = Xn.astype(np.float64).copy()
    rng = np.random.default_rng(2026)
    Xn[rng.random(Xn.shape) < 0.05] = np.nan
    ds.append({"name": "breast_cancer_nan5pct", "task": "classification", "source": "sklearn/BSD-3-Clause+MCAR_5pct_NaN", "X": Xn, "y": yn})
    X, y = load_diabetes(return_X_y=True)
    ds.append({"name": "diabetes", "task": "regression", "source": "sklearn/BSD-3-Clause", "X": X.astype(np.float64), "y": y.astype(np.float64)})

    # Optional real OpenML regression datasets from local cache if available (zero network).
    cache_root = Path("/tmp/amde_openml_cache")
    if cache_root.exists():
        import openml

        openml.config.set_root_cache_directory(str(cache_root))
        for did, label in ((507, "space_ga"), (531, "boston_excluded_check"), (42225, "diamonds_skip")):
            if label.endswith("_check") or label.endswith("_skip"):
                continue
            try:
                od = openml.datasets.get_dataset(did, download_data=False, download_qualities=False)
                Xdf, yser, _, _ = od.get_data(target=od.default_target_attribute, dataset_format="dataframe")
                num = Xdf.select_dtypes(include=["number"]).to_numpy(dtype=np.float64)
                yv = np.asarray(yser, dtype=np.float64)
                ok = np.isfinite(yv)
                if num.shape[1] >= 2 and ok.sum() >= 200:
                    ds.append({"name": f"openml_{label}_{did}", "task": "regression", "source": f"openml/{did}/local_cache", "X": num[ok], "y": yv[ok]})
            except Exception:
                pass
    return ds


def _eval_v711(task: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, seed: int) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        if task == "classification":
            est = AMDEClassifier(
                time_budget_s=int(TIME_BUDGET_S),
                random_state=seed,
                use_stacking=True,
                n_jobs=1,
                verbose=0,
            )
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            out: dict[str, Any] = {
                "status": "OK",
                "accuracy": round(float(accuracy_score(yte, pred)), 6),
                "balanced_accuracy": round(float(balanced_accuracy_score(yte, pred)), 6),
                "f1_macro": round(float(f1_score(yte, pred, average="macro")), 6),
            }
            try:
                proba = est.predict_proba(Xte)
                out["log_loss"] = round(float(log_loss(yte, proba)), 6)
            except Exception:
                out["log_loss"] = None
        else:
            est = AMDERegressor(
                time_budget_s=int(TIME_BUDGET_S),
                random_state=seed,
                use_stacking=True,
                n_jobs=1,
                verbose=0,
            )
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            out = {
                "status": "OK",
                "rmse": round(math.sqrt(float(mean_squared_error(yte, pred))), 6),
                "mae": round(float(mean_absolute_error(yte, pred)), 6),
                "r2": round(float(r2_score(yte, pred)), 6),
            }
    except Exception as exc:
        out = {"status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["peak_tracemalloc_mb"] = round(peak / (1024.0 * 1024.0), 2)
    return out


def _eval_v8_slice1(task: str, Xtr: np.ndarray, ytr: np.ndarray, seed: int, td: str) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        cols = [f"f{i}" for i in range(Xtr.shape[1])]
        p = DiscoveryPipeline(Path(td) / f"s1_{seed}")
        rep = p.run(
            Xtr.tolist(),
            ytr.tolist(),
            cols,
            run_id=f"s1-{seed}",
            task=task,
            cv_folds=3,
            seed=seed,
            budget=4,
        )
        out: dict[str, Any] = {
            "status": rep.status,
            "best_cv_score": rep.best_cv_score,
            "best_candidate_id": rep.best_candidate_id,
            "candidates_planned": rep.candidates_planned,
            "note": "CV-only API (V8 Slice 1 DiscoveryPipeline does not expose held-out predict() or NaN imputation).",
        }
    except Exception as exc:
        out = {"status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["peak_tracemalloc_mb"] = round(peak / (1024.0 * 1024.0), 2)
    return out


def _eval_v8_adaptive(
    task: str,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    seed: int,
    td: str,
    *,
    include_gbdt: bool,
    tag: str,
) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        ws = Path(td) / f"{tag}_{seed}"
        eng = AdaptiveDiscoveryEngine(ws)
        rep = eng.discover_tabular(
            Xtr,
            ytr,
            X_test=Xte,
            y_test=yte,
            task=task,
            run_id=f"{tag}-{seed}",
            time_budget_s=TIME_BUDGET_S,
            seed=seed,
            include_optional_gbdt=include_gbdt,
            n_jobs=1,
        )
        replay = verify_and_replay_bundle(ws, rep.report_artifact_sha256)
        out: dict[str, Any] = {
            "status": rep.status,
            "selection_decision": rep.selection_decision,
            "selected_members": rep.selected_members,
            "calibration_decision": rep.calibration_decision,
            "pareto_count": len(rep.pareto_points),
            "halving_rounds": len(rep.halving_history),
            "replay_verified": bool(replay["verified"]),
            "memory_limit_enforced": bool(rep.resource_report.get("memory_limit_enforced", False)),
            **rep.test_metrics,
        }
    except Exception as exc:
        out = {"status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["peak_tracemalloc_mb"] = round(peak / (1024.0 * 1024.0), 2)
    return out


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 6) if vals else None


def main() -> int:
    datasets = _load_real_datasets()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="amde_v711_v8_") as td:
        for d in datasets:
            name, task, X, y = d["name"], d["task"], d["X"], d["y"]
            per_seed: list[dict[str, Any]] = []
            for seed in SEEDS:
                kw = {"stratify": y} if task == "classification" else {}
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, **kw)
                seed_dir = f"{td}/{name}"
                r_v711 = _eval_v711(task, Xtr, ytr, Xte, yte, seed)
                r_s1 = _eval_v8_slice1(task, Xtr, ytr, seed, seed_dir)
                r_v8_cpu = _eval_v8_adaptive(task, Xtr, ytr, Xte, yte, seed, seed_dir, include_gbdt=False, tag="v8_cpu")
                r_v8_gbdt = _eval_v8_adaptive(task, Xtr, ytr, Xte, yte, seed, seed_dir, include_gbdt=True, tag="v8_gbdt")
                per_seed.append(
                    {
                        "seed": seed,
                        "v711_classic": r_v711,
                        "v8_slice1_pipeline": r_s1,
                        "v8_adaptive_cpu": r_v8_cpu,
                        "v8_adaptive_gbdt": r_v8_gbdt,
                    }
                )
                print(
                    f"  {name} seed={seed}: v711={r_v711.get('status')}({r_v711.get('elapsed_ms')}ms) "
                    f"s1={r_s1.get('status')}({r_s1.get('elapsed_ms')}ms) "
                    f"v8cpu={r_v8_cpu.get('status')}({r_v8_cpu.get('elapsed_ms')}ms) "
                    f"v8gbdt={r_v8_gbdt.get('status')}({r_v8_gbdt.get('elapsed_ms')}ms)",
                    flush=True,
                )
            metric_key = "accuracy" if task == "classification" else "rmse"
            summary: dict[str, Any] = {}
            for method in ("v711_classic", "v8_slice1_pipeline", "v8_adaptive_cpu", "v8_adaptive_gbdt"):
                ok = [s[method] for s in per_seed if s[method].get("status") not in ("ERROR", "FAILED")]
                m_vals = [float(x[metric_key]) for x in ok if metric_key in x and x[metric_key] is not None]
                t_vals = [float(x[method]["elapsed_ms"]) for x in per_seed]
                p_vals = [float(x[method]["peak_tracemalloc_mb"]) for x in per_seed]
                summary[method] = {
                    "ok_runs": len(ok),
                    "total_runs": len(per_seed),
                    f"mean_{metric_key}": _mean(m_vals),
                    "mean_elapsed_ms": _mean(t_vals),
                    "mean_peak_tracemalloc_mb": _mean(p_vals),
                }
                if method == "v8_adaptive_cpu" or method == "v8_adaptive_gbdt":
                    summary[method]["replay_verified_count"] = sum(1 for x in ok if x.get("replay_verified"))
                    summary[method]["ensemble_selected_count"] = sum(1 for x in ok if x.get("selection_decision") == "SELECTED_CARUANA_ENSEMBLE")
                    if task == "classification":
                        summary[method]["mean_log_loss"] = _mean([float(x["log_loss"]) for x in ok if x.get("log_loss") is not None])
                        summary[method]["mean_brier"] = _mean([float(x["brier"]) for x in ok if x.get("brier") is not None])
                    else:
                        summary[method]["mean_r2"] = _mean([float(x["r2"]) for x in ok if x.get("r2") is not None])
                elif method == "v711_classic":
                    if task == "classification":
                        summary[method]["mean_log_loss"] = _mean([float(x["log_loss"]) for x in ok if x.get("log_loss") is not None])
                    else:
                        summary[method]["mean_r2"] = _mean([float(x["r2"]) for x in ok if x.get("r2") is not None])
            rows.append(
                {
                    "name": name,
                    "task": task,
                    "source": d["source"],
                    "shape": [int(X.shape[0]), int(X.shape[1])],
                    "summary": summary,
                    "per_seed": per_seed,
                }
            )
            print(f"[{name}] {json.dumps(summary)}", flush=True)

    payload = {
        "schema": "amde-v711-vs-v8-breakthrough-bench/1.0.0",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seeds": list(SEEDS),
        "time_budget_s": TIME_BUDGET_S,
        "n_jobs": 1,
        "process_peak_rss_mb": _rss_mb(),
        "lightgbm_loadable": False,
        "note": "Fair head-to-head on identical splits, seeds, n_jobs=1, time_budget_s=8.0. V8 Slice 1 DiscoveryPipeline is CV-only and rejects NaN; V8 AdaptiveDiscoveryEngine runs multi-fidelity screening, OOF Caruana, calibration gate, drift check, and verifiable CAS+WAL replay.",
        "datasets": rows,
    }
    try:
        import lightgbm  # noqa: F401

        payload["lightgbm_loadable"] = True
    except (ImportError, OSError):
        pass

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evidence/v711_vs_v8_breakthrough_bench_v1.json")
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
