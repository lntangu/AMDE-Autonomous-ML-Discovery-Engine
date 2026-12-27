#!/usr/bin/env python3
"""Workstream A (v2): Resource-Aware Caruana Regression Ensemble Benchmark (10 datasets x 5 seeds).

Compares resource-aware `run_oof_weighted_regression_ensemble` (`time_budget_s=8.0`,
`max_oof_samples=2500`, `n_splits=4`, `n_jobs=2`, bounded `max_estimators`) directly
against the saved v1 baseline results (`evidence/classic_regression_ensemble_eval_v1.json`)
using IDENTICAL datasets, splits, seeds (`[11, 22, 33, 44, 55]`), `15.0s` hard wall-clock
process-group kill, and `2560 MB` process-group `VmRSS` ceiling.

Records every run's `status` (`COMPLETED`, `PARTIAL_OOF_BUDGET_EXHAUSTED`,
`FINAL_FIT_INCOMPLETE`, `FALLBACK_RIDGE_BUDGET_EXHAUSTED`), timeouts, OOM kills, and crashes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
TORCH_LIB = "/home/lnta/.local/lib/python3.14/site-packages/torch/lib"
SEEDS = [11, 22, 33, 44, 55]
HARD_TIMEOUT_S = 15.0
MAX_RSS_MB = 2560.0

sys.path.insert(0, str(ROOT / "scripts"))
import run_external_benchmark_v3 as b3
import run_regression_ensemble_eval as v1

WORKER = r'''
import json, resource, sys, time
import numpy as np
from amde_v8.algorithm_ecosystem import run_oof_weighted_regression_ensemble

t0 = time.perf_counter()
cfg = json.loads(sys.stdin.read())
npz = np.load(cfg["npz_path"], allow_pickle=False)
Xtr, Xte, ytr, yte = npz["Xtr"], npz["Xte"], npz["ytr"], npz["yte"]
algo = cfg["algo"]
seed = int(cfg["seed"])
r0 = resource.getrusage(resource.RUSAGE_SELF)

if algo == "amde_oof_caruana_sklearn_ra":
    members = ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"]
    max_est = 40
elif algo == "amde_oof_caruana_full_ra":
    members = ["ridge", "extra_trees", "hist_gradient_boosting", "lightgbm", "xgboost", "catboost"]
    max_est = 45
else:
    raise ValueError(algo)

res = run_oof_weighted_regression_ensemble(
    members,
    Xtr, ytr, Xte, yte,
    n_splits=4,
    max_steps=16,
    seed=seed,
    time_budget_s=8.0,
    max_oof_samples=2500,
    n_jobs=2,
    max_estimators=max_est,
)
r1 = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps({
    "status": "OK",
    "ensemble_status": res["status"],
    "budget_exhausted": res["budget_exhausted"],
    "oof_subsampled": res["oof_subsampled"],
    "oof_sample_count": res["oof_sample_count"],
    "final_fit_sample_count": res["final_fit_sample_count"],
    "completed_oof_members": res["completed_oof_members"],
    "skipped_oof_members": res["skipped_oof_members"],
    "incomplete_final_members": res["incomplete_final_members"],
    "rmse": res["rmse"],
    "mae": res["mae"],
    "r2": res["r2"],
    "fit_ms": res["elapsed_ms"],
    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    "peak_rss_mb": round(r1.ru_maxrss / 1024.0, 2),
    "cpu_time_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 4),
    "weights": res["weights"],
}))
'''


def _run_ra_worker(cfg: dict[str, Any]) -> dict[str, Any]:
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
        [sys.executable, "-c", WORKER],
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
            return {"status": "OOM_LIMIT", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2)}
        if (time.perf_counter() - t0) > HARD_TIMEOUT_S:
            b3._kill_process_group(proc)
            return {"status": "TIMEOUT", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2)}
        time.sleep(0.35)
    out = proc.stdout.read() if proc.stdout else ""
    err = proc.stderr.read() if proc.stderr else ""
    if proc.returncode != 0 or not out.strip():
        return {"status": "CRASH", "total_ms": round((time.perf_counter() - t0) * 1000.0, 2), "peak_rss_mb": round(peak, 2), "error": err.strip()[-250:]}
    rec = json.loads(out.strip().splitlines()[-1])
    rec["peak_rss_mb"] = round(max(float(rec["peak_rss_mb"]), peak), 2)
    return rec


def main() -> int:
    from sklearn.model_selection import train_test_split

    v1_data = json.loads((ROOT / "evidence" / "classic_regression_ensemble_eval_v1.json").read_text())
    v1_by_name = {ds["name"]: ds for ds in v1_data["datasets"]}
    datasets = v1._load_reg_datasets()
    ra_algos = ["amde_oof_caruana_sklearn_ra", "amde_oof_caruana_full_ra"]

    ranks: dict[str, list[float]] = {}
    wins: dict[str, int] = {}
    out_ds: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        for ds in datasets:
            per: dict[str, list[dict[str, Any]]] = {a: [] for a in ra_algos}
            jobs = []
            for sd in SEEDS:
                Xtr, Xte, ytr, yte = train_test_split(ds["X"], ds["y"], test_size=0.3, random_state=sd)
                npz_p = Path(td) / f"{ds['name']}_{sd}.npz"
                np.savez(npz_p, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)
                for a in ra_algos:
                    jobs.append((a, sd, str(npz_p)))
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [(a, sd, pool.submit(_run_ra_worker, {"npz_path": npz_s, "algo": a, "seed": sd})) for a, sd, npz_s in jobs]
                for a, _sd, f in futs:
                    per[a].append(f.result())

            merged_summary = dict(v1_by_name[ds["name"]]["summary"])
            for a in ra_algos:
                runs = per[a]
                ok = [r for r in runs if r["status"] == "OK"]
                status_counts: dict[str, int] = {}
                for r in ok:
                    st = r["ensemble_status"]
                    status_counts[st] = status_counts.get(st, 0) + 1
                merged_summary[a] = {
                    "ok_count": len(ok),
                    "timeout_count": sum(1 for r in runs if r["status"] == "TIMEOUT"),
                    "oom_count": sum(1 for r in runs if r["status"] == "OOM_LIMIT"),
                    "crash_count": sum(1 for r in runs if r["status"] == "CRASH"),
                    "ensemble_status_counts": status_counts,
                    "rmse": v1._summarize([r["rmse"] for r in ok]),
                    "mae": v1._summarize([r["mae"] for r in ok]),
                    "r2": v1._summarize([r["r2"] for r in ok]),
                    "total_ms": v1._summarize([r["total_ms"] for r in ok]),
                    "peak_rss_mb": v1._summarize([r["peak_rss_mb"] for r in ok]),
                    "oof_subsampled_any": any(r.get("oof_subsampled") for r in ok),
                }

            all_algos = sorted(merged_summary)
            complete = sorted([(a, merged_summary[a]["rmse"]["mean"]) for a in all_algos if merged_summary[a]["ok_count"] == len(SEEDS)], key=lambda p: (p[1], p[0]))
            winner = complete[0][0] if complete else None
            if winner:
                wins[winner] = wins.get(winner, 0) + 1
            for idx, (a, _) in enumerate(complete, start=1):
                ranks.setdefault(a, []).append(float(idx))

            meta = {k: v for k, v in ds.items() if k not in ("X", "y")}
            out_ds.append({**meta, "winner_5of5": winner, "summary": merged_summary})
            sk_ra = merged_summary["amde_oof_caruana_sklearn_ra"]
            fu_ra = merged_summary["amde_oof_caruana_full_ra"]
            print(f"DONE {ds['name']:28s} sk_ra={sk_ra['ok_count']}/5({sk_ra['rmse']['mean']}, {sk_ra['ensemble_status_counts']}) full_ra={fu_ra['ok_count']}/5({fu_ra['rmse']['mean']}, {fu_ra['ensemble_status_counts']})", flush=True)

    report = {
        "schema": "amde-v8-classic-regression-ensemble-eval/2.0.0",
        "baseline_ref": "evidence/classic_regression_ensemble_eval_v1.json",
        "platform": platform.platform(),
        "seeds": SEEDS,
        "hard_timeout_s": HARD_TIMEOUT_S,
        "max_rss_mb": MAX_RSS_MB,
        "ra_config": {"time_budget_s": 8.0, "max_oof_samples": 2500, "n_splits": 4, "n_jobs": 2, "sklearn_max_estimators": 40, "full_max_estimators": 45},
        "dataset_count": len(out_ds),
        "aggregate": {
            "wins_5of5": dict(sorted(wins.items(), key=lambda kv: (-kv[1], kv[0]))),
            "mean_rank": {a: round(statistics.mean(rs), 3) for a, rs in sorted(ranks.items(), key=lambda kv: statistics.mean(kv[1]))},
            "ra_total_timeouts": sum(ds["summary"][a]["timeout_count"] for ds in out_ds for a in ra_algos),
            "ra_total_oom_kills": sum(ds["summary"][a]["oom_count"] for ds in out_ds for a in ra_algos),
            "ra_total_crashes": sum(ds["summary"][a]["crash_count"] for ds in out_ds for a in ra_algos),
        },
        "datasets": out_ds,
    }
    out = ROOT / "evidence" / "classic_regression_ensemble_eval_v2_ra.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("V2_RA_AGG:", json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
