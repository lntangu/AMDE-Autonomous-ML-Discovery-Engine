#!/usr/bin/env python3
"""Workstream B4: Targeted Classic Adaptive Caruana Stress Benchmark (isolated subprocesses).

Covers 5 representative regimes (5 seeds? 3 deterministic seeds for fast reproducibility):
- small (`180 x 8`)
- medium (`1500 x 16`)
- large (`12000 x 16`)
- high_dim (`400 x 120`)
- noisy_outlier (`1000 x 12`, heavy noise + 2% extreme training outliers)

Uses `select_adaptive_caruana_budget` + `run_oof_weighted_regression_ensemble` strictly
inside `X_train`/`y_train`, isolated with `15.0s` hard kill & `2560 MB` process-group RSS cap.
Note: Synthetic stress fixtures ONLY — not directly comparable to OpenML external benchmarks!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
TORCH_LIB = "/home/lnta/.local/lib/python3.14/site-packages/torch/lib"
HARD_TIMEOUT_S = 15.0
MAX_RSS_MB = 2560.0

sys.path.insert(0, str(ROOT / "scripts"))
import run_external_benchmark_v3 as b3

SCENARIOS = (
    ("small", 180, 8, False),
    ("medium", 1500, 16, False),
    ("large", 12000, 16, False),
    ("high_dim", 400, 120, False),
    ("noisy_outlier", 1000, 12, True),
)

WORKER = r'''
import json, resource, sys, time
import numpy as np
from amde_v8.algorithm_ecosystem import run_oof_weighted_regression_ensemble, select_adaptive_caruana_budget

t0 = time.perf_counter()
cfg = json.loads(sys.stdin.read())
npz = np.load(cfg["npz_path"], allow_pickle=False)
Xtr, Xte, ytr, yte = npz["Xtr"], npz["Xte"], npz["ytr"], npz["yte"]
seed = int(cfg["seed"])
r0 = resource.getrusage(resource.RUSAGE_SELF)
members = ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"]
pol = select_adaptive_caruana_budget(Xtr.shape[0], Xtr.shape[1], time_budget_s=8.0, memory_limit_mb=512.0, n_candidates=len(members))
res = run_oof_weighted_regression_ensemble(
    members, Xtr, ytr, Xte, yte,
    n_splits=pol["n_splits"],
    max_steps=16,
    seed=seed,
    time_budget_s=pol["time_budget_s"],
    max_oof_samples=pol["max_oof_samples"],
    n_jobs=2,
    max_estimators=pol["max_estimators"],
)
r1 = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps({
    "status": "OK",
    "regime": pol["regime"],
    "ensemble_status": res["status"],
    "oof_sample_count": res["oof_sample_count"],
    "final_fit_sample_count": res["final_fit_sample_count"],
    "n_splits": res["n_splits"],
    "max_estimators": res["max_estimators"],
    "rmse": res["rmse"],
    "mae": res["mae"],
    "r2": res["r2"],
    "fit_ms": res["elapsed_ms"],
    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    "peak_rss_mb": round(r1.ru_maxrss / 1024.0, 2),
    "cpu_time_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 4),
}))
'''


def _run_one(npz_path: str, seed: int) -> dict[str, Any]:
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp"), "PYTHONPATH": SRC_DIR, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    if Path(TORCH_LIB).is_dir():
        env["LD_LIBRARY_PATH"] = TORCH_LIB
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
    assert proc.stdin is not None
    proc.stdin.write(json.dumps({"npz_path": npz_path, "seed": seed}))
    proc.stdin.close()
    peak = 0.0
    while proc.poll() is None:
        rss = b3._pgid_rss_mb(proc.pid)
        peak = max(peak, rss)
        if rss > MAX_RSS_MB:
            b3._kill_process_group(proc)
            return {"status": "OOM_LIMIT", "peak_rss_mb": round(peak, 2)}
        if (time.perf_counter() - t0) > HARD_TIMEOUT_S:
            b3._kill_process_group(proc)
            return {"status": "TIMEOUT", "peak_rss_mb": round(peak, 2)}
        time.sleep(0.3)
    out = proc.stdout.read() if proc.stdout else ""
    if proc.returncode != 0 or not out.strip():
        return {"status": "CRASH", "peak_rss_mb": round(peak, 2), "err": (proc.stderr.read() if proc.stderr else "")[-200:]}
    rec = json.loads(out.strip().splitlines()[-1])
    rec["peak_rss_mb"] = round(max(float(rec["peak_rss_mb"]), peak), 2)
    return rec


def main() -> int:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for name, n_rows, n_feat, noisy in SCENARIOS:
            rng = np.random.default_rng(100 + n_rows + n_feat)
            X = rng.normal(size=(n_rows, n_feat))
            y = np.sin(X[:, 0] * 1.5) + 0.5 * (X[:, 1] ** 2) - 0.3 * X[:, 2] + rng.normal(0.0, 1.0 if noisy else 0.15, size=n_rows)
            split = int(0.7 * n_rows)
            y_tr = y[:split].copy()
            if noisy:
                out_idx = rng.choice(split, size=max(1, int(0.02 * split)), replace=False)
                y_tr[out_idx] += 25.0
            npz_p = Path(td) / f"{name}.npz"
            np.savez(npz_p, Xtr=X[:split], Xte=X[split:], ytr=y_tr, yte=y[split:])
            for sd in (11, 22, 33):
                rec = _run_one(str(npz_p), sd)
                rec["scenario"] = name
                rec["seed"] = sd
                rec["shape"] = [n_rows, n_feat]
                rows.append(rec)
                print(f"{name:14s} sd={sd} status={rec['status']:7s} ens={rec.get('ensemble_status')} regime={rec.get('regime')} rmse={rec.get('rmse')} fit_ms={rec.get('fit_ms')} rss={rec.get('peak_rss_mb')}", flush=True)
    report = {
        "schema": "amde-v8-classic-adaptive-stress/1.0.0",
        "note": "Synthetic stress fixtures ONLY — tests scaling, adaptive policy, timeout, and RSS stability; NOT directly comparable to external OpenML benchmarks.",
        "platform": platform.platform(),
        "hard_timeout_s": HARD_TIMEOUT_S,
        "max_rss_mb": MAX_RSS_MB,
        "total_runs": len(rows),
        "completed_runs": sum(1 for r in rows if r["status"] == "OK"),
        "timeouts": sum(1 for r in rows if r["status"] == "TIMEOUT"),
        "oom_kills": sum(1 for r in rows if r["status"] == "OOM_LIMIT"),
        "crashes": sum(1 for r in rows if r["status"] == "CRASH"),
        "runs": rows,
    }
    out = ROOT / "evidence" / "classic_adaptive_stress_bench_v1.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE stress bench: {report['completed_runs']}/{report['total_runs']} OK, timeouts={report['timeouts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
