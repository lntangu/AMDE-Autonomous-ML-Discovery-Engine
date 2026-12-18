#!/usr/bin/env python3
"""Offline smoke runner for the AMDE V7.1.1 independent benchmark scaffold.

This is deliberately a smoke lane, not a comprehensive or comparative benchmark.
It uses deterministic synthetic data, a fixed split, bounded search budgets and
writes append-only JSONL records plus a provenance manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_metadata(seed: int, budget_s: int, evaluations: int) -> dict[str, Any]:
    try:
        from importlib.metadata import version
        amde_version = version("amde-automl")
    except Exception:
        amde_version = "NOT_INSTALLED"
    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = "UNKNOWN"
    try:
        import psutil
        rss = int(psutil.Process().memory_info().rss)
    except Exception:
        rss = None
    return {
        "benchmark_id": "AMDE-V711-ICB",
        "benchmark_version": "0.1.0-scaffold",
        "lane": "OFFLINE_SYNTHETIC_SMOKE",
        "claim_level": "SMOKE_EXPLORATORY",
        "seed": seed,
        "time_budget_s": budget_s,
        "max_evaluations": evaluations,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scikit_learn": sklearn_version,
        "amde_automl": amde_version,
        "initial_rss_bytes": rss,
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")
        },
    }


def build_cases(seed: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    # Easy binary classification.
    X, y = make_classification(
        n_samples=240, n_features=12, n_informative=8, n_redundant=2,
        class_sep=1.5, random_state=seed,
    )
    cases.append({"id": "clf_binary_easy", "task": "classification", "X": X, "y": y})
    # Imbalanced, noisy multiclass classification.
    X, y = make_classification(
        n_samples=360, n_features=24, n_informative=10, n_redundant=4,
        n_classes=4, n_clusters_per_class=1, weights=[0.70, 0.18, 0.09, 0.03],
        flip_y=0.08, class_sep=0.8, random_state=seed + 1,
    )
    cases.append({"id": "clf_imbalanced_noisy_multiclass", "task": "classification", "X": X, "y": y})
    # Wide, low-sample classification.
    X, y = make_classification(
        n_samples=180, n_features=160, n_informative=18, n_redundant=12,
        n_classes=3, random_state=seed + 2,
    )
    cases.append({"id": "clf_wide_low_n", "task": "classification", "X": X, "y": y})
    # Missingness robustness: deterministic MCAR corruption in features only.
    X, y = make_classification(
        n_samples=280, n_features=18, n_informative=10, random_state=seed + 3,
    )
    rng = np.random.default_rng(seed + 30)
    mask = rng.random(X.shape) < 0.08
    X[mask] = np.nan
    cases.append({"id": "clf_mcar_8pct", "task": "classification", "X": X, "y": y})
    # Linear regression with moderate noise.
    X, y = make_regression(
        n_samples=280, n_features=18, n_informative=12, noise=12.0,
        random_state=seed + 4,
    )
    cases.append({"id": "reg_linear_noisy", "task": "regression", "X": X, "y": y})
    # Nonlinear regression with heteroscedastic noise and outliers.
    rng = np.random.default_rng(seed + 5)
    X = rng.normal(size=(320, 10))
    signal = 2.0 * X[:, 0] - 1.3 * X[:, 1] + np.sin(3.0 * X[:, 2]) + X[:, 3] ** 2
    noise = rng.normal(scale=0.15 + 0.8 * np.abs(X[:, 0]), size=len(X))
    y = signal + noise
    outlier_idx = rng.choice(len(y), size=5, replace=False)
    y[outlier_idx] += rng.normal(0, 18, size=len(outlier_idx))
    cases.append({"id": "reg_nonlinear_heteroscedastic_outliers", "task": "regression", "X": X, "y": y})
    # Extreme finite magnitudes test numerical stability without injecting Inf/NaN.
    X, y = make_regression(
        n_samples=220, n_features=12, n_informative=8, noise=0.5,
        random_state=seed + 6,
    )
    X = X * np.geomspace(1e-6, 1e6, X.shape[1])
    cases.append({"id": "reg_extreme_feature_scales", "task": "regression", "X": X, "y": y})
    return cases


def evaluate_case(case: dict[str, Any], seed: int, budget_s: int, evaluations: int, artifact_dir: Path) -> dict[str, Any]:
    from amde import AMDEClassifier, AMDERegressor

    X, y = case["X"], case["y"]
    stratify = y if case["task"] == "classification" and np.min(np.unique(y, return_counts=True)[1]) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=stratify,
    )
    common = {
        "time_budget": budget_s,
        "max_evaluations": evaluations,
        "seed": seed,
        "holdout_size": 0.0,
        "n_jobs": 1,
        "device": "cpu",
        "verbose": 0,
    }
    estimator = AMDEClassifier(metric="balanced_accuracy", **common) if case["task"] == "classification" else AMDERegressor(metric="r2", **common)
    start = time.perf_counter()
    record: dict[str, Any] = {
        "case_id": case["id"], "task": case["task"], "seed": seed,
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "n_features": int(X.shape[1]), "status": "ERROR",
    }
    try:
        estimator.fit(X_train, y_train)
        fit_s = time.perf_counter() - start
        pred_start = time.perf_counter()
        pred = estimator.predict(X_test)
        predict_s = time.perf_counter() - pred_start
        if case["task"] == "classification":
            score = float(balanced_accuracy_score(y_test, pred))
            record["macro_f1"] = float(f1_score(y_test, pred, average="macro", zero_division=0))
            record["balanced_accuracy"] = score
        else:
            score = float(r2_score(y_test, pred))
            record["r2"] = score
            record["mae"] = float(mean_absolute_error(y_test, pred))
        record.update({
            "status": "COMPLETED",
            "primary_score": score,
            "fit_seconds": fit_s,
            "predict_seconds": predict_s,
            "total_seconds": time.perf_counter() - start,
            "budget_seconds": budget_s,
            "budget_overrun": bool(fit_s > budget_s * 1.25),
            "ledger_sha256": getattr(estimator, "ledger_sha256_", None),
        })
    except Exception as exc:
        record.update({
            "status": "FAILED",
            "exception_type": type(exc).__name__,
            "error": str(exc)[:1000],
            "traceback": traceback.format_exc()[-3000:],
            "total_seconds": time.perf_counter() - start,
        })
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/independent_v711_smoke"))
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--budget-seconds", type=int, default=8)
    parser.add_argument("--max-evaluations", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases; 0 means all smoke cases.")
    args = parser.parse_args()
    if args.budget_seconds < 1 or args.max_evaluations < 1:
        parser.error("budget and max-evaluations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = build_cases(args.seed)
    if args.limit:
        cases = cases[:args.limit]
    metadata = runtime_metadata(args.seed, args.budget_seconds, args.max_evaluations)
    metadata["case_ids"] = [c["id"] for c in cases]
    metadata_bytes = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    (args.output / "run_manifest.json").write_bytes(metadata_bytes)
    records_path = args.output / "results.jsonl"
    # New run directory is expected; refuse accidental overwrite.
    if records_path.exists():
        raise SystemExit(f"Refusing to overwrite existing results: {records_path}")
    records = []
    with records_path.open("x", encoding="utf-8") as stream:
        for case in cases:
            row = evaluate_case(case, args.seed, args.budget_seconds, args.max_evaluations, args.output)
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            print(f"{row['status']:>9} {row['case_id']}")
    summary = {
        "status": "COMPLETED_WITH_FAILURES" if any(r["status"] != "COMPLETED" for r in records) else "SMOKE_COMPLETED",
        "claim_level": "SMOKE_EXPLORATORY",
        "completed": sum(r["status"] == "COMPLETED" for r in records),
        "failed": sum(r["status"] != "COMPLETED" for r in records),
        "results_sha256": sha256_bytes(records_path.read_bytes()),
        "manifest_sha256": sha256_bytes(metadata_bytes),
        "results": records,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("status", "completed", "failed", "results_sha256")}, indent=2))
    return 0 if summary["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
