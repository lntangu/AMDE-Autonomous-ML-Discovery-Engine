#!/usr/bin/env python3
"""Recovery Validation Benchmarks for AMDE v5.1.1 (OpenML-6 & Large-Scale-5).

Evaluates AMDE v5.1.1 against installed baselines (FLAML v2.8.0) across:
1. OpenML 6-dataset heterogeneous categorical suite (31, 37, 38, 54, 1464, 40975) at budget=60s.
2. Large-Scale 5-dataset benchmark (bank-marketing 1461, eeg-eye-state 1471, adult 1590, covertype 1596, MiniBooNE 41150) at budget=120s.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Ensure torch libgomp is discoverable for LightGBM if needed
for p in sys.path:
    cand = Path(p) / "torch" / "lib" / "libgomp.so.1"
    if cand.exists():
        try:
            ctypes.cdll.LoadLibrary(str(cand))
        except Exception:
            pass
        break

from amde.wrapper import AMDEClassifier

OPENML_6_DATASETS = [
    (31, "credit-g"),
    (37, "diabetes"),
    (38, "sick"),
    (54, "vehicle"),
    (1464, "blood-transfusion"),
    (40975, "car"),
]

LARGESCALE_5_DATASETS = [
    (1461, "bank-marketing"),
    (1471, "eeg-eye-state"),
    (1590, "adult"),
    (1596, "covertype"),
    (41150, "MiniBooNE"),
]


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def _load_openml_dataset(did: int, label: str) -> tuple[pd.DataFrame, pd.Series]:
    try:
        data = fetch_openml(data_id=did, as_frame=True, parser="auto")
    except Exception:
        data = fetch_openml(data_id=did, as_frame=True, parser="liac-arff")
    df = data.frame
    target_col = data.target_names[0] if (hasattr(data, "target_names") and data.target_names) else df.columns[-1]
    df = df.dropna(subset=[target_col])
    return df.drop(columns=[target_col]), df[target_col]


def _run_suite(
    datasets: list[tuple[int, str]],
    budget_s: int,
    seed: int = 42,
    run_flaml: bool = True,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    flaml_cls = None
    flaml_ver = "NOT_INSTALLED"
    if run_flaml:
        try:
            import flaml
            flaml_cls = flaml.AutoML
            flaml_ver = getattr(flaml, "__version__", "unknown")
        except ImportError:
            flaml_cls = None

    for did, name in datasets:
        print(f"\n=== Dataset {did}: {name} (budget={budget_s}s) ===", flush=True)
        X, y = _load_openml_dataset(did, name)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

        # 1. AMDE v5.1.1
        t0 = time.monotonic()
        rss0 = _rss_mb()
        amde_rec: dict[str, Any] = {
            "dataset_id": did,
            "dataset_name": name,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "n_classes": int(pd.Series(y).nunique()),
            "system": "AMDE v5.1.1",
            "time_budget_s": budget_s,
            "seed": seed,
            "status": "FAILED",
        }
        try:
            clf = AMDEClassifier(time_budget=budget_s, seed=seed, verbose=0)
            clf.fit(X_tr, y_tr)
            wall = round(time.monotonic() - t0, 2)
            preds = clf.predict(X_te)
            wf1 = round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 5)
            acc = round(float(accuracy_score(y_te, preds)), 5)
            bacc = round(float(balanced_accuracy_score(y_te, preds)), 5)
            rss1 = _rss_mb()
            amde_rec.update({
                "status": "PASS",
                "weighted_f1": wf1,
                "accuracy": acc,
                "balanced_accuracy": bacc,
                "wall_time_s": wall,
                "overrun_pct": round(max(0.0, (wall - budget_s) / max(1, budget_s) * 100.0), 2),
                "rss_mb": max(rss0, rss1),
                "stacking_active": bool(getattr(clf, "is_stacking_active_", False)),
                "stacking_models_count": int(getattr(clf, "stacking_models_count_", 1)),
                "incumbent_family": clf.incumbent_candidate_.genome.get("model", {}).get("family") if clf.incumbent_candidate_ else None,
                "evaluations_completed": clf.budget_ledger_.get("evaluations_completed", 0),
                "budget_exceeded": clf.budget_ledger_.get("budget_exceeded", False),
            })
            print(f"  [AMDE 5.1.1] F1={wf1:.5f} acc={acc:.5f} wall={wall:.2f}s fam={amde_rec['incumbent_family']} stack={amde_rec['stacking_models_count']}", flush=True)
        except Exception as exc:
            amde_rec["wall_time_s"] = round(time.monotonic() - t0, 2)
            amde_rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  [AMDE 5.1.1] FAIL: {amde_rec['error']}", flush=True)
        results.append(amde_rec)
        gc.collect()

        # 2. FLAML Baseline
        if run_flaml:
            flaml_rec: dict[str, Any] = {
                "dataset_id": did,
                "dataset_name": name,
                "n_samples": int(len(X)),
                "n_features": int(X.shape[1]),
                "n_classes": int(pd.Series(y).nunique()),
                "system": f"FLAML v{flaml_ver}",
                "time_budget_s": budget_s,
                "seed": seed,
                "status": "BLOCKED" if flaml_cls is None else "FAILED",
            }
            if flaml_cls is not None:
                # FLAML requires numeric/category clean labels
                t0 = time.monotonic()
                try:
                    y_tr_fl = pd.Series(y_tr).astype(str) if isinstance(y_tr.dtype, pd.CategoricalDtype) or y_tr.dtype == object else y_tr
                    y_te_fl = pd.Series(y_te).astype(str) if isinstance(y_te.dtype, pd.CategoricalDtype) or y_te.dtype == object else y_te
                    automl = flaml_cls()
                    automl.fit(X_train=X_tr, y_train=y_tr_fl, time_budget=budget_s, metric="accuracy", task="classification", seed=seed, verbose=0)
                    wall = round(time.monotonic() - t0, 2)
                    preds_fl = automl.predict(X_te)
                    wf1 = round(float(f1_score(y_te_fl, preds_fl, average="weighted", zero_division=0)), 5)
                    acc = round(float(accuracy_score(y_te_fl, preds_fl)), 5)
                    bacc = round(float(balanced_accuracy_score(y_te_fl, preds_fl)), 5)
                    flaml_rec.update({
                        "status": "PASS",
                        "weighted_f1": wf1,
                        "accuracy": acc,
                        "balanced_accuracy": bacc,
                        "wall_time_s": wall,
                        "best_estimator": getattr(automl, "best_estimator", None),
                    })
                    print(f"  [FLAML {flaml_ver}] F1={wf1:.5f} acc={acc:.5f} wall={wall:.2f}s est={flaml_rec['best_estimator']}", flush=True)
                except Exception as exc:
                    flaml_rec["wall_time_s"] = round(time.monotonic() - t0, 2)
                    flaml_rec["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"  [FLAML] FAIL: {flaml_rec['error']}", flush=True)
            results.append(flaml_rec)
            gc.collect()

    return results


def _write_markdown(title: str, results: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        f"# {title}",
        "",
        "| Dataset | ID | Rows x Cols | System | Status | Weighted F1 | Accuracy | Balanced Acc | Wall Time (s) | Notes |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        notes = r.get("incumbent_family") or r.get("best_estimator") or r.get("error") or ""
        lines.append(
            f"| {r['dataset_name']} | {r['dataset_id']} | {r['n_samples']}x{r['n_features']} | "
            f"{r['system']} | **{r['status']}** | {r.get('weighted_f1', 'N/A')} | "
            f"{r.get('accuracy', 'N/A')} | {r.get('balanced_accuracy', 'N/A')} | "
            f"{r.get('wall_time_s', 'N/A')} | {notes} |"
        )
    lines.extend(["", "> Note: `AutoGluon 1.6.3` is NOT_INSTALLED in this environment and therefore omitted / marked NOT_INSTALLED rather than simulated."])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["openml6", "largescale5", "both"], default="both")
    parser.add_argument("--openml6-budget", type=int, default=60)
    parser.add_argument("--large-budget", type=int, default=120)
    parser.add_argument("--no-flaml", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "reports" / "v5_1_recovery" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("openml6", "both"):
        res6 = _run_suite(OPENML_6_DATASETS, budget_s=args.openml6_budget, run_flaml=not args.no_flaml)
        (out_dir / "openml_6_results.json").write_text(json.dumps(res6, indent=2), encoding="utf-8")
        _write_markdown("AMDE v5.1.1 OpenML-6 Categorical Suite Results", res6, out_dir / "OPENML_6_REPORT.md")

    if args.suite in ("largescale5", "both"):
        res5 = _run_suite(LARGESCALE_5_DATASETS, budget_s=args.large_budget, run_flaml=not args.no_flaml)
        (out_dir / "largescale_5_results.json").write_text(json.dumps(res5, indent=2), encoding="utf-8")
        _write_markdown("AMDE v5.1.1 Large-Scale 5-Dataset Benchmark Results", res5, out_dir / "LARGESCALE_5_REPORT.md")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
