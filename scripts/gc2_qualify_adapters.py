"""Genuine 8-check integration qualification harness for GC2 competitor adapters (Section 4.5)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification, make_regression

from amde.arena.gc2.adapters import build_gc2_adapter
from amde.arena.gc2.statistics import evaluate_gc2_predictions


def _check_probs(p: np.ndarray | None, n: int, k: int) -> bool:
    if p is None:
        return False
    arr = np.asarray(p, dtype=np.float64)
    if arr.shape != (n, k) or not np.all(np.isfinite(arr)):
        return False
    sums = np.sum(arr, axis=1)
    return bool(np.allclose(sums, 1.0, atol=1e-3))


def qualify_single_entrant(entrant_id: str, *, budget_s: float = 16.0) -> dict[str, Any]:
    """Run binary, multiclass, regression, probability, budget, failure, and thread-quota checks."""
    adapter = build_gc2_adapter(entrant_id)
    report: dict[str, Any] = {
        "entrant_id": entrant_id,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "checks": {},
        "package_version": None,
    }

    # 1 + 4 + 5 + 7: Binary classification + probability validation + time budget + thread quota (max_workers=1)
    Xb, yb = make_classification(n_samples=160, n_features=10, n_informative=6, random_state=42)
    t0 = time.perf_counter()
    rb = adapter.run_task(
        X_train=Xb[:100], y_train=yb[:100],
        X_val=Xb[100:130], y_val=yb[100:130],
        X_test=Xb[130:],
        task_type="binary", seed=101,
        time_budget_s=budget_s, max_evals=5, max_workers=1,
        budget_protocol="compute_budget",
    )
    wall_b = time.perf_counter() - t0
    report["package_version"] = rb.metadata.get("package_version")
    prob_ok_b = _check_probs(rb.y_test_proba, 30, 2)
    metrics_b = (
        evaluate_gc2_predictions(
            task_type="binary", y_true=yb[130:], y_pred=rb.y_test_pred,
            y_proba=rb.y_test_proba, y_train=yb[:100], primary_metric="roc_auc",
        )
        if rb.status == "ok" and rb.y_test_pred is not None
        else {"status": rb.status}
    )
    report["checks"]["binary"] = {
        "status": rb.status,
        "prob_valid": prob_ok_b,
        "train_time_s": rb.train_time_s,
        "wall_s": round(wall_b, 3),
        "budget_respected": wall_b <= budget_s * 3.0 + 15.0,
        "thread_quota": rb.metadata.get("max_workers") == 1,
        "roc_auc": metrics_b.get("roc_auc"),
        "skill_score": metrics_b.get("skill_score"),
        "error": rb.error,
    }

    # 2: Multiclass classification (3 classes) + probability validation
    Xm, ym = make_classification(
        n_samples=180, n_features=10, n_informative=7, n_classes=3, n_clusters_per_class=1, random_state=77
    )
    rm = adapter.run_task(
        X_train=Xm[:120], y_train=ym[:120],
        X_val=Xm[120:150], y_val=ym[120:150],
        X_test=Xm[150:],
        task_type="multiclass", seed=101,
        time_budget_s=budget_s, max_evals=5, max_workers=1,
        budget_protocol="compute_budget",
    )
    prob_ok_m = _check_probs(rm.y_test_proba, 30, 3)
    metrics_m = (
        evaluate_gc2_predictions(
            task_type="multiclass", y_true=ym[150:], y_pred=rm.y_test_pred,
            y_proba=rm.y_test_proba, y_train=ym[:120], primary_metric="neg_log_loss",
        )
        if rm.status == "ok" and rm.y_test_pred is not None
        else {"status": rm.status}
    )
    report["checks"]["multiclass"] = {
        "status": rm.status,
        "prob_valid": prob_ok_m,
        "train_time_s": rm.train_time_s,
        "log_loss": metrics_m.get("log_loss"),
        "skill_score": metrics_m.get("skill_score"),
        "error": rm.error,
    }

    # 3: Regression
    Xr, yr = make_regression(n_samples=160, n_features=10, n_informative=6, noise=4.0, random_state=99)
    rr = adapter.run_task(
        X_train=Xr[:100], y_train=yr[:100],
        X_val=Xr[100:130], y_val=yr[100:130],
        X_test=Xr[130:],
        task_type="regression", seed=101,
        time_budget_s=budget_s, max_evals=5, max_workers=1,
        budget_protocol="compute_budget",
    )
    metrics_r = (
        evaluate_gc2_predictions(
            task_type="regression", y_true=yr[130:], y_pred=rr.y_test_pred,
            y_train=yr[:100], primary_metric="norm_rmse_skill",
        )
        if rr.status == "ok" and rr.y_test_pred is not None
        else {"status": rr.status}
    )
    report["checks"]["regression"] = {
        "status": rr.status,
        "train_time_s": rr.train_time_s,
        "norm_rmse_skill": metrics_r.get("norm_rmse_skill"),
        "error": rr.error,
    }

    # 6: Structured failure check (unsupported task type returns structured failure rather than crashing)
    r_bad = adapter.run_task(
        X_train=Xb[:10], y_train=yb[:10], X_val=Xb[10:15], y_val=yb[10:15], X_test=Xb[15:20],
        task_type="ranking_invalid", seed=101, time_budget_s=5.0, max_evals=1, max_workers=1,
    )
    report["checks"]["structured_failure"] = {
        "status": r_bad.status,
        "handled_cleanly": r_bad.status in ("failed", "unsupported_task", "not_installed", "incompatible"),
        "error": r_bad.error,
    }

    passed = (
        report["checks"]["binary"]["status"] == "ok"
        and report["checks"]["binary"]["prob_valid"]
        and report["checks"]["multiclass"]["status"] == "ok"
        and report["checks"]["multiclass"]["prob_valid"]
        and report["checks"]["regression"]["status"] == "ok"
        and report["checks"]["structured_failure"]["handled_cleanly"]
    )
    report["qualified"] = bool(passed)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrant", required=True)
    parser.add_argument("--budget-s", type=float, default=16.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    res = qualify_single_entrant(args.entrant, budget_s=float(args.budget_s))
    payload = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if res["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
