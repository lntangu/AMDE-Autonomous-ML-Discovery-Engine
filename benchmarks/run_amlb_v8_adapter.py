#!/usr/bin/env python3
"""Reproducible AMLB / TabArena adapter harness for AMDE V8 (dry-run ready, honest baseline probes).

Never fabricates missing competitor scores (`NOT_INSTALLED_IN_ENV`) and never tunes on hidden test data.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

COMPETITORS: dict[str, tuple[str, str]] = {
    "autogluon": ("autogluon.tabular", "autogluon.tabular"),
    "autosklearn": ("autosklearn", "auto-sklearn"),
    "flaml": ("flaml", "flaml"),
    "h2o": ("h2o", "h2o"),
}


def _ensure_local_src() -> None:
    if importlib.util.find_spec("amde_v8") is None:
        src_dir = Path(__file__).resolve().parents[1] / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))


def probe_frameworks() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, (mod_name, dist_name) in COMPETITORS.items():
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            out[label] = {"status": "NOT_INSTALLED_IN_ENV", "version": None}
            continue
        try:
            ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            ver = "installed_version_unknown"
        out[label] = {"status": "AVAILABLE", "version": ver}
    return out


def run_dry_run_check(seed: int, budget_s: float) -> dict[str, Any]:
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
    import tempfile

    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.25, stratify=data.target, random_state=seed)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        rep = AdaptiveDiscoveryEngine(td).discover_tabular(
            X_tr, y_tr, X_test=X_te, y_test=y_te,
            run_id=f"amlb_dry_s{seed}", time_budget_s=budget_s, seed=seed,
            execution_profile="governed_deterministic", include_optional_gbdt=False,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "dataset": "sklearn_breast_cancer_dry_run_only",
        "seed": seed,
        "budget_s": budget_s,
        "elapsed_ms": elapsed_ms,
        "verification_status": rep.verification_status,
        "selection_decision": rep.selection_decision,
        "test_metrics": rep.test_metrics,
        "note": "Offline schema/contract dry-run ONLY; NOT an official AMLB or TabArena result.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Run offline breast_cancer contract check only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-s", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    _ensure_local_src()
    import amde_v8
    try:
        dist_ver: str | None = importlib.metadata.version("amde-automl")
    except importlib.metadata.PackageNotFoundError:
        dist_ver = None

    payload: dict[str, Any] = {
        "schema": "amde-v8-amlb-adapter/1.0",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "competitors": probe_frameworks(),
        "amde_v8_version": amde_v8.__version__,
        "amde_automl_dist_version": dist_ver,
        "protocol": {
            "primary_suite": "OpenML_AMLB",
            "secondary_suite": "TabArena",
            "confirmatory_min_clusters": 12,
            "multiplicity": "holm_bonferroni_alpha_0.05",
            "seed_policy": "fixed_deterministic_clustered_per_dataset",
            "hidden_test_tuning": "FORBIDDEN",
        },
        "dry_run_result": run_dry_run_check(args.seed, args.budget_s) if args.dry_run else None,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
