"""Export verified real AMDE V7.1 Stable quickstart and Pareto demo data to web/data/demo_runs.json.

This module executes the authentic local `examples/quickstart.py` workflow
(AMDEClassifier on Breast Cancer Wisconsin, AMDERegressor on Diabetes, and
SE_QDM_Engine bounded symbolic discovery) and validates every non-dominated
Pareto entry so placeholder ``unknown`` / zero entries can never be published
to the web portal.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sklearn.datasets import load_breast_cancer, load_diabetes  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import amde  # noqa: E402
from amde import AMDEClassifier, AMDERegressor, EventLedger, HardwareProfile  # noqa: E402
from amde.v6 import SE_QDM_Engine, build_discovery_tasks  # noqa: E402


def _extract_family(candidate: Any) -> str:
    """Resolve the model family from a Candidate object or genome mapping."""
    if candidate is None:
        return ""
    genome = getattr(candidate, "genome", None)
    if genome is None and isinstance(candidate, dict):
        genome = candidate.get("genome", candidate)
    if isinstance(genome, dict):
        model_cfg = genome.get("model")
        if isinstance(model_cfg, dict):
            return str(model_cfg.get("family") or "").strip()
    return str(getattr(candidate, "family", "") or "").strip()


def _is_valid_pareto_metrics(
    family: str,
    val_score: float,
    latency_ms: float,
    memory_mb: float,
) -> bool:
    """Return True only for genuine finite non-placeholder Pareto measurements."""
    norm_fam = family.strip().lower()
    if not norm_fam or norm_fam in {"unknown", "none", "null", "n/a"}:
        return False
    if not (math.isfinite(val_score) and math.isfinite(latency_ms) and math.isfinite(memory_mb)):
        return False
    if latency_ms <= 0.0 or memory_mb <= 0.0:
        return False
    return True


def extract_pareto_frontier_preview(pareto_frontier: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract validated Pareto frontier display entries from `clf.pareto_frontier_`.

    Supports canonical `ParetoArchive.frontier` dictionaries (keys ``candidate``,
    ``loss``, ``latency``, ``memory``, ``candidate_hash``) as well as object
    entries. Invalid/placeholder entries are excluded; if none qualify, an
    empty list is returned rather than inventing values.
    """
    preview: list[dict[str, Any]] = []
    for entry in pareto_frontier or ():
        if isinstance(entry, dict):
            cand = entry.get("candidate")
            loss = entry.get("loss")
            latency = entry.get("latency")
            memory = entry.get("memory")
            cand_hash = entry.get("candidate_hash") or getattr(cand, "canonical_hash", "")
        else:
            cand = getattr(entry, "candidate", entry)
            loss = getattr(entry, "loss", None)
            latency = getattr(entry, "latency", None)
            memory = getattr(entry, "memory", None)
            cand_hash = getattr(entry, "candidate_hash", "") or getattr(cand, "canonical_hash", "")

        if loss is None or latency is None or memory is None:
            continue
        try:
            val_score = round(-float(loss), 4)
            latency_ms = round(float(latency), 3)
            memory_mb = round(float(memory), 2)
        except (TypeError, ValueError):
            continue

        family = _extract_family(cand)
        if not _is_valid_pareto_metrics(family, val_score, latency_ms, memory_mb):
            continue

        item: dict[str, Any] = {
            "family": family,
            "val_score": val_score,
            "latency_ms": latency_ms,
            "memory_mb": memory_mb,
        }
        if cand_hash:
            item["candidate_hash"] = str(cand_hash)[:12]
        preview.append(item)
    return preview


def validate_pareto_frontier_preview(entries: Sequence[dict[str, Any]]) -> None:
    """Raise ValueError if any Pareto preview row is a placeholder or malformed."""
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Pareto entry #{idx} must be a dict, got {type(entry).__name__}")
        family = str(entry.get("family") or "").strip()
        try:
            val_score = float(entry["val_score"])
            latency_ms = float(entry["latency_ms"])
            memory_mb = float(entry["memory_mb"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Pareto entry #{idx} missing numeric fields: {exc}") from exc

        if not _is_valid_pareto_metrics(family, val_score, latency_ms, memory_mb):
            raise ValueError(
                f"Invalid placeholder Pareto entry #{idx}: family={family!r}, "
                f"val_score={val_score}, latency_ms={latency_ms}, memory_mb={memory_mb}"
            )


def _finite_round(value: Any, digits: int, default: float | None = None) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return round(num, digits)


def _format_trials_preview(trial_history: Sequence[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in (trial_history or ())[:limit]:
        rows.append(
            {
                "trial_id": int(row.get("trial_id", len(rows) + 1)),
                "family": str(row.get("model_family") or "unknown"),
                "strategy": str(row.get("strategy") or "unknown"),
                "val_score": _finite_round(row.get("val_score", 0.0), 4),
                "inf_latency_ms": _finite_round(row.get("inf_latency_ms", 0.0), 3, default=0.0),
                "memory_mb": _finite_round(row.get("memory_mb", 0.0), 2, default=0.0),
                "status": str(row.get("status") or "completed"),
                "candidate_hash": str(row.get("candidate_hash") or "")[:12],
            }
        )
    return rows


def build_demo_runs_payload(time_budget: int = 10, seed: int = 42, v6_seed: int = 11, v6_budget: int = 12) -> dict[str, Any]:
    """Run the real local quickstart workflow and build a validated web JSON payload."""
    hw = HardwareProfile.detect()
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger_path = Path(tmp_dir) / "amde_quickstart_ledger.sqlite3"
        clf = AMDEClassifier(
            time_budget=time_budget,
            random_state=seed,
            use_stacking=True,
            ledger_path=ledger_path,
            verbose=0,
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]

        acc = round(float(accuracy_score(y_test, preds)), 4)
        f1 = round(float(f1_score(y_test, preds)), 4)
        auc = round(float(roc_auc_score(y_test, proba)), 4)

        with EventLedger(ledger_path) as ledger:
            chain_ok, chain_msg = ledger.verify_chain()
            ledger_sha = clf.ledger_sha256_ or ledger.compute_ledger_sha256()

        bl = dict(clf.budget_ledger_ or {})
        pareto_preview = extract_pareto_frontier_preview(clf.pareto_frontier_)
        validate_pareto_frontier_preview(pareto_preview)
        trials_preview = _format_trials_preview(clf.search_history_)

        tabular_run = {
            "dataset": "sklearn.datasets.load_breast_cancer",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "n_features": int(X.shape[1]),
            "config": {
                "time_budget_s": int(time_budget),
                "random_state": int(seed),
                "use_stacking": True,
                "metric": str(getattr(clf, "metric", "balanced_accuracy")),
            },
            "metrics": {
                "test_accuracy": acc,
                "test_f1": f1,
                "test_roc_auc": auc,
                "best_val_score": round(float(clf.best_val_score_), 4),
                "stacking_active": bool(clf.is_stacking_active_),
                "stacking_models_count": int(clf.stacking_models_count_),
                "pareto_size": int(len(pareto_preview)),
            },
            "runtime": {
                "cpu_physical_cores": int(hw.cpu_physical_cores),
                "cpu_logical_cores": int(hw.cpu_logical_cores),
                "total_wallclock_duration_s": round(float(bl.get("total_wallclock_duration_s", 0.0)), 4),
                "phases": {
                    str(k): round(float(v), 4)
                    for k, v in (bl.get("phases") or {}).items()
                },
                "evaluations_completed": int(bl.get("evaluations_completed", len(trials_preview))),
            },
            "provenance": {
                "ledger_verified": bool(chain_ok),
                "ledger_message": str(chain_msg),
                "ledger_sha256": str(ledger_sha),
            },
            "trials_preview": trials_preview,
            "pareto_frontier_preview": pareto_preview,
        }

        Xr, yr = load_diabetes(return_X_y=True)
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            Xr, yr, test_size=0.25, random_state=seed
        )
        reg_ledger_path = Path(tmp_dir) / "amde_regressor_quickstart_ledger.sqlite3"
        reg = AMDERegressor(
            time_budget=time_budget,
            random_state=seed,
            use_stacking=True,
            ledger_path=reg_ledger_path,
            verbose=0,
        )
        reg.fit(Xr_train, yr_train)
        reg_preds = reg.predict(Xr_test)
        reg_r2 = round(float(r2_score(yr_test, reg_preds)), 4)
        reg_mae = round(float(mean_absolute_error(yr_test, reg_preds)), 4)
        reg_rmse = round(float(mean_squared_error(yr_test, reg_preds) ** 0.5), 4)

        with EventLedger(reg_ledger_path) as reg_ledger:
            reg_chain_ok, reg_chain_msg = reg_ledger.verify_chain()
            reg_ledger_sha = reg.ledger_sha256_ or reg_ledger.compute_ledger_sha256()

        reg_bl = dict(reg.budget_ledger_ or {})
        reg_pareto = extract_pareto_frontier_preview(reg.pareto_frontier_)
        validate_pareto_frontier_preview(reg_pareto)
        reg_trials = _format_trials_preview(reg.search_history_)

        regression_run = {
            "dataset": "sklearn.datasets.load_diabetes",
            "train_samples": int(len(Xr_train)),
            "test_samples": int(len(Xr_test)),
            "n_features": int(Xr.shape[1]),
            "config": {
                "time_budget_s": int(time_budget),
                "random_state": int(seed),
                "use_stacking": True,
                "metric": str(getattr(reg, "metric", "r2")),
            },
            "metrics": {
                "test_r2": reg_r2,
                "test_mae": reg_mae,
                "test_rmse": reg_rmse,
                "best_val_score": round(float(reg.best_val_score_), 4),
                "stacking_active": bool(reg.is_stacking_active_),
                "stacking_models_count": int(reg.stacking_models_count_),
                "pareto_size": int(len(reg_pareto)),
            },
            "runtime": {
                "cpu_physical_cores": int(hw.cpu_physical_cores),
                "cpu_logical_cores": int(hw.cpu_logical_cores),
                "total_wallclock_duration_s": round(float(reg_bl.get("total_wallclock_duration_s", 0.0)), 4),
                "phases": {
                    str(k): round(float(v), 4)
                    for k, v in (reg_bl.get("phases") or {}).items()
                },
                "evaluations_completed": int(reg_bl.get("evaluations_completed", len(reg_trials))),
            },
            "provenance": {
                "ledger_verified": bool(reg_chain_ok),
                "ledger_message": str(reg_chain_msg),
                "ledger_sha256": str(reg_ledger_sha),
            },
            "trials_preview": reg_trials,
            "pareto_frontier_preview": reg_pareto,
        }

    v6_tasks = build_discovery_tasks()[:2]
    v6_res = SE_QDM_Engine(method_label="quickstart_demo").run(
        v6_tasks, budget=v6_budget, seed=v6_seed
    )
    prog = v6_res["best_program"]
    symbolic_run = {
        "engine": "SE_QDM_Engine",
        "seed": int(v6_seed),
        "budget": int(v6_budget),
        "evals_consumed": int(v6_res["evals_consumed"]),
        "best_fitness": round(float(v6_res["best_fitness"]), 6),
        "best_lr": float(v6_res["best_lr"]),
        "wall_time_s": round(float(v6_res["wall_time_s"]), 3),
        "algir_sha256": str(prog.structural_hash()),
        "program_pretty": str(prog.describe()),
        "cli_command": f"amde-v6 demo --budget {v6_budget} --seed {v6_seed} --json",
    }

    return {
        "schema": "amde-web-demo-runs-v1",
        "version": str(amde.__version__),
        "execution_disclosure": "PRECOMPUTED_REAL_AMDE_EXECUTION_ZERO_SERVER_PYTHON",
        "reproduce_command": "python examples/quickstart.py",
        "tabular_quickstart_run": tabular_run,
        "tabular_regression_quickstart_run": regression_run,
        "symbolic_discovery_run": symbolic_run,
    }


def export_demo_runs(out_path: Path | None = None) -> Path:
    """Write validated quickstart demo output to `web/data/demo_runs.json`."""
    target = out_path or (ROOT / "web" / "data" / "demo_runs.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_demo_runs_payload()
    validate_pareto_frontier_preview(payload["tabular_quickstart_run"]["pareto_frontier_preview"])
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with target.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
    pareto_n = len(payload["tabular_quickstart_run"]["pareto_frontier_preview"])
    print(f"Exported {target} ({target.stat().st_size} bytes, pareto={pareto_n}, sha256={digest})")
    return target


if __name__ == "__main__":
    export_demo_runs()
