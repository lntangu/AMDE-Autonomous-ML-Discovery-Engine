"""Championship 01: AutoML Championship runner with leak-free splits & paired statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from amde.v6.scheduler import scoped_thread_limits
from ..adapters.automl.builtin import build_automl_adapter
from ..artifacts.manifest import build_default_run_id, write_immutable_run_bundle
from ..datasets.leakage_audit import audit_split_leakage
from ..datasets.registry import (
    ArenaDataset,
    build_pinned_external_suite_specs,
    build_smoke_automl_suite,
    load_openml_task_dataset,
)
from ..datasets.splits import build_disjoint_split
from ..protocol import (
    ARENA_PROTOCOL_VERSION,
    BudgetProtocol,
    ChampionshipType,
    HardwareTrack,
    RunOfficiality,
    TrackScope,
)
from ..registry import EntrantRegistry
from ..runners.resource_monitor import capture_environment_metadata, collect_dependency_versions
from ..scoring.metrics import evaluate_predictions
from ..scoring.normalization import normalize_task_scores
from ..scoring.ranking import compute_task_ranks_and_elo
from ..statistics.report import build_statistical_audit


@dataclass(frozen=True)
class AutoMLChampionshipConfig:
    suite: str = "smoke"  # smoke | openml_curated
    track_scope: Optional[TrackScope] = None
    budget_protocol: BudgetProtocol = BudgetProtocol.EVALUATION_BUDGET
    hardware_track: HardwareTrack = HardwareTrack.CPU_ONLY
    officiality: RunOfficiality = RunOfficiality.SMOKE_NON_OFFICIAL
    seeds: tuple[int, ...] = (11, 23)
    time_budget_s: float = 10.0
    max_evals: int = 8
    max_workers: int = 1
    blas_threads: int = 1
    entrants: Optional[tuple[str, ...]] = None
    reference_entrant: str = "lightgbm_model"
    output_root: Path = Path("results/arena/community")
    run_id: Optional[str] = None
    max_datasets: Optional[int] = None


def _default_smoke_automl_entrants() -> tuple[str, ...]:
    return (
        "amde_v5_classifier",
        "flaml_automl",
        "lightgbm_model",
        "xgboost_model",
        "catboost_model",
        "random_forest_model",
        "hist_gbdt_model",
        "mlp_sklearn_model",
    )


def _load_automl_datasets(config: AutoMLChampionshipConfig) -> list[ArenaDataset]:
    if config.suite == "smoke":
        all_ds = build_smoke_automl_suite()
    elif config.suite in ("openml_curated", "tabarena_subset", "amlb_subset"):
        specs = build_pinned_external_suite_specs()
        key_map = {
            "tabarena_subset": ["tabarena_v0_1_iid"],
            "amlb_subset": ["amlb_cc18_subset"],
            "openml_curated": list(specs.keys()),
        }
        all_ds = []
        seen_tids: set[int] = set()
        for skey in key_map[config.suite]:
            entry = specs[skey]
            scope = TrackScope(str(entry["track_scope"]))
            for tid in entry.get("openml_task_ids", []):
                if int(tid) in seen_tids:
                    continue
                seen_tids.add(int(tid))
                all_ds.append(load_openml_task_dataset(int(tid), track_scope=scope))
    else:
        raise ValueError(f"Unknown AutoML benchmark suite: {config.suite!r}")

    if config.track_scope is not None:
        all_ds = [ds for ds in all_ds if ds.track_scope == config.track_scope]
    if config.max_datasets is not None:
        all_ds = all_ds[: max(1, int(config.max_datasets))]
    return all_ds


def _prepare_test_split(ds: ArenaDataset, seed: int):
    split = build_disjoint_split(
        ds.X,
        ds.y,
        task_type=ds.task_type,
        split_kind=ds.split_kind,
        seed=seed,
        groups=ds.groups,
        timestamps=ds.timestamps,
    )
    audit = audit_split_leakage(ds.X, split)
    if not audit.passed:
        raise RuntimeError(f"Split leakage audit failed on {ds.dataset_id}: {audit.violations}")

    X_tr = ds.X[split.train_idx]
    y_tr = ds.y[split.train_idx]
    X_va = ds.X[split.val_idx]
    y_va = ds.y[split.val_idx]
    if ds.shift_test_X is not None and ds.shift_test_y is not None:
        X_te = ds.shift_test_X
        y_te = ds.shift_test_y
    else:
        X_te = ds.X[split.test_idx]
        y_te = ds.y[split.test_idx]
    return X_tr, y_tr, X_va, y_va, X_te, y_te, audit


def run_automl_championship(
    config: AutoMLChampionshipConfig,
    *,
    registry: Optional[EntrantRegistry] = None,
) -> dict[str, Any]:
    """Execute Championship 01 with zero leakage, category separation, and immutable artifact logging."""
    reg = registry or EntrantRegistry()
    datasets = _load_automl_datasets(config)
    entrant_ids = list(config.entrants or _default_smoke_automl_entrants())
    run_id = config.run_id or build_default_run_id("automl", config.suite)
    started_utc = datetime.now(timezone.utc).isoformat()

    raw_records: list[dict[str, Any]] = []
    log_lines: list[str] = [
        f"[{started_utc}] AMDE Championship Arena — AutoML Championship start (run_id={run_id})",
        f"suite={config.suite} scope={config.track_scope.value if config.track_scope else 'all'} officiality={config.officiality.value} seeds={list(config.seeds)}",
    ]

    leakage_reports: dict[str, Any] = {}
    with scoped_thread_limits(config.blas_threads):
        for ds in datasets:
            for seed in config.seeds:
                X_tr, y_tr, X_va, y_va, X_te, y_te, audit = _prepare_test_split(ds, int(seed))
                leakage_reports[f"{ds.dataset_id}__seed{seed}"] = audit.to_dict()
                for eid in entrant_ids:
                    spec = reg.get(eid)
                    adapter = build_automl_adapter(eid)
                    fit_res = adapter.run_task(
                        X_train=X_tr,
                        y_train=y_tr,
                        X_val=X_va,
                        y_val=y_va,
                        X_test=X_te,
                        task_type=ds.task_type,
                        seed=int(seed),
                        time_budget_s=float(config.time_budget_s),
                        max_evals=int(config.max_evals),
                        max_workers=int(config.max_workers),
                    )
                    metrics: dict[str, Any] = {}
                    primary_score: Optional[float] = None
                    if fit_res.status == "ok" and fit_res.y_test_pred is not None:
                        metrics = evaluate_predictions(
                            task_type=ds.task_type,
                            y_true=y_te,
                            y_pred=fit_res.y_test_pred,
                            y_proba=fit_res.y_test_proba,
                        )
                        primary_score = float(metrics["primary_score"])

                    rec = {
                        "run_id": run_id,
                        "entrant_id": eid,
                        "display_name": spec.display_name,
                        "category": spec.category.value,
                        "task_id": ds.dataset_id,
                        "dataset_id": ds.dataset_id,
                        "track_scope": ds.track_scope.value,
                        "split_kind": ds.split_kind,
                        "task_type": ds.task_type,
                        "seed": int(seed),
                        "status": fit_res.status,
                        "score": primary_score,
                        "metrics": metrics,
                        "train_time_s": round(float(fit_res.train_time_s), 6),
                        "inference_time_s": round(float(fit_res.inference_time_s), 6),
                        "peak_rss_mb": round(float(fit_res.peak_rss_mb), 3),
                        "eval_trials": int(fit_res.eval_trials),
                        "error": fit_res.error,
                    }
                    raw_records.append(rec)
                    log_lines.append(
                        f"dataset={ds.dataset_id} scope={ds.track_scope.value} seed={seed} entrant={eid} "
                        f"status={fit_res.status} score={primary_score} time={rec['train_time_s']}s"
                    )

    # Separate normalized rankings by track scope and entrant category
    normalized_by_scope: dict[str, Any] = {}
    stats_by_scope: dict[str, Any] = {}
    enriched_records: list[dict[str, Any]] = []

    scopes_present = sorted({r["track_scope"] for r in raw_records})
    for scope in scopes_present:
        scope_recs = [r for r in raw_records if r["track_scope"] == scope]
        norm_scope = normalize_task_scores(scope_recs)
        enriched_records.extend(norm_scope)

        # Category-separated standings + transparent overall view
        per_category: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in norm_scope}):
            cat_recs = [r for r in norm_scope if r["category"] == cat]
            per_category[cat] = compute_task_ranks_and_elo(cat_recs, score_key="normalized_score")

        overall_scope_rank = compute_task_ranks_and_elo(norm_scope, score_key="normalized_score")
        normalized_by_scope[scope] = {
            "overall_normalized": overall_scope_rank,
            "by_category": per_category,
        }
        ref_id = (
            config.reference_entrant
            if config.reference_entrant in entrant_ids
            else entrant_ids[0]
        )
        stats_by_scope[scope] = build_statistical_audit(
            norm_scope,
            reference_entrant=ref_id,
            n_seeds=len(config.seeds),
            score_key="normalized_score",
        )

    all_normalized_ranking = compute_task_ranks_and_elo(enriched_records, score_key="normalized_score")
    hw_payload = capture_environment_metadata(
        blas_threads=config.blas_threads,
        max_workers=config.max_workers,
    )
    results_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.AUTOML.value,
        "run_id": run_id,
        "officiality": config.officiality.value,
        "suite": config.suite,
        "track_scope": config.track_scope.value if config.track_scope else "all",
        "budget_protocol": config.budget_protocol.value,
        "hardware_track": config.hardware_track.value,
        "seeds": list(config.seeds),
        "time_budget_s": config.time_budget_s,
        "max_evals": config.max_evals,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [ds.provenance.to_dict() for ds in datasets],
        "leakage_audit": leakage_reports,
        "standings_overall": all_normalized_ranking["ranking"],
        "by_track_scope": normalized_by_scope,
        "statistical_audit": stats_by_scope,
        "records": enriched_records,
    }
    manifest_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.AUTOML.value,
        "suite": config.suite,
        "track_scope": config.track_scope.value if config.track_scope else "all",
        "officiality": config.officiality.value,
        "budget_protocol": config.budget_protocol.value,
        "hardware_track": config.hardware_track.value,
        "seeds": list(config.seeds),
        "entrants": entrant_ids,
        "dependency_versions": collect_dependency_versions(),
    }

    flat_rows = [
        {
            "run_id": r["run_id"],
            "entrant_id": r["entrant_id"],
            "category": r["category"],
            "dataset_id": r["dataset_id"],
            "track_scope": r["track_scope"],
            "task_type": r["task_type"],
            "seed": r["seed"],
            "status": r["status"],
            "score": r["score"],
            "normalized_score": r["normalized_score"],
            "normalized_regret": r["normalized_regret"],
            "train_time_s": r["train_time_s"],
            "eval_trials": r["eval_trials"],
            "error": r["error"] or "",
        }
        for r in enriched_records
    ]

    bundle = write_immutable_run_bundle(
        output_root=config.output_root,
        run_id=run_id,
        manifest_payload=manifest_payload,
        results_payload=results_payload,
        tabular_rows=flat_rows,
        hardware_payload=hw_payload,
        log_lines=log_lines,
        officiality=config.officiality,
    )
    results_payload["bundle_dir"] = str(bundle.run_dir)
    results_payload["checksums_txt"] = str(bundle.checksums_txt)
    return results_payload
