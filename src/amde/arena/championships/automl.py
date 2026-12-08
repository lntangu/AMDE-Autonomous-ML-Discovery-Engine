"""Championship 01: AutoML Championship runner with leak-free splits & paired statistics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
from ..datasets.staging import load_staged_datasets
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
from ..statistics.report import build_statistical_audit, determine_championship_verdict


@dataclass(frozen=True)
class AutoMLChampionshipConfig:
    suite: str = "smoke"  # smoke | openml_curated | staged
    track_scope: Optional[TrackScope] = None
    budget_protocol: BudgetProtocol = BudgetProtocol.EVALUATION_BUDGET
    hardware_track: HardwareTrack = HardwareTrack.CPU_ONLY
    officiality: RunOfficiality = RunOfficiality.SMOKE_NON_OFFICIAL
    seeds: tuple[int, ...] = (11, 23)
    seed_shard: Optional[int] = None
    staged_dir: Optional[Path] = None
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
    if config.staged_dir is not None:
        all_ds = load_staged_datasets(config.staged_dir, track_scope=config.track_scope)
    elif config.suite == "smoke":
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


def _interleaved_entrant_order(entrant_ids: Sequence[str], dataset_id: str, seed: int) -> list[str]:
    digest = hashlib.sha256(f"{dataset_id}:{int(seed)}".encode("utf-8")).hexdigest()
    rng = np.random.RandomState(int(digest[:8], 16))
    ordered = list(entrant_ids)
    perm = rng.permutation(len(ordered))
    return [ordered[int(i)] for i in perm]


def _summarize_failures(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_ent: dict[str, dict[str, Any]] = {}
    for rec in records:
        eid = str(rec["entrant_id"])
        bucket = by_ent.setdefault(
            eid,
            {"total": 0, "ok": 0, "unsupported": 0, "not_installed": 0, "failed_or_timeout": 0},
        )
        bucket["total"] += 1
        st = str(rec.get("status", "failed"))
        if st == "ok":
            bucket["ok"] += 1
        elif st == "unsupported_task":
            bucket["unsupported"] += 1
        elif st == "not_installed":
            bucket["not_installed"] += 1
        else:
            bucket["failed_or_timeout"] += 1
    for bucket in by_ent.values():
        tot = max(1, int(bucket["total"]))
        bucket["failure_rate"] = round((tot - int(bucket["ok"])) / tot, 4)
    return by_ent


def _aggregate_and_write_automl_bundle(
    *,
    raw_records: list[dict[str, Any]],
    datasets_meta: list[dict[str, Any]],
    leakage_reports: dict[str, Any],
    log_lines: list[str],
    entrant_ids: list[str],
    seeds: Sequence[int],
    run_id: str,
    started_utc: str,
    suite: str,
    track_scope_label: str,
    budget_protocol: BudgetProtocol,
    hardware_track: HardwareTrack,
    officiality: RunOfficiality,
    time_budget_s: float,
    max_evals: int,
    max_workers: int,
    blas_threads: int,
    reference_entrant: str,
    output_root: Path,
    extra_manifest: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    # Strictly separate normalization, rankings, statistical audits, and verdicts by (category, track_scope).
    # Never mix complete_automl_system, model_only, or tabular_foundation_model into one shared ranking or verdict.
    by_track_scope: dict[str, Any] = {}
    by_category_and_scope: dict[str, Any] = {}
    stats_by_category: dict[str, Any] = {}
    verdicts_by_category: dict[str, Any] = {}
    stats_by_scope: dict[str, Any] = {}
    verdict_by_scope: dict[str, Any] = {}
    enriched_records: list[dict[str, Any]] = []

    categories_present = sorted({str(r["category"]) for r in raw_records})
    scopes_present = sorted({str(r["track_scope"]) for r in raw_records})

    for scope in scopes_present:
        by_track_scope[scope] = {"by_category": {}}

    for cat in categories_present:
        by_category_and_scope[cat] = {}
        stats_by_category[cat] = {}
        verdicts_by_category[cat] = {}
        for scope in scopes_present:
            cs_recs = [r for r in raw_records if str(r["category"]) == cat and str(r["track_scope"]) == scope]
            if not cs_recs:
                continue
            norm_cs = normalize_task_scores(cs_recs)
            enriched_records.extend(norm_cs)

            cs_rank = compute_task_ranks_and_elo(norm_cs, score_key="normalized_score")
            cat_entrants = sorted({str(r["entrant_id"]) for r in norm_cs})
            if cat == "complete_automl_system":
                cat_ref = "flaml_automl" if "flaml_automl" in cat_entrants else cat_entrants[0]
            else:
                cat_ref = reference_entrant if reference_entrant in cat_entrants else cat_entrants[0]

            cs_stats = build_statistical_audit(
                norm_cs,
                reference_entrant=cat_ref,
                n_seeds=len(seeds),
                unit_key="task_id",
                score_key="normalized_score",
            )
            cs_verdict = determine_championship_verdict(
                norm_cs,
                cs_rank["ranking"],
                n_seeds=len(seeds),
                unit_key="task_id",
                score_key="normalized_score",
            )
            by_track_scope[scope]["by_category"][cat] = cs_rank
            by_category_and_scope[cat][scope] = cs_rank
            stats_by_category[cat][scope] = cs_stats
            verdicts_by_category[cat][scope] = cs_verdict

    # Combined-scope within-category summaries (still strictly separated by category, NEVER across categories)
    for cat in categories_present:
        cat_all_recs = [r for r in enriched_records if str(r["category"]) == cat]
        if cat_all_recs:
            by_category_and_scope[cat]["all_scopes"] = compute_task_ranks_and_elo(
                cat_all_recs, score_key="normalized_score"
            )
            cat_entrants = sorted({str(r["entrant_id"]) for r in cat_all_recs})
            if cat == "complete_automl_system":
                cat_ref = "flaml_automl" if "flaml_automl" in cat_entrants else cat_entrants[0]
            else:
                cat_ref = reference_entrant if reference_entrant in cat_entrants else cat_entrants[0]
            stats_by_category[cat]["all_scopes"] = build_statistical_audit(
                cat_all_recs,
                reference_entrant=cat_ref,
                n_seeds=len(seeds),
                unit_key="task_id",
                score_key="normalized_score",
            )
            verdicts_by_category[cat]["all_scopes"] = determine_championship_verdict(
                cat_all_recs,
                by_category_and_scope[cat]["all_scopes"]["ranking"],
                n_seeds=len(seeds),
                unit_key="task_id",
                score_key="normalized_score",
            )

    primary_cat = "complete_automl_system" if "complete_automl_system" in categories_present else categories_present[0]
    for scope in scopes_present:
        if scope in verdicts_by_category.get(primary_cat, {}):
            verdict_by_scope[scope] = verdicts_by_category[primary_cat][scope]
            stats_by_scope[scope] = stats_by_category[primary_cat][scope]

    primary_scope = "iid" if "iid" in by_category_and_scope.get(primary_cat, {}) else "all_scopes"
    primary_standings = by_category_and_scope[primary_cat][primary_scope]["ranking"]
    primary_verdict = verdicts_by_category[primary_cat][primary_scope]
    failure_summary = _summarize_failures(enriched_records)

    hw_payload = capture_environment_metadata(
        blas_threads=blas_threads,
        max_workers=max_workers,
    )
    results_payload: dict[str, Any] = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.AUTOML.value,
        "run_id": run_id,
        "officiality": officiality.value,
        "suite": suite,
        "track_scope": track_scope_label,
        "budget_protocol": budget_protocol.value,
        "hardware_track": hardware_track.value,
        "category_separated": True,
        "cross_category_ranking_prohibited": True,
        "standings_overall_category": primary_cat,
        "standings_overall_scope": primary_scope,
        "seeds": [int(s) for s in seeds],
        "time_budget_s": time_budget_s,
        "max_evals": max_evals,
        "max_workers": max_workers,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": datasets_meta,
        "leakage_audit": leakage_reports,
        "verdict": primary_verdict,
        "verdicts_by_category": verdicts_by_category,
        "verdicts_by_scope": verdict_by_scope,
        "failure_summary": failure_summary,
        "standings_overall": primary_standings,
        "by_category_and_scope": by_category_and_scope,
        "by_track_scope": by_track_scope,
        "statistical_audit": stats_by_scope,
        "statistical_audit_by_category": stats_by_category,
        "records": enriched_records,
    }
    manifest_payload: dict[str, Any] = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.AUTOML.value,
        "suite": suite,
        "track_scope": track_scope_label,
        "officiality": officiality.value,
        "budget_protocol": budget_protocol.value,
        "hardware_track": hardware_track.value,
        "seeds": [int(s) for s in seeds],
        "entrants": entrant_ids,
        "dependency_versions": collect_dependency_versions(),
    }
    if extra_manifest:
        manifest_payload.update(extra_manifest)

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
            "cpu_time_s": r.get("cpu_time_s", 0.0),
            "eval_trials": r["eval_trials"],
            "error": r["error"] or "",
        }
        for r in enriched_records
    ]

    bundle = write_immutable_run_bundle(
        output_root=output_root,
        run_id=run_id,
        manifest_payload=manifest_payload,
        results_payload=results_payload,
        tabular_rows=flat_rows,
        hardware_payload=hw_payload,
        log_lines=log_lines,
        officiality=officiality,
    )
    results_payload["bundle_dir"] = str(bundle.run_dir)
    results_payload["checksums_txt"] = str(bundle.checksums_txt)
    return results_payload


def run_automl_championship(
    config: AutoMLChampionshipConfig,
    *,
    registry: Optional[EntrantRegistry] = None,
) -> dict[str, Any]:
    """Execute Championship 01 with zero leakage, interleaved entrant order, and immutable artifact logging."""
    reg = registry or EntrantRegistry()
    datasets = _load_automl_datasets(config)
    entrant_ids = list(config.entrants or _default_smoke_automl_entrants())
    seeds_to_run = (int(config.seed_shard),) if config.seed_shard is not None else tuple(int(s) for s in config.seeds)
    run_id = config.run_id or build_default_run_id("automl", config.suite)
    started_utc = datetime.now(timezone.utc).isoformat()

    raw_records: list[dict[str, Any]] = []
    log_lines: list[str] = [
        f"[{started_utc}] AMDE Championship Arena — AutoML Championship start (run_id={run_id})",
        f"suite={config.suite} scope={config.track_scope.value if config.track_scope else 'all'} officiality={config.officiality.value} seeds={list(seeds_to_run)} staged={config.staged_dir is not None}",
    ]

    leakage_reports: dict[str, Any] = {}
    with scoped_thread_limits(config.blas_threads):
        for ds in datasets:
            for seed in seeds_to_run:
                X_tr, y_tr, X_va, y_va, X_te, y_te, audit = _prepare_test_split(ds, int(seed))
                leakage_reports[f"{ds.dataset_id}__seed{seed}"] = audit.to_dict()
                ordered_entrants = _interleaved_entrant_order(entrant_ids, ds.dataset_id, int(seed))
                for eid in ordered_entrants:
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
                        budget_protocol=config.budget_protocol.value,
                    )
                    metrics: dict[str, Any] = {}
                    primary_score: Optional[float] = None
                    eff_status = fit_res.status
                    eff_error = fit_res.error
                    wall_s = float(fit_res.train_time_s)
                    overrun_limit = float(config.time_budget_s) * 1.5 + 5.0
                    budget_overrun = bool(
                        config.budget_protocol == BudgetProtocol.COMPUTE_BUDGET and wall_s > overrun_limit
                    )
                    if budget_overrun and eff_status == "ok":
                        eff_status = "BUDGET_OVERRUN"
                        eff_error = f"Train wall time {wall_s:.2f}s exceeded compute tolerance {overrun_limit:.2f}s."
                    elif eff_status == "ok" and fit_res.y_test_pred is not None:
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
                        "status": eff_status,
                        "budget_overrun": budget_overrun,
                        "score": primary_score,
                        "metrics": metrics,
                        "train_time_s": round(wall_s, 6),
                        "cpu_time_s": round(float(fit_res.metadata.get("cpu_time_s", 0.0)), 6),
                        "inference_time_s": round(float(fit_res.inference_time_s), 6),
                        "peak_rss_mb": round(float(fit_res.peak_rss_mb), 3),
                        "eval_trials": int(fit_res.eval_trials),
                        "error": eff_error,
                    }
                    raw_records.append(rec)
                    log_lines.append(
                        f"dataset={ds.dataset_id} scope={ds.track_scope.value} seed={seed} entrant={eid} "
                        f"status={eff_status} score={primary_score} wall={rec['train_time_s']}s cpu={rec['cpu_time_s']}s"
                    )

    return _aggregate_and_write_automl_bundle(
        raw_records=raw_records,
        datasets_meta=[ds.provenance.to_dict() for ds in datasets],
        leakage_reports=leakage_reports,
        log_lines=log_lines,
        entrant_ids=entrant_ids,
        seeds=seeds_to_run,
        run_id=run_id,
        started_utc=started_utc,
        suite=config.suite,
        track_scope_label=config.track_scope.value if config.track_scope else "all",
        budget_protocol=config.budget_protocol,
        hardware_track=config.hardware_track,
        officiality=config.officiality,
        time_budget_s=config.time_budget_s,
        max_evals=config.max_evals,
        max_workers=config.max_workers,
        blas_threads=config.blas_threads,
        reference_entrant=config.reference_entrant,
        output_root=config.output_root,
        extra_manifest={"seed_shard": config.seed_shard} if config.seed_shard is not None else None,
    )


def merge_automl_shards(
    shard_dirs: Sequence[Path],
    *,
    output_root: Path,
    run_id: str,
    officiality: Optional[RunOfficiality] = None,
    reference_entrant: str = "lightgbm_model",
) -> dict[str, Any]:
    """Merge independent sharded AutoML run bundles into one unified statistical & immutable bundle."""
    if not shard_dirs:
        raise ValueError("merge_automl_shards requires at least one shard directory.")

    raw_records: list[dict[str, Any]] = []
    datasets_by_id: dict[str, dict[str, Any]] = {}
    leakage_reports: dict[str, Any] = {}
    log_lines: list[str] = [f"Merged shards into run_id={run_id}:"]
    seeds_seen: set[int] = set()
    entrants_seen: set[str] = set()
    first_meta: Optional[dict[str, Any]] = None

    for sdir in sorted(Path(p) for p in shard_dirs):
        res = json.loads((sdir / "results.json").read_text(encoding="utf-8"))
        if first_meta is None:
            first_meta = res
        for s in res.get("seeds", []):
            seeds_seen.add(int(s))
        for ds_meta in res.get("datasets", []):
            datasets_by_id[str(ds_meta["dataset_id"])] = ds_meta
        leakage_reports.update(res.get("leakage_audit", {}))
        for rec in res.get("records", []):
            copy_rec = dict(rec)
            copy_rec["run_id"] = run_id
            entrants_seen.add(str(copy_rec["entrant_id"]))
            raw_records.append(copy_rec)
        log_lines.append(f"- shard={sdir.name} records={len(res.get('records', []))} seeds={res.get('seeds', [])}")

    assert first_meta is not None
    eff_officiality = officiality or RunOfficiality(str(first_meta.get("officiality", RunOfficiality.OFFICIAL_SANDBOXED.value)))
    ordered_seeds = sorted(seeds_seen)
    ordered_entrants = sorted(entrants_seen)
    return _aggregate_and_write_automl_bundle(
        raw_records=raw_records,
        datasets_meta=[datasets_by_id[k] for k in sorted(datasets_by_id.keys())],
        leakage_reports=leakage_reports,
        log_lines=log_lines,
        entrant_ids=ordered_entrants,
        seeds=ordered_seeds,
        run_id=run_id,
        started_utc=str(first_meta.get("started_utc") or datetime.now(timezone.utc).isoformat()),
        suite=str(first_meta.get("suite", "staged")),
        track_scope_label=str(first_meta.get("track_scope", "all")),
        budget_protocol=BudgetProtocol(str(first_meta.get("budget_protocol", BudgetProtocol.COMPUTE_BUDGET.value))),
        hardware_track=HardwareTrack(str(first_meta.get("hardware_track", HardwareTrack.CPU_ONLY.value))),
        officiality=eff_officiality,
        time_budget_s=float(first_meta.get("time_budget_s", 25.0)),
        max_evals=int(first_meta.get("max_evals", 16)),
        max_workers=int(first_meta.get("max_workers", 1)),
        blas_threads=1,
        reference_entrant=reference_entrant,
        output_root=output_root,
        extra_manifest={"merged_shards": [Path(p).name for p in shard_dirs]},
    )
