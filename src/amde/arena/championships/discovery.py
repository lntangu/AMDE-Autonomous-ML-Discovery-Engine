"""Championship 02: Autonomous Algorithm Discovery System Championship runner.

Protocol notice (AMDE V7.1 OOD methodological disclosure):
    Arena Protocol 1.0.0 calls ``evaluate_program_on_tasks(..., ood_tasks)``
    without ``fixed_lr`` so longitudinal V6/Arena scoreboard comparisons
    remain comparable across historical runs. Because OOD LR grid sweeps can
    overstate OOD performance relative to validation-frozen protocols, Arena v1
    results carry ``ood_lr_protocol = "legacy_arena_v1_grid_sweep"`` and MUST NOT
    be represented as validation-frozen confirmatory OOD evidence (use V7.1
    ``ConfirmatoryOODGuard`` + ``fixed_lr`` for unbiased confirmatory claims).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from amde.v6.benchmarks import (
    SealedOODSuite,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
)
from amde.v6.scheduler import scoped_thread_limits
from amde.v6.ir import make_baseline_programs
from ..adapters.artifacts.candidate import CandidateArtifact
from ..adapters.discovery.base import DiscoveryTask
from ..adapters.discovery.builtin import build_discovery_adapter
from ..artifacts.manifest import build_default_run_id, write_immutable_run_bundle
from ..protocol import (
    ARENA_PROTOCOL_VERSION,
    BudgetProtocol,
    ChampionshipType,
    HardwareTrack,
    RunOfficiality,
)
from ..registry import EntrantRegistry
from ..runners.resource_monitor import capture_environment_metadata, collect_dependency_versions
from ..scoring.ranking import compute_task_ranks_and_elo
from ..statistics.report import build_statistical_audit, determine_championship_verdict


@dataclass(frozen=True)
class DiscoveryChampionshipConfig:
    suite: str = "smoke"  # smoke | full_v6
    budget_protocol: BudgetProtocol = BudgetProtocol.SAMPLE_EFFICIENCY
    hardware_track: HardwareTrack = HardwareTrack.CPU_ONLY
    officiality: RunOfficiality = RunOfficiality.SMOKE_NON_OFFICIAL
    seeds: tuple[int, ...] = (11, 23)
    search_budget: int = 8
    time_budget_s: float = 20.0
    entrants: Optional[tuple[str, ...]] = None
    reference_entrant: str = "random_search_discovery"
    output_root: Path = Path("results/arena/community")
    run_id: Optional[str] = None
    blas_threads: int = 1


def _default_smoke_discovery_entrants() -> tuple[str, ...]:
    return (
        "amde_v6_full",
        "amde_v6_no_motifs",
        "regularized_evolution_discovery",
        "standard_gp_discovery",
        "random_search_discovery",
        "optuna_tpe_discovery",
    )


def run_discovery_championship(
    config: DiscoveryChampionshipConfig,
    *,
    registry: Optional[EntrantRegistry] = None,
) -> dict[str, Any]:
    """Evaluate discovery systems under identical search budgets and sealed OOD referee tasks."""
    reg = registry or EntrantRegistry()
    entrant_ids = list(config.entrants or _default_smoke_discovery_entrants())
    run_id = config.run_id or build_default_run_id("discovery", config.suite)
    started_utc = datetime.now(timezone.utc).isoformat()

    raw_disc = build_discovery_tasks()
    raw_val = build_validation_tasks()
    if config.suite == "smoke":
        raw_disc = raw_disc[:4]
        raw_val = raw_val[:2]

    disc_tasks = [
        DiscoveryTask(
            task_id=t.task_id,
            problem_family=t.domain,
            tier=t.tier,
            dim=t.dim,
            steps=t.steps,
            seed=t.seed,
            underlying_task=t,
            metadata={"provenance_sha256": t.provenance_sha256},
        )
        for t in raw_disc
    ]

    # Sealed OOD suite opened once cleanly by referee for post-discovery test only
    sealed_suite = SealedOODSuite()
    ood_tasks = sealed_suite.open_tasks(sealed_suite.token)
    if config.suite == "smoke":
        ood_tasks = ood_tasks[:4]

    baseline_progs = make_baseline_programs()
    ref_baseline_ood: dict[str, Any] = {}
    with scoped_thread_limits(config.blas_threads):
        for bname in ("adam", "adamw", "lion", "momentum", "sgd"):
            ev = evaluate_program_on_tasks(baseline_progs[bname], ood_tasks)
            ref_baseline_ood[bname] = {
                "mean_score": ev["fitness"],
                "best_lr": ev["best_lr"],
                "task_scores": {k: v["score"] for k, v in ev["per_task"].items()},
            }

        records: list[dict[str, Any]] = []
        ood_family_records: list[dict[str, Any]] = []
        artifacts_emitted: dict[str, dict[str, Any]] = {}
        log_lines: list[str] = [
            f"[{started_utc}] AMDE Championship Arena — Discovery Championship start (run_id={run_id})",
            f"suite={config.suite} search_budget={config.search_budget} seeds={list(config.seeds)}",
        ]

        for seed in config.seeds:
            for eid in entrant_ids:
                spec = reg.get(eid)
                adapter = build_discovery_adapter(eid)
                res = adapter.discover(
                    disc_tasks,
                    budget=int(config.search_budget),
                    seed=int(seed),
                    time_budget_s=float(config.time_budget_s),
                    budget_protocol=config.budget_protocol.value,
                )

                val_score: Optional[float] = None
                ood_score: Optional[float] = None
                ood_best_lr: Optional[float] = None
                per_ood_task: dict[str, float] = {}
                artifact_id: Optional[str] = None
                structural_hash: Optional[str] = None
                repro_ok = False
                gen_gap: Optional[float] = None
                telemetry = dict(res.metadata.get("search_telemetry") or {})
                overrun_limit = float(config.time_budget_s) + max(2.5, float(config.time_budget_s) * 0.25)
                budget_overrun = bool(telemetry.get("budget_overrun", False))
                if config.budget_protocol == BudgetProtocol.COMPUTE_EFFICIENCY and float(res.wall_time_s) > overrun_limit:
                    budget_overrun = True
                elif (
                    config.budget_protocol == BudgetProtocol.SAMPLE_EFFICIENCY
                    and int(res.evals_consumed) > int(config.search_budget)
                ):
                    budget_overrun = True
                telemetry["budget_overrun"] = budget_overrun

                eff_status = res.status
                eff_error = res.error
                if budget_overrun and eff_status == "ok":
                    eff_status = "BUDGET_OVERRUN"
                    eff_error = (
                        f"Exceeded budget protocol {config.budget_protocol.value}: "
                        f"wall={res.wall_time_s}s (limit {overrun_limit:.2f}s), evals={res.evals_consumed}."
                    )
                    log_lines.append(f"BUDGET_OVERRUN seed={seed} entrant={eid}: {eff_error}")

                if eff_status == "ok" and res.best_program is not None:
                    structural_hash = res.best_program.structural_hash()
                    ev_val = evaluate_program_on_tasks(res.best_program, raw_val)
                    val_score = float(ev_val["fitness"])
                    ev_ood = evaluate_program_on_tasks(res.best_program, ood_tasks)
                    ev_ood_recheck = evaluate_program_on_tasks(res.best_program, ood_tasks)
                    ood_score = float(ev_ood["fitness"])
                    repro_ok = abs(ood_score - float(ev_ood_recheck["fitness"])) <= 1e-9
                    gen_gap = round(float(res.discovery_fitness) - ood_score, 6)
                    ood_best_lr = float(ev_ood["best_lr"])
                    per_ood_task = {k: float(v["score"]) for k, v in ev_ood["per_task"].items()}

                    artifact_id = f"{eid}_seed{seed}_{structural_hash[:10]}"
                    cand = CandidateArtifact.from_algir(
                        algorithm_id=artifact_id,
                        algorithm_name=f"{spec.display_name} Candidate (seed={seed})",
                        program=res.best_program,
                        parent_discovery_system=eid,
                        parent_run_id=run_id,
                        seed=int(seed),
                        evaluation_budget=int(res.evals_consumed),
                        known_baseline_comparisons={
                            "ood_mean_score": ood_score,
                            "adam_ood_mean_score": ref_baseline_ood["adam"]["mean_score"],
                        },
                    )
                    artifacts_emitted[artifact_id] = cand.to_dict()

                    # Also emit top unique secondary archive candidates for downstream novelty audit
                    for idx_top, alt_prog in enumerate(res.top_programs[:3]):
                        alt_hash = alt_prog.structural_hash()
                        alt_aid = f"{eid}_seed{seed}_{alt_hash[:10]}"
                        if alt_aid not in artifacts_emitted:
                            alt_ev = evaluate_program_on_tasks(alt_prog, ood_tasks)
                            alt_cand = CandidateArtifact.from_algir(
                                algorithm_id=alt_aid,
                                algorithm_name=f"{spec.display_name} Top-{idx_top + 1} (seed={seed})",
                                program=alt_prog,
                                parent_discovery_system=eid,
                                parent_run_id=run_id,
                                seed=int(seed),
                                evaluation_budget=int(res.evals_consumed),
                                known_baseline_comparisons={
                                    "ood_mean_score": float(alt_ev["fitness"]),
                                    "adam_ood_mean_score": ref_baseline_ood["adam"]["mean_score"],
                                },
                            )
                            artifacts_emitted[alt_aid] = alt_cand.to_dict()

                    for t_id, t_sc in per_ood_task.items():
                        # Independent statistical unit is ood_task (NOT task x seed)
                        ood_family_records.append(
                            {
                                "entrant_id": eid,
                                "discovery_category": spec.discovery_category.value if spec.discovery_category else None,
                                "task_id": t_id,
                                "ood_task": t_id,
                                "seed": int(seed),
                                "status": "ok",
                                "score": t_sc,
                            }
                        )
                elif eff_status != "ok":
                    # Preserve failure/overrun record per OOD task so rankings never silently exclude failed entrants
                    for ot in ood_tasks:
                        ood_family_records.append(
                            {
                                "entrant_id": eid,
                                "discovery_category": spec.discovery_category.value if spec.discovery_category else None,
                                "task_id": ot.task_id,
                                "ood_task": ot.task_id,
                                "seed": int(seed),
                                "status": eff_status,
                                "score": None,
                            }
                        )

                dup_filtered = max(0, int(res.generated_candidates) - int(res.validated_candidates))
                cpu_time_s = round(float(res.metadata.get("cpu_time_s", 0.0)), 6)
                rec = {
                    "run_id": run_id,
                    "entrant_id": eid,
                    "display_name": spec.display_name,
                    "category": spec.category.value,
                    "discovery_category": spec.discovery_category.value if spec.discovery_category else None,
                    "task_id": f"{config.suite}_seed{seed}",
                    "seed": int(seed),
                    "status": eff_status,
                    "budget_overrun": budget_overrun,
                    "search_time_s": round(float(res.wall_time_s), 6),
                    "cpu_time_s": cpu_time_s,
                    "candidate_evaluations_used": int(res.evals_consumed),
                    "valid_candidates_found": int(res.validated_candidates),
                    "duplicate_filtered_count": dup_filtered,
                    "discovery_score": round(float(res.discovery_fitness), 6),
                    "validation_score": round(val_score, 6) if val_score is not None else None,
                    "sealed_ood_score": round(ood_score, 6) if ood_score is not None else None,
                    "generalization_gap": gen_gap,
                    "reproduction_verified": repro_ok,
                    "score": round(ood_score, 6) if ood_score is not None else None,
                    "ood_best_lr": ood_best_lr,
                    "per_ood_task_scores": per_ood_task,
                    "emitted_artifact_id": artifact_id,
                    "structural_hash": structural_hash,
                    "search_telemetry": telemetry,
                    "llm_cost": res.llm_cost.to_dict(),
                    "error": eff_error,
                }
                records.append(rec)
                log_lines.append(
                    f"seed={seed} entrant={eid} status={eff_status} val={rec['validation_score']} "
                    f"sealed_ood={rec['sealed_ood_score']} gap={gen_gap} time={rec['search_time_s']}s "
                    f"gen={telemetry.get('evolutionary_generations', 0)} mut={telemetry.get('mutation_count', 0)}"
                )

    ranking_source = ood_family_records if ood_family_records else records
    ranking_unit = "ood_task" if ood_family_records else "task_id"
    ranking_overall = compute_task_ranks_and_elo(ranking_source, unit_key=ranking_unit, score_key="score")
    by_disc_cat: dict[str, Any] = {}
    for dcat in sorted({r["discovery_category"] or "unknown" for r in ranking_source}):
        d_recs = [r for r in ranking_source if (r["discovery_category"] or "unknown") == dcat]
        by_disc_cat[dcat] = compute_task_ranks_and_elo(d_recs, unit_key=ranking_unit, score_key="score")

    ref_id = config.reference_entrant if config.reference_entrant in entrant_ids else entrant_ids[0]
    stats_audit = build_statistical_audit(
        ranking_source,
        reference_entrant=ref_id,
        n_seeds=len(config.seeds),
        unit_key=ranking_unit,
        score_key="score",
    )
    verdict = determine_championship_verdict(
        ranking_source,
        ranking_overall["ranking"],
        n_seeds=len(config.seeds),
        unit_key=ranking_unit,
        score_key="score",
    )
    repro_rates: dict[str, float] = {}
    telemetry_summary: dict[str, dict[str, Any]] = {}
    for eid in entrant_ids:
        e_recs = [r for r in records if r["entrant_id"] == eid]
        ok_recs = [r for r in e_recs if r["status"] == "ok"]
        repro_rates[eid] = round(
            sum(1 for r in ok_recs if r.get("reproduction_verified")) / max(1, len(ok_recs)),
            4,
        )
        t_list = [r.get("search_telemetry") or {} for r in e_recs]
        n_t = max(1, len(t_list))
        telemetry_summary[eid] = {
            "runs": len(e_recs),
            "ok_runs": len(ok_recs),
            "overrun_runs": sum(1 for r in e_recs if r.get("budget_overrun")),
            "mean_initial_population_size": round(sum(float(t.get("initial_population_size", 0)) for t in t_list) / n_t, 2),
            "mean_evolutionary_generations": round(sum(float(t.get("evolutionary_generations", 0)) for t in t_list) / n_t, 2),
            "total_mutation_count": sum(int(t.get("mutation_count", 0)) for t in t_list),
            "total_crossover_count": sum(int(t.get("crossover_count", 0)) for t in t_list),
            "total_aging_eviction_count": sum(int(t.get("aging_eviction_count", 0)) for t in t_list),
            "total_random_proposals": sum(int(t.get("random_proposals", 0)) for t in t_list),
            "mean_unique_evaluated": round(sum(float(t.get("unique_evaluated_candidates", 0)) for t in t_list) / n_t, 2),
            "total_duplicate_proposals": sum(int(t.get("duplicate_proposals", 0)) for t in t_list),
            "mean_wall_time_s": round(sum(float(t.get("actual_wall_time_s", 0.0)) for t in t_list) / n_t, 3),
        }

    hw_payload = capture_environment_metadata(blas_threads=config.blas_threads, max_workers=1)
    results_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "ood_lr_protocol": "legacy_arena_v1_grid_sweep",
        "ood_lr_protocol_note": (
            "Legacy Arena v1.0.0 grid-sweep OOD protocol retained for historical V6 "
            "comparability; not validation-frozen confirmatory OOD evidence "
            "(see AMDE V7.1 ConfirmatoryOODGuard fixed_lr protocol)."
        ),
        "championship": ChampionshipType.DISCOVERY.value,
        "run_id": run_id,
        "officiality": config.officiality.value,
        "suite": config.suite,
        "budget_protocol": config.budget_protocol.value,
        "hardware_track": config.hardware_track.value,
        "independent_unit_type": ranking_unit,
        "n_independent_units": len(ood_tasks),
        "n_seeds": len(config.seeds),
        "total_task_seed_observations": len(ood_tasks) * len(config.seeds),
        "seeds": list(config.seeds),
        "search_budget": int(config.search_budget),
        "time_budget_s": float(config.time_budget_s),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_ood_reference": ref_baseline_ood,
        "verdict": verdict,
        "reproduction_rates": repro_rates,
        "search_telemetry_summary": telemetry_summary,
        "standings_overall": ranking_overall["ranking"],
        "by_discovery_category": by_disc_cat,
        "statistical_audit": stats_audit,
        "emitted_artifacts": artifacts_emitted,
        "records": records,
    }
    manifest_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "ood_lr_protocol": "legacy_arena_v1_grid_sweep",
        "ood_lr_protocol_note": (
            "Legacy Arena v1.0.0 grid-sweep OOD protocol retained for historical V6 "
            "comparability; not validation-frozen confirmatory OOD evidence "
            "(see AMDE V7.1 ConfirmatoryOODGuard fixed_lr protocol)."
        ),
        "championship": ChampionshipType.DISCOVERY.value,
        "suite": config.suite,
        "officiality": config.officiality.value,
        "budget_protocol": config.budget_protocol.value,
        "hardware_track": config.hardware_track.value,
        "seeds": list(config.seeds),
        "search_budget": int(config.search_budget),
        "entrants": entrant_ids,
        "dependency_versions": collect_dependency_versions(),
    }
    flat_rows = [
        {
            "run_id": r["run_id"],
            "entrant_id": r["entrant_id"],
            "discovery_category": r["discovery_category"] or "",
            "seed": r["seed"],
            "status": r["status"],
            "budget_overrun": bool(r.get("budget_overrun", False)),
            "search_time_s": r["search_time_s"],
            "candidate_evaluations_used": r["candidate_evaluations_used"],
            "evolutionary_generations": int((r.get("search_telemetry") or {}).get("evolutionary_generations", 0)),
            "mutation_count": int((r.get("search_telemetry") or {}).get("mutation_count", 0)),
            "crossover_count": int((r.get("search_telemetry") or {}).get("crossover_count", 0)),
            "aging_eviction_count": int((r.get("search_telemetry") or {}).get("aging_eviction_count", 0)),
            "validation_score": r["validation_score"],
            "sealed_ood_score": r["sealed_ood_score"],
            "emitted_artifact_id": r["emitted_artifact_id"] or "",
            "structural_hash": r["structural_hash"] or "",
            "error": r["error"] or "",
        }
        for r in records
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
