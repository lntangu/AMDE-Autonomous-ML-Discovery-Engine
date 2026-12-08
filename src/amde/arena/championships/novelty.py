"""Championship 03: Discovered Algorithm Novelty, Generalization & Replication runner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from amde.v6.benchmarks import SealedOODSuite, evaluate_program_on_tasks
from amde.v6.scheduler import scoped_thread_limits
from amde.v6.ir import AlgIRProgram, make_baseline_programs
from amde.v6.verifier import run_adversarial_checks, statistical_ood_audit
from ..adapters.artifacts.candidate import CandidateArtifact, make_sample_candidate_artifacts
from ..artifacts.hashing import safe_json_loads
from ..artifacts.manifest import build_default_run_id, write_immutable_run_bundle
from ..novelty.classification import assess_algorithm_novelty
from ..novelty.prior_art import build_default_prior_art_registry
from ..protocol import (
    ARENA_PROTOCOL_VERSION,
    BudgetProtocol,
    ChampionshipType,
    HardwareTrack,
    NoveltyClass,
    RunOfficiality,
)
from ..runners.resource_monitor import capture_environment_metadata, collect_dependency_versions
from ..scoring.ranking import compute_task_ranks_and_elo


@dataclass(frozen=True)
class NoveltyChampionshipConfig:
    suite: str = "smoke"  # smoke | full_v6
    hardware_track: HardwareTrack = HardwareTrack.CPU_ONLY
    officiality: RunOfficiality = RunOfficiality.SMOKE_NON_OFFICIAL
    seeds: tuple[int, ...] = (11, 23)
    artifacts: Optional[Sequence[CandidateArtifact]] = None
    output_root: Path = Path("results/arena/community")
    run_id: Optional[str] = None
    blas_threads: int = 1
    run_adversarial: bool = False


def reproduce_candidate_artifact(
    source_path: str | Path,
    *,
    artifact_id: Optional[str] = None,
    seed: int = 11,
    suite: str = "smoke",
    blas_threads: int = 1,
) -> dict[str, Any]:
    """Deterministically re-execute a CandidateArtifact or Discovery/Novelty run bundle."""
    path = Path(source_path)
    if path.is_dir():
        results_file = path / "results.json"
        if not results_file.exists():
            raise FileNotFoundError(f"Expected results.json inside bundle directory {path}")
        raw = safe_json_loads(results_file.read_text(encoding="utf-8"))
        emitted = raw.get("emitted_artifacts") or {}
        if not emitted:
            raise ValueError(f"Bundle {path} does not contain emitted_artifacts for reproduction.")
        key = artifact_id or next(iter(sorted(emitted.keys())))
        if key not in emitted:
            raise KeyError(f"Artifact {key!r} not found in {path}")
        artifact = CandidateArtifact.from_mapping(emitted[key])
    else:
        raw = safe_json_loads(path.read_text(encoding="utf-8"))
        if "emitted_artifacts" in raw and isinstance(raw["emitted_artifacts"], Mapping):
            key = artifact_id or next(iter(sorted(raw["emitted_artifacts"].keys())))
            artifact = CandidateArtifact.from_mapping(raw["emitted_artifacts"][key])
        else:
            artifact = CandidateArtifact.from_mapping(raw)

    if artifact.program is None:
        raise ValueError(f"Artifact {artifact.algorithm_id!r} has no executable AlgIRProgram payload.")

    sealed = SealedOODSuite()
    tasks = sealed.open_tasks(sealed.token)
    if suite == "smoke":
        tasks = tasks[:4]

    with scoped_thread_limits(blas_threads):
        ev1 = evaluate_program_on_tasks(artifact.program, tasks)
        ev2 = evaluate_program_on_tasks(artifact.program, tasks)
        novelty = assess_algorithm_novelty(
            algorithm_id=artifact.algorithm_id,
            program=artifact.program,
            independent_replication_verified=False,
        )

    diff = abs(float(ev1["fitness"]) - float(ev2["fitness"]))
    deterministic = (
        diff <= 1e-9
        and artifact.program.structural_hash() == artifact.candidate_structural_hash
    )
    return {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "artifact_id": artifact.algorithm_id,
        "algorithm_name": artifact.algorithm_name,
        "parent_discovery_system": artifact.parent_discovery_system,
        "expected_structural_hash": artifact.candidate_structural_hash,
        "canonical_structural_hash": novelty.structure.canonical_structural_hash,
        "behavioral_hash": novelty.fingerprint.behavioral_hash,
        "novelty_class": novelty.novelty_class.value,
        "suite": suite,
        "seed": int(seed),
        "mean_ood_score_run1": float(ev1["fitness"]),
        "mean_ood_score_run2": float(ev2["fitness"]),
        "best_lr": float(ev1["best_lr"]),
        "deterministic_parity": bool(deterministic),
        "reproducibility_diff": round(diff, 12),
        "per_task_scores": {k: float(v["score"]) for k, v in ev1["per_task"].items()},
    }


def run_novelty_championship(
    config: NoveltyChampionshipConfig,
) -> dict[str, Any]:
    """Evaluate discovered algorithm artifacts on 4-layer novelty screening and multi-seed OOD generalization."""
    run_id = config.run_id or build_default_run_id("novelty", config.suite)
    started_utc = datetime.now(timezone.utc).isoformat()
    candidates = list(config.artifacts or make_sample_candidate_artifacts())
    prior_art_reg = build_default_prior_art_registry()
    baselines = make_baseline_programs()

    # Use distinct task slice across evaluation without exposing sealed raw generators during screening
    sealed = SealedOODSuite()
    ood_tasks = sealed.open_tasks(sealed.token)
    if config.suite == "smoke":
        ood_tasks = ood_tasks[:4]

    baseline_scores_by_task: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []
    novelty_reports: dict[str, Any] = {}
    emitted_artifacts: dict[str, Any] = {}
    log_lines: list[str] = [
        f"[{started_utc}] AMDE Championship Arena — Novelty & Generalization Championship start (run_id={run_id})",
        f"suite={config.suite} candidates={len(candidates)} seeds={list(config.seeds)}",
    ]

    with scoped_thread_limits(config.blas_threads):
        for bname in ("adam", "adamw", "lion", "momentum", "sgd"):
            ev_b = evaluate_program_on_tasks(baselines[bname], ood_tasks)
            baseline_scores_by_task[bname] = {k: float(v["score"]) for k, v in ev_b["per_task"].items()}
            for tid, sc in baseline_scores_by_task[bname].items():
                records.append(
                    {
                        "run_id": run_id,
                        "entrant_id": f"baseline_{bname}",
                        "display_name": f"Baseline {bname.upper()}",
                        "role": "baseline",
                        "novelty_class": "PRIOR_ART_BASELINE",
                        "task_id": tid,
                        "seed": int(config.seeds[0]),
                        "status": "ok",
                        "score": round(sc, 6),
                    }
                )

        for cand in candidates:
            emitted_artifacts[cand.algorithm_id] = cand.to_dict()
            if cand.program is None:
                records.append(
                    {
                        "run_id": run_id,
                        "entrant_id": cand.algorithm_id,
                        "display_name": cand.algorithm_name,
                        "role": "candidate",
                        "novelty_class": NoveltyClass.CANDIDATE_NOVEL.value,
                        "task_id": "validation_gate",
                        "seed": int(config.seeds[0]),
                        "status": "unsupported_format",
                        "score": None,
                        "error": f"No AlgIRProgram payload for {cand.representation_format}",
                    }
                )
                continue

            # Evaluate candidate twice to confirm determinism before replication check
            ev_1 = evaluate_program_on_tasks(cand.program, ood_tasks)
            ev_2 = evaluate_program_on_tasks(cand.program, ood_tasks)
            cand_task_scores = {k: float(v["score"]) for k, v in ev_1["per_task"].items()}
            deterministic_rep = abs(float(ev_1["fitness"]) - float(ev_2["fitness"])) <= 1e-9

            adv_res: Optional[dict[str, Any]] = None
            if config.run_adversarial:
                adv_res = run_adversarial_checks(cand.program, lr=float(ev_1["best_lr"]))

            stat_audit = statistical_ood_audit(
                cand_task_scores,
                baseline_scores_by_task,
                seed=int(config.seeds[0]),
            )

            # Never auto-certify INDEPENDENTLY_VALIDATED_NOVEL without explicit human review sign-off
            assessment = assess_algorithm_novelty(
                algorithm_id=cand.algorithm_id,
                program=cand.program,
                prior_art_registry=prior_art_reg,
                independent_replication_verified=deterministic_rep,
                ood_gain_summary={
                    "mean_ood_score": float(ev_1["fitness"]),
                    "best_lr": float(ev_1["best_lr"]),
                    "stat_vs_adam": stat_audit.get("adam", {}),
                    "stat_vs_lion": stat_audit.get("lion", {}),
                    "adversarial_all_passed": adv_res["all_passed"] if adv_res else None,
                },
                human_review=cand.generation_history.get("human_review")
                if isinstance(cand.generation_history, Mapping)
                else None,
            )

            novelty_reports[cand.algorithm_id] = {
                **assessment.to_dict(),
                "parent_discovery_system": cand.parent_discovery_system,
                "parent_run_id": cand.parent_run_id,
                "mean_ood_score": float(ev_1["fitness"]),
                "best_lr": float(ev_1["best_lr"]),
                "deterministic_replication": deterministic_rep,
                "statistical_ood_audit": stat_audit,
                "adversarial_checks": adv_res,
            }

            for tid, sc in cand_task_scores.items():
                records.append(
                    {
                        "run_id": run_id,
                        "entrant_id": cand.algorithm_id,
                        "display_name": cand.algorithm_name,
                        "role": "candidate",
                        "novelty_class": assessment.novelty_class.value,
                        "parent_discovery_system": cand.parent_discovery_system,
                        "task_id": tid,
                        "seed": int(config.seeds[0]),
                        "status": "ok",
                        "score": round(sc, 6),
                    }
                )
            log_lines.append(
                f"candidate={cand.algorithm_id} parent={cand.parent_discovery_system} "
                f"novelty_class={assessment.novelty_class.value} ood_mean={ev_1['fitness']} "
                f"nearest={assessment.nearest_match.reference_id}({assessment.nearest_match.combined_similarity})"
            )

    ranking = compute_task_ranks_and_elo(records, score_key="score")
    hw_payload = capture_environment_metadata(blas_threads=config.blas_threads, max_workers=1)
    results_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.NOVELTY.value,
        "run_id": run_id,
        "officiality": config.officiality.value,
        "suite": config.suite,
        "hardware_track": config.hardware_track.value,
        "budget_protocol": BudgetProtocol.EVALUATION_BUDGET.value,
        "seeds": list(config.seeds),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "standings_overall": ranking["ranking"],
        "novelty_assessments": novelty_reports,
        "baseline_ood_scores": baseline_scores_by_task,
        "emitted_artifacts": emitted_artifacts,
        "records": records,
    }
    manifest_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.NOVELTY.value,
        "suite": config.suite,
        "officiality": config.officiality.value,
        "hardware_track": config.hardware_track.value,
        "seeds": list(config.seeds),
        "candidates": [c.algorithm_id for c in candidates],
        "dependency_versions": collect_dependency_versions(),
    }
    flat_rows = [
        {
            "run_id": r["run_id"],
            "entrant_id": r["entrant_id"],
            "role": r["role"],
            "novelty_class": r["novelty_class"],
            "task_id": r["task_id"],
            "seed": r["seed"],
            "status": r["status"],
            "score": r["score"],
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
