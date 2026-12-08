"""Championship 03: Discovered Algorithm Novelty, Generalization & Replication runner."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from amde.v6.benchmarks import (
    OptimizationTask,
    SealedOODSuite,
    _make_aniso_quartic,
    _make_huber_sparse,
    _make_ill_conditioned_quad,
    _make_imbalanced_logreg,
    _make_rastrigin_basin,
    _make_rosenbrock,
    _make_shifted_griewank,
    _make_softmax_4class,
    evaluate_program_on_tasks,
)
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
    ReplicationStatus,
    RunOfficiality,
)
from ..runners.resource_monitor import capture_environment_metadata, collect_dependency_versions
from ..scoring.ranking import compute_task_ranks_and_elo
from ..statistics.report import build_statistical_audit, determine_championship_verdict


@dataclass(frozen=True)
class NoveltyChampionshipConfig:
    suite: str = "smoke"  # smoke | full_v6
    hardware_track: HardwareTrack = HardwareTrack.CPU_ONLY
    officiality: RunOfficiality = RunOfficiality.SMOKE_NON_OFFICIAL
    seeds: tuple[int, ...] = (11, 23)
    artifacts: Optional[Sequence[CandidateArtifact]] = None
    from_discovery_bundle: Optional[Path] = None
    output_root: Path = Path("results/arena/community")
    run_id: Optional[str] = None
    blas_threads: int = 1
    run_adversarial: bool = False
    verify_subprocess_repro: bool = False


def load_candidates_from_discovery_bundle(bundle_path: str | Path) -> list[CandidateArtifact]:
    """Load all unique emitted CandidateArtifact records from a Championship 02 bundle."""
    path = Path(bundle_path)
    results_file = (path / "results.json") if path.is_dir() else path
    if not results_file.is_file():
        raise FileNotFoundError(f"Discovery results file not found: {results_file}")
    raw = safe_json_loads(results_file.read_text(encoding="utf-8"))
    emitted = raw.get("emitted_artifacts") or {}
    if not isinstance(emitted, Mapping) or not emitted:
        raise ValueError(f"No emitted_artifacts found in discovery bundle: {path}")
    out: list[CandidateArtifact] = []
    seen_hashes: set[str] = set()
    for key in sorted(emitted.keys()):
        cand = CandidateArtifact.from_mapping(emitted[key])
        if cand.candidate_structural_hash not in seen_hashes:
            seen_hashes.add(cand.candidate_structural_hash)
            out.append(cand)
    return out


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


def build_fresh_referee_ood_tasks(seed: int, *, suite: str = "full_v6") -> list[OptimizationTask]:
    """Generate fresh independent referee OOD tasks parameterized by seed (disjoint from Discovery)."""
    base = 5000 + int(seed) * 31
    tasks: list[OptimizationTask] = [
        _make_shifted_griewank("referee_shifted_griewank", "fresh_referee_ood", dim=12, steps=80, seed=base + 1),
        _make_rosenbrock("referee_rosenbrock", "fresh_referee_ood", dim=10, steps=80, seed=base + 2),
        _make_ill_conditioned_quad(
            "referee_ill_cond_noisy",
            "fresh_referee_ood",
            dim=20,
            cond=1000.0,
            steps=80,
            seed=base + 3,
            noise_std=0.05,
        ),
        _make_imbalanced_logreg(
            "referee_imbal_logreg",
            "fresh_referee_ood",
            n_samples=220,
            dim=12,
            steps=80,
            seed=base + 4,
        ),
        _make_huber_sparse(
            "referee_huber_sparse",
            "fresh_referee_ood",
            n_samples=220,
            dim=14,
            steps=80,
            seed=base + 5,
        ),
        _make_rastrigin_basin("referee_rastrigin", "fresh_referee_ood", dim=10, steps=80, seed=base + 6),
        _make_aniso_quartic("referee_aniso_quartic", "fresh_referee_ood", dim=12, steps=80, seed=base + 7),
        _make_softmax_4class(
            "referee_softmax_4class",
            "fresh_referee_ood",
            n_samples=200,
            dim=10,
            steps=80,
            seed=base + 8,
        ),
    ]
    return tasks[:4] if suite == "smoke" else tasks


def _verify_candidate_in_subprocess(
    artifact: CandidateArtifact,
    *,
    seed: int,
    suite: str,
    expected_fresh_mean: float,
    blas_threads: int = 1,
) -> tuple[bool, Optional[float], str]:
    """Re-evaluate candidate in an isolated fresh Python subprocess starting from zero memory."""
    script = (
        "import json, sys\n"
        "from amde.arena.adapters.artifacts.candidate import CandidateArtifact\n"
        "from amde.arena.championships.novelty import build_fresh_referee_ood_tasks\n"
        "from amde.v6.benchmarks import evaluate_program_on_tasks\n"
        "from amde.v6.scheduler import scoped_thread_limits\n"
        "payload = json.loads(sys.stdin.read())\n"
        "art = CandidateArtifact.from_mapping(payload['artifact'])\n"
        "tasks = build_fresh_referee_ood_tasks(int(payload['seed']), suite=str(payload['suite']))\n"
        "with scoped_thread_limits(int(payload['blas_threads'])):\n"
        "    ev = evaluate_program_on_tasks(art.program, tasks)\n"
        "print(json.dumps({'fitness': float(ev['fitness']), 'best_lr': float(ev['best_lr'])}))\n"
    )
    req_payload = {
        "artifact": artifact.to_dict(),
        "seed": int(seed),
        "suite": str(suite),
        "blas_threads": int(blas_threads),
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(req_payload),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, None, (proc.stderr or f"exit={proc.returncode}").strip()[:240]
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        sub_fit = float(parsed["fitness"])
        diff = abs(sub_fit - float(expected_fresh_mean))
        return diff <= 1e-7, sub_fit, f"diff={diff:.2e}"
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def _validate_independent_runner_attestation(attestation: Any, expected_hash: str) -> bool:
    """Return True ONLY when an external independent-runner attestation is structurally complete and valid."""
    if not isinstance(attestation, Mapping):
        return False
    if attestation.get("verified") is not True:
        return False
    runner_id = str(attestation.get("runner_id", "")).strip()
    host_fp = str(attestation.get("host_fingerprint", "")).strip()
    struct_hash = str(attestation.get("artifact_structural_hash", "")).strip()
    if not runner_id or not host_fp or struct_hash != expected_hash:
        return False
    try:
        return math.isfinite(float(attestation.get("reproduced_fitness")))
    except (TypeError, ValueError):
        return False


def run_novelty_championship(
    config: NoveltyChampionshipConfig,
) -> dict[str, Any]:
    """Evaluate discovered algorithm artifacts across multi-seed fresh referee OOD suites and 4-layer novelty checks."""
    run_id = config.run_id or build_default_run_id("novelty", config.suite)
    started_utc = datetime.now(timezone.utc).isoformat()
    if config.artifacts is not None:
        candidates = list(config.artifacts)
    elif config.from_discovery_bundle is not None:
        candidates = load_candidates_from_discovery_bundle(config.from_discovery_bundle)
    else:
        candidates = list(make_sample_candidate_artifacts())
    prior_art_reg = build_default_prior_art_registry()
    baselines = make_baseline_programs()
    seeds_list = [int(s) for s in (config.seeds or (11, 23))]

    # Separate: (1) reused Discovery SealedOODSuite (diagnostic) vs (2) Fresh multi-seed Referee OOD suite
    sealed = SealedOODSuite()
    reused_discovery_ood = sealed.open_tasks(sealed.token)
    if config.suite == "smoke":
        reused_discovery_ood = reused_discovery_ood[:4]

    fresh_tasks_by_seed: dict[int, list[OptimizationTask]] = {
        s: build_fresh_referee_ood_tasks(s, suite=config.suite) for s in seeds_list
    }
    fresh_families = [t.task_id for t in fresh_tasks_by_seed[seeds_list[0]]]

    baseline_fresh_scores_mean: dict[str, dict[str, float]] = {}
    baseline_reused_scores: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []
    novelty_reports: dict[str, Any] = {}
    emitted_artifacts: dict[str, Any] = {}
    log_lines: list[str] = [
        f"[{started_utc}] AMDE Championship Arena — Novelty & Generalization Championship start (run_id={run_id})",
        f"suite={config.suite} candidates={len(candidates)} seeds={seeds_list} fresh_families={len(fresh_families)} reused_sealed={len(reused_discovery_ood)}",
    ]

    with scoped_thread_limits(config.blas_threads):
        for bname in ("adam", "adamw", "lion", "momentum", "sgd"):
            ev_reused = evaluate_program_on_tasks(baselines[bname], reused_discovery_ood)
            baseline_reused_scores[bname] = {k: float(v["score"]) for k, v in ev_reused["per_task"].items()}
            fam_accum: dict[str, list[float]] = {fam: [] for fam in fresh_families}
            for s in seeds_list:
                ev_b = evaluate_program_on_tasks(baselines[bname], fresh_tasks_by_seed[s])
                for fam, m in ev_b["per_task"].items():
                    sc = float(m["score"])
                    fam_accum[fam].append(sc)
                    records.append(
                        {
                            "run_id": run_id,
                            "entrant_id": f"baseline_{bname}",
                            "display_name": f"Baseline {bname.upper()}",
                            "role": "baseline",
                            "novelty_class": "PRIOR_ART_BASELINE",
                            "task_id": fam,
                            "task_family": fam,
                            "ood_suite_id": "fresh_referee_ood_v2",
                            "evaluator_version": ARENA_PROTOCOL_VERSION,
                            "candidate_source_hash": baselines[bname].structural_hash(),
                            "seed": s,
                            "status": "ok",
                            "raw_score": round(sc, 6),
                            "score": round(sc, 6),
                        }
                    )
            baseline_fresh_scores_mean[bname] = {
                fam: sum(vs) / max(1, len(vs)) for fam, vs in fam_accum.items()
            }

        cand_eval_contexts: list[dict[str, Any]] = []

        for cand in candidates:
            emitted_artifacts[cand.algorithm_id] = cand.to_dict()
            if cand.program is None:
                for s in seeds_list:
                    records.append(
                        {
                            "run_id": run_id,
                            "entrant_id": cand.algorithm_id,
                            "display_name": cand.algorithm_name,
                            "role": "candidate",
                            "novelty_class": NoveltyClass.CANDIDATE_NOVEL.value,
                            "task_id": "validation_gate",
                            "task_family": "validation_gate",
                            "ood_suite_id": "fresh_referee_ood_v2",
                            "evaluator_version": ARENA_PROTOCOL_VERSION,
                            "candidate_source_hash": cand.candidate_structural_hash,
                            "seed": s,
                            "status": "unsupported_format",
                            "raw_score": None,
                            "score": None,
                            "error": f"No AlgIRProgram payload for {cand.representation_format}",
                        }
                    )
                continue

            # Diagnostic reused Discovery OOD score (kept separate from official fresh referee OOD)
            ev_reused_c = evaluate_program_on_tasks(cand.program, reused_discovery_ood)
            reused_mean = float(ev_reused_c["fitness"])

            # True multi-seed evaluation over fresh unseen referee OOD suite
            per_seed_means: dict[int, float] = {}
            per_seed_best_lr: dict[int, float] = {}
            fam_accum_c: dict[str, list[float]] = {fam: [] for fam in fresh_families}
            seed0_repeat_fitness: Optional[float] = None

            for idx_s, s in enumerate(seeds_list):
                ev_fresh = evaluate_program_on_tasks(cand.program, fresh_tasks_by_seed[s])
                per_seed_means[s] = float(ev_fresh["fitness"])
                per_seed_best_lr[s] = float(ev_fresh["best_lr"])
                if idx_s == 0:
                    ev_fresh_repeat = evaluate_program_on_tasks(cand.program, fresh_tasks_by_seed[s])
                    seed0_repeat_fitness = float(ev_fresh_repeat["fitness"])
                for fam, m in ev_fresh["per_task"].items():
                    sc = float(m["score"])
                    fam_accum_c[fam].append(sc)
                    records.append(
                        {
                            "run_id": run_id,
                            "entrant_id": cand.algorithm_id,
                            "display_name": cand.algorithm_name,
                            "role": "candidate",
                            "novelty_class": "PENDING",
                            "parent_discovery_system": cand.parent_discovery_system,
                            "task_id": fam,
                            "task_family": fam,
                            "ood_suite_id": "fresh_referee_ood_v2",
                            "evaluator_version": ARENA_PROTOCOL_VERSION,
                            "candidate_source_hash": cand.candidate_structural_hash,
                            "seed": s,
                            "status": "ok",
                            "raw_score": round(sc, 6),
                            "score": round(sc, 6),
                        }
                    )

            seed0 = seeds_list[0]
            deterministic_repeat = (
                seed0_repeat_fitness is not None
                and abs(per_seed_means[seed0] - seed0_repeat_fitness) <= 1e-9
            )
            multi_seed_repro = (
                len(seeds_list) >= 2
                and len(per_seed_means) == len(seeds_list)
                and all(math.isfinite(v) for v in per_seed_means.values())
                and min(per_seed_means.values()) > 0.0
            )
            fresh_family_means = {fam: sum(vs) / max(1, len(vs)) for fam, vs in fam_accum_c.items()}
            fresh_overall_mean = sum(per_seed_means.values()) / max(1, len(per_seed_means))
            fresh_overall_min_seed = min(per_seed_means.values())

            adv_res: Optional[dict[str, Any]] = None
            if config.run_adversarial:
                adv_res = run_adversarial_checks(cand.program, lr=per_seed_best_lr[seed0])

            stat_audit_c = statistical_ood_audit(
                fresh_family_means,
                baseline_fresh_scores_mean,
                seed=seed0,
            )
            runner_att = (
                cand.generation_history.get("independent_runner_attestation")
                if isinstance(cand.generation_history, Mapping)
                else None
            )
            indep_runner_ok = _validate_independent_runner_attestation(
                runner_att,
                cand.candidate_structural_hash,
            )

            cand_eval_contexts.append(
                {
                    "cand": cand,
                    "reused_mean": reused_mean,
                    "per_seed_means": per_seed_means,
                    "per_seed_best_lr": per_seed_best_lr,
                    "seed0": seed0,
                    "seed0_repeat_fitness": seed0_repeat_fitness,
                    "deterministic_repeat": bool(deterministic_repeat),
                    "multi_seed_repro": bool(multi_seed_repro),
                    "fresh_overall_mean": fresh_overall_mean,
                    "fresh_overall_min_seed": fresh_overall_min_seed,
                    "adv_res": adv_res,
                    "stat_audit_c": stat_audit_c,
                    "subprocess_attempted": False,
                    "independent_process_ok": False,
                    "subprocess_repro_detail": "not_executed",
                    "independent_runner_ok": bool(indep_runner_ok),
                }
            )

    # Optional independent clean-subprocess verification for top 3 valid candidates by fresh OOD mean
    if config.verify_subprocess_repro and cand_eval_contexts:
        top3_contexts = sorted(
            cand_eval_contexts,
            key=lambda c: c["fresh_overall_mean"],
            reverse=True,
        )[:3]
        for ctx in top3_contexts:
            cand = ctx["cand"]
            seed0 = ctx["seed0"]
            ok_sub, sub_fit, detail = _verify_candidate_in_subprocess(
                cand,
                seed=seed0,
                suite=config.suite,
                expected_fresh_mean=ctx["per_seed_means"][seed0],
                blas_threads=config.blas_threads,
            )
            ctx["subprocess_attempted"] = True
            ctx["independent_process_ok"] = bool(ok_sub)
            ctx["subprocess_repro_detail"] = (
                f"verified sub_fit={sub_fit} ({detail})" if ok_sub else f"failed: {detail}"
            )
            log_lines.append(
                f"subprocess_repro candidate={cand.algorithm_id} ok={ok_sub} detail={ctx['subprocess_repro_detail']}"
            )

    # Finalize Layers 1-4 assessments with strict replication semantics
    for ctx in cand_eval_contexts:
        cand = ctx["cand"]
        seed0 = ctx["seed0"]
        fresh_overall_mean = ctx["fresh_overall_mean"]
        reused_mean = ctx["reused_mean"]
        per_seed_means = ctx["per_seed_means"]
        per_seed_best_lr = ctx["per_seed_best_lr"]

        # NOTE: `independent_replication_verified` is strictly True ONLY when `independent_runner_verified`
        # is True (external independent runner attestation). Neither deterministic repeatability nor same-host
        # subprocess reproduction grants independent replication or Layer 4 novelty certification.
        assessment = assess_algorithm_novelty(
            algorithm_id=cand.algorithm_id,
            program=cand.program,
            prior_art_registry=prior_art_reg,
            deterministic_repeat_verified=ctx["deterministic_repeat"],
            multi_seed_reproduced=ctx["multi_seed_repro"],
            subprocess_reproduction_attempted=ctx["subprocess_attempted"],
            independent_process_reproduced=ctx["independent_process_ok"],
            independent_runner_verified=ctx["independent_runner_ok"],
            independent_replication_verified=ctx["independent_runner_ok"],
            ood_gain_summary={
                "fresh_referee_ood_mean": round(fresh_overall_mean, 6),
                "reused_discovery_sealed_ood_mean": round(reused_mean, 6),
                "best_lr_seed0": per_seed_best_lr[seed0],
                "stat_vs_adam": ctx["stat_audit_c"].get("adam", {}),
                "stat_vs_lion": ctx["stat_audit_c"].get("lion", {}),
                "adversarial_all_passed": ctx["adv_res"]["all_passed"] if ctx["adv_res"] else None,
            },
            human_review=cand.generation_history.get("human_review")
            if isinstance(cand.generation_history, Mapping)
            else None,
        )

        # Stamp finalized novelty_class back onto candidate's fresh records
        for rec in records:
            if rec["entrant_id"] == cand.algorithm_id and rec.get("role") == "candidate":
                rec["novelty_class"] = assessment.novelty_class.value

        replication_statuses = {
            ReplicationStatus.DETERMINISTIC_REPEAT_VERIFIED.value: bool(ctx["deterministic_repeat"]),
            ReplicationStatus.MULTI_SEED_REPRODUCED.value: bool(ctx["multi_seed_repro"]),
            ReplicationStatus.INDEPENDENT_PROCESS_REPRODUCED.value: bool(ctx["independent_process_ok"]),
            ReplicationStatus.INDEPENDENT_RUNNER_REPRODUCED.value: bool(ctx["independent_runner_ok"]),
            ReplicationStatus.INDEPENDENTLY_VALIDATED_NOVEL.value: (
                assessment.novelty_class == NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL
            ),
        }

        view_reports = {
            "layer1_structural": {
                "raw_structural_hash": assessment.structure.raw_structural_hash,
                "exact_canonical_match": assessment.nearest_match.exact_canonical_hash_match,
            },
            "layer2_canonical_algebraic": {
                "canonical_structural_hash": assessment.structure.canonical_structural_hash,
                "nearest_reference": assessment.nearest_match.reference_id,
                "ast_exact_similarity": assessment.nearest_match.ast_exact_similarity,
                "ast_skeleton_similarity": assessment.nearest_match.ast_skeleton_similarity,
            },
            "layer3_semantic_behavioral": {
                "behavioral_hash": assessment.fingerprint.behavioral_hash,
                "behavioral_valid": assessment.fingerprint.valid,
                "behavioral_similarity": assessment.nearest_match.behavioral_similarity,
                "combined_similarity": assessment.nearest_match.combined_similarity,
            },
            "layer4_ood_and_reproduction": {
                "fresh_referee_ood_mean": round(fresh_overall_mean, 6),
                "fresh_referee_ood_min_seed": round(ctx["fresh_overall_min_seed"], 6),
                "reused_discovery_sealed_ood_mean": round(reused_mean, 6),
                "generalization_gap_reused_minus_fresh": round(reused_mean - fresh_overall_mean, 6),
                "per_seed_fresh_means": {str(k): round(v, 6) for k, v in per_seed_means.items()},
                "replication_statuses": replication_statuses,
                "subprocess_reproduction_attempted": bool(ctx["subprocess_attempted"]),
                "independent_process_reproduced": bool(ctx["independent_process_ok"]),
                "independent_runner_verified": bool(ctx["independent_runner_ok"]),
                "independent_replication_verified": bool(ctx["independent_runner_ok"]),
                "reproduction_diff": round(
                    abs(per_seed_means[seed0] - (ctx["seed0_repeat_fitness"] or per_seed_means[seed0])),
                    12,
                ),
            },
        }

        novelty_reports[cand.algorithm_id] = {
            **assessment.to_dict(),
            "parent_discovery_system": cand.parent_discovery_system,
            "parent_run_id": cand.parent_run_id,
            "fresh_referee_ood_mean": round(fresh_overall_mean, 6),
            "mean_ood_score": round(fresh_overall_mean, 6),
            "unseen_shifted_mean_score": round(fresh_overall_mean, 6),
            "reused_discovery_sealed_ood_mean": round(reused_mean, 6),
            "generalization_gap": round(reused_mean - fresh_overall_mean, 6),
            "per_seed_fresh_means": {str(k): round(v, 6) for k, v in per_seed_means.items()},
            "best_lr": per_seed_best_lr[seed0],
            "deterministic_repeat_verified": bool(ctx["deterministic_repeat"]),
            "deterministic_replication": bool(ctx["deterministic_repeat"]),
            "multi_seed_reproduced": bool(ctx["multi_seed_repro"]),
            "subprocess_reproduction_attempted": bool(ctx["subprocess_attempted"]),
            "independent_process_reproduced": bool(ctx["independent_process_ok"]),
            "independent_runner_verified": bool(ctx["independent_runner_ok"]),
            "independent_replication_verified": bool(ctx["independent_runner_ok"]),
            "replication_statuses": replication_statuses,
            "subprocess_repro_detail": ctx["subprocess_repro_detail"],
            "statistical_ood_audit": ctx["stat_audit_c"],
            "adversarial_checks": ctx["adv_res"],
            "four_view_screening": view_reports,
        }
        log_lines.append(
            f"candidate={cand.algorithm_id} parent={cand.parent_discovery_system} "
            f"class={assessment.novelty_class.value} fresh_ood={round(fresh_overall_mean, 6)} "
            f"reused={round(reused_mean, 6)} multi_seed={ctx['multi_seed_repro']} "
            f"subproc={ctx['independent_process_ok']} indep_runner={ctx['independent_runner_ok']} "
            f"nearest={assessment.nearest_match.reference_id}({assessment.nearest_match.combined_similarity})"
        )

    replication_evidence_summary = {
        "total_candidates": len(novelty_reports),
        "deterministic_repeat_verified_count": sum(
            1 for v in novelty_reports.values() if v.get("deterministic_repeat_verified")
        ),
        "multi_seed_reproduced_count": sum(
            1 for v in novelty_reports.values() if v.get("multi_seed_reproduced")
        ),
        "subprocess_reproduction_attempted_count": sum(
            1 for v in novelty_reports.values() if v.get("subprocess_reproduction_attempted")
        ),
        "independent_process_reproduced_count": sum(
            1 for v in novelty_reports.values() if v.get("independent_process_reproduced")
        ),
        "independent_runner_verified_count": sum(
            1 for v in novelty_reports.values() if v.get("independent_runner_verified")
        ),
        "independent_replication_verified_count": sum(
            1 for v in novelty_reports.values() if v.get("independent_replication_verified")
        ),
        "independently_validated_novel_count": sum(
            1
            for v in novelty_reports.values()
            if v.get("novelty_class") == NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL.value
        ),
        "evidence_definitions": {
            "deterministic_repeat_verified": "Same-process seed-0 repeat evaluation within 1e-9.",
            "multi_seed_reproduced": "Executed with >= 2 seeds yielding finite positive fitness across all seeds.",
            "subprocess_reproduction_attempted": "Fresh clean Python subprocess re-evaluation was executed for this candidate.",
            "independent_process_reproduced": "Fresh clean Python subprocess starting from zero memory matched main fitness within 1e-7.",
            "independent_runner_verified": "External non-author runner attestation verified matching structural hash and reproduced fitness.",
            "independent_replication_verified": "Strictly true ONLY when independent_runner_verified is True.",
            "INDEPENDENTLY_VALIDATED_NOVEL": "Requires candidate_novelty + independent_runner_verified=True + valid signed HumanReviewRecord.",
        },
    }

    # Statistical evaluation strictly on fresh_referee_ood_v2 clustered by independent task_family
    ranking = compute_task_ranks_and_elo(records, unit_key="task_family", score_key="score")
    stats_audit = build_statistical_audit(
        records,
        reference_entrant="baseline_adam",
        n_seeds=len(seeds_list),
        unit_key="task_family",
        score_key="score",
    )
    verdict = determine_championship_verdict(
        records,
        ranking["ranking"],
        n_seeds=len(seeds_list),
        unit_key="task_family",
        score_key="score",
    )
    hw_payload = capture_environment_metadata(blas_threads=config.blas_threads, max_workers=1)
    results_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.NOVELTY.value,
        "run_id": run_id,
        "officiality": config.officiality.value,
        "suite": config.suite,
        "ood_suite_id": "fresh_referee_ood_v2",
        "independent_unit_type": "task_family",
        "n_independent_units": len(fresh_families),
        "n_seeds": len(seeds_list),
        "total_task_seed_observations": len(fresh_families) * len(seeds_list),
        "hardware_track": config.hardware_track.value,
        "budget_protocol": BudgetProtocol.EVALUATION_BUDGET.value,
        "seeds": seeds_list,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "statistical_audit": stats_audit,
        "standings_overall": ranking["ranking"],
        "replication_evidence_summary": replication_evidence_summary,
        "novelty_assessments": novelty_reports,
        "baseline_ood_scores": baseline_fresh_scores_mean,
        "baseline_reused_discovery_scores": baseline_reused_scores,
        "emitted_artifacts": emitted_artifacts,
        "records": records,
    }
    manifest_payload = {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "championship": ChampionshipType.NOVELTY.value,
        "suite": config.suite,
        "ood_suite_id": "fresh_referee_ood_v2",
        "officiality": config.officiality.value,
        "hardware_track": config.hardware_track.value,
        "seeds": seeds_list,
        "candidates": [c.algorithm_id for c in candidates],
        "dependency_versions": collect_dependency_versions(),
    }
    flat_rows = [
        {
            "run_id": r["run_id"],
            "entrant_id": r["entrant_id"],
            "role": r["role"],
            "novelty_class": r["novelty_class"],
            "task_family": r["task_family"],
            "ood_suite_id": r["ood_suite_id"],
            "seed": r["seed"],
            "status": r["status"],
            "raw_score": r["raw_score"],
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
