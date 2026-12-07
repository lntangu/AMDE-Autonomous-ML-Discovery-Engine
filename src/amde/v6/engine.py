"""AMDE v6 Discovery Engine (SE-QDM) and Matched-Budget Search Baselines."""

from __future__ import annotations

import random
import time
from typing import Any, Optional, Sequence

try:
    import resource  # type: ignore
except ImportError:
    resource = None  # POSIX-only stdlib module; Windows uses psutil fallback

from .benchmarks import OptimizationTask, evaluate_program_on_tasks
from .egraph import BehavioralProbe, canonicalize_program
from .ir import AlgIRProgram
from .memory import ResearchMemory
from .meta_policy import OnlineOperatorBandit, SearchPolicyGenome
from .operators import (
    crossover,
    egraph_rewrite_mutate,
    motif_inject,
    mutate_point,
    mutate_subtree,
    polish_constants,
    random_program,
)
from .planner import AdaptiveExecutionPlanner, WorkloadSpec
from .qd_archive import ArchiveEntry, BehavioralMAPElites, MotifLibrary, ScalarEliteArchive
from .scheduler import ResourceOverrides, scoped_thread_limits


def _rss_mb() -> float:
    if resource is not None:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _baseline_result_dict(
    *,
    method_name: str,
    best_program: AlgIRProgram,
    best_eval: dict[str, Any],
    evals_consumed: int,
    algebraic_dups: int,
    behavioral_dups: int,
    probe_failures: int,
    motifs_extracted: int,
    motifs_used: int,
    qd_coverage: float,
    qd_score: float,
    elapsed_s: float,
    trajectory: list[float],
    top_programs: Optional[list[AlgIRProgram]] = None,
) -> dict[str, Any]:
    return {
        "method": method_name,
        "best_program": best_program,
        "top_programs": top_programs if top_programs is not None else [best_program],
        "best_fitness": float(best_eval["fitness"]),
        "best_lr": float(best_eval["best_lr"]),
        "per_task": best_eval["per_task"],
        "evals_consumed": evals_consumed,
        "algebraic_dups_skipped": algebraic_dups,
        "behavioral_dups_skipped": behavioral_dups,
        "probe_failures_skipped": probe_failures,
        "motifs_extracted": motifs_extracted,
        "motifs_used": motifs_used,
        "qd_coverage": round(qd_coverage, 4),
        "qd_score": round(qd_score, 4),
        "wall_time_s": round(elapsed_s, 3),
        "peak_rss_mb": _rss_mb(),
        "trajectory": trajectory,
    }


class SE_QDM_Engine:
    """Saturation-Guided E-Graph + Behavioral MAP-Elites + Wake-Sleep Motif + Memetic Polishing Engine."""

    def __init__(
        self,
        *,
        use_egraph: bool = True,
        use_behavioral_dedup: bool = True,
        use_qd_archive: bool = True,
        use_motif_library: bool = True,
        use_constant_polish: bool = True,
        use_online_bandit: bool = True,
        policy: Optional[SearchPolicyGenome] = None,
        method_label: str = "AMDE_V6_Full",
        execution_profile: str = "auto",
        resource_overrides: Optional[ResourceOverrides] = None,
    ) -> None:
        self.use_egraph = use_egraph
        self.use_behavioral_dedup = use_behavioral_dedup
        self.use_qd_archive = use_qd_archive
        self.use_motif_library = use_motif_library
        self.use_constant_polish = use_constant_polish
        self.use_online_bandit = use_online_bandit
        self.policy = policy or SearchPolicyGenome.default()
        self.method_label = method_label
        self.execution_profile = execution_profile
        self.resource_overrides = resource_overrides

    def run(
        self,
        tasks: Sequence[OptimizationTask],
        *,
        budget: int = 200,
        seed: int = 42,
        memory: Optional[ResearchMemory] = None,
    ) -> dict[str, Any]:
        planner = AdaptiveExecutionPlanner(
            profile=self.execution_profile,
            overrides=self.resource_overrides,
        )
        max_dim = max((t.dim for t in tasks), default=10)
        max_steps = max((t.steps for t in tasks), default=80)
        decision = planner.plan(
            WorkloadSpec(dim=max_dim, steps=max_steps, num_tasks=max(1, len(tasks)), num_lrs=4, batch_size=1)
        )
        eval_backend = (
            self.resource_overrides.backend
            if (self.resource_overrides is not None and self.resource_overrides.backend is not None)
            else decision.backend
        )
        with scoped_thread_limits(planner.resource_plan.blas_threads):
            result = self._run_impl(
                tasks,
                budget=budget,
                seed=seed,
                memory=memory,
                eval_backend=eval_backend,
            )
        result["hardware_capabilities"] = planner.capabilities.to_dict()
        result["resource_plan"] = planner.resource_plan.to_dict()
        result["execution_decision"] = decision.to_dict()
        return result

    def _run_impl(
        self,
        tasks: Sequence[OptimizationTask],
        *,
        budget: int = 200,
        seed: int = 42,
        memory: Optional[ResearchMemory] = None,
        eval_backend: Optional[str] = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        rng = random.Random(seed)
        probe = BehavioralProbe(dim=8)
        archive: Any = BehavioralMAPElites() if self.use_qd_archive else ScalarEliteArchive(capacity=24)
        motif_lib = MotifLibrary(max_motifs=24)
        bandit = OnlineOperatorBandit(
            self.policy.op_weights,
            eta=self.policy.bandit_eta if self.use_online_bandit else 0.0,
        )

        seen_egraph_hashes: set[str] = set()
        seen_behavioral_hashes: set[str] = set()
        evals_consumed = 0
        algebraic_dups = 0
        behavioral_dups = 0
        probe_failures = 0
        last_sleep_eval = 0
        generation = 0
        trajectory: list[float] = []

        best_program: Optional[AlgIRProgram] = None
        best_eval: Optional[dict[str, Any]] = None

        def _record_eval(
            prog: AlgIRProgram,
            e_hash: str,
            b_hash: str,
            desc: tuple[float, float, float, float],
            res: dict[str, Any],
            op_name: str,
            parent_hashes: tuple[str, ...],
        ) -> tuple[bool, bool]:
            nonlocal best_program, best_eval
            fit = float(res["fitness"])
            inserted, improved_global = archive.add(
                prog,
                egraph_hash=e_hash,
                behavioral_hash=b_hash,
                fitness=fit,
                descriptor=desc,
                generation=generation,
                operator=op_name,
                parent_hashes=parent_hashes,
                best_lr=float(res["best_lr"]),
            )
            if best_eval is None or fit > float(best_eval["fitness"]) + 1e-12:
                best_program = prog
                best_eval = res
            trajectory.append(round(float(best_eval["fitness"]), 6))
            return inserted, improved_global

        # Phase A: Diverse Random Initialization (strictly zero-prior: NO seeded Adam/Lion!)
        init_target = min(max(6, budget // 8), 24, budget)
        proposals = 0
        max_init_proposals = max(40, init_target * 8)
        while evals_consumed < init_target and proposals < max_init_proposals:
            proposals += 1
            cand = random_program(rng, name=f"init_{proposals}")
            if self.use_egraph:
                cand, e_hash = canonicalize_program(cand)
            else:
                e_hash = cand.structural_hash()
            if e_hash in seen_egraph_hashes:
                algebraic_dups += 1
                continue
            pr = probe.probe(cand, backend=eval_backend)
            if not pr.valid:
                probe_failures += 1
                seen_egraph_hashes.add(e_hash)
                if memory is not None:
                    memory.record_failure(e_hash, pr.failure_reason or "probe_invalid", {"phase": "init"})
                continue
            if self.use_behavioral_dedup and pr.behavioral_hash in seen_behavioral_hashes:
                behavioral_dups += 1
                seen_egraph_hashes.add(e_hash)
                continue

            seen_egraph_hashes.add(e_hash)
            if self.use_behavioral_dedup:
                seen_behavioral_hashes.add(pr.behavioral_hash)

            res = evaluate_program_on_tasks(cand, tasks, backend=eval_backend)
            evals_consumed += 1
            _record_eval(cand, e_hash, pr.behavioral_hash, pr.descriptor, res, "init_random", ())

        # Fallback if all random initial proposals somehow failed probe
        if best_program is None or best_eval is None:
            fallback_p = random_program(rng, name="fallback")
            best_program = fallback_p
            best_eval = evaluate_program_on_tasks(fallback_p, tasks, backend=eval_backend)
            evals_consumed += 1
            pr = probe.probe(fallback_p, backend=eval_backend)
            _record_eval(
                fallback_p,
                fallback_p.structural_hash(),
                pr.behavioral_hash or "fallback",
                pr.descriptor,
                best_eval,
                "fallback",
                (),
            )

        # Phase B: Quality-Diversity + Wake-Sleep + Bandit-Guided Discovery Loop
        max_loop_proposals = max(80, (budget - evals_consumed) * 8)
        loop_proposals = 0
        while evals_consumed < budget and loop_proposals < max_loop_proposals:
            loop_proposals += 1
            generation += 1

            # Wake-Sleep motif extraction cadence
            if self.use_motif_library and (evals_consumed - last_sleep_eval) >= self.policy.sleep_interval:
                motif_lib.sleep_extract(archive.entries(), top_k=24, min_distinct_niches=2)
                last_sleep_eval = evals_consumed

            parent_entry = archive.sample_parent(
                rng,
                curiosity_weight=self.policy.curiosity_weight,
                fitness_weight=self.policy.fitness_weight,
                uniform_weight=self.policy.uniform_weight,
            )
            if parent_entry is None:
                cand = random_program(rng, name=f"cand_{generation}")
                op_name = "random"
                p_hashes: tuple[str, ...] = ()
            else:
                allow_m = bool(self.use_motif_library and motif_lib.motifs)
                op_name = bandit.select(rng, allow_motif=allow_m)
                p1 = parent_entry.program
                p_hashes = (parent_entry.egraph_hash,)
                if op_name == "mutate_subtree":
                    cand = mutate_subtree(p1, rng)
                elif op_name == "mutate_point":
                    cand = mutate_point(p1, rng)
                elif op_name == "crossover":
                    p2_entry = archive.sample_parent(
                        rng,
                        curiosity_weight=self.policy.curiosity_weight,
                        fitness_weight=self.policy.fitness_weight,
                        uniform_weight=self.policy.uniform_weight,
                    )
                    p2 = p2_entry.program if p2_entry is not None else random_program(rng)
                    cand = crossover(p1, p2, rng)
                    if p2_entry is not None:
                        p_hashes = (parent_entry.egraph_hash, p2_entry.egraph_hash)
                elif op_name == "egraph_rewrite":
                    cand = egraph_rewrite_mutate(p1, rng)
                elif op_name == "motif_inject":
                    cand = motif_inject(p1, motif_lib, rng)
                else:  # pragma: no cover
                    cand = mutate_subtree(p1, rng)

            if self.use_egraph:
                cand, e_hash = canonicalize_program(cand)
            else:
                e_hash = cand.structural_hash()

            if e_hash in seen_egraph_hashes:
                algebraic_dups += 1
                bandit.update(op_name, -0.05)
                if parent_entry is not None:
                    archive.update_curiosity(parent_entry.egraph_hash, -0.05)
                continue

            pr = probe.probe(cand, backend=eval_backend)
            if not pr.valid:
                probe_failures += 1
                seen_egraph_hashes.add(e_hash)
                bandit.update(op_name, -0.10)
                if parent_entry is not None:
                    archive.update_curiosity(parent_entry.egraph_hash, -0.10)
                if memory is not None:
                    memory.record_failure(e_hash, pr.failure_reason or "probe_invalid", {"op": op_name})
                continue

            if self.use_behavioral_dedup and pr.behavioral_hash in seen_behavioral_hashes:
                behavioral_dups += 1
                seen_egraph_hashes.add(e_hash)
                bandit.update(op_name, -0.03)
                continue

            seen_egraph_hashes.add(e_hash)
            if self.use_behavioral_dedup:
                seen_behavioral_hashes.add(pr.behavioral_hash)

            res = evaluate_program_on_tasks(cand, tasks, backend=eval_backend)
            evals_consumed += 1
            inserted, improved_global = _record_eval(
                cand, e_hash, pr.behavioral_hash, pr.descriptor, res, op_name, p_hashes
            )

            reward = 0.0
            if improved_global:
                reward = 1.0
            elif inserted:
                reward = 0.4
            else:
                reward = -0.05
            bandit.update(op_name, reward)
            if parent_entry is not None:
                archive.update_curiosity(parent_entry.egraph_hash, 0.25 if inserted else -0.05)

            # Budget-accounted memetic constant polishing on promising candidates (post-warmup global improvements only)
            if (
                self.use_constant_polish
                and self.policy.polish_max_evals > 0
                and evals_consumed < budget
                and evals_consumed >= max(24, budget // 3)
                and improved_global
                and rng.random() < self.policy.polish_prob
            ):
                p_budget = min(self.policy.polish_max_evals, budget - evals_consumed)
                polished_prog, polished_res, polish_used = polish_constants(
                    cand,
                    lambda p_: evaluate_program_on_tasks(p_, tasks, backend=eval_backend),
                    rng,
                    current_eval=res,
                    max_evals=p_budget,
                )
                evals_consumed += polish_used
                if float(polished_res["fitness"]) > float(res["fitness"]) + 1e-12:
                    if self.use_egraph:
                        polished_prog, p_eh = canonicalize_program(polished_prog)
                    else:
                        p_eh = polished_prog.structural_hash()
                    p_pr = probe.probe(polished_prog, backend=eval_backend)
                    if p_pr.valid:
                        seen_egraph_hashes.add(p_eh)
                        if self.use_behavioral_dedup:
                            seen_behavioral_hashes.add(p_pr.behavioral_hash)
                        _record_eval(
                            polished_prog,
                            p_eh,
                            p_pr.behavioral_hash,
                            p_pr.descriptor,
                            polished_res,
                            f"{op_name}+polish",
                            (e_hash,),
                        )

        assert evals_consumed <= budget, f"Budget exceeded: {evals_consumed} > {budget}"
        if memory is not None and best_program is not None and best_eval is not None:
            memory.record_discovery(
                program_hash=best_program.structural_hash(),
                name=f"{self.method_label}_seed{seed}",
                epistemic_status="EXPERIMENTALLY_SUPPORTED",
                discovery_fitness=float(best_eval["fitness"]),
                program_dict=best_program.to_dict(),
                lineage={"method": self.method_label, "seed": seed, "evals": evals_consumed},
            )

        return _baseline_result_dict(
            method_name=self.method_label,
            best_program=best_program,
            best_eval=best_eval,
            evals_consumed=evals_consumed,
            algebraic_dups=algebraic_dups,
            behavioral_dups=behavioral_dups,
            probe_failures=probe_failures,
            motifs_extracted=len(motif_lib.motifs),
            motifs_used=motif_lib.uses_count,
            qd_coverage=archive.coverage,
            qd_score=archive.qd_score,
            elapsed_s=time.monotonic() - t0,
            trajectory=trajectory,
            top_programs=[e.program for e in archive.top_k(3)] or [best_program],
        )


def run_random_search_baseline(
    tasks: Sequence[OptimizationTask],
    *,
    budget: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Matched-budget pure Random Search baseline over valid AlgIR programs."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    probe = BehavioralProbe(dim=8)
    best_prog: Optional[AlgIRProgram] = None
    best_eval: Optional[dict[str, Any]] = None
    seen: set[str] = set()
    evals = 0
    dups = 0
    probe_fails = 0
    traj: list[float] = []
    proposals = 0

    while evals < budget and proposals < budget * 8:
        proposals += 1
        cand = random_program(rng, name=f"rs_{proposals}")
        s_hash = cand.structural_hash()
        if s_hash in seen:
            dups += 1
            continue
        seen.add(s_hash)
        pr = probe.probe(cand)
        if not pr.valid:
            probe_fails += 1
            continue
        res = evaluate_program_on_tasks(cand, tasks)
        evals += 1
        if best_eval is None or float(res["fitness"]) > float(best_eval["fitness"]) + 1e-12:
            best_prog = cand
            best_eval = res
        traj.append(round(float(best_eval["fitness"]), 6))

    if best_prog is None or best_eval is None:
        best_prog = random_program(rng, name="rs_fallback")
        best_eval = evaluate_program_on_tasks(best_prog, tasks)
        evals += 1
        traj.append(round(float(best_eval["fitness"]), 6))

    return _baseline_result_dict(
        method_name="Random",
        best_program=best_prog,
        best_eval=best_eval,
        evals_consumed=evals,
        algebraic_dups=dups,
        behavioral_dups=0,
        probe_failures=probe_fails,
        motifs_extracted=0,
        motifs_used=0,
        qd_coverage=0.0,
        qd_score=float(best_eval["fitness"]),
        elapsed_s=time.monotonic() - t0,
        trajectory=traj,
    )


def run_standard_gp_baseline(
    tasks: Sequence[OptimizationTask],
    *,
    budget: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Matched-budget Standard GP (tournament + subtree/point/crossover, syntactic dedup only)."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    probe = BehavioralProbe(dim=8)
    pop: list[tuple[float, AlgIRProgram, dict[str, Any]]] = []
    seen: set[str] = set()
    evals = 0
    dups = 0
    probe_fails = 0
    traj: list[float] = []
    best_prog: Optional[AlgIRProgram] = None
    best_eval: Optional[dict[str, Any]] = None

    init_n = min(20, max(6, budget // 8))
    proposals = 0
    while evals < init_n and proposals < init_n * 8:
        proposals += 1
        cand = random_program(rng, name=f"gp_init_{proposals}")
        sh = cand.structural_hash()
        if sh in seen:
            dups += 1
            continue
        seen.add(sh)
        pr = probe.probe(cand)
        if not pr.valid:
            probe_fails += 1
            continue
        res = evaluate_program_on_tasks(cand, tasks)
        evals += 1
        fit = float(res["fitness"])
        pop.append((fit, cand, res))
        if best_eval is None or fit > float(best_eval["fitness"]) + 1e-12:
            best_prog, best_eval = cand, res
        traj.append(round(float(best_eval["fitness"]), 6))

    loop_p = 0
    max_loop_proposals = max(80, (budget - evals) * 8)
    while evals < budget and loop_p < max_loop_proposals:
        loop_p += 1
        if not pop:
            cand = random_program(rng, name=f"gp_{loop_p}")
        else:
            tourn1 = rng.sample(pop, min(3, len(pop)))
            p1 = max(tourn1, key=lambda x: x[0])[1]
            r = rng.random()
            if r < 0.45:
                cand = mutate_subtree(p1, rng)
            elif r < 0.75:
                cand = mutate_point(p1, rng)
            else:
                tourn2 = rng.sample(pop, min(3, len(pop)))
                p2 = max(tourn2, key=lambda x: x[0])[1]
                cand = crossover(p1, p2, rng)
        sh = cand.structural_hash()
        if sh in seen:
            dups += 1
            continue
        seen.add(sh)
        pr = probe.probe(cand)
        if not pr.valid:
            probe_fails += 1
            continue
        res = evaluate_program_on_tasks(cand, tasks)
        evals += 1
        fit = float(res["fitness"])
        pop.append((fit, cand, res))
        pop.sort(key=lambda x: x[0], reverse=True)
        pop = pop[:24]
        if best_eval is None or fit > float(best_eval["fitness"]) + 1e-12:
            best_prog, best_eval = cand, res
        traj.append(round(float(best_eval["fitness"]), 6))

    if best_prog is None or best_eval is None:
        best_prog = random_program(rng, name="gp_fb")
        best_eval = evaluate_program_on_tasks(best_prog, tasks)
        evals += 1
        traj.append(round(float(best_eval["fitness"]), 6))

    return _baseline_result_dict(
        method_name="StandardGP",
        best_program=best_prog,
        best_eval=best_eval,
        evals_consumed=evals,
        algebraic_dups=dups,
        behavioral_dups=0,
        probe_failures=probe_fails,
        motifs_extracted=0,
        motifs_used=0,
        qd_coverage=0.0,
        qd_score=float(best_eval["fitness"]),
        elapsed_s=time.monotonic() - t0,
        trajectory=traj,
    )


def run_regularized_evolution_baseline(
    tasks: Sequence[OptimizationTask],
    *,
    budget: int = 200,
    seed: int = 42,
    pop_size: int = 24,
    tournament_size: int = 5,
) -> dict[str, Any]:
    """Matched-budget Aging/Regularized Evolution baseline (modeled on Lion, Chen et al. 2023)."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    probe = BehavioralProbe(dim=8)
    queue: list[tuple[float, AlgIRProgram, dict[str, Any]]] = []
    seen: set[str] = set()
    evals = 0
    dups = 0
    probe_fails = 0
    traj: list[float] = []
    best_prog: Optional[AlgIRProgram] = None
    best_eval: Optional[dict[str, Any]] = None

    init_n = min(pop_size, max(6, budget // 8))
    proposals = 0
    while evals < init_n and proposals < init_n * 8:
        proposals += 1
        cand = random_program(rng, name=f"regevol_init_{proposals}")
        sh = cand.structural_hash()
        if sh in seen:
            dups += 1
            continue
        seen.add(sh)
        pr = probe.probe(cand)
        if not pr.valid:
            probe_fails += 1
            continue
        res = evaluate_program_on_tasks(cand, tasks)
        evals += 1
        fit = float(res["fitness"])
        queue.append((fit, cand, res))
        if best_eval is None or fit > float(best_eval["fitness"]) + 1e-12:
            best_prog, best_eval = cand, res
        traj.append(round(float(best_eval["fitness"]), 6))

    loop_p = 0
    max_loop_proposals = max(80, (budget - evals) * 8)
    while evals < budget and loop_p < max_loop_proposals:
        loop_p += 1
        if not queue:
            cand = random_program(rng, name=f"regevol_{loop_p}")
        else:
            sample = rng.sample(queue, min(tournament_size, len(queue)))
            parent = max(sample, key=lambda x: x[0])[1]
            cand = mutate_subtree(parent, rng) if rng.random() < 0.6 else mutate_point(parent, rng)
        sh = cand.structural_hash()
        if sh in seen:
            dups += 1
            continue
        seen.add(sh)
        pr = probe.probe(cand)
        if not pr.valid:
            probe_fails += 1
            continue
        res = evaluate_program_on_tasks(cand, tasks)
        evals += 1
        fit = float(res["fitness"])
        queue.append((fit, cand, res))
        if len(queue) > pop_size:
            queue.pop(0)  # Aging eviction (oldest individual removed)
        if best_eval is None or fit > float(best_eval["fitness"]) + 1e-12:
            best_prog, best_eval = cand, res
        traj.append(round(float(best_eval["fitness"]), 6))

    if best_prog is None or best_eval is None:
        best_prog = random_program(rng, name="regevol_fb")
        best_eval = evaluate_program_on_tasks(best_prog, tasks)
        evals += 1
        traj.append(round(float(best_eval["fitness"]), 6))

    return _baseline_result_dict(
        method_name="RegEvo_LionStyle",
        best_program=best_prog,
        best_eval=best_eval,
        evals_consumed=evals,
        algebraic_dups=dups,
        behavioral_dups=0,
        probe_failures=probe_fails,
        motifs_extracted=0,
        motifs_used=0,
        qd_coverage=0.0,
        qd_score=float(best_eval["fitness"]),
        elapsed_s=time.monotonic() - t0,
        trajectory=traj,
    )
