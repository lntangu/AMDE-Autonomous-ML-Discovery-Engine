"""Model-free internal & Optuna discovery adapters plus external LLM discovery adapters."""

from __future__ import annotations

import importlib.util
import time
from typing import Any, Optional, Sequence

from amde.v6.benchmarks import evaluate_program_on_tasks
from amde.v6.egraph import BehavioralProbe
from amde.v6.engine import (
    SE_QDM_Engine,
    run_random_search_baseline,
    run_regularized_evolution_baseline,
    run_standard_gp_baseline,
)
from amde.v6.ir import AlgIRProgram, make_op_node, var_node, const_node
from .base import DiscoveryRunResult, DiscoveryTask, LLMCostRecord


def _extract_optimization_tasks(tasks: Sequence[DiscoveryTask]) -> list[Any]:
    out = []
    for t in tasks:
        if t.underlying_task is None:
            raise ValueError(f"DiscoveryTask {t.task_id!r} missing underlying OptimizationTask.")
        out.append(t.underlying_task)
    return out


class AMDEV6EngineAdapter:
    """Adapter for AMDE v6 SE-QDM Engine and its true component ablations."""

    def __init__(
        self,
        entrant_id: str,
        *,
        use_egraph: bool = True,
        use_behavioral_dedup: bool = True,
        use_qd_archive: bool = True,
        use_motif_library: bool = True,
    ) -> None:
        self.entrant_id = entrant_id
        self.use_egraph = use_egraph
        self.use_behavioral_dedup = use_behavioral_dedup
        self.use_qd_archive = use_qd_archive
        self.use_motif_library = use_motif_library

    def discover(
        self,
        tasks: Sequence[DiscoveryTask],
        *,
        budget: int,
        seed: int,
        time_budget_s: float = 60.0,
        budget_protocol: str = "sample_efficiency",
    ) -> DiscoveryRunResult:
        opt_tasks = _extract_optimization_tasks(tasks)
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        eff_budget = max(2000, int(budget)) if budget_protocol == "compute_efficiency" else max(1, int(budget))
        eff_time_limit: Optional[float] = float(time_budget_s) if budget_protocol == "compute_efficiency" else None

        res = SE_QDM_Engine(
            use_egraph=self.use_egraph,
            use_behavioral_dedup=self.use_behavioral_dedup,
            use_qd_archive=self.use_qd_archive,
            use_motif_library=self.use_motif_library,
            method_label=self.entrant_id,
            execution_profile="balanced",
        ).run(opt_tasks, budget=eff_budget, seed=int(seed), time_budget_s=eff_time_limit)
        wall = round(time.perf_counter() - t0, 4)
        cpu = round(time.process_time() - cpu0, 4)
        ev = int(res["evals_consumed"])
        dups = int(res.get("algebraic_dups_skipped", 0)) + int(res.get("behavioral_dups_skipped", 0))
        fails = int(res.get("probe_failures_skipped", 0))
        telemetry = dict(res.get("search_telemetry") or {})
        telemetry.setdefault("actual_wall_time_s", wall)
        return DiscoveryRunResult(
            entrant_id=self.entrant_id,
            status="ok",
            best_program=res["best_program"],
            top_programs=list(res.get("top_programs", [res["best_program"]])),
            discovery_fitness=float(res["best_fitness"]),
            selected_lr=float(res["best_lr"]),
            evals_consumed=ev,
            generated_candidates=ev + dups + fails,
            validated_candidates=ev,
            wall_time_s=wall,
            llm_cost=LLMCostRecord(uses_llm=False),
            trajectory=list(res.get("trajectory", [])),
            metadata={
                "execution_decision": res.get("execution_decision"),
                "cpu_time_s": cpu,
                "budget_protocol": budget_protocol,
                "search_telemetry": telemetry,
            },
        )


class BuiltinBaselineDiscoveryAdapter:
    """Adapter for Random Search, Standard GP, and Regularized Evolution baselines."""

    def __init__(self, entrant_id: str, fn_kind: str) -> None:
        self.entrant_id = entrant_id
        self.fn_kind = fn_kind

    def discover(
        self,
        tasks: Sequence[DiscoveryTask],
        *,
        budget: int,
        seed: int,
        time_budget_s: float = 60.0,
        budget_protocol: str = "sample_efficiency",
    ) -> DiscoveryRunResult:
        if budget_protocol != "compute_efficiency" and self.fn_kind in ("standard_gp", "regevol") and int(budget) < 6:
            return DiscoveryRunResult(
                entrant_id=self.entrant_id,
                status="invalid_budget",
                best_program=None,
                error=(
                    f"{self.entrant_id} requires evaluation budget >= 6 to execute evolutionary "
                    f"updates beyond initial population (got budget={budget})."
                ),
            )

        opt_tasks = _extract_optimization_tasks(tasks)
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        eff_budget = max(2000, int(budget)) if budget_protocol == "compute_efficiency" else max(1, int(budget))
        eff_time_limit: Optional[float] = float(time_budget_s) if budget_protocol == "compute_efficiency" else None

        if self.fn_kind == "random":
            res = run_random_search_baseline(opt_tasks, budget=eff_budget, seed=int(seed), time_budget_s=eff_time_limit)
        elif self.fn_kind == "standard_gp":
            res = run_standard_gp_baseline(opt_tasks, budget=eff_budget, seed=int(seed), time_budget_s=eff_time_limit)
        elif self.fn_kind == "regevol":
            res = run_regularized_evolution_baseline(
                opt_tasks, budget=eff_budget, seed=int(seed), time_budget_s=eff_time_limit
            )
        else:
            raise ValueError(f"Unknown builtin baseline discovery kind: {self.fn_kind!r}")

        wall = round(time.perf_counter() - t0, 4)
        cpu = round(time.process_time() - cpu0, 4)
        ev = int(res["evals_consumed"])
        dups = int(res.get("algebraic_dups_skipped", 0)) + int(res.get("behavioral_dups_skipped", 0))
        fails = int(res.get("probe_failures_skipped", 0))
        telemetry = dict(res.get("search_telemetry") or {})
        telemetry.setdefault("actual_wall_time_s", wall)
        return DiscoveryRunResult(
            entrant_id=self.entrant_id,
            status="ok",
            best_program=res["best_program"],
            top_programs=list(res.get("top_programs", [res["best_program"]])),
            discovery_fitness=float(res["best_fitness"]),
            selected_lr=float(res["best_lr"]),
            evals_consumed=ev,
            generated_candidates=ev + dups + fails,
            validated_candidates=ev,
            wall_time_s=wall,
            llm_cost=LLMCostRecord(uses_llm=False),
            trajectory=list(res.get("trajectory", [])),
            metadata={
                "cpu_time_s": cpu,
                "budget_protocol": budget_protocol,
                "search_telemetry": telemetry,
            },
        )


class OptunaTPEDiscoveryAdapter:
    """Bayesian TPE search over typed AlgIR optimizer skeletons using Optuna."""

    entrant_id = "optuna_tpe_discovery"

    def discover(
        self,
        tasks: Sequence[DiscoveryTask],
        *,
        budget: int,
        seed: int,
        time_budget_s: float = 60.0,
        budget_protocol: str = "sample_efficiency",
    ) -> DiscoveryRunResult:
        try:
            import optuna  # type: ignore
        except ImportError as exc:
            return DiscoveryRunResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                best_program=None,
                error=f"optuna not installed: {exc}",
            )

        opt_tasks = _extract_optimization_tasks(tasks)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        probe = BehavioralProbe(dim=8)

        sampler = optuna.samplers.TPESampler(seed=int(seed))
        study = optuna.create_study(direction="maximize", sampler=sampler)

        vec_vars = ["g", "x", "m", "v", "prev_g", "prev_x"]
        evals_consumed = 0
        generated = 0
        best_prog: Optional[AlgIRProgram] = None
        best_fit = -1.0
        best_lr = 0.03
        traj: list[float] = []
        seen_hashes: set[str] = set()

        def _build_from_trial(trial: Any, tidx: int) -> AlgIRProgram:
            m_decay = trial.suggest_float("m_decay", 0.0, 0.99)
            v_decay = trial.suggest_float("v_decay", 0.0, 0.999)
            op_delta = trial.suggest_categorical("delta_op", ["div_pos", "clip_sym", "mul", "sub"])
            u_op = trial.suggest_categorical("unary_op", ["softsign", "tanh", "sign", "abs"])
            num_var = trial.suggest_categorical("num_var", ["g", "m", "prev_g"])
            den_kind = trial.suggest_categorical("den_kind", ["rms_norm", "mean_abs", "max_abs"])
            den_var = trial.suggest_categorical("den_var", ["g", "v", "m"])
            scale_c = trial.suggest_float("scale_c", 0.01, 2.0)

            m_expr = make_op_node("lerp", [var_node("m"), var_node("g"), const_node(round(m_decay, 4))])
            v_expr = make_op_node(
                "lerp",
                [var_node("v"), make_op_node("square", [var_node("g")]), const_node(round(v_decay, 4))],
            )
            num_node = make_op_node(u_op, [var_node(num_var)])
            den_node = make_op_node("mul", [make_op_node(den_kind, [var_node(den_var)]), const_node(round(scale_c, 4))])
            delta_expr = make_op_node(op_delta, [num_node, den_node])
            return AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=delta_expr, name=f"optuna_tpe_{tidx}")

        eff_eval_limit = 500 if budget_protocol == "compute_efficiency" else int(budget)
        max_attempts = max(eff_eval_limit * 3, eff_eval_limit + 8)
        top_pool: list[AlgIRProgram] = []
        for attempt in range(max_attempts):
            if evals_consumed >= eff_eval_limit or (time.perf_counter() - t0) >= float(time_budget_s):
                break
            trial = study.ask()
            generated += 1
            try:
                cand = _build_from_trial(trial, attempt)
                sh = cand.structural_hash()
                pr = probe.probe(cand)
                if not pr.valid:
                    study.tell(trial, 0.0)
                    continue
                if sh in seen_hashes:
                    # Still return deterministic score cleanly without counting duplicate full eval
                    study.tell(trial, max(0.0, best_fit * 0.99))
                    continue
                seen_hashes.add(sh)
                res = evaluate_program_on_tasks(cand, opt_tasks)
                evals_consumed += 1
                fit = float(res["fitness"])
                study.tell(trial, fit)
                if best_prog is None or fit > best_fit + 1e-12:
                    best_prog = cand
                    best_fit = fit
                    best_lr = float(res["best_lr"])
                    top_pool.append(cand)
                traj.append(round(best_fit, 6))
            except Exception:
                study.tell(trial, 0.0)

        if best_prog is None:
            # Deterministic fallback to SGD AlgIR
            best_prog = AlgIRProgram(
                m_expr=const_node(0.0),
                v_expr=const_node(0.0),
                delta_expr=var_node("g"),
                name="optuna_tpe_fallback",
            )
            fb = evaluate_program_on_tasks(best_prog, opt_tasks)
            evals_consumed += 1
            best_fit = float(fb["fitness"])
            best_lr = float(fb["best_lr"])
            traj.append(round(best_fit, 6))

        wall = round(time.perf_counter() - t0, 4)
        cpu = round(time.process_time() - cpu0, 4)
        overrun = bool(
            budget_protocol == "compute_efficiency"
            and wall > float(time_budget_s) + max(2.5, float(time_budget_s) * 0.25)
        )
        tpe_telemetry = {
            "initial_population_size": 0,
            "evolutionary_generations": evals_consumed,
            "mutation_count": 0,
            "crossover_count": 0,
            "aging_eviction_count": 0,
            "random_proposals": generated,
            "unique_evaluated_candidates": evals_consumed,
            "duplicate_proposals": max(0, generated - evals_consumed),
            "valid_objective_evaluations": evals_consumed,
            "actual_wall_time_s": wall,
            "budget_overrun": overrun,
        }
        return DiscoveryRunResult(
            entrant_id=self.entrant_id,
            status="ok",
            best_program=best_prog,
            top_programs=top_pool[-3:] if top_pool else [best_prog],
            discovery_fitness=round(best_fit, 6),
            selected_lr=float(best_lr),
            evals_consumed=evals_consumed,
            generated_candidates=generated,
            validated_candidates=evals_consumed,
            wall_time_s=wall,
            llm_cost=LLMCostRecord(uses_llm=False),
            trajectory=traj,
            metadata={"cpu_time_s": cpu, "budget_protocol": budget_protocol, "search_telemetry": tpe_telemetry},
        )


class ExternalDiscoveryStubAdapter:
    """Honest adapter for external LLM/heuristic discovery frameworks (no fabricated runs)."""

    def __init__(self, entrant_id: str, package_name: Optional[str], source_url: str, notes: str) -> None:
        self.entrant_id = entrant_id
        self.package_name = package_name
        self.source_url = source_url
        self.notes = notes

    def discover(
        self,
        tasks: Sequence[DiscoveryTask],
        *,
        budget: int,
        seed: int,
        time_budget_s: float = 60.0,
        budget_protocol: str = "sample_efficiency",
    ) -> DiscoveryRunResult:
        if not self.package_name:
            return DiscoveryRunResult(
                entrant_id=self.entrant_id,
                status="paper_reference_only",
                best_program=None,
                error=f"{self.entrant_id} is a published-paper reference only ({self.source_url}); {self.notes}",
                llm_cost=LLMCostRecord(uses_llm=True),
            )
        if importlib.util.find_spec(self.package_name) is None:
            return DiscoveryRunResult(
                entrant_id=self.entrant_id,
                status="not_installed",
                best_program=None,
                error=f"External discovery package `{self.package_name}` is not installed; see {self.source_url}",
                llm_cost=LLMCostRecord(uses_llm=True),
            )
        return DiscoveryRunResult(
            entrant_id=self.entrant_id,
            status="failed",
            best_program=None,
            error=(
                f"`{self.package_name}` is installed, but requires configured LLM provider credentials "
                "and standardized LLM track approval before live evaluation."
            ),
            llm_cost=LLMCostRecord(uses_llm=True),
        )


def build_discovery_adapter(entrant_id: str) -> Any:
    """Instantiate a DiscoverySystemAdapter by entrant_id."""
    if entrant_id == "amde_v6_full":
        return AMDEV6EngineAdapter("amde_v6_full")
    if entrant_id == "amde_v6_no_motifs":
        return AMDEV6EngineAdapter("amde_v6_no_motifs", use_motif_library=False)
    if entrant_id == "amde_v6_no_egraph":
        return AMDEV6EngineAdapter("amde_v6_no_egraph", use_egraph=False)
    if entrant_id == "amde_v6_no_behavioral_dedup":
        return AMDEV6EngineAdapter("amde_v6_no_behavioral_dedup", use_behavioral_dedup=False)
    if entrant_id == "random_search_discovery":
        return BuiltinBaselineDiscoveryAdapter("random_search_discovery", "random")
    if entrant_id == "standard_gp_discovery":
        return BuiltinBaselineDiscoveryAdapter("standard_gp_discovery", "standard_gp")
    if entrant_id == "regularized_evolution_discovery":
        return BuiltinBaselineDiscoveryAdapter("regularized_evolution_discovery", "regevol")
    if entrant_id == "optuna_tpe_discovery":
        return OptunaTPEDiscoveryAdapter()

    external_map = {
        "openevolve": ("openevolve", "https://github.com/algorithmicsuperintelligence/openevolve", "Requires LLM API key & config."),
        "shinkaevolve": ("shinkaevolve", "https://github.com/SakanaAI/ShinkaEvolve", "Requires LLM API key & config."),
        "codeevolve": ("codeevolve", "https://github.com/inter-co/science-codeevolve", "Requires LLM API key & config."),
        "eoh": ("eoh", "https://github.com/FeiLiu36/EoH", "Requires LLM endpoint config."),
        "funsearch": (None, "https://github.com/google-deepmind/funsearch", "DeepMind reference code requires custom LLM sampler wiring."),
        "alphaevolve_ref": (None, "https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/", "Closed proprietary system."),
    }
    if entrant_id in external_map:
        pkg, url, notes = external_map[entrant_id]
        return ExternalDiscoveryStubAdapter(entrant_id, pkg, url, notes)
    raise KeyError(f"Unknown discovery entrant_id: {entrant_id!r}")
