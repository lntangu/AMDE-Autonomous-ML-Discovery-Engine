"""Phase 6 Single Pristine Confirmatory OOD Evaluation (C1..C8).

Protocol Governance:
- Executes ONCE ONLY against `ConfirmatoryOODGuard` (disjoint C1..C8 problems).
- Refuses to overwrite an existing output bundle unless `--force` is explicitly provided.
- Publishes raw per-seed scores, per-task mean C1..C8 breakdowns, bootstrap 95% CIs,
  exact paired sign-flip p-values, Holm-Bonferroni adjusted p-values, and Cliff's delta.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from amde.v6.benchmarks import (
    OptimizationTask,
    build_discovery_tasks,
    build_validation_tasks,
)
from amde.v6.engine import SE_QDM_Engine, run_random_search_baseline, run_regularized_evolution_baseline
from amde.v6.ir import AlgIRProgram, make_baseline_programs
from amde.v7.confirmatory_suite import CONFIRMATORY_SUITE_SHA256, ConfirmatoryOODGuard
from amde.v7.discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig
from amde.v7.native import NATIVE_AVAILABLE, native_eval_task_suite

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_bench_helpers() -> Any:
    path = REPO_ROOT / "scripts" / "v7" / "run_v7_benchmarks.py"
    spec = importlib.util.spec_from_file_location("_v7_bench_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    gt = 0
    lt = 0
    for x in a:
        for y in b:
            if x > y + 1e-12:
                gt += 1
            elif x < y - 1e-12:
                lt += 1
    return round((gt - lt) / (na * nb), 6)


def _paired_comparison(
    helpers: Any,
    primary: Sequence[float],
    comp: Sequence[float],
    *,
    primary_label: str,
) -> dict[str, Any]:
    stats = helpers._paired_stats(primary, comp)
    stats[f"{primary_label}_mean"] = stats.pop("v7_mean")
    stats[f"{primary_label}_std"] = stats.pop("v7_std")
    stats["mean_diff"] = stats.pop("mean_diff_v7_minus_comp")
    stats["cliffs_delta"] = _cliffs_delta(primary, comp)
    return stats


def _apply_holm_generic(stats_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    items = sorted(stats_map.items(), key=lambda kv: kv[1]["p_raw_exact_signflip"])
    m = len(items)
    running_max = 0.0
    for idx, (_, rec) in enumerate(items):
        adj = min(1.0, (m - idx) * rec["p_raw_exact_signflip"])
        running_max = max(running_max, adj)
        rec["p_holm"] = round(running_max, 6)
        if running_max < 0.05:
            rec["verdict"] = "SIGNIFICANT_WIN" if rec["mean_diff"] > 0 else "SIGNIFICANT_LOSS"
        else:
            rec["verdict"] = "INCONCLUSIVE_NO_SIGNIFICANT_DIFF"
    return stats_map


def _eval_confirmatory_record(
    prog: AlgIRProgram,
    raw: dict[str, Any],
    val_res: dict[str, Any],
    wall_s: float,
    conf_tasks: Sequence[OptimizationTask],
    *,
    seed: int,
) -> dict[str, Any]:
    frozen_lr = float(val_res["best_lr"])
    conf_res = native_eval_task_suite(prog, conf_tasks, fixed_lr=frozen_lr, use_simd=True)
    per_task = {
        tid: round(float(info["score"]), 6)
        for tid, info in conf_res["per_task"].items()
    }
    return {
        "seed": int(seed),
        "selected_program": prog.name,
        "selected_nodes": int(prog.total_nodes()),
        "selected_hash": prog.structural_hash(),
        "evals_consumed": int(raw["evals_consumed"]),
        "elapsed_s": round(max(1e-6, float(wall_s)), 4),
        "evals_per_sec": round(int(raw["evals_consumed"]) / max(1e-6, float(wall_s)), 3),
        "discovery_fitness": float(raw["best_fitness"]),
        "validation_fitness": float(val_res["fitness"]),
        "frozen_lr": frozen_lr,
        "confirmatory_ood_fitness": float(conf_res["fitness"]),
        "confirmatory_best_lr": float(conf_res["best_lr"]),
        "confirmatory_per_task": per_task,
    }


def _summarize_records(
    records: dict[str, list[dict[str, Any]]],
    task_ids: Sequence[str],
    primary_method: str,
    helpers: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    summary: dict[str, Any] = {}
    for m, recs in records.items():
        per_task_means = {
            tid: round(statistics.mean(r["confirmatory_per_task"][tid] for r in recs), 6)
            for tid in task_ids
        }
        summary[m] = {
            "mean_evals": round(statistics.mean(r["evals_consumed"] for r in recs), 2),
            "mean_elapsed_s": round(statistics.mean(r["elapsed_s"] for r in recs), 4),
            "mean_evals_per_sec": round(statistics.mean(r["evals_per_sec"] for r in recs), 3),
            "mean_discovery": round(statistics.mean(r["discovery_fitness"] for r in recs), 6),
            "mean_validation": round(statistics.mean(r["validation_fitness"] for r in recs), 6),
            "mean_confirmatory_ood": round(statistics.mean(r["confirmatory_ood_fitness"] for r in recs), 6),
            "std_confirmatory_ood": round(statistics.stdev(r["confirmatory_ood_fitness"] for r in recs), 6) if len(recs) > 1 else 0.0,
            "median_confirmatory_ood": round(statistics.median(r["confirmatory_ood_fitness"] for r in recs), 6),
            "mean_selected_nodes": round(statistics.mean(r["selected_nodes"] for r in recs), 2),
            "per_task_mean_confirmatory": per_task_means,
        }

    paired: dict[str, Any] = {}
    for metric_key in ("discovery_fitness", "validation_fitness", "confirmatory_ood_fitness"):
        prim_vals = [float(r[metric_key]) for r in records[primary_method]]
        sub: dict[str, dict[str, Any]] = {}
        for comp in records:
            if comp == primary_method:
                continue
            sub[comp] = _paired_comparison(
                helpers,
                prim_vals,
                [float(r[metric_key]) for r in records[comp]],
                primary_label=primary_method.lower(),
            )
        paired[f"{primary_method}_vs_baselines_{metric_key}"] = _apply_holm_generic(sub)
    return summary, paired


def run_confirmatory_benchmark(
    *,
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
    eval_budget: int = 60,
    compute_budget_s: float = 2.0,
    validation_top_k: int = 3,
    workers: int = 4,
) -> dict[str, Any]:
    helpers = _load_bench_helpers()
    disc_tasks = build_discovery_tasks()
    val_tasks = build_validation_tasks()

    # Single pristine access to disjoint C1..C8 confirmatory tasks
    guard = ConfirmatoryOODGuard()
    conf_tasks = guard.open_tasks(guard.token)
    conf_task_ids = [t.task_id for t in conf_tasks]

    human_baselines: dict[str, Any] = {}
    for bname, bprog in make_baseline_programs().items():
        d_res = native_eval_task_suite(bprog, disc_tasks, use_simd=True)
        v_res = native_eval_task_suite(bprog, val_tasks, use_simd=True)
        baseline_frozen_lr = float(v_res["best_lr"])
        c_res = native_eval_task_suite(
            bprog,
            conf_tasks,
            fixed_lr=baseline_frozen_lr,
            use_simd=True,
        )
        if abs(float(c_res["best_lr"]) - baseline_frozen_lr) > 1e-12:
            raise AssertionError(
                f"Confirmatory OOD LR drift detected for baseline {bname}: "
                f"expected frozen_lr={baseline_frozen_lr}, got {c_res['best_lr']}"
            )
        human_baselines[bname] = {
            "discovery_fitness": float(d_res["fitness"]),
            "validation_fitness": float(v_res["fitness"]),
            "val_best_lr": baseline_frozen_lr,
            "frozen_lr": baseline_frozen_lr,
            "confirmatory_best_lr": float(c_res["best_lr"]),
            "confirmatory_ood_fitness": float(c_res["fitness"]),
            "confirmatory_per_task": {tid: round(float(info["score"]), 6) for tid, info in c_res["per_task"].items()},
            "nodes": bprog.total_nodes(),
        }

    # --- Protocol A: Strictly matched evaluation budget ---
    proto_a_methods = [
        "V7_Omega",
        "V7_Baseline_ff4c195",
        "AMDE_V6_Full",
        "Random",
        "RegEvo_LionStyle",
        "Optuna_TPE_Parametric",
    ]
    proto_a_records: dict[str, list[dict[str, Any]]] = {m: [] for m in proto_a_methods}

    for seed in seeds:
        print(f"[Confirmatory Protocol A eval_budget={eval_budget}] seed={seed}...", flush=True)

        cfg_omega = V7DiscoveryConfig.omega_default(
            protocol="eval_budget",
            eval_budget=eval_budget,
            seed=seed,
            workers=workers,
            validation_top_k=validation_top_k,
        )
        t0 = time.perf_counter()
        out_omega = AMDEV7DiscoveryEngine(cfg_omega).discover(disc_tasks)
        wall_omega = time.perf_counter() - t0
        p_o, v_o = helpers._select_validation_candidate(
            out_omega["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=cfg_omega.effective_complexity_penalty,
        )
        proto_a_records["V7_Omega"].append(
            _eval_confirmatory_record(p_o, out_omega, v_o, wall_omega, conf_tasks, seed=seed)
        )

        cfg_base = V7DiscoveryConfig(
            protocol="eval_budget",
            eval_budget=eval_budget,
            seed=seed,
            workers=workers,
            validation_top_k=validation_top_k,
        )
        t0 = time.perf_counter()
        out_base = AMDEV7DiscoveryEngine(cfg_base).discover(disc_tasks)
        wall_base = time.perf_counter() - t0
        p_b, v_b = helpers._select_validation_candidate(
            out_base["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=cfg_base.effective_complexity_penalty,
        )
        proto_a_records["V7_Baseline_ff4c195"].append(
            _eval_confirmatory_record(p_b, out_base, v_b, wall_base, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_v6 = SE_QDM_Engine().run(disc_tasks, budget=eval_budget, seed=seed)
        wall_v6 = time.perf_counter() - t0
        p_6, v_6 = helpers._select_validation_candidate(
            out_v6["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_a_records["AMDE_V6_Full"].append(
            _eval_confirmatory_record(p_6, out_v6, v_6, wall_v6, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_rnd = run_random_search_baseline(disc_tasks, budget=eval_budget, seed=seed)
        wall_rnd = time.perf_counter() - t0
        p_r, v_r = helpers._select_validation_candidate(
            out_rnd["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_a_records["Random"].append(
            _eval_confirmatory_record(p_r, out_rnd, v_r, wall_rnd, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_re = run_regularized_evolution_baseline(disc_tasks, budget=eval_budget, seed=seed)
        wall_re = time.perf_counter() - t0
        p_re, v_re = helpers._select_validation_candidate(
            out_re["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_a_records["RegEvo_LionStyle"].append(
            _eval_confirmatory_record(p_re, out_re, v_re, wall_re, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_opt = helpers.run_optuna_tpe_baseline(disc_tasks, budget=eval_budget, seed=seed)
        wall_opt = time.perf_counter() - t0
        p_opt, v_opt = helpers._select_validation_candidate(
            out_opt["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_a_records["Optuna_TPE_Parametric"].append(
            _eval_confirmatory_record(p_opt, out_opt, v_opt, wall_opt, conf_tasks, seed=seed)
        )

    proto_a_summary, proto_a_paired = _summarize_records(
        proto_a_records, conf_task_ids, "V7_Omega", helpers
    )

    # --- Protocol B: Strictly matched wall-clock compute budget ---
    proto_b_methods = [
        "V7_Omega_Compute",
        "V7_Baseline_Compute",
        "AMDE_V6_Full",
        "Random",
        "Optuna_TPE_Parametric",
    ]
    proto_b_records: dict[str, list[dict[str, Any]]] = {m: [] for m in proto_b_methods}

    for seed in seeds:
        print(f"[Confirmatory Protocol B time_budget_s={compute_budget_s}] seed={seed}...", flush=True)

        cfg_oc = V7DiscoveryConfig.omega_default(
            protocol="compute_budget",
            eval_budget=2000,
            time_budget_s=compute_budget_s,
            seed=seed,
            workers=workers,
            use_asha_screening=False,
            validation_top_k=validation_top_k,
        )
        t0 = time.perf_counter()
        out_oc = AMDEV7DiscoveryEngine(cfg_oc).discover(disc_tasks)
        wall_oc = time.perf_counter() - t0
        p_oc, v_oc = helpers._select_validation_candidate(
            out_oc["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=cfg_oc.effective_complexity_penalty,
        )
        proto_b_records["V7_Omega_Compute"].append(
            _eval_confirmatory_record(p_oc, out_oc, v_oc, wall_oc, conf_tasks, seed=seed)
        )

        cfg_bc = V7DiscoveryConfig(
            protocol="compute_budget",
            eval_budget=2000,
            time_budget_s=compute_budget_s,
            seed=seed,
            workers=workers,
            use_asha_screening=False,
            validation_top_k=validation_top_k,
        )
        t0 = time.perf_counter()
        out_bc = AMDEV7DiscoveryEngine(cfg_bc).discover(disc_tasks)
        wall_bc = time.perf_counter() - t0
        p_bc, v_bc = helpers._select_validation_candidate(
            out_bc["top_programs"],
            val_tasks,
            use_stability=True,
            top_k=validation_top_k,
            complexity_penalty=cfg_bc.effective_complexity_penalty,
        )
        proto_b_records["V7_Baseline_Compute"].append(
            _eval_confirmatory_record(p_bc, out_bc, v_bc, wall_bc, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_v6b = SE_QDM_Engine().run(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
        wall_v6b = time.perf_counter() - t0
        p_6b, v_6b = helpers._select_validation_candidate(
            out_v6b["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_b_records["AMDE_V6_Full"].append(
            _eval_confirmatory_record(p_6b, out_v6b, v_6b, wall_v6b, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_rb = run_random_search_baseline(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
        wall_rb = time.perf_counter() - t0
        p_rb, v_rb = helpers._select_validation_candidate(
            out_rb["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_b_records["Random"].append(
            _eval_confirmatory_record(p_rb, out_rb, v_rb, wall_rb, conf_tasks, seed=seed)
        )

        t0 = time.perf_counter()
        out_ob = helpers.run_optuna_tpe_baseline(disc_tasks, budget=2000, seed=seed, time_budget_s=compute_budget_s)
        wall_ob = time.perf_counter() - t0
        p_ob, v_ob = helpers._select_validation_candidate(
            out_ob["top_programs"], val_tasks, use_stability=False, top_k=validation_top_k
        )
        proto_b_records["Optuna_TPE_Parametric"].append(
            _eval_confirmatory_record(p_ob, out_ob, v_ob, wall_ob, conf_tasks, seed=seed)
        )

    proto_b_summary, proto_b_paired = _summarize_records(
        proto_b_records, conf_task_ids, "V7_Omega_Compute", helpers
    )

    return {
        "schema_version": "amde.v7.confirmatory.v2_frozen_lr",
        "ood_lr_protocol": "validation_frozen_fixed_lr_all_methods_and_baselines",
        "supersedes": "reports/v7/omega_confirmatory_v1.json",
        "supersession_note": (
            "Supersedes reports/v7/omega_confirmatory_v1.json where human baselines "
            "re-tuned LR on C1..C8; all V7/V6/search methods and all 9 human baselines "
            "evaluate C1..C8 strictly at their validation-frozen learning rates."
        ),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "native_rust_available": bool(NATIVE_AVAILABLE),
        "cuda_used": False,
        "confirmatory_suite_sha256": CONFIRMATORY_SUITE_SHA256,
        "confirmatory_task_ids": conf_task_ids,
        "guard_opened_once": guard.is_opened,
        "omega_config_note": "omega_default activates Track 7.1 (VoI), 7.3 (ADV_* co-evolution), 7.4 (typed composition); Track 7.2 LSH kept opt-in after validation ablation.",
        "human_baselines": human_baselines,
        "protocol_a_eval_budget": {
            "eval_budget": eval_budget,
            "validation_top_k": validation_top_k,
            "seeds": list(seeds),
            "summary": proto_a_summary,
            "paired_stats_v7_omega_vs_baselines": proto_a_paired,
            "per_seed_records": proto_a_records,
        },
        "protocol_b_compute_budget": {
            "time_budget_s": compute_budget_s,
            "validation_top_k": validation_top_k,
            "seeds": list(seeds),
            "workers": workers,
            "throughput_ratio_v7_omega_vs_v6": round(
                proto_b_summary["V7_Omega_Compute"]["mean_evals_per_sec"]
                / max(1e-9, proto_b_summary["AMDE_V6_Full"]["mean_evals_per_sec"]),
                2,
            ),
            "summary": proto_b_summary,
            "paired_stats_v7_omega_compute_vs_baselines": proto_b_paired,
            "per_seed_records": proto_b_records,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run single pristine Phase 6 confirmatory OOD evaluation (C1..C8).")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "reports" / "v7" / "omega_confirmatory_v2_frozen_lr.json")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing report bundle.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.output.exists() and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite pristine confirmatory bundle {args.output} without --force."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run_confirmatory_benchmark()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote pristine confirmatory report: {args.output}", flush=True)
    print("Protocol A summary:", json.dumps(report["protocol_a_eval_budget"]["summary"], indent=2), flush=True)
    print("Protocol B summary:", json.dumps(report["protocol_b_compute_budget"]["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
