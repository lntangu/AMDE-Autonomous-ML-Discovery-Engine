#!/usr/bin/env python3
"""Reproducible Experimental Campaigns for AMDE v6 Foundation (`AMDE-V6-TECHNOLOGY-BREAKTHROUGH`).

Executes:
- Experiment 1: Matched-budget Search & Ablation Campaign (8 methods x 5 seeds on D1-D6, evaluated on V1-V4).
- Experiment 2: Single-Use Sealed OOD Generalization (OOD1-OOD8) vs 9 LR-tuned human/Lion baselines
                + Independent PyTorch Autograd MLP verification + Adversarial & Differential checks.
- Experiment 3: Controlled Meta-Discovery of AMDE's SearchPolicyGenome (meta_train -> meta_val gate
                -> held-out discovery test on V3-V4 + rollback verification).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import multiprocessing
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from amde.research.statistics import bootstrap_mean_ci, paired_sign_flip
from amde.v6 import (
    ControlledMetaDiscovery,
    ResearchMemory,
    SE_QDM_Engine,
    SealedOODSuite,
    SearchPolicyGenome,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
    independent_pytorch_mlp_verify,
    make_baseline_programs,
    run_adversarial_checks,
    run_random_search_baseline,
    run_regularized_evolution_baseline,
    run_standard_gp_baseline,
    statistical_ood_audit,
)


PREREGISTERED_SEEDS = [11, 23, 37, 53, 71]


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 6), round(sd, 6)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _exp1_worker(args: tuple[str, int, int]) -> dict[str, Any]:
    m_name, budget, seed = args
    disc_tasks = build_discovery_tasks()
    val_tasks = build_validation_tasks()

    if m_name == "Random":
        res = run_random_search_baseline(disc_tasks, budget=budget, seed=seed)
    elif m_name == "StandardGP":
        res = run_standard_gp_baseline(disc_tasks, budget=budget, seed=seed)
    elif m_name == "RegEvo_LionStyle":
        res = run_regularized_evolution_baseline(disc_tasks, budget=budget, seed=seed)
    elif m_name == "SEQDM_NoEGraph":
        res = SE_QDM_Engine(use_egraph=False, method_label=m_name).run(disc_tasks, budget=budget, seed=seed)
    elif m_name == "SEQDM_NoQD":
        res = SE_QDM_Engine(use_qd_archive=False, method_label=m_name).run(disc_tasks, budget=budget, seed=seed)
    elif m_name == "SEQDM_NoMotifs":
        res = SE_QDM_Engine(use_motif_library=False, method_label=m_name).run(disc_tasks, budget=budget, seed=seed)
    elif m_name == "SEQDM_NoPolish":
        res = SE_QDM_Engine(use_constant_polish=False, method_label=m_name).run(disc_tasks, budget=budget, seed=seed)
    elif m_name == "AMDE_V6_Full":
        res = SE_QDM_Engine(method_label=m_name).run(disc_tasks, budget=budget, seed=seed)
    else:
        raise ValueError(f"Unknown method: {m_name}")

    prog = res["best_program"]
    val_eval = evaluate_program_on_tasks(prog, val_tasks)

    finalist_info: dict[str, Any] | None = None
    if m_name == "AMDE_V6_Full":
        candidates = res.get("top_programs", [prog])[:3]
        best_comp = -1e9
        for idx, cand_p in enumerate(candidates):
            if cand_p.structural_hash() == prog.structural_hash():
                c_disc = float(res["best_fitness"])
                c_val = val_eval
            else:
                c_disc = float(evaluate_program_on_tasks(cand_p, disc_tasks)["fitness"])
                c_val = evaluate_program_on_tasks(cand_p, val_tasks)
            comp = 0.5 * c_disc + 0.5 * float(c_val["fitness"])
            if comp > best_comp:
                best_comp = comp
                finalist_info = {
                    "program_dict": cand_p.to_dict(),
                    "program_hash": cand_p.structural_hash(),
                    "discovery_fitness": round(c_disc, 6),
                    "validation_fitness": round(float(c_val["fitness"]), 6),
                    "composite_score": round(comp, 6),
                    "frozen_lr": float(c_val["best_lr"]),
                    "rank_in_top3": idx,
                }

    return {
        "method": m_name,
        "seed": seed,
        "evals_consumed": res["evals_consumed"],
        "discovery_fitness": round(res["best_fitness"], 6),
        "validation_fitness": round(val_eval["fitness"], 6),
        "discovery_lr": res["best_lr"],
        "validation_lr": val_eval["best_lr"],
        "algebraic_dups_skipped": res["algebraic_dups_skipped"],
        "behavioral_dups_skipped": res["behavioral_dups_skipped"],
        "probe_failures_skipped": res["probe_failures_skipped"],
        "motifs_extracted": res["motifs_extracted"],
        "motifs_used": res["motifs_used"],
        "qd_coverage": res["qd_coverage"],
        "qd_score": res["qd_score"],
        "wall_time_s": res["wall_time_s"],
        "program_hash": prog.structural_hash(),
        "program_pretty": prog.describe(),
        "program_dict": prog.to_dict(),
        "finalist_info": finalist_info,
    }


def _exp3_pair_worker(args: tuple[dict[str, Any], dict[str, Any], int, int]) -> dict[str, Any]:
    def_dict, sel_dict, conf_budget, s = args
    val_tasks = build_validation_tasks()
    heldout_eval = val_tasks[2:]
    def_pol = SearchPolicyGenome(
        version=def_dict["version"],
        op_weights=tuple(def_dict["op_weights"]),
        curiosity_weight=def_dict["curiosity_weight"],
        fitness_weight=def_dict["fitness_weight"],
        uniform_weight=def_dict["uniform_weight"],
        polish_prob=def_dict["polish_prob"],
        polish_max_evals=def_dict["polish_max_evals"],
        sleep_interval=def_dict["sleep_interval"],
        bandit_eta=def_dict["bandit_eta"],
        stagnation_window=def_dict["stagnation_window"],
    )
    sel_pol = SearchPolicyGenome(
        version=sel_dict["version"],
        op_weights=tuple(sel_dict["op_weights"]),
        curiosity_weight=sel_dict["curiosity_weight"],
        fitness_weight=sel_dict["fitness_weight"],
        uniform_weight=sel_dict["uniform_weight"],
        polish_prob=sel_dict["polish_prob"],
        polish_max_evals=sel_dict["polish_max_evals"],
        sleep_interval=sel_dict["sleep_interval"],
        bandit_eta=sel_dict["bandit_eta"],
        stagnation_window=sel_dict["stagnation_window"],
    )
    r_def = SE_QDM_Engine(policy=def_pol, method_label="DefaultPolicy").run(heldout_eval, budget=conf_budget, seed=s)
    r_met = SE_QDM_Engine(policy=sel_pol, method_label="MetaPolicy").run(heldout_eval, budget=conf_budget, seed=s)
    return {
        "seed": s,
        "default_heldout_fitness": round(float(r_def["best_fitness"]), 6),
        "meta_heldout_fitness": round(float(r_met["best_fitness"]), 6),
        "delta": round(float(r_met["best_fitness"]) - float(r_def["best_fitness"]), 6),
    }


def run_experiment_1(
    *,
    seeds: list[int],
    budget: int,
    max_workers: int,
    memory: ResearchMemory,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from amde.v6.ir import AlgIRProgram

    print(f"\n=== EXPERIMENT 1: Search Ablation Campaign (budget={budget}, seeds={seeds}, workers={max_workers}) ===")
    method_order = [
        "Random",
        "StandardGP",
        "RegEvo_LionStyle",
        "SEQDM_NoEGraph",
        "SEQDM_NoQD",
        "SEQDM_NoMotifs",
        "SEQDM_NoPolish",
        "AMDE_V6_Full",
    ]
    jobs = [(m_name, budget, s) for m_name in method_order for s in seeds]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        results = list(ex.map(_exp1_worker, jobs))

    raw_runs: list[dict[str, Any]] = []
    full_champions: list[dict[str, Any]] = []
    for item in results:
        prog_dict = item.pop("program_dict")
        finalist_info = item.pop("finalist_info", None)
        raw_runs.append(item)
        if item["method"] == "AMDE_V6_Full":
            f_info = finalist_info or {
                "program_dict": prog_dict,
                "program_hash": item["program_hash"],
                "discovery_fitness": float(item["discovery_fitness"]),
                "validation_fitness": float(item["validation_fitness"]),
                "composite_score": round(0.5 * float(item["discovery_fitness"]) + 0.5 * float(item["validation_fitness"]), 6),
                "frozen_lr": float(item["validation_lr"]),
                "rank_in_top3": 0,
            }
            prog = AlgIRProgram.from_dict(f_info["program_dict"])
            memory.record_discovery(
                program_hash=f_info["program_hash"],
                name=f"AMDE_V6_Full_seed{item['seed']}",
                epistemic_status="EXPERIMENTALLY_SUPPORTED",
                discovery_fitness=float(f_info["discovery_fitness"]),
                validation_fitness=float(f_info["validation_fitness"]),
                program_dict=f_info["program_dict"],
                lineage={
                    "method": "AMDE_V6_Full",
                    "seed": item["seed"],
                    "evals": item["evals_consumed"],
                    "rank_in_top3": f_info["rank_in_top3"],
                },
            )
            full_champions.append(
                {
                    "seed": item["seed"],
                    "program": prog,
                    "discovery_fitness": float(f_info["discovery_fitness"]),
                    "validation_fitness": float(f_info["validation_fitness"]),
                    "composite_score": float(f_info["composite_score"]),
                    "frozen_lr": float(f_info["frozen_lr"]),
                    "rank_in_top3": int(f_info["rank_in_top3"]),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for m_name in method_order:
        m_rows = [r for r in raw_runs if r["method"] == m_name]
        dm, dsd = _mean_sd([r["discovery_fitness"] for r in m_rows])
        vm, vsd = _mean_sd([r["validation_fitness"] for r in m_rows])
        alg_m, _ = _mean_sd([float(r["algebraic_dups_skipped"]) for r in m_rows])
        beh_m, _ = _mean_sd([float(r["behavioral_dups_skipped"]) for r in m_rows])
        cov_m, _ = _mean_sd([float(r["qd_coverage"]) for r in m_rows])
        qds_m, _ = _mean_sd([float(r["qd_score"]) for r in m_rows])
        tm, _ = _mean_sd([float(r["wall_time_s"]) for r in m_rows])
        print(f"  [{m_name:18s}] Disc={dm:.4f}+/-{dsd:.4f} | Val={vm:.4f}+/-{vsd:.4f} | MeanWall={tm:.2f}s/seed")
        summary_rows.append(
            {
                "method": m_name,
                "n_seeds": len(m_rows),
                "discovery_mean": dm,
                "discovery_sd": dsd,
                "validation_mean": vm,
                "validation_sd": vsd,
                "mean_algebraic_dups_skipped": round(alg_m, 2),
                "mean_behavioral_dups_skipped": round(beh_m, 2),
                "mean_qd_coverage": round(cov_m, 4),
                "mean_qd_score": round(qds_m, 4),
                "mean_wall_time_s": round(tm, 2),
            }
        )

    return raw_runs, summary_rows, full_champions


def run_experiment_2(
    *,
    full_champions: list[dict[str, Any]],
    val_tasks: list[Any],
    seeds: list[int],
    memory: ResearchMemory,
) -> dict[str, Any]:
    print("\n=== EXPERIMENT 2: Sealed OOD Generalization & Independent Verification ===")
    # Select single highest composite (0.5*Discovery + 0.5*Validation) champion strictly BEFORE touching SealedOODSuite
    selected = max(full_champions, key=lambda c: c["composite_score"])
    champ_prog = selected["program"]
    champ_lr = float(selected["frozen_lr"])
    print(
        f"  Frozen Composite Champion: seed={selected['seed']} rank={selected.get('rank_in_top3', 0)} "
        f"hash={champ_prog.structural_hash()[:12]} disc={selected['discovery_fitness']:.4f} "
        f"val={selected['validation_fitness']:.4f} comp={selected['composite_score']:.4f} lr={champ_lr}"
    )
    print(f"  Formula:\n{champ_prog.describe()}")

    # Tune scalar lr for all 9 human/Lion baselines ONLY on Validation tier (strict parity!)
    baselines = make_baseline_programs()
    baseline_val_lrs: dict[str, float] = {}
    baseline_val_scores: dict[str, float] = {}
    for b_name, b_prog in baselines.items():
        v_res = evaluate_program_on_tasks(b_prog, val_tasks)
        baseline_val_lrs[b_name] = float(v_res["best_lr"])
        baseline_val_scores[b_name] = float(v_res["fitness"])

    # Open single-use SealedOODSuite EXACTLY ONCE
    sealed = SealedOODSuite()
    ood_tasks = sealed.open_tasks(sealed.token)

    # Evaluate selected AMDE v6 champion + all 5 per-seed champions (frozen LRs) on Sealed OOD
    champ_ood = evaluate_program_on_tasks(champ_prog, ood_tasks, fixed_lr=champ_lr)
    champ_per_family = {tid: float(d["score"]) for tid, d in champ_ood["per_task"].items()}

    per_seed_ood: list[dict[str, Any]] = []
    for c_item in full_champions:
        res_s = evaluate_program_on_tasks(c_item["program"], ood_tasks, fixed_lr=float(c_item["frozen_lr"]))
        per_seed_ood.append(
            {
                "seed": c_item["seed"],
                "rank_in_top3": c_item.get("rank_in_top3", 0),
                "hash": c_item["program"].structural_hash(),
                "frozen_lr": c_item["frozen_lr"],
                "discovery_fitness": c_item["discovery_fitness"],
                "validation_fitness": c_item["validation_fitness"],
                "composite_score": c_item["composite_score"],
                "ood_mean_fitness": float(res_s["fitness"]),
            }
        )

    baseline_ood: dict[str, dict[str, Any]] = {}
    baseline_ood_family_scores: dict[str, dict[str, float]] = {}
    for b_name, b_prog in baselines.items():
        b_res = evaluate_program_on_tasks(b_prog, ood_tasks, fixed_lr=baseline_val_lrs[b_name])
        baseline_ood[b_name] = {
            "frozen_val_lr": baseline_val_lrs[b_name],
            "validation_fitness": baseline_val_scores[b_name],
            "ood_mean_fitness": float(b_res["fitness"]),
            "per_task": b_res["per_task"],
        }
        baseline_ood_family_scores[b_name] = {tid: float(d["score"]) for tid, d in b_res["per_task"].items()}
        print(f"  Baseline [{b_name:10s}] Val={baseline_val_scores[b_name]:.4f} (lr={baseline_val_lrs[b_name]}) -> OOD={b_res['fitness']:.4f}")

    print(f"  [AMDE_V6_Champion]   Val={selected['validation_fitness']:.4f} (lr={champ_lr}) -> OOD={champ_ood['fitness']:.4f}")

    # Statistical paired family-level audit (8 independent OOD families, Holm-Bonferroni)
    stat_audit = statistical_ood_audit(champ_per_family, baseline_ood_family_scores, seed=42)

    # Independent adversarial checks + Differential interpreter + Independent PyTorch MLP verification
    adv_res = run_adversarial_checks(champ_prog, lr=champ_lr)
    pt_res = independent_pytorch_mlp_verify(champ_prog, program_lr=champ_lr, seeds=seeds)
    print(f"  Adversarial + Differential + Sandbox Checks: all_passed={adv_res['all_passed']}")
    print(f"  PyTorch MLP Summary: {pt_res['summary']}")

    memory.record_discovery(
        program_hash=champ_prog.structural_hash(),
        name=f"AMDE_V6_Champion_seed{selected['seed']}",
        epistemic_status="VERIFIED" if adv_res["all_passed"] else "EXPERIMENTALLY_SUPPORTED",
        discovery_fitness=selected["discovery_fitness"],
        validation_fitness=selected["validation_fitness"],
        ood_fitness=float(champ_ood["fitness"]),
        program_dict=champ_prog.to_dict(),
        lineage={"frozen_lr": champ_lr, "seed": selected["seed"], "sealed_opened": sealed.is_opened},
        event_id=f"champion_{champ_prog.structural_hash()[:12]}",
    )

    return {
        "champion": {
            "seed": selected["seed"],
            "program_hash": champ_prog.structural_hash(),
            "program_dict": champ_prog.to_dict(),
            "program_pretty": champ_prog.describe(),
            "frozen_lr": champ_lr,
            "discovery_fitness": selected["discovery_fitness"],
            "validation_fitness": selected["validation_fitness"],
            "composite_score": selected["composite_score"],
            "ood_mean_fitness": float(champ_ood["fitness"]),
            "ood_per_task": champ_ood["per_task"],
        },
        "per_seed_ood": per_seed_ood,
        "baselines_ood": baseline_ood,
        "statistical_audit": stat_audit,
        "adversarial_checks": adv_res,
        "pytorch_verification": pt_res,
    }


def run_experiment_3(
    *,
    disc_tasks: list[Any],
    val_tasks: list[Any],
    seeds: list[int],
    inner_budget: int,
    conf_budget: int,
    max_workers: int,
    memory: ResearchMemory,
) -> dict[str, Any]:
    print(f"\n=== EXPERIMENT 3: Controlled Meta-Discovery (Track 05, inner_budget={inner_budget}, conf_budget={conf_budget}) ===")
    meta_train = disc_tasks[:4]
    meta_val = disc_tasks[4:] + val_tasks[:2]

    def _eval_policy(pol: SearchPolicyGenome, ts, budget_inner: int, seed_inner: int) -> dict[str, Any]:
        return SE_QDM_Engine(policy=pol, method_label=f"meta_{pol.policy_hash()}").run(
            ts, budget=budget_inner, seed=seed_inner
        )

    meta = ControlledMetaDiscovery(
        _eval_policy,
        inner_budget=inner_budget,
        n_policy_candidates=6,
        meta_seeds=(101, 102),
        seed=42,
    )
    meta_res = meta.run(meta_train, meta_val)
    sel_pol = meta_res.selected_policy
    memory.record_policy(sel_pol.policy_hash(), meta_res.status, meta_res.candidate_meta_val_score, sel_pol.to_dict())

    # Rollback verification: gating identical baseline policy (0 improvement) must trigger REJECTED_ROLLBACK
    default_pol = SearchPolicyGenome.default()
    rb_check = meta.gate_policy(default_pol, meta_val)

    ctx = multiprocessing.get_context("spawn")
    pair_jobs = [(default_pol.to_dict(), sel_pol.to_dict(), conf_budget, s) for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        paired_rows = list(ex.map(_exp3_pair_worker, pair_jobs))

    default_scores = [r["default_heldout_fitness"] for r in paired_rows]
    meta_scores = [r["meta_heldout_fitness"] for r in paired_rows]

    dm, dsd = _mean_sd(default_scores)
    mm, msd = _mean_sd(meta_scores)
    print(f"  MetaGate: {meta_res.status} (default_val={meta_res.default_meta_val_score:.4f} -> cand_val={meta_res.candidate_meta_val_score:.4f})")
    print(f"  Rollback Gate Verification (0-gain policy): {rb_check.status} (rollback={rb_check.rollback_triggered})")
    print(f"  Held-Out Confirmation [V3, V4]: Default={dm:.4f}+/-{dsd:.4f} | Meta={mm:.4f}+/-{msd:.4f}")

    return {
        "meta_gate_status": meta_res.status,
        "promoted": meta_res.promoted,
        "default_meta_val_score": meta_res.default_meta_val_score,
        "candidate_meta_val_score": meta_res.candidate_meta_val_score,
        "selected_policy": sel_pol.to_dict(),
        "selected_policy_hash": sel_pol.policy_hash(),
        "candidates_evaluated": meta_res.candidates_evaluated,
        "rollback_verification": {
            "status": rb_check.status,
            "rollback_triggered": rb_check.rollback_triggered,
            "tested_val_score": rb_check.candidate_meta_val_score,
        },
        "heldout_confirmation": {
            "default_mean": dm,
            "default_sd": dsd,
            "meta_mean": mm,
            "meta_sd": msd,
            "paired_rows": paired_rows,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AMDE v6 experimental campaigns.")
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--inner-budget", type=int, default=45)
    parser.add_argument("--conf-budget", type=int, default=90)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--pilot", action="store_true", help="Quick 2-seed pilot sanity run.")
    args = parser.parse_args()

    seeds = [11, 23] if args.pilot else list(PREREGISTERED_SEEDS)
    out_dir = ROOT / "research" / "v6" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    disc_tasks = build_discovery_tasks()
    val_tasks = build_validation_tasks()

    with ResearchMemory() as memory:
        raw1, sum1, champions = run_experiment_1(
            seeds=seeds, budget=args.budget, max_workers=args.workers, memory=memory
        )
        exp2 = run_experiment_2(
            full_champions=champions, val_tasks=val_tasks, seeds=seeds, memory=memory
        )
        exp3 = run_experiment_3(
            disc_tasks=disc_tasks,
            val_tasks=val_tasks,
            seeds=seeds,
            inner_budget=args.inner_budget,
            conf_budget=args.conf_budget,
            max_workers=args.workers,
            memory=memory,
        )
        chain_ok, chain_msg = memory.verify_integrity()
        print(f"\n  ResearchMemory EventLedger integrity: {chain_ok} ({chain_msg})")

    exp1_raw_path = out_dir / "exp1_ablation_raw.csv"
    with exp1_raw_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw1[0].keys()))
        writer.writeheader()
        writer.writerows(raw1)

    exp1_sum_path = out_dir / "exp1_ablation_summary.json"
    exp1_sum_path.write_text(json.dumps(sum1, indent=2), encoding="utf-8")

    exp2_path = out_dir / "exp2_sealed_ood_results.json"
    exp2_path.write_text(json.dumps(exp2, indent=2), encoding="utf-8")

    exp3_path = out_dir / "exp3_meta_discovery_results.json"
    exp3_path.write_text(json.dumps(exp3, indent=2), encoding="utf-8")

    manifest = {
        "total_wall_time_s": round(time.monotonic() - t_all, 2),
        "seeds": seeds,
        "budget": args.budget,
        "ledger_verified": chain_ok,
        "ledger_message": chain_msg,
        "artifact_sha256": {
            exp1_raw_path.name: _sha256_file(exp1_raw_path),
            exp1_sum_path.name: _sha256_file(exp1_sum_path),
            exp2_path.name: _sha256_file(exp2_path),
            exp3_path.name: _sha256_file(exp3_path),
        },
    }
    manifest_path = out_dir / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL V6 CAMPAIGNS COMPLETE in {manifest['total_wall_time_s']}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
