"""Safe bounded CLI entrypoint (`amde-v6`) for AMDE v6.0.0b1 Public Beta.

Runs strictly local, deterministic AlgIR inspection, adversarial verification,
and bounded demo discovery over fixed in-memory tasks. Never executes arbitrary
untrusted user scripts or starts network servers.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .. import __version__
from .benchmarks import build_discovery_tasks
from .engine import SE_QDM_Engine
from .hardware import detect_hardware_capabilities
from .planner import AdaptiveExecutionPlanner, WorkloadSpec
from .ir import (
    BINARY_ELEMENTWISE_OPS,
    REDUCTION_BINARY_OPS,
    REDUCTION_UNARY_OPS,
    TERNARY_OPS,
    UNARY_ELEMENTWISE_OPS,
    make_baseline_programs,
)
from .verifier import run_adversarial_checks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amde-v6",
        description=(
            "AMDE v6 Symbolic Discovery CLI: SE-QDM symbolic optimizer discovery, "
            "AlgIR verification, and baseline inspection."
        ),
        epilog="Quickstart: `amde-v6 info --json`, `amde-v6 baselines`, `amde-v6 demo --budget 12 --seed 11`",
    )
    parser.add_argument("--version", action="version", version=f"amde-v6 {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    info_p = sub.add_parser("info", help="Show AMDE v6 beta metadata, AlgIR ops, and safety notice.")
    info_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    base_p = sub.add_parser("baselines", help="List the 9 native AlgIR baseline optimizers.")
    base_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    verify_p = sub.add_parser("verify", help="Run differential and adversarial verification on native baselines.")
    verify_p.add_argument(
        "--baseline",
        choices=("adam", "lion", "rmsprop", "sgd", "momentum", "nesterov", "sign_sgd", "adagrad", "adamw"),
        default="adam",
        help="Native baseline to verify (default: adam).",
    )
    verify_p.add_argument("--lr", type=float, default=0.03, help="Step size in (0, 1.0].")
    verify_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    demo_p = sub.add_parser("demo", help="Run a bounded local SE-QDM discovery demo (budget 4..60).")
    demo_p.add_argument("--budget", type=int, default=12, help="Evaluation budget in [4, 60] (default: 12).")
    demo_p.add_argument("--seed", type=int, default=11, help="Deterministic RNG seed (default: 11).")
    demo_p.add_argument(
        "--profile",
        choices=("auto", "low_resource", "balanced", "high_performance"),
        default="auto",
        help="Hardware execution profile (default: auto).",
    )
    demo_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    hw_p = sub.add_parser("hardware", help="Inspect detected hardware tier, resource plan, and adaptive dispatch.")
    hw_p.add_argument(
        "--profile",
        choices=("auto", "low_resource", "balanced", "high_performance"),
        default="auto",
        help="Execution profile to preview (default: auto).",
    )
    hw_p.add_argument("--dim", type=int, default=64, help="Sample vector dimension for dispatch preview.")
    hw_p.add_argument("--batch", type=int, default=1, help="Sample candidate batch size for concurrency preview.")
    hw_p.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "info":
        payload = {
            "version": __version__,
            "status": "public_beta_experimental",
            "discovery_engine": "SE-QDM (Saturation-Guided E-Graph + Behavioral MAP-Elites + Motifs)",
            "algir_ops": {
                "unary_elementwise": sorted(UNARY_ELEMENTWISE_OPS),
                "reduction_unary": sorted(REDUCTION_UNARY_OPS),
                "reduction_binary": sorted(REDUCTION_BINARY_OPS),
                "binary_elementwise": sorted(BINARY_ELEMENTWISE_OPS),
                "ternary": sorted(TERNARY_OPS),
            },
            "security_model": "Local typed AST interpreter + bounded resource subprocess sandbox; zero remote code execution.",
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"AMDE v6 ({__version__}) - {payload['discovery_engine']}")
            print(f"Status: {payload['status']}")
            print(f"Security: {payload['security_model']}")
        return 0

    if args.command == "baselines":
        progs = make_baseline_programs()
        payload = {
            name: {
                "hash": prog.structural_hash(),
                "nodes": prog.total_nodes(),
                "formula": prog.describe(),
            }
            for name, prog in progs.items()
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for name, item in payload.items():
                print(f"[{name}] nodes={item['nodes']} hash={item['hash'][:12]}")
                print(item["formula"])
        return 0

    if args.command == "verify":
        if not (0.0 < float(args.lr) <= 1.0):
            parser.error("--lr must satisfy 0 < lr <= 1.0")
        progs = make_baseline_programs()
        prog = progs[args.baseline]
        res = run_adversarial_checks(prog, lr=float(args.lr))
        payload = {
            "baseline": args.baseline,
            "lr": float(args.lr),
            "program_hash": prog.structural_hash(),
            "all_passed": bool(res["all_passed"]),
            "checks": res["checks"],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Verified {args.baseline} (lr={args.lr}): all_passed={payload['all_passed']}")
        return 0 if payload["all_passed"] else 1

    if args.command == "demo":
        if not (4 <= int(args.budget) <= 60):
            parser.error("--budget must be between 4 and 60 for safe CLI demo execution")
        tasks = build_discovery_tasks()[:2]
        res = SE_QDM_Engine(
            method_label="cli_demo",
            execution_profile=str(args.profile),
        ).run(tasks, budget=int(args.budget), seed=int(args.seed))
        best = res["best_program"]
        payload = {
            "seed": int(args.seed),
            "budget": int(args.budget),
            "profile": str(args.profile),
            "evals_consumed": int(res["evals_consumed"]),
            "best_fitness": round(float(res["best_fitness"]), 6),
            "best_lr": float(res["best_lr"]),
            "program_hash": best.structural_hash(),
            "program_pretty": best.describe(),
            "wall_time_s": res["wall_time_s"],
            "execution_decision": res.get("execution_decision"),
            "resource_plan": res.get("resource_plan"),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"AMDE v6 Bounded Demo (seed={args.seed}, evals={payload['evals_consumed']}/{args.budget}, profile={args.profile})")
            print(f"Fitness={payload['best_fitness']:.4f} lr={payload['best_lr']}")
            print(payload["program_pretty"])
        return 0

    if args.command == "hardware":
        caps = detect_hardware_capabilities()
        planner = AdaptiveExecutionPlanner(caps=caps, profile=str(args.profile))
        decision = planner.plan(WorkloadSpec(dim=int(args.dim), steps=100, batch_size=int(args.batch)))
        payload = {
            "capabilities": caps.to_dict(),
            "resource_plan": planner.resource_plan.to_dict(),
            "execution_decision": decision.to_dict(),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Hardware: {caps.cpu_model} ({caps.os_name}/{caps.arch}) | tier={caps.tier.value}")
            print(f"Cores: effective={caps.effective_cpu_cores} (phys={caps.physical_cores}, log={caps.logical_cores}) | RAM={caps.effective_available_ram_mb:.0f}/{caps.effective_ram_mb:.0f} MiB")
            print(f"Profile={planner.resource_plan.effective_profile.value} | workers={decision.workers} ({decision.parallel_mode}) | backend={decision.backend}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
