"""CLI entrypoint (`python -m amde.v7`) for AMDE V7.1 runtime and discovery."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from . import __version__
from .runtime import AMDEComputeRuntime, AcrWorkload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="amde-v7", description="AMDE V7.1 Stable Runtime & Discovery CLI")
    parser.add_argument("--version", action="version", version=f"amde-v7 {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show Rust/ACR capability metadata.")
    p_info.add_argument("--json", action="store_true")

    p_dev = sub.add_parser("devices", help="List detected CUDA-free ACR compute devices.")
    p_dev.add_argument("--json", action="store_true")

    p_disp = sub.add_parser(
        "dispatch",
        help="Preview ACR routing; memory_limit_mb is advisory, not an enforced cap.",
    )
    p_disp.add_argument("--dim", type=int, default=64)
    p_disp.add_argument("--steps", type=int, default=80)
    p_disp.add_argument("--batch", type=int, default=1)
    p_disp.add_argument("--allow-f32-gpu", action="store_true")
    p_disp.add_argument("--json", action="store_true")

    p_disc = sub.add_parser("discover", help="Run AMDE V7.1 autonomous optimizer discovery.")
    p_disc.add_argument("--protocol", choices=["eval_budget", "compute_budget"], default="eval_budget")
    p_disc.add_argument("--eval-budget", type=int, default=30)
    p_disc.add_argument("--time-budget", type=float, default=None)
    p_disc.add_argument("--seed", type=int, default=42)
    p_disc.add_argument("--workers", type=int, default=4)
    p_disc.add_argument("--with-validation", action="store_true")
    p_disc.add_argument("--json", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    acr = AMDEComputeRuntime()
    if args.cmd == "info":
        payload = acr.info()
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0
    if args.cmd == "devices":
        devs = [d.__dict__ for d in acr.list_devices()]
        print(json.dumps({"cuda_used": False, "devices": devs}, indent=2))
        return 0
    if args.cmd == "dispatch":
        dec = acr.dispatch(
            AcrWorkload(
                dim=args.dim,
                steps=args.steps,
                batch_size=args.batch,
                require_f64_strict=not args.allow_f32_gpu,
            )
        )
        print(json.dumps(dec.to_dict(), indent=2))
        return 0
    if args.cmd == "discover":
        from amde.v6.benchmarks import build_discovery_tasks, build_validation_tasks
        from .discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig

        time_budget = args.time_budget
        if args.protocol == "compute_budget" and time_budget is None:
            time_budget = 2.0
        cfg = V7DiscoveryConfig(
            protocol=args.protocol,
            eval_budget=args.eval_budget if args.protocol == "eval_budget" else max(args.eval_budget, 2000),
            time_budget_s=time_budget,
            seed=args.seed,
            workers=args.workers,
        )
        engine = AMDEV7DiscoveryEngine(cfg)
        val_tasks = build_validation_tasks() if args.with_validation else None
        out = engine.discover(build_discovery_tasks(), validation_tasks=val_tasks)
        summary = {
            "method": out["method"],
            "protocol": out["protocol"],
            "native_rust_active": out["native_rust_active"],
            "cuda_used": out["cuda_used"],
            "evals_consumed": out["evals_consumed"],
            "elapsed_s": out["elapsed_s"],
            "evals_per_sec": out["evals_per_sec"],
            "best_fitness": out["best_fitness"],
            "best_stability_score": out["best_stability_score"],
            "qd_coverage": out["qd_coverage"],
            "scale_probe_rejections": out["scale_probe_rejections"],
            "surrogate_screened": out["surrogate_screened"],
            "asha_rung1_evals": out["asha_rung1_evals"],
            "best_program_name": out["best_program"].name,
            "validation_fitness": out["validation"]["validation_fitness"] if out["validation"] else None,
        }
        print(json.dumps(summary, indent=2) if args.json else summary)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
