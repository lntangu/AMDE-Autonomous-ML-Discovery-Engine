"""CLI entrypoint (`python -m amde.v7`) for AMDE 7.0 runtime and discovery."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from . import __version__
from .runtime import AMDEComputeRuntime, AcrWorkload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="amde-v7", description="AMDE 7.0 Experimental CLI")
    parser.add_argument("--version", action="version", version=f"amde-v7 {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show Rust/ACR capability metadata.")
    p_info.add_argument("--json", action="store_true")

    p_dev = sub.add_parser("devices", help="List detected CUDA-free ACR compute devices.")
    p_dev.add_argument("--json", action="store_true")

    p_disp = sub.add_parser("dispatch", help="Preview ACR routing decision for a workload.")
    p_disp.add_argument("--dim", type=int, default=64)
    p_disp.add_argument("--steps", type=int, default=80)
    p_disp.add_argument("--batch", type=int, default=1)
    p_disp.add_argument("--allow-f32-gpu", action="store_true")
    p_disp.add_argument("--json", action="store_true")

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
