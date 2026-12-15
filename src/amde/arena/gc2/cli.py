"""CLI entrypoints for AMDE Global Championship II validation and Observatory server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml

from ..artifacts.hashing import safe_json_dumps
from .budget import validate_campaign_budget_spec
from .protocol import validate_protocol_spec
from .registry import validate_competitor_registry
from .store import ObservatoryStore, seed_demo_vertical_slice


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amde-gc2", description="AMDE Global Championship II CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proto = sub.add_parser("validate-protocol", help="Validate protocol_version_draft.json")
    p_proto.add_argument("--file", required=True, type=Path)

    p_reg = sub.add_parser("validate-registry", help="Validate competitor_registry_draft.json against schema")
    p_reg.add_argument("--file", required=True, type=Path)
    p_reg.add_argument("--schema", required=True, type=Path)

    p_bud = sub.add_parser("validate-budget", help="Validate benchmark_campaign_1367.yaml arithmetic & disjointness")
    p_bud.add_argument("--file", required=True, type=Path)

    p_seed = sub.add_parser("seed-demo", help="Seed DEMO — NON-OFFICIAL vertical slice SQLite DB + snapshot")
    p_seed.add_argument("--db", required=True, type=Path)
    p_seed.add_argument("--evidence-root", required=True, type=Path)
    p_seed.add_argument("--registry", required=True, type=Path)
    p_seed.add_argument("--campaign", required=True, type=Path)
    p_seed.add_argument("--event-schema", type=Path, default=None)
    p_seed.add_argument("--snapshot-out", type=Path, default=None)

    p_chain = sub.add_parser("verify-chain", help="Verify SHA-256 Observatory event hash chain")
    p_chain.add_argument("--db", required=True, type=Path)

    p_srv = sub.add_parser("serve-observatory", help="Launch read-only FastAPI + SSE Observatory server (official-only by default)")
    p_srv.add_argument("--db", required=True, type=Path)
    p_srv.add_argument("--static-dir", type=Path, default=Path("web/observatory"))
    p_srv.add_argument("--repo-root", type=Path, default=Path("."))
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8052)
    p_srv.add_argument("--include-demo", action="store_true", help="Explicitly include DEMO_NON_OFFICIAL records for local development")
    p_srv.add_argument("--official-only", action="store_true", help="Exclude DEMO_NON_OFFICIAL records from API (default)")

    p_pre = sub.add_parser("preflight", help="Run fail-closed 10-gate GC2 campaign readiness preflight check")
    p_pre.add_argument("--repo-root", type=Path, default=Path("."))
    p_pre.add_argument("--mode", default="OFFICIAL_SANDBOXED", choices=["OFFICIAL_SANDBOXED", "LOCAL_SMOKE_NON_OFFICIAL"])

    p_smk = sub.add_parser("run-local-smoke", help="Run DEMO — NON-OFFICIAL local smoke campaign with real telemetry")
    p_smk.add_argument("--db", required=True, type=Path)
    p_smk.add_argument("--evidence-root", type=Path, default=None)
    p_smk.add_argument("--repo-root", type=Path, default=Path("."))
    p_smk.add_argument("--entrants", nargs="+", default=["amde_v7_1_automl"])
    p_smk.add_argument("--budget-s", type=float, default=4.0)

    p_od_val = sub.add_parser("validate-one-day", help="Validate One-Day protocol (2.1.0-one-day) and campaign YAML")
    p_od_val.add_argument("--protocol", type=Path, default=Path("docs/championship/one-day/protocol_one_day_2_1_0.json"))
    p_od_val.add_argument("--campaign", type=Path, default=Path("docs/championship/one-day/campaign_one_day.yaml"))

    p_od_pre = sub.add_parser("one-day-preflight", help="Run fail-closed One-Day (2.1.0-one-day) campaign readiness preflight check")
    p_od_pre.add_argument("--repo-root", type=Path, default=Path("."))
    p_od_pre.add_argument("--mode", default="OFFICIAL_SANDBOXED", choices=["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"])
    p_od_pre.add_argument("--staging-dir", type=Path, default=None)
    p_od_pre.add_argument("--require-review-report", action="store_true", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-protocol":
        raw = json.loads(args.file.read_text(encoding="utf-8"))
        errs = validate_protocol_spec(raw)
        print(safe_json_dumps({"valid": len(errs) == 0, "errors": errs}))
        return 0 if not errs else 1

    if args.command == "validate-registry":
        reg = json.loads(args.file.read_text(encoding="utf-8"))
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        summary = validate_competitor_registry(reg, schema)
        print(safe_json_dumps({"valid": summary["valid"], "eligible_main_track_count": summary["eligible_main_track_count"], "eligible_main_track_ids": summary["eligible_main_track_ids"]}))
        return 0 if summary["valid"] else 1

    if args.command == "validate-budget":
        spec = yaml.safe_load(args.file.read_text(encoding="utf-8"))
        summary = validate_campaign_budget_spec(spec)
        print(safe_json_dumps(summary))
        return 0

    if args.command == "seed-demo":
        res = seed_demo_vertical_slice(
            db_path=args.db,
            evidence_root=args.evidence_root,
            registry_path=args.registry,
            campaign_yaml_path=args.campaign,
            event_schema_path=args.event_schema,
            snapshot_output_path=args.snapshot_out,
        )
        print(safe_json_dumps(res))
        return 0

    if args.command == "verify-chain":
        store = ObservatoryStore(args.db)
        res = store.verify_event_chain()
        print(safe_json_dumps(res))
        return 0 if res["valid"] else 1

    if args.command == "serve-observatory":
        import uvicorn

        from .api import create_observatory_app

        store = ObservatoryStore(args.db)
        include_demo = bool(args.include_demo) and not bool(args.official_only)
        app = create_observatory_app(
            store,
            static_dir=args.static_dir,
            include_demo=include_demo,
            repo_root=args.repo_root.resolve(),
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "preflight":
        from .runner import evaluate_campaign_preflight

        rep = evaluate_campaign_preflight(args.repo_root.resolve(), mode=args.mode)
        print(safe_json_dumps(rep))
        ok = rep["ready_for_local_smoke"] if args.mode == "LOCAL_SMOKE_NON_OFFICIAL" else rep["ready_for_official_campaign"]
        return 0 if ok else 2

    if args.command == "run-local-smoke":
        from .runner import run_local_smoke_campaign

        res = run_local_smoke_campaign(
            repo_root=args.repo_root.resolve(),
            db_path=args.db,
            evidence_root=args.evidence_root,
            entrants=args.entrants,
            budget_s=float(args.budget_s),
        )
        print(safe_json_dumps(res))
        return 0 if res.get("event_chain_valid") else 1

    if args.command == "validate-one-day":
        from .one_day_protocol import (
            GC2_ONE_DAY_PROTOCOL_VERSION,
            load_one_day_spec_file,
            validate_one_day_campaign_spec,
            validate_one_day_protocol_spec,
        )

        proto_raw = load_one_day_spec_file(args.protocol)
        proto_errors = validate_one_day_protocol_spec(proto_raw)
        camp_summary: dict[str, object] | None = None
        camp_error: str | None = None
        try:
            camp_raw = load_one_day_spec_file(args.campaign)
            camp_summary = validate_one_day_campaign_spec(camp_raw)
        except Exception as exc:
            camp_error = str(exc)

        valid = (len(proto_errors) == 0) and (camp_summary is not None)
        print(
            safe_json_dumps(
                {
                    "valid": valid,
                    "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
                    "protocol_valid": len(proto_errors) == 0,
                    "protocol_errors": proto_errors,
                    "campaign_valid": camp_summary is not None,
                    "campaign_summary": camp_summary,
                    "campaign_error": camp_error,
                }
            )
        )
        return 0 if valid else 1

    if args.command == "one-day-preflight":
        from .one_day_runner import evaluate_one_day_preflight

        rep = evaluate_one_day_preflight(
            args.repo_root.resolve(),
            mode=args.mode,
            staging_dir=args.staging_dir,
            require_review_report=args.require_review_report,
        )
        print(safe_json_dumps(rep))
        ok = rep["ready_for_demo"] if args.mode == "DEMO_NON_OFFICIAL" else rep["ready_for_official_campaign"]
        return 0 if ok else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
