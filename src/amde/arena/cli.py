"""Unified CLI entrypoint (`amde-arena`) for AMDE Championship Arena."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .artifacts.hashing import safe_json_dumps, safe_json_loads, write_rfc8259_json
from .artifacts.schema import validate_submission_file
from .artifacts.verifier import verify_run_bundle
from .championships.automl import AutoMLChampionshipConfig, merge_automl_shards, run_automl_championship
from .championships.discovery import DiscoveryChampionshipConfig, run_discovery_championship
from .championships.novelty import (
    NoveltyChampionshipConfig,
    reproduce_candidate_artifact,
    run_novelty_championship,
)
from .config import ArenaRunConfig, load_structured_file
from .datasets.registry import build_pinned_external_suite_specs, build_smoke_automl_suite
from .datasets.staging import stage_qualification_datasets
from .leaderboard.builder import build_arena_leaderboard
from .leaderboard.exporters import export_leaderboard_bundle
from .leaderboard.history import append_leaderboard_history
from .manifests import build_doctor_report
from .protocol import (
    ARENA_PROTOCOL_VERSION,
    CHAMPIONSHIP_SPECS,
    BudgetProtocol,
    ChampionshipType,
    HardwareTrack,
    RunOfficiality,
    TrackScope,
)
from .registry import EntrantRegistry
from .reporting.html import render_run_html_report
from .reporting.markdown import render_run_markdown_report
from .reporting.tables import write_standings_csv
from .runners.calibration import WINDOWS_P2000_LOCAL_REFERENCE, calibrate_planner_thresholds
from .runners.container_runner import run_container_security_self_test
from .. import __version__


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(safe_json_dumps(payload, indent=2))
        return
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                print(f"{k}: {safe_json_dumps(v)}")
            else:
                print(f"{k}: {v}")
    else:
        print(str(payload))


def _parse_seeds(raw: Sequence[int] | str | None, default: tuple[int, ...] = (11, 23)) -> tuple[int, ...]:
    if raw is None:
        return default
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return tuple(int(p) for p in parts) if parts else default
    return tuple(int(x) for x in raw) if raw else default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amde-arena",
        description=f"AMDE Championship Arena CLI (Protocol {ARENA_PROTOCOL_VERSION})",
        epilog="Quickstart: `amde-arena doctor --json`, `amde-arena entrants list`, `amde-arena run automl --suite smoke`",
    )
    parser.add_argument("--version", action="version", version=f"amde-arena {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect runtime, dependencies, Docker sandbox, and registered entrants.")
    p_doc.add_argument("--results-root", default="results/arena")
    p_doc.add_argument("--json", action="store_true")

    # championships list
    p_ch = sub.add_parser("championships", help="Championship track inspection.")
    p_ch_sub = p_ch.add_subparsers(dest="subcommand", required=True)
    p_ch_list = p_ch_sub.add_parser("list", help="List the three separated championships and protocol specs.")
    p_ch_list.add_argument("--json", action="store_true")

    # entrants list
    p_en = sub.add_parser("entrants", help="Inspect registered entrants across championships.")
    p_en_sub = p_en.add_subparsers(dest="subcommand", required=True)
    p_en_list = p_en_sub.add_parser("list", help="List registered entrants and live runtime availability.")
    p_en_list.add_argument("--championship", choices=("all", "automl", "discovery", "novelty"), default="all")
    p_en_list.add_argument("--json", action="store_true")

    # dataset validate
    p_ds = sub.add_parser("dataset", help="Dataset suite & leakage config validation.")
    p_ds_sub = p_ds.add_subparsers(dest="subcommand", required=True)
    p_ds_val = p_ds_sub.add_parser("validate", help="Validate a benchmark suite config or built-in smoke suite.")
    p_ds_val.add_argument("--config", default=None, help="Path to YAML/JSON suite or run config.")
    p_ds_val.add_argument("--suite", choices=("smoke", "external_catalog"), default="smoke")
    p_ds_val.add_argument("--json", action="store_true")

    p_ds_stage = p_ds_sub.add_parser("stage", help="Download and freeze pinned OpenML qualification tasks to SHA-256 NPZ.")
    p_ds_stage.add_argument("--output-dir", required=True)
    p_ds_stage.add_argument("--json", action="store_true")

    # security-self-test
    p_sec = sub.add_parser("security-self-test", help="Probe container/runtime isolation invariants.")
    p_sec.add_argument("--json", action="store_true")

    # submission validate
    p_subm = sub.add_parser("submission", help="Validate competitor submission metadata & schema.")
    p_subm_sub = p_subm.add_subparsers(dest="subcommand", required=True)
    p_subm_val = p_subm_sub.add_parser("validate", help="Validate a YAML/JSON submission file.")
    p_subm_val.add_argument("--file", required=True)
    p_subm_val.add_argument("--json", action="store_true")

    # run {automl, discovery, novelty}
    p_run = sub.add_parser("run", help="Run a championship evaluation.")
    p_run_sub = p_run.add_subparsers(dest="championship", required=True)

    p_run_auto = p_run_sub.add_parser("automl", help="Run Championship 01 (AutoML Championship).")
    p_run_auto.add_argument("--suite", default="smoke", choices=("smoke", "openml_curated", "tabarena_subset", "amlb_subset", "staged"))
    p_run_auto.add_argument("--staged-dir", default=None, help="Offline pre-staged dataset directory containing dataset_manifest.json.")
    p_run_auto.add_argument("--track", default="all", choices=("iid", "beyond_iid", "all"))
    p_run_auto.add_argument(
        "--budget-protocol",
        default=BudgetProtocol.EVALUATION_BUDGET.value,
        choices=tuple(b.value for b in BudgetProtocol),
    )
    p_run_auto.add_argument(
        "--hardware-track",
        default=HardwareTrack.CPU_ONLY.value,
        choices=tuple(h.value for h in HardwareTrack),
    )
    p_run_auto.add_argument(
        "--officiality",
        default=RunOfficiality.SMOKE_NON_OFFICIAL.value,
        choices=tuple(o.value for o in RunOfficiality),
    )
    p_run_auto.add_argument("--seeds", nargs="+", type=int, default=None)
    p_run_auto.add_argument("--seed-shard", type=int, default=None, help="Run a single seed shard for parallel CI jobs.")
    p_run_auto.add_argument("--max-evals", type=int, default=8)
    p_run_auto.add_argument("--time-budget", type=float, default=10.0)
    p_run_auto.add_argument("--max-workers", type=int, default=1)
    p_run_auto.add_argument("--blas-threads", type=int, default=1)
    p_run_auto.add_argument("--entrants", nargs="+", default=None)
    p_run_auto.add_argument("--reference-entrant", default="lightgbm_model")
    p_run_auto.add_argument("--max-datasets", type=int, default=None)
    p_run_auto.add_argument("--output-root", default="results/arena/community")
    p_run_auto.add_argument("--run-id", default=None)
    p_run_auto.add_argument("--json", action="store_true")

    # merge-shards
    p_merge = sub.add_parser("merge-shards", help="Merge parallel sharded AutoML bundles into one immutable bundle.")
    p_merge.add_argument("--shard-dirs", nargs="+", required=True)
    p_merge.add_argument("--output-root", required=True)
    p_merge.add_argument("--run-id", required=True)
    p_merge.add_argument(
        "--officiality",
        default=None,
        choices=tuple(o.value for o in RunOfficiality),
    )
    p_merge.add_argument("--reference-entrant", default="lightgbm_model")
    p_merge.add_argument("--json", action="store_true")

    p_run_disc = p_run_sub.add_parser("discovery", help="Run Championship 02 (Discovery Championship).")
    p_run_disc.add_argument("--suite", default="smoke", choices=("smoke", "full_v6"))
    p_run_disc.add_argument(
        "--budget-protocol",
        default=BudgetProtocol.SAMPLE_EFFICIENCY.value,
        choices=tuple(b.value for b in BudgetProtocol),
    )
    p_run_disc.add_argument(
        "--officiality",
        default=RunOfficiality.SMOKE_NON_OFFICIAL.value,
        choices=tuple(o.value for o in RunOfficiality),
    )
    p_run_disc.add_argument("--seeds", nargs="+", type=int, default=None)
    p_run_disc.add_argument("--search-budget", type=int, default=8)
    p_run_disc.add_argument("--time-budget", type=float, default=20.0)
    p_run_disc.add_argument("--blas-threads", type=int, default=1)
    p_run_disc.add_argument("--entrants", nargs="+", default=None)
    p_run_disc.add_argument("--output-root", default="results/arena/community")
    p_run_disc.add_argument("--run-id", default=None)
    p_run_disc.add_argument("--json", action="store_true")

    p_run_nov = p_run_sub.add_parser("novelty", help="Run Championship 03 (Novelty & Generalization Championship).")
    p_run_nov.add_argument("--suite", default="smoke", choices=("smoke", "full_v6"))
    p_run_nov.add_argument("--from-discovery-bundle", default=None, help="Directory or results.json from Championship 02.")
    p_run_nov.add_argument(
        "--officiality",
        default=RunOfficiality.SMOKE_NON_OFFICIAL.value,
        choices=tuple(o.value for o in RunOfficiality),
    )
    p_run_nov.add_argument("--seeds", nargs="+", type=int, default=None)
    p_run_nov.add_argument("--blas-threads", type=int, default=1)
    p_run_nov.add_argument("--run-adversarial", action="store_true")
    p_run_nov.add_argument("--verify-subprocess-repro", action="store_true")
    p_run_nov.add_argument("--output-root", default="results/arena/community")
    p_run_nov.add_argument("--run-id", default=None)
    p_run_nov.add_argument("--json", action="store_true")

    # verify
    p_ver = sub.add_parser("verify", help="Verify cryptographic hashes & RFC 8259 validity of a run bundle.")
    p_ver.add_argument("--run-dir", required=True)
    p_ver.add_argument("--json", action="store_true")

    # reproduce
    p_rep_art = sub.add_parser("reproduce", help="Deterministically re-execute a candidate artifact or bundle.")
    p_rep_art.add_argument("--artifact", required=True, help="Path to artifact JSON or Discovery/Novelty bundle directory.")
    p_rep_art.add_argument("--artifact-id", default=None)
    p_rep_art.add_argument("--seed", type=int, default=11)
    p_rep_art.add_argument("--suite", default="smoke", choices=("smoke", "full_v6"))
    p_rep_art.add_argument("--json", action="store_true")

    # report
    p_rep = sub.add_parser("report", help="Generate Markdown/HTML/CSV reports from a verified run bundle.")
    p_rep.add_argument("--run-dir", required=True)
    p_rep.add_argument("--format", default="all", choices=("markdown", "html", "csv", "all"))
    p_rep.add_argument("--out-dir", default="reports/arena")
    p_rep.add_argument("--json", action="store_true")

    # leaderboard build
    p_lb = sub.add_parser("leaderboard", help="Build strictly verified leaderboards (official vs non-official separated).")
    p_lb_sub = p_lb.add_subparsers(dest="subcommand", required=True)
    p_lb_b = p_lb_sub.add_parser("build", help="Aggregate verified bundles into JSON and CSV leaderboard outputs.")
    p_lb_b.add_argument("--championship", default="all", choices=("all", "automl", "discovery", "novelty"))
    p_lb_b.add_argument("--results-root", default="results/arena")
    p_lb_b.add_argument("--out-json", default="web/data/arena_leaderboard.json")
    p_lb_b.add_argument("--out-csv", default="reports/arena/arena_leaderboard.csv")
    p_lb_b.add_argument("--history-jsonl", default=None)
    p_lb_b.add_argument("--json", action="store_true")

    # calibrate-planner
    p_cal = sub.add_parser("calibrate-planner", help="Run repeatable hardware planner calibration on the local host.")
    p_cal.add_argument("--trials", type=int, default=3)
    p_cal.add_argument("--steps", type=int, default=20)
    p_cal.add_argument("--seed", type=int, default=11)
    p_cal.add_argument("--include-reference", action="store_true")
    p_cal.add_argument("--json", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False))

    if args.command == "doctor":
        payload = build_doctor_report(results_root=args.results_root)
        _emit(payload, as_json=as_json)
        return 0

    if args.command == "championships" and args.subcommand == "list":
        payload = {
            "protocol_version": ARENA_PROTOCOL_VERSION,
            "championships": [spec.to_dict() for spec in CHAMPIONSHIP_SPECS.values()],
        }
        _emit(payload, as_json=as_json)
        return 0

    if args.command == "entrants" and args.subcommand == "list":
        reg = EntrantRegistry()
        champ_filter = None if args.championship == "all" else ChampionshipType(args.championship)
        statuses = reg.list_entrants(championship=champ_filter)
        _emit(
            {
                "protocol_version": ARENA_PROTOCOL_VERSION,
                "championship": args.championship,
                "count": len(statuses),
                "entrants": statuses,
            },
            as_json=as_json,
        )
        return 0

    if args.command == "dataset" and args.subcommand == "stage":
        manifest_path = stage_qualification_datasets(Path(args.output_dir))
        _emit({"staged": True, "manifest_path": str(manifest_path)}, as_json=as_json)
        return 0

    if args.command == "security-self-test":
        sec = run_container_security_self_test()
        _emit(sec, as_json=as_json)
        return 0 if sec.get("all_passed") else 2

    if args.command == "dataset" and args.subcommand == "validate":
        if args.config:
            loaded = load_structured_file(args.config)
            run_cfg = ArenaRunConfig.from_mapping(loaded) if "championship" in loaded else None
            _emit(
                {
                    "valid": True,
                    "config_path": args.config,
                    "parsed_keys": sorted(loaded.keys()),
                    "parsed_run_config": run_cfg.championship.value if run_cfg else None,
                },
                as_json=as_json,
            )
            return 0
        if args.suite == "external_catalog":
            specs = build_pinned_external_suite_specs()
            _emit(
                {
                    "valid": True,
                    "suite": "external_catalog",
                    "suite_count": len(specs),
                    "suites": [
                        {
                            "suite_id": sid,
                            "source_repo": s["source_repo"],
                            "track_scope": s["track_scope"],
                            "license": s["license"],
                            "openml_task_ids": s["openml_task_ids"],
                            "requires_network": s["requires_network"],
                        }
                        for sid, s in specs.items()
                    ],
                },
                as_json=as_json,
            )
            return 0
        smoke = build_smoke_automl_suite()
        _emit(
            {
                "valid": True,
                "suite": "smoke",
                "dataset_count": len(smoke),
                "datasets": [ds.provenance.to_dict() for ds in smoke],
            },
            as_json=as_json,
        )
        return 0

    if args.command == "submission" and args.subcommand == "validate":
        res = validate_submission_file(args.file)
        _emit(
            {
                "file": args.file,
                "valid": res.valid,
                "errors": res.errors,
                "warnings": res.warnings,
            },
            as_json=as_json,
        )
        return 0 if res.valid else 2

    if args.command == "merge-shards":
        res = merge_automl_shards(
            [Path(p) for p in args.shard_dirs],
            output_root=Path(args.output_root),
            run_id=str(args.run_id),
            officiality=RunOfficiality(args.officiality) if args.officiality else None,
            reference_entrant=str(args.reference_entrant),
        )
        _emit(res, as_json=as_json)
        return 0

    if args.command == "run":
        if args.championship == "automl":
            cfg = AutoMLChampionshipConfig(
                suite=args.suite,
                staged_dir=Path(args.staged_dir) if args.staged_dir else None,
                track_scope=None if args.track == "all" else TrackScope(args.track),
                budget_protocol=BudgetProtocol(args.budget_protocol),
                hardware_track=HardwareTrack(args.hardware_track),
                officiality=RunOfficiality(args.officiality),
                seeds=_parse_seeds(args.seeds),
                seed_shard=args.seed_shard,
                time_budget_s=float(args.time_budget),
                max_evals=int(args.max_evals),
                max_workers=int(args.max_workers),
                blas_threads=int(args.blas_threads),
                entrants=tuple(args.entrants) if args.entrants else None,
                reference_entrant=str(args.reference_entrant),
                output_root=Path(args.output_root),
                run_id=args.run_id,
                max_datasets=args.max_datasets,
            )
            res = run_automl_championship(cfg)
            _emit(res, as_json=as_json)
            return 0

        if args.championship == "discovery":
            cfg = DiscoveryChampionshipConfig(
                suite=args.suite,
                budget_protocol=BudgetProtocol(args.budget_protocol),
                officiality=RunOfficiality(args.officiality),
                seeds=_parse_seeds(args.seeds),
                search_budget=int(args.search_budget),
                time_budget_s=float(args.time_budget),
                blas_threads=int(args.blas_threads),
                entrants=tuple(args.entrants) if args.entrants else None,
                output_root=Path(args.output_root),
                run_id=args.run_id,
            )
            res = run_discovery_championship(cfg)
            _emit(res, as_json=as_json)
            return 0

        if args.championship == "novelty":
            cfg = NoveltyChampionshipConfig(
                suite=args.suite,
                from_discovery_bundle=Path(args.from_discovery_bundle) if args.from_discovery_bundle else None,
                officiality=RunOfficiality(args.officiality),
                seeds=_parse_seeds(args.seeds),
                blas_threads=int(args.blas_threads),
                run_adversarial=bool(args.run_adversarial),
                verify_subprocess_repro=bool(args.verify_subprocess_repro),
                output_root=Path(args.output_root),
                run_id=args.run_id,
            )
            res = run_novelty_championship(cfg)
            _emit(res, as_json=as_json)
            return 0

    if args.command == "verify":
        ver = verify_run_bundle(args.run_dir)
        _emit(ver.to_dict(), as_json=as_json)
        return 0 if ver.passed else 2

    if args.command == "reproduce":
        rep = reproduce_candidate_artifact(
            args.artifact,
            artifact_id=args.artifact_id,
            seed=int(args.seed),
            suite=args.suite,
        )
        _emit(rep, as_json=as_json)
        return 0 if rep.get("deterministic_parity") else 2

    if args.command == "report":
        run_dir = Path(args.run_dir)
        ver = verify_run_bundle(run_dir)
        if not ver.passed:
            _emit({"error": "Run bundle failed verification", "verification": ver.to_dict()}, as_json=as_json)
            return 2
        results_payload = safe_json_loads((run_dir / "results.json").read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir) / run_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, str] = {}
        if args.format in ("markdown", "all"):
            md_path = out_dir / "report.md"
            md_path.write_text(render_run_markdown_report(results_payload), encoding="utf-8")
            written["markdown"] = str(md_path)
        if args.format in ("html", "all"):
            html_path = out_dir / "report.html"
            html_path.write_text(render_run_html_report(results_payload), encoding="utf-8")
            written["html"] = str(html_path)
        if args.format in ("csv", "all"):
            csv_path = write_standings_csv(results_payload, out_dir / "standings.csv")
            written["csv"] = str(csv_path)
        _emit({"run_id": ver.run_id, "verified": True, "written": written}, as_json=as_json)
        return 0

    if args.command == "leaderboard" and args.subcommand == "build":
        lb = build_arena_leaderboard(championship=args.championship, results_root=args.results_root)
        exported = export_leaderboard_bundle(
            lb,
            json_path=args.out_json,
            csv_path=args.out_csv,
        )
        if args.history_jsonl:
            hist = append_leaderboard_history(args.history_jsonl, lb)
            exported["history_jsonl"] = str(hist)
        _emit(
            {
                "protocol_version": lb["protocol_version"],
                "generated_utc": lb["generated_utc"],
                "verification_audit": lb["verification_audit"],
                "exported": exported,
                "official_statuses": {
                    k: v["status"] for k, v in lb["official_championships"].items()
                },
            },
            as_json=as_json,
        )
        return 0

    if args.command == "calibrate-planner":
        cal = calibrate_planner_thresholds(
            steps_per_trial=int(args.steps),
            trials=int(args.trials),
            seed=int(args.seed),
        )
        if args.include_reference:
            cal["user_supplied_local_reference"] = WINDOWS_P2000_LOCAL_REFERENCE
        _emit(cal, as_json=as_json)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
