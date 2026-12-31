"""CLI entry point for ACTN (`amde-actn` and `python -m amde_actn`).

Zero eager heavy-ML imports, zero automatic uploads, meaningful exit codes:
  0 = PASSED / valid
  1 = FAILED / PARTIAL / validation or runtime error
  2 = CLI usage error
  130 = CANCELLED
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from amde_actn import BENCHMARK_SUITE_VERSION, SCHEMA_VERSION, __version__
from amde_actn.constants import DEFAULT_MAX_THREADS, DEFAULT_QUICK_TEST_BUDGET_S, DEFAULT_TASK_TIME_BUDGET_S
from amde_actn.maintainer import (
    compare_reports,
    export_repro_config,
    inspect_report,
    summarize_reports,
    validate_report,
    verify_by_rerun,
)
from amde_actn.runner import detect_amde_version, run_suite
from amde_actn.sanitize import build_sharing_preview, resolve_safe_path, sanitize_report, write_json_atomic
from amde_actn.schema import load_report_file
from amde_actn.tasks import SUITE_DEFINITIONS, list_suites


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json or not isinstance(payload, dict):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    for k, v in payload.items():
        if isinstance(v, (dict, list)):
            print(f"{k}: {json.dumps(v, sort_keys=True)}")
        else:
            print(f"{k}: {v}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="amde-actn",
        description="AMDE Community Testing Network (ACTN) — local-first, offline-capable testing & benchmarking runner.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_info = sub.add_parser("info", help="Show ACTN runner, schema, and AMDE versions (zero heavy imports).")
    sp_info.add_argument("--json", action="store_true", help="Emit JSON output (default).")

    sp_qt = sub.add_parser("quick-test", help="Run offline lightweight Quick Test suite.")
    sp_qt.add_argument("--output", type=str, default=None, help="Write sanitized JSON report to path.")
    sp_qt.add_argument("--time-budget-s", type=float, default=DEFAULT_QUICK_TEST_BUDGET_S, help="Per-task budget (seconds).")
    sp_qt.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS, help="Requested max worker threads.")
    sp_qt.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    sp_qt.add_argument("--json", action="store_true", help="Emit full JSON report to stdout.")

    sp_bm = sub.add_parser("benchmark", help="List or execute standardized offline benchmark suites.")
    bm_sub = sp_bm.add_subparsers(dest="bm_cmd", required=True)

    sp_bl = bm_sub.add_parser("list", help="List registered suites and versioned allowlisted tasks.")
    sp_bl.add_argument("--suite", choices=sorted(SUITE_DEFINITIONS), default=None, help="Filter to one suite.")
    sp_bl.add_argument("--json", action="store_true", help="Emit JSON output.")

    sp_br = bm_sub.add_parser("run", help="Run an allowlisted offline benchmark suite.")
    sp_br.add_argument("suite", choices=sorted(SUITE_DEFINITIONS), help="Registered suite name.")
    sp_br.add_argument("--task", dest="tasks", action="append", default=None, help="Optional allowlisted task ID filter (repeatable).")
    sp_br.add_argument("--output", type=str, default=None, help="Write sanitized JSON report to path.")
    sp_br.add_argument("--time-budget-s", type=float, default=DEFAULT_TASK_TIME_BUDGET_S, help="Per-task budget (seconds).")
    sp_br.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS, help="Requested max worker threads.")
    sp_br.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    sp_br.add_argument("--json", action="store_true", help="Emit full JSON report to stdout.")

    sp_rep = sub.add_parser("report", help="Inspect, validate, sanitize, summarize, compare, or rerun reports locally.")
    rep_sub = sp_rep.add_subparsers(dest="rep_cmd", required=True)

    sp_ri = rep_sub.add_parser("inspect", help="Inspect report metadata, status, and schema result.")
    sp_ri.add_argument("file", type=str)
    sp_ri.add_argument("--json", action="store_true")

    sp_rv = rep_sub.add_parser("validate", help="Validate report strictly against schema v1.0.0 and consistency rules.")
    sp_rv.add_argument("file", type=str)
    sp_rv.add_argument("--json", action="store_true")

    sp_rs = rep_sub.add_parser("sanitize", help="Sanitize sensitive paths/tokens and preview before optional export.")
    sp_rs.add_argument("file", type=str)
    sp_rs.add_argument("--output", type=str, default=None, help="Destination path for sanitized JSON export.")
    sp_rs.add_argument("--preview", action="store_true", help="Display exact sanitized sharing preview and redactions.")
    sp_rs.add_argument("--confirm-local-export", action="store_true", help="Explicit confirmation to write sanitized export file.")

    sp_rm = rep_sub.add_parser("summarize", help="Summarize valid local reports in a directory (no tester rankings).")
    sp_rm.add_argument("directory", type=str)
    sp_rm.add_argument("--json", action="store_true")

    sp_rc = rep_sub.add_parser("compare", help="Compare two validated reports for regressions or drift.")
    sp_rc.add_argument("file_a", type=str)
    sp_rc.add_argument("file_b", type=str)
    sp_rc.add_argument("--json", action="store_true")

    sp_re = rep_sub.add_parser("export-repro", help="Export minimal sanitized reproduction configuration.")
    sp_re.add_argument("file", type=str)
    sp_re.add_argument("--output", type=str, required=True)

    sp_rr = rep_sub.add_parser("verify-rerun", help="Independently rerun allowlisted tasks to verify a report.")
    sp_rr.add_argument("file", type=str)
    sp_rr.add_argument("--task", dest="tasks", action="append", default=None)
    sp_rr.add_argument("--output", type=str, default=None)
    sp_rr.add_argument(
        "--time-budget-s",
        type=float,
        default=None,
        help="Per-task budget override (seconds). Defaults to report reproducibility_metadata.time_budget_s, or the suite default for legacy reports.",
    )
    sp_rr.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS)
    sp_rr.add_argument("--json", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "info":
            _emit(
                {
                    "actn_runner_version": __version__,
                    "schema_version": SCHEMA_VERSION,
                    "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
                    "amde_version": detect_amde_version(),
                    "offline_only": True,
                    "automatic_upload": False,
                    "coordinator_deployed": False,
                },
                as_json=True,
            )
            return 0

        if args.command == "quick-test":
            out = Path(args.output) if args.output else None
            progress = None if args.json else (lambda msg: print(msg, file=sys.stderr))
            rep = run_suite(
                "quick_test",
                time_budget_s=args.time_budget_s,
                max_threads=args.max_threads,
                seed_override=args.seed,
                output_path=out,
                progress_cb=progress,
                install_sigint_handler=True,
            )
            if args.json:
                _emit(rep, as_json=True)
            else:
                _emit(
                    {
                        "run_id": rep["run_id"],
                        "execution_status": rep["execution_status"],
                        "verification_status": rep["verification_status"],
                        "duration_s": rep["duration"],
                        "tasks_passed": sum(1 for r in rep["task_results"] if r["status"] == "PASSED"),
                        "tasks_total": len(rep["task_results"]),
                        "output": str(out) if out else "(not written; pass --output PATH)",
                        "automatic_upload": False,
                    },
                    as_json=False,
                )
            any_cancelled = any(r["status"] == "CANCELLED" for r in rep["task_results"])
            any_failed = any(r["status"] == "FAILED" for r in rep["task_results"])
            return 130 if (rep["execution_status"] == "CANCELLED" or (any_cancelled and not any_failed)) else (0 if rep["execution_status"] == "PASSED" else 1)

        if args.command == "benchmark":
            if args.bm_cmd == "list":
                suites = list_suites()
                if args.suite:
                    suites = [s for s in suites if s["suite"] == args.suite]
                _emit({"suites": suites, "benchmark_suite_version": BENCHMARK_SUITE_VERSION}, as_json=True)
                return 0
            out = Path(args.output) if args.output else None
            progress = None if args.json else (lambda msg: print(msg, file=sys.stderr))
            rep = run_suite(
                args.suite,
                task_ids=args.tasks,
                time_budget_s=args.time_budget_s,
                max_threads=args.max_threads,
                seed_override=args.seed,
                output_path=out,
                progress_cb=progress,
                install_sigint_handler=True,
            )
            if args.json:
                _emit(rep, as_json=True)
            else:
                _emit(
                    {
                        "run_id": rep["run_id"],
                        "benchmark_suite": rep["benchmark_suite"],
                        "execution_status": rep["execution_status"],
                        "verification_status": rep["verification_status"],
                        "duration_s": rep["duration"],
                        "tasks_passed": sum(1 for r in rep["task_results"] if r["status"] == "PASSED"),
                        "tasks_total": len(rep["task_results"]),
                        "output": str(out) if out else "(not written; pass --output PATH)",
                        "automatic_upload": False,
                    },
                    as_json=False,
                )
            any_cancelled = any(r["status"] == "CANCELLED" for r in rep["task_results"])
            any_failed = any(r["status"] == "FAILED" for r in rep["task_results"])
            return 130 if (rep["execution_status"] == "CANCELLED" or (any_cancelled and not any_failed)) else (0 if rep["execution_status"] == "PASSED" else 1)

        if args.command == "report":
            if args.rep_cmd == "inspect":
                res = inspect_report(args.file)
                _emit(res, as_json=True)
                return 0 if res["valid"] else 1
            if args.rep_cmd == "validate":
                res = validate_report(args.file)
                _emit(res, as_json=True)
                return 0 if res["valid"] else 1
            if args.rep_cmd == "sanitize":
                raw = load_report_file(args.file)
                if args.preview or not args.output:
                    prev = build_sharing_preview(raw)
                    _emit(prev, as_json=True)
                    if args.output and not args.confirm_local_export:
                        return 0
                if args.output:
                    if not args.confirm_local_export:
                        print("Refusing export without --confirm-local-export (review --preview first).", file=sys.stderr)
                        return 1
                    cleaned, audit = sanitize_report(raw)
                    nbytes = write_json_atomic(resolve_safe_path(args.output), cleaned)
                    _emit({"exported": str(args.output), "bytes": nbytes, "redactions_count": len(audit)}, as_json=True)
                return 0
            if args.rep_cmd == "summarize":
                _emit(summarize_reports(args.directory), as_json=True)
                return 0
            if args.rep_cmd == "compare":
                _emit(compare_reports(args.file_a, args.file_b), as_json=True)
                return 0
            if args.rep_cmd == "export-repro":
                _emit(export_repro_config(args.file, args.output), as_json=True)
                return 0
            if args.rep_cmd == "verify-rerun":
                out = Path(args.output) if args.output else None
                res = verify_by_rerun(
                    args.file,
                    task_ids=args.tasks,
                    output_path=out,
                    time_budget_s=args.time_budget_s,
                    max_threads=args.max_threads,
                )
                _emit(res, as_json=True)
                return 0 if res["verification_status"] == "REPRODUCED" else 1
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    return 2
