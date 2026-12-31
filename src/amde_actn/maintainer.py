"""Local maintainer inspection, trust validation, aggregation, comparison, and selective rerun tools."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from amde_actn.runner import run_suite
from amde_actn.sanitize import compute_report_digest, resolve_safe_path, write_json_atomic
from amde_actn.schema import load_report_file, validate_report_dict
from amde_actn.tasks import TASK_REGISTRY


def inspect_report(path: str | Path) -> dict[str, Any]:
    report = load_report_file(path)
    valid, errors, warnings = validate_report_dict(report)
    status_counts: dict[str, int] = defaultdict(int)
    for tr in report.get("task_results", []):
        if isinstance(tr, dict):
            status_counts[str(tr.get("status", "UNKNOWN"))] += 1
    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "schema_version": report.get("schema_version"),
        "actn_runner_version": report.get("actn_runner_version"),
        "amde_version": report.get("amde_version"),
        "benchmark_suite": report.get("benchmark_suite"),
        "run_id": report.get("run_id"),
        "execution_status": report.get("execution_status"),
        "verification_status": report.get("verification_status"),
        "duration_s": report.get("duration"),
        "task_status_counts": dict(sorted(status_counts.items())),
        "failure_count": len(report.get("failure_details", [])),
        "digest_sha256": compute_report_digest(report) if valid else None,
        "trust_note": "Schema validation checks structure only; independent reproduction requires verify-rerun.",
    }


def validate_report(path: str | Path) -> dict[str, Any]:
    report = load_report_file(path)
    valid, errors, warnings = validate_report_dict(report)
    recommendation = "SCHEMA_VALIDATED" if valid else "QUARANTINED"
    if any("Digest mismatch" in w for w in warnings):
        recommendation = "UNVERIFIED"
    if any("REPRODUCED requires" in e or "out of [0, 1]" in e for e in errors):
        recommendation = "QUARANTINED"
    return {
        "valid": valid,
        "recommended_verification_status": recommendation,
        "claimed_verification_status": report.get("verification_status"),
        "errors": errors,
        "warnings": warnings,
    }


def summarize_reports(directory: str | Path) -> dict[str, Any]:
    """Summarize multiple local reports without creating public tester rankings."""
    safe_dir = resolve_safe_path(directory, must_exist=True)
    if not safe_dir.is_dir():
        raise ValueError(f"Not a directory: {safe_dir}")
    json_files = sorted(p for p in safe_dir.iterdir() if p.is_file() and p.suffix == ".json" and not p.is_symlink())
    seen_digests: set[str] = set()
    valid_count = 0
    invalid_files: list[dict[str, Any]] = []
    duplicate_files: list[str] = []
    failures_by_task: dict[str, int] = defaultdict(int)
    failures_by_version: dict[str, int] = defaultdict(int)
    status_by_version: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    categories_seen: dict[str, int] = defaultdict(int)

    for jf in json_files:
        try:
            report = load_report_file(jf)
        except Exception as exc:
            invalid_files.append({"file": jf.name, "reason": str(exc)})
            continue
        ok, errs, _warns = validate_report_dict(report)
        if not ok:
            invalid_files.append({"file": jf.name, "errors": errs})
            continue
        digest = compute_report_digest(report)
        if digest in seen_digests:
            duplicate_files.append(jf.name)
            continue
        seen_digests.add(digest)
        valid_count += 1
        amde_ver = str(report.get("amde_version", "unknown"))
        exec_st = str(report.get("execution_status", "UNKNOWN"))
        status_by_version[amde_ver][exec_st] += 1
        for tr in report.get("task_results", []):
            if isinstance(tr, dict):
                categories_seen[str(tr.get("category", "unknown"))] += 1
        for fd in report.get("failure_details", []):
            if isinstance(fd, dict):
                failures_by_task[str(fd.get("task_id", "unknown"))] += 1
                failures_by_version[amde_ver] += 1

    return {
        "files_scanned": len(json_files),
        "valid_unique_reports": valid_count,
        "duplicate_reports_skipped": duplicate_files,
        "invalid_reports": invalid_files,
        "status_by_amde_version": {k: dict(sorted(v.items())) for k, v in sorted(status_by_version.items())},
        "failures_by_task": dict(sorted(failures_by_task.items())),
        "failures_by_amde_version": dict(sorted(failures_by_version.items())),
        "task_observations_by_category": dict(sorted(categories_seen.items())),
        "ranking_policy": "DISABLED — ACTN summarizes engineering defects and reproducibility, not tester volume.",
    }


def compare_reports(path_a: str | Path, path_b: str | Path, *, rel_tol: float = 0.01) -> dict[str, Any]:
    rep_a = load_report_file(path_a)
    rep_b = load_report_file(path_b)
    ok_a, errs_a, _ = validate_report_dict(rep_a)
    ok_b, errs_b, _ = validate_report_dict(rep_b)
    if not (ok_a and ok_b):
        raise ValueError(f"Both reports must pass schema validation (a_errors={errs_a}, b_errors={errs_b})")

    map_a = {r["task_id"]: r for r in rep_a["task_results"]}
    map_b = {r["task_id"]: r for r in rep_b["task_results"]}
    shared = sorted(set(map_a) & set(map_b))
    diffs: list[dict[str, Any]] = []
    for tid in shared:
        ra, rb = map_a[tid], map_b[tid]
        status_changed = ra["status"] != rb["status"]
        metric_diffs: dict[str, dict[str, Any]] = {}
        for mk in sorted(set(ra["metrics"]) & set(rb["metrics"])):
            va, vb = ra["metrics"][mk], rb["metrics"][mk]
            if isinstance(va, (int, float)) and not isinstance(va, bool) and isinstance(vb, (int, float)) and not isinstance(vb, bool):
                if va != vb:
                    denom = max(abs(float(va)), 1e-12)
                    rel = abs(float(vb) - float(va)) / denom
                    metric_diffs[mk] = {"a": va, "b": vb, "abs_diff": round(float(vb) - float(va), 6), "exceeds_tol": rel > rel_tol}
            elif va != vb:
                metric_diffs[mk] = {"a": va, "b": vb, "exceeds_tol": True}
        dur_a, dur_b = float(ra["duration_s"]), float(rb["duration_s"])
        dur_ratio = round(dur_b / dur_a, 3) if dur_a > 0 else None
        if status_changed or metric_diffs or (dur_ratio is not None and dur_ratio > 2.0):
            diffs.append({
                "task_id": tid,
                "status_a": ra["status"],
                "status_b": rb["status"],
                "duration_ratio_b_over_a": dur_ratio,
                "metric_diffs": metric_diffs,
            })
    return {
        "run_a": rep_a["run_id"],
        "run_b": rep_b["run_id"],
        "amde_version_a": rep_a["amde_version"],
        "amde_version_b": rep_b["amde_version"],
        "shared_tasks": len(shared),
        "only_in_a": sorted(set(map_a) - set(map_b)),
        "only_in_b": sorted(set(map_b) - set(map_a)),
        "differences": diffs,
    }


def export_repro_config(path: str | Path, out_path: str | Path) -> dict[str, Any]:
    """Export a minimal sanitized reproduction recipe (allowlisted tasks only, zero paths/secrets)."""
    rep = load_report_file(path)
    ok, errs, _ = validate_report_dict(rep)
    if not ok:
        raise ValueError(f"Cannot export repro config from invalid report: {errs}")
    tids = [r["task_id"] for r in rep["task_results"] if r["task_id"] in TASK_REGISTRY]
    payload = {
        "schema_version": rep["schema_version"],
        "source_run_id": rep["run_id"],
        "amde_version": rep["amde_version"],
        "benchmark_suite": rep["benchmark_suite"],
        "benchmark_suite_version": rep["benchmark_suite_version"],
        "seed": rep["reproducibility_metadata"].get("seed"),
        "allowlisted_task_ids": tids,
        "environment_summary": {
            "os_family": rep["environment"].get("os_family"),
            "python_version": rep["environment"].get("python_version"),
            "architecture": rep["environment"].get("architecture"),
            "cpu_count_logical": rep["environment"].get("cpu_count_logical"),
        },
        "repro_command": f"amde-actn benchmark run {rep['benchmark_suite']}" + (
            "".join(f" --task {tid}" for tid in tids) if tids else ""
        ),
    }
    write_json_atomic(resolve_safe_path(out_path), payload)
    return payload


def verify_by_rerun(
    path: str | Path,
    *,
    task_ids: list[str] | None = None,
    output_path: Path | None = None,
    time_budget_s: float = 10.0,
    max_threads: int = 2,
) -> dict[str, Any]:
    """Selectively rerun allowlisted tasks from a report to independently verify claims.

    Marks `REPRODUCED` ONLY when the actual rerun executes and matches statuses and
    deterministic metrics within explicit tolerance.
    """
    claimed = load_report_file(path)
    ok, errs, _ = validate_report_dict(claimed)
    if not ok:
        return {
            "verification_status": "QUARANTINED",
            "explanation": f"Claimed report failed schema validation: {errs}",
            "mismatches": errs,
        }
    claimed_tasks = [r for r in claimed["task_results"] if (not task_ids or r["task_id"] in task_ids)]
    if not claimed_tasks:
        raise ValueError("No matching tasks found for selective rerun")
    for ct in claimed_tasks:
        if ct["task_id"] not in TASK_REGISTRY:
            return {
                "verification_status": "QUARANTINED",
                "explanation": f"Task {ct['task_id']!r} is not in allowlisted TASK_REGISTRY",
                "mismatches": [ct["task_id"]],
            }

    selected_ids = [ct["task_id"] for ct in claimed_tasks]
    rerun = run_suite(
        claimed["benchmark_suite"],
        task_ids=selected_ids,
        time_budget_s=time_budget_s,
        max_threads=max_threads,
        seed_override=claimed["reproducibility_metadata"].get("seed"),
    )
    rerun_map = {r["task_id"]: r for r in rerun["task_results"]}
    mismatches: list[str] = []
    for ct in claimed_tasks:
        rr = rerun_map.get(ct["task_id"])
        if rr is None:
            mismatches.append(f"{ct['task_id']}: missing in rerun")
            continue
        if rr["status"] != ct["status"]:
            mismatches.append(f"{ct['task_id']}: status claimed={ct['status']} rerun={rr['status']}")
            continue
        for mk in ("accuracy", "roc_auc", "exact_match", "supported"):
            if mk in ct["metrics"] and mk in rr["metrics"]:
                cv, rv = ct["metrics"][mk], rr["metrics"][mk]
                if isinstance(cv, (int, float)) and not isinstance(cv, bool) and isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    if abs(float(cv) - float(rv)) > 0.05:
                        mismatches.append(f"{ct['task_id']}.{mk}: claimed={cv} rerun={rv} (>0.05 tol)")
                elif cv != rv:
                    mismatches.append(f"{ct['task_id']}.{mk}: claimed={cv!r} rerun={rv!r}")

    status = "REPRODUCED" if not mismatches else "UNVERIFIED"
    explanation = (
        f"Selective independent rerun matched {len(claimed_tasks)}/{len(claimed_tasks)} task(s)."
        if not mismatches
        else f"Independent rerun found {len(mismatches)} discrepancy/discrepancies."
    )
    result = {
        "verification_status": status,
        "rerun_id": rerun["run_id"],
        "claimed_run_id": claimed["run_id"],
        "tasks_rerun": selected_ids,
        "matched_digest": rerun["reproducibility_metadata"]["report_digest_sha256"],
        "mismatches": mismatches,
        "explanation": explanation,
    }
    if output_path is not None:
        from amde_actn.sanitize import write_json_atomic as _wja

        _wja(output_path, result)
    return result
