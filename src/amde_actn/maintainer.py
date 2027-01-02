"""Local maintainer inspection, trust validation, aggregation, comparison, and selective rerun tools."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from amde_actn import BENCHMARK_SUITE_VERSION
from amde_actn.constants import DEFAULT_QUICK_TEST_BUDGET_S, DEFAULT_TASK_TIME_BUDGET_S
from amde_actn.runner import detect_amde_version, run_suite
from amde_actn.sanitize import compute_report_digest, resolve_safe_path, write_json_atomic
from amde_actn.schema import load_report_file, validate_report_dict
from amde_actn.tasks import (
    METRIC_COMPARISON_POLICY,
    SUITE_DEFINITIONS,
    TASK_REGISTRY,
    get_comparable_metric_spec,
)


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
    if any("REPRODUCED requires" in e or "out of [0, 1]" in e or "Duplicate task_id" in e for e in errors):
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
    json_files = sorted(p for p in safe_dir.iterdir() if p.suffix == ".json" and (p.is_file() or p.is_symlink()))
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
    tb_raw = rep.get("reproducibility_metadata", {}).get("time_budget_s")
    tb_val = (
        float(tb_raw)
        if isinstance(tb_raw, (int, float))
        and not isinstance(tb_raw, bool)
        and math.isfinite(float(tb_raw))
        and float(tb_raw) > 0.0
        else None
    )
    payload = {
        "schema_version": rep["schema_version"],
        "source_run_id": rep["run_id"],
        "amde_version": rep["amde_version"],
        "benchmark_suite": rep["benchmark_suite"],
        "benchmark_suite_version": rep["benchmark_suite_version"],
        "seed": rep["reproducibility_metadata"].get("seed"),
        "time_budget_s": tb_val,
        "allowlisted_task_ids": tids,
        "environment_summary": {
            "os_family": rep["environment"].get("os_family"),
            "python_version": rep["environment"].get("python_version"),
            "architecture": rep["environment"].get("architecture"),
            "cpu_count_logical": rep["environment"].get("cpu_count_logical"),
        },
        "repro_command": (
            f"amde-actn benchmark run {rep['benchmark_suite']}"
            + ("".join(f" --task {tid}" for tid in tids) if tids else "")
            + (f" --time-budget-s {tb_val:g}" if tb_val is not None else "")
        ),
    }
    write_json_atomic(Path(out_path), payload)
    return payload


def _normalize_comparable_value(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 6)
    return val


def compute_comparable_evidence_digest(
    *,
    suite: str,
    suite_version: str,
    amde_version: str,
    tasks_payload: list[dict[str, Any]],
    compared_keys_by_task: dict[str, list[str]],
) -> str:
    """Compute canonical SHA-256 over normalized comparable task evidence only.

    Excludes volatile `run_id`, timestamps, and hardware-dependent runtime/memory timings.
    """
    normalized_tasks: list[dict[str, Any]] = []
    for tr in sorted(tasks_payload, key=lambda r: str(r.get("task_id", ""))):
        tid = str(tr.get("task_id", ""))
        keys = sorted(compared_keys_by_task.get(tid, []))
        metrics_in = tr.get("metrics", {})
        comparable_metrics = {
            k: _normalize_comparable_value(metrics_in[k])
            for k in keys
            if isinstance(metrics_in, dict) and k in metrics_in
        }
        normalized_tasks.append({
            "task_id": tid,
            "task_version": tr.get("task_version"),
            "status": tr.get("status"),
            "seed": tr.get("seed"),
            "comparable_metrics": comparable_metrics,
        })
    envelope = {
        "suite": suite,
        "suite_version": suite_version,
        "amde_version": amde_version,
        "tasks": normalized_tasks,
    }
    raw = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compare_metric_value(key: str, claimed: Any, rerun: Any) -> tuple[bool, str | None]:
    policy = METRIC_COMPARISON_POLICY.get(key, {"mode": "exact"})
    mode = policy["mode"]
    if mode == "non_comparable":
        return True, None
    if mode == "exact":
        if type(claimed) is bool or type(rerun) is bool:
            ok = (type(claimed) is type(rerun)) and (claimed == rerun)
        else:
            ok = claimed == rerun
        return ok, (None if ok else f"exact mismatch claimed={claimed!r} rerun={rerun!r}")
    # Tolerance mode
    if claimed is None and rerun is None:
        return True, None
    if (
        isinstance(claimed, bool)
        or isinstance(rerun, bool)
        or not isinstance(claimed, (int, float))
        or not isinstance(rerun, (int, float))
        or not math.isfinite(float(claimed))
        or not math.isfinite(float(rerun))
    ):
        return False, f"type/finiteness mismatch claimed={claimed!r} rerun={rerun!r}"
    abs_tol = float(policy.get("abs_tol", 0.0))
    rel_tol = float(policy.get("rel_tol", 0.0))
    cv, rv = float(claimed), float(rerun)
    bound = max(abs_tol, rel_tol * max(abs(cv), abs(rv), 1e-12))
    diff = abs(cv - rv)
    if diff <= bound:
        return True, None
    return False, f"claimed={cv} rerun={rv} diff={diff:.6g} > tol={bound:.6g}"


def _resolve_rerun_time_budget(
    claimed: dict[str, Any],
    suite: str,
    override: float | None,
) -> tuple[float, str]:
    """Resolve effective per-task rerun budget without weakening explicit overrides."""
    if override is not None:
        if (
            isinstance(override, bool)
            or not isinstance(override, (int, float))
            or not math.isfinite(float(override))
            or float(override) <= 0.0
        ):
            raise ValueError(f"time_budget_s must be finite and > 0, got {override!r}")
        return float(override), "explicit_override"

    repro = claimed.get("reproducibility_metadata")
    if isinstance(repro, dict) and repro.get("time_budget_s") is not None:
        tb = repro.get("time_budget_s")
        if (
            isinstance(tb, (int, float))
            and not isinstance(tb, bool)
            and math.isfinite(float(tb))
            and float(tb) > 0.0
        ):
            return float(tb), "report_reproducibility_metadata"

    if suite == "quick_test":
        return float(DEFAULT_QUICK_TEST_BUDGET_S), "suite_default"
    return float(DEFAULT_TASK_TIME_BUDGET_S), "task_default"


def _is_incomplete_engine_metrics(metrics: dict[str, Any]) -> bool:
    return (
        metrics.get("engine_status") == "PARTIAL_BUDGET_EXHAUSTED"
        or metrics.get("verification_status") == "INCOMPLETE"
    )


def verify_by_rerun(
    path: str | Path,
    *,
    task_ids: list[str] | None = None,
    output_path: Path | None = None,
    time_budget_s: float | None = None,
    max_threads: int = 2,
) -> dict[str, Any]:
    """Selectively rerun allowlisted tasks from a report under a strict metric-comparison policy.

    Verifies suite version, task version, task-to-suite membership, AMDE version compatibility,
    seeds, required/extra comparable metrics, execution completeness, and canonical
    comparable-evidence digests. When `time_budget_s` is `None`, inherits the claimed report's
    `reproducibility_metadata.time_budget_s` (falling back to suite defaults for legacy reports).
    Marks `REPRODUCED` ONLY after an actual complete independent rerun matches every check.
    """
    if time_budget_s is not None and (
        isinstance(time_budget_s, bool)
        or not isinstance(time_budget_s, (int, float))
        or not math.isfinite(float(time_budget_s))
        or float(time_budget_s) <= 0.0
    ):
        raise ValueError(f"time_budget_s must be finite and > 0, got {time_budget_s!r}")

    claimed = load_report_file(path)
    # Explicitly reject duplicate task IDs across the entire report BEFORE building any task dict/mapping.
    raw_tasks = claimed.get("task_results")
    if isinstance(raw_tasks, list):
        seen_raw_ids: set[str] = set()
        dup_ids: list[str] = []
        for entry in raw_tasks:
            if isinstance(entry, dict) and isinstance(entry.get("task_id"), str):
                tid_raw = entry["task_id"]
                if tid_raw in seen_raw_ids:
                    if tid_raw not in dup_ids:
                        dup_ids.append(tid_raw)
                else:
                    seen_raw_ids.add(tid_raw)
        if dup_ids:
            dup_errs = [f"duplicate_task_id:{d}" for d in sorted(dup_ids)]
            res_dup = {
                "verification_status": "QUARANTINED",
                "claimed_run_id": claimed.get("run_id"),
                "rerun_id": None,
                "suite_version": claimed.get("benchmark_suite_version"),
                "task_ids": sorted(seen_raw_ids),
                "task_versions": {},
                "claimed_result_digest": None,
                "rerun_result_digest": None,
                "matched_digest": None,
                "compared_metric_keys": [],
                "metric_comparison_policy": {},
                "tolerances": {},
                "mismatches": dup_errs,
                "explanation": f"Claimed report contains duplicate task_id entries (never deduplicated): {sorted(dup_ids)}",
            }
            if output_path is not None:
                write_json_atomic(output_path, res_dup)
            return res_dup

    ok, errs, _ = validate_report_dict(claimed)
    if not ok:
        res_bad = {
            "verification_status": "QUARANTINED",
            "claimed_run_id": claimed.get("run_id"),
            "rerun_id": None,
            "suite_version": claimed.get("benchmark_suite_version"),
            "task_ids": [],
            "task_versions": {},
            "claimed_result_digest": None,
            "rerun_result_digest": None,
            "matched_digest": None,
            "compared_metric_keys": [],
            "metric_comparison_policy": {},
            "tolerances": {},
            "mismatches": errs,
            "explanation": f"Claimed report failed schema validation: {errs}",
        }
        if output_path is not None:
            write_json_atomic(output_path, res_bad)
        return res_bad

    suite = str(claimed["benchmark_suite"])
    suite_version = str(claimed["benchmark_suite_version"])
    claimed_amde = str(claimed["amde_version"])
    current_amde = detect_amde_version()

    claimed_tasks = [r for r in claimed["task_results"] if (not task_ids or r["task_id"] in task_ids)]
    if not claimed_tasks:
        raise ValueError("No matching tasks found for selective rerun")

    selected_ids = [str(ct["task_id"]) for ct in claimed_tasks]
    claimed_task_versions = {str(ct["task_id"]): ct.get("task_version") for ct in claimed_tasks}

    # Check 1: unknown/disallowed tasks -> QUARANTINED
    for tid in selected_ids:
        if tid not in TASK_REGISTRY:
            return {
                "verification_status": "QUARANTINED",
                "claimed_run_id": claimed["run_id"],
                "rerun_id": None,
                "suite_version": suite_version,
                "task_ids": selected_ids,
                "task_versions": claimed_task_versions,
                "claimed_result_digest": None,
                "rerun_result_digest": None,
                "matched_digest": None,
                "compared_metric_keys": [],
                "metric_comparison_policy": {},
                "tolerances": {},
                "mismatches": [f"unregistered_task_id:{tid}"],
                "explanation": f"Task {tid!r} is not in allowlisted TASK_REGISTRY.",
            }

    # Check 2: suite existence, suite version, task version, membership, and AMDE version compatibility
    compat_mismatches: list[str] = []
    if suite not in SUITE_DEFINITIONS:
        compat_mismatches.append(f"unknown_suite:{suite}")
    if suite_version != BENCHMARK_SUITE_VERSION:
        compat_mismatches.append(f"suite_version_mismatch:claimed={suite_version},registry={BENCHMARK_SUITE_VERSION}")
    if claimed_amde != current_amde:
        compat_mismatches.append(f"amde_version_mismatch:claimed={claimed_amde},current={current_amde}")
    allowed_suite_tasks = set(SUITE_DEFINITIONS.get(suite, ()))
    for ct in claimed_tasks:
        tid = str(ct["task_id"])
        spec = TASK_REGISTRY[tid]
        if tid not in allowed_suite_tasks:
            compat_mismatches.append(f"task_not_in_suite:{tid} not in {suite}")
        if ct.get("task_version") != spec.task_version:
            compat_mismatches.append(f"task_version_mismatch:{tid}:claimed={ct.get('task_version')},registry={spec.task_version}")

    if compat_mismatches:
        result = {
            "verification_status": "UNVERIFIED",
            "claimed_run_id": claimed["run_id"],
            "rerun_id": None,
            "suite_version": suite_version,
            "task_ids": selected_ids,
            "task_versions": claimed_task_versions,
            "claimed_result_digest": None,
            "rerun_result_digest": None,
            "matched_digest": None,
            "compared_metric_keys": [],
            "metric_comparison_policy": {},
            "tolerances": {},
            "mismatches": compat_mismatches,
            "explanation": f"Version or suite compatibility mismatch prevents reproduction: {compat_mismatches}",
        }
        if output_path is not None:
            write_json_atomic(output_path, result)
        return result

    effective_time_budget_s, time_budget_source = _resolve_rerun_time_budget(claimed, suite, time_budget_s)

    # Execute rerun per task to honor per-task seeds precisely
    rerun_results: list[dict[str, Any]] = []
    rerun_ids: list[str] = []
    for ct in claimed_tasks:
        tid = str(ct["task_id"])
        task_seed = ct.get("seed")
        if task_seed is None:
            task_seed = claimed["reproducibility_metadata"].get("seed")
        rr_rep = run_suite(
            suite,
            task_ids=[tid],
            time_budget_s=effective_time_budget_s,
            max_threads=max_threads,
            seed_override=task_seed,
        )
        rerun_ids.append(rr_rep["run_id"])
        if rr_rep["task_results"]:
            rerun_results.append(rr_rep["task_results"][0])

    rerun_map = {str(r["task_id"]): r for r in rerun_results}
    mismatches: list[str] = []
    compared_keys_by_task: dict[str, list[str]] = {}
    all_compared_keys: set[str] = set()
    used_policy: dict[str, str] = {}
    used_tolerances: dict[str, dict[str, float]] = {}

    for ct in claimed_tasks:
        tid = str(ct["task_id"])
        spec = TASK_REGISTRY[tid]
        rr = rerun_map.get(tid)
        if rr is None:
            mismatches.append(f"{tid}:missing_in_rerun")
            continue
        if rr["status"] != ct["status"]:
            mismatches.append(f"{tid}:status_mismatch:claimed={ct['status']},rerun={rr['status']}")
            continue

        req_keys, opt_keys = get_comparable_metric_spec(spec)
        allowed_comparable = set(req_keys) | set(opt_keys)
        c_metrics = ct.get("metrics") or {}
        r_metrics = rr.get("metrics") or {}

        # Never relabel incomplete / budget-exhausted executions as REPRODUCED,
        # even if both claimed and rerun exhausted their budgets with matching metrics.
        if _is_incomplete_engine_metrics(c_metrics):
            mismatches.append(
                f"{tid}:incomplete_claimed_execution:"
                f"engine_status={c_metrics.get('engine_status')!r},"
                f"verification_status={c_metrics.get('verification_status')!r}"
            )
        if _is_incomplete_engine_metrics(r_metrics):
            mismatches.append(
                f"{tid}:incomplete_rerun_execution:"
                f"engine_status={r_metrics.get('engine_status')!r},"
                f"verification_status={r_metrics.get('verification_status')!r}"
            )

        # Detect unexplained extra comparable metrics in claimed report
        for mk in sorted(c_metrics):
            pol = METRIC_COMPARISON_POLICY.get(mk)
            if pol is None or pol["mode"] != "non_comparable":
                if mk not in allowed_comparable:
                    mismatches.append(f"{tid}:unexpected_extra_comparable_metric:{mk}")

        task_compared: list[str] = []
        # Check required comparable metrics exist and match
        for mk in req_keys:
            if mk not in c_metrics:
                mismatches.append(f"{tid}:missing_required_claimed_metric:{mk}")
                continue
            if mk not in r_metrics:
                mismatches.append(f"{tid}:missing_required_rerun_metric:{mk}")
                continue
            task_compared.append(mk)
            all_compared_keys.add(mk)
            pol = METRIC_COMPARISON_POLICY.get(mk, {"mode": "exact"})
            used_policy[mk] = pol["mode"]
            if pol["mode"] == "tolerance":
                used_tolerances[mk] = {"abs_tol": float(pol["abs_tol"]), "rel_tol": float(pol["rel_tol"])}
            ok_m, reason = _compare_metric_value(mk, c_metrics[mk], r_metrics[mk])
            if not ok_m:
                mismatches.append(f"{tid}.{mk}:{reason}")

        # Check optional comparable metrics when present in either report
        for mk in opt_keys:
            if mk in c_metrics and mk not in r_metrics:
                mismatches.append(f"{tid}:unexpected_optional_metric_absent_in_rerun:{mk}")
                continue
            if mk not in c_metrics and mk in r_metrics:
                mismatches.append(f"{tid}:missing_optional_comparable_metric_in_claimed:{mk}")
                continue
            if mk in c_metrics and mk in r_metrics:
                task_compared.append(mk)
                all_compared_keys.add(mk)
                pol = METRIC_COMPARISON_POLICY.get(mk, {"mode": "exact"})
                used_policy[mk] = pol["mode"]
                if pol["mode"] == "tolerance":
                    used_tolerances[mk] = {"abs_tol": float(pol["abs_tol"]), "rel_tol": float(pol["rel_tol"])}
                ok_m, reason = _compare_metric_value(mk, c_metrics[mk], r_metrics[mk])
                if not ok_m:
                    mismatches.append(f"{tid}.{mk}:{reason}")

        compared_keys_by_task[tid] = sorted(task_compared)

    claimed_digest = compute_comparable_evidence_digest(
        suite=suite,
        suite_version=suite_version,
        amde_version=claimed_amde,
        tasks_payload=claimed_tasks,
        compared_keys_by_task=compared_keys_by_task,
    )
    rerun_digest = compute_comparable_evidence_digest(
        suite=suite,
        suite_version=suite_version,
        amde_version=current_amde,
        tasks_payload=rerun_results,
        compared_keys_by_task=compared_keys_by_task,
    )

    reproduced = len(mismatches) == 0
    status = "REPRODUCED" if reproduced else "UNVERIFIED"
    explanation = (
        f"Selective independent rerun matched {len(claimed_tasks)}/{len(claimed_tasks)} task(s) "
        f"across {len(all_compared_keys)} comparable metric key(s)."
        if reproduced
        else f"Independent rerun found {len(mismatches)} mismatch(es) under metric comparison policy."
    )
    result = {
        "verification_status": status,
        "claimed_run_id": claimed["run_id"],
        "rerun_id": rerun_ids[0] if len(rerun_ids) == 1 else f"multi:{len(rerun_ids)}:{rerun_ids[0]}",
        "suite_version": suite_version,
        "time_budget_s": effective_time_budget_s,
        "time_budget_source": time_budget_source,
        "task_ids": selected_ids,
        "task_versions": claimed_task_versions,
        "claimed_result_digest": claimed_digest,
        "rerun_result_digest": rerun_digest,
        "matched_digest": rerun_digest if reproduced else None,
        "compared_metric_keys": sorted(all_compared_keys),
        "metric_comparison_policy": dict(sorted(used_policy.items())),
        "tolerances": dict(sorted(used_tolerances.items())),
        "mismatches": mismatches,
        "explanation": explanation,
    }
    if output_path is not None:
        write_json_atomic(output_path, result)
    return result
