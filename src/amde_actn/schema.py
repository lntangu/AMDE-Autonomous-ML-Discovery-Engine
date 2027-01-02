"""Strict pure-stdlib validator for ACTN report schema v1.0.0."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from amde_actn import SCHEMA_VERSION
from amde_actn.constants import (
    EXECUTION_STATUSES,
    FAILURE_CATEGORIES,
    MAX_REPORT_BYTES,
    MAX_TASKS_PER_REPORT,
    TASK_CATEGORIES,
    TASK_STATUSES,
    VERIFICATION_STATUSES,
)
from amde_actn.sanitize import compute_report_digest, read_bytes_safe

TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")
RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{3,127}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "schema_version",
    "actn_runner_version",
    "amde_version",
    "benchmark_suite",
    "benchmark_suite_version",
    "run_id",
    "started_at",
    "duration",
    "execution_status",
    "verification_status",
    "environment",
    "resource_measurements",
    "task_results",
    "failure_details",
    "reproducibility_metadata",
)


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant forbidden: {token}")


def load_report_file(path: str | Path) -> dict[str, Any]:
    """Load an ACTN JSON report strictly enforcing size cap, symlink safety, and RFC 8259 JSON."""
    raw = read_bytes_safe(path, max_bytes=MAX_REPORT_BYTES).decode("utf-8")
    obj = json.loads(raw, parse_constant=_reject_nonfinite)
    if not isinstance(obj, dict):
        raise ValueError("Report root must be a JSON object")
    return obj


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_report_dict(report: Any) -> tuple[bool, list[str], list[str]]:
    """Validate report structure, internal consistency, and suspicious metric ranges.

    Returns `(is_valid, errors, warnings)`.
    Note: Schema validity does NOT imply independent reproduction.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(report, dict):
        return False, ["Report root must be a JSON object"], warnings

    for key in REQUIRED_TOP_LEVEL:
        if key not in report:
            errors.append(f"Missing required field: {key}")

    if report.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {report.get('schema_version')!r} (expected {SCHEMA_VERSION!r})")

    for str_key in ("actn_runner_version", "amde_version", "benchmark_suite_version", "started_at"):
        val = report.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{str_key} must be a non-empty string")

    suite = report.get("benchmark_suite")
    if not isinstance(suite, str) or not TASK_ID_RE.match(suite):
        errors.append(f"Invalid benchmark_suite identifier: {suite!r}")

    run_id = report.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
        errors.append(f"Invalid run_id identifier: {run_id!r}")

    duration = report.get("duration")
    if not _is_finite_number(duration) or float(duration) < 0.0:
        errors.append(f"duration must be a finite number >= 0, got {duration!r}")

    exec_status = report.get("execution_status")
    if exec_status not in EXECUTION_STATUSES:
        errors.append(f"Invalid execution_status: {exec_status!r}")

    verif_status = report.get("verification_status")
    if verif_status not in VERIFICATION_STATUSES:
        errors.append(f"Invalid verification_status: {verif_status!r}")

    # Environment check
    env = report.get("environment")
    if not isinstance(env, dict):
        errors.append("environment must be an object")
    else:
        for ek in ("os_family", "python_version", "architecture"):
            if not isinstance(env.get(ek), str) or not env.get(ek):
                errors.append(f"environment.{ek} must be a non-empty string")
        cpus = env.get("cpu_count_logical")
        if not isinstance(cpus, int) or isinstance(cpus, bool) or cpus < 1:
            errors.append("environment.cpu_count_logical must be an integer >= 1")
        for forbidden in ("username", "hostname", "home_dir", "mac_address", "serial_number", "api_key", "token"):
            if forbidden in env:
                errors.append(f"Forbidden privacy-sensitive field in environment: {forbidden}")

    # Resource measurements check
    res = report.get("resource_measurements")
    if not isinstance(res, dict):
        errors.append("resource_measurements must be an object")
    else:
        tw = res.get("total_wall_s")
        if not _is_finite_number(tw) or float(tw) < 0.0:
            errors.append("resource_measurements.total_wall_s must be finite >= 0")
        pm = res.get("max_observed_memory_mb")
        if pm is not None and (not _is_finite_number(pm) or float(pm) < 0.0):
            errors.append("resource_measurements.max_observed_memory_mb must be null or finite >= 0")
        if not isinstance(res.get("memory_backend"), str) or not res.get("memory_backend"):
            errors.append("resource_measurements.memory_backend must be a non-empty string")
        sm = res.get("memory_sampling_mode")
        if sm is not None and (not isinstance(sm, str) or not sm):
            errors.append("resource_measurements.memory_sampling_mode must be a non-empty string when present")
        si = res.get("sampling_interval_ms")
        if si is not None and (not _is_finite_number(si) or float(si) <= 0.0):
            errors.append("resource_measurements.sampling_interval_ms must be null or finite > 0")
        mt = res.get("max_threads_requested")
        if not isinstance(mt, int) or isinstance(mt, bool) or mt < 1:
            errors.append("resource_measurements.max_threads_requested must be an integer >= 1")

    # Task results check + internal consistency
    tasks = report.get("task_results")
    failed_task_ids: set[str] = set()
    cancelled_task_ids: set[str] = set()
    seen_task_ids: set[str] = set()
    if not isinstance(tasks, list):
        errors.append("task_results must be a list")
    else:
        if len(tasks) > MAX_TASKS_PER_REPORT:
            errors.append(f"task_results exceeds limit ({len(tasks)} > {MAX_TASKS_PER_REPORT})")
        for idx, tr in enumerate(tasks):
            if not isinstance(tr, dict):
                errors.append(f"task_results[{idx}] must be an object")
                continue
            tid = tr.get("task_id")
            if not isinstance(tid, str) or not TASK_ID_RE.match(tid):
                errors.append(f"task_results[{idx}].task_id invalid: {tid!r}")
            elif tid in seen_task_ids:
                errors.append(f"Duplicate task_id in task_results: {tid}")
            else:
                seen_task_ids.add(tid)
            if tr.get("category") not in TASK_CATEGORIES:
                errors.append(f"task_results[{idx}].category invalid: {tr.get('category')!r}")
            tstat = tr.get("status")
            if tstat not in TASK_STATUSES:
                errors.append(f"task_results[{idx}].status invalid: {tstat!r}")
            elif tstat == "FAILED" and isinstance(tid, str):
                failed_task_ids.add(tid)
            elif tstat == "CANCELLED" and isinstance(tid, str):
                cancelled_task_ids.add(tid)
            tdur = tr.get("duration_s")
            if not _is_finite_number(tdur) or float(tdur) < 0.0:
                errors.append(f"task_results[{idx}].duration_s must be finite >= 0")
            metrics = tr.get("metrics")
            if not isinstance(metrics, dict):
                errors.append(f"task_results[{idx}].metrics must be an object")
            else:
                # Suspicious / impossible metric checks
                for mkey in ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc"):
                    mv = metrics.get(mkey)
                    if mv is not None:
                        if not _is_finite_number(mv) or not (0.0 <= float(mv) <= 1.0):
                            errors.append(f"task_results[{idx}].metrics.{mkey} out of [0, 1]: {mv!r}")
                for mkey in ("rmse", "log_loss", "brier"):
                    mv = metrics.get(mkey)
                    if mv is not None and (not _is_finite_number(mv) or float(mv) < 0.0):
                        errors.append(f"task_results[{idx}].metrics.{mkey} must be finite >= 0: {mv!r}")

    # Failure details check
    failures = report.get("failure_details")
    if not isinstance(failures, list):
        errors.append("failure_details must be a list")
    else:
        for idx, fd in enumerate(failures):
            if not isinstance(fd, dict):
                errors.append(f"failure_details[{idx}] must be an object")
                continue
            for fk in ("task_id", "stage", "message"):
                if not isinstance(fd.get(fk), str) or not fd.get(fk):
                    errors.append(f"failure_details[{idx}].{fk} must be a non-empty string")
            if fd.get("category") not in FAILURE_CATEGORIES:
                errors.append(f"failure_details[{idx}].category invalid: {fd.get('category')!r}")

    # Reproducibility metadata & digest integrity
    repro = report.get("reproducibility_metadata")
    if not isinstance(repro, dict):
        errors.append("reproducibility_metadata must be an object")
    else:
        if repro.get("automatic_upload") is not False:
            errors.append("reproducibility_metadata.automatic_upload must be false")
        if not isinstance(repro.get("offline_mode"), bool):
            errors.append("reproducibility_metadata.offline_mode must be a boolean")
        if "time_budget_s" in repro and repro.get("time_budget_s") is not None:
            tb = repro.get("time_budget_s")
            if not _is_finite_number(tb) or float(tb) <= 0.0:
                errors.append(f"reproducibility_metadata.time_budget_s must be finite > 0, got {tb!r}")
        digest = repro.get("report_digest_sha256")
        if not isinstance(digest, str) or not SHA256_RE.match(digest):
            errors.append(f"Invalid reproducibility_metadata.report_digest_sha256: {digest!r}")
        elif not errors:
            actual = compute_report_digest(report)
            if actual != digest:
                warnings.append(
                    f"Digest mismatch (claimed={digest[:12]}..., actual={actual[:12]}...); report may have been edited after creation"
                )

    # Status consistency rules
    if exec_status == "PASSED" and failed_task_ids:
        errors.append(f"execution_status=PASSED contradicts FAILED tasks: {sorted(failed_task_ids)}")
    if exec_status == "PASSED" and cancelled_task_ids:
        errors.append(f"execution_status=PASSED contradicts CANCELLED tasks: {sorted(cancelled_task_ids)}")

    # Anti-self-certification guard for REPRODUCED status
    if verif_status == "REPRODUCED":
        ev = report.get("reproduction_evidence")
        if not isinstance(ev, dict):
            errors.append("verification_status=REPRODUCED requires reproduction_evidence object")
        else:
            for rk in ("rerun_id", "suite_version"):
                if not isinstance(ev.get(rk), str) or not ev.get(rk):
                    errors.append(f"verification_status=REPRODUCED requires reproduction_evidence.{rk}")
            for dk in ("matched_digest", "claimed_result_digest", "rerun_result_digest"):
                dv = ev.get(dk)
                if not isinstance(dv, str) or not SHA256_RE.match(dv):
                    errors.append(f"verification_status=REPRODUCED requires valid sha256 reproduction_evidence.{dk}")
            cmk = ev.get("compared_metric_keys")
            if not isinstance(cmk, list) or not cmk:
                errors.append("verification_status=REPRODUCED requires non-empty reproduction_evidence.compared_metric_keys")

    # Check privacy marker
    privacy = report.get("privacy")
    if isinstance(privacy, dict) and privacy.get("sanitized") is False:
        warnings.append("Report privacy.sanitized is false; run `amde-actn report sanitize` before sharing")

    return len(errors) == 0, errors, warnings
