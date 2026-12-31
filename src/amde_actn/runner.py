"""Local-first ACTN execution runner with cancellation, resource tracking, and privacy sanitization."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata as md
import os
from pathlib import Path
import signal
import threading
import time
import traceback
import tracemalloc
from typing import Any, Callable
import uuid

from amde_actn import BENCHMARK_SUITE_VERSION, SCHEMA_VERSION, __version__
from amde_actn.constants import DEFAULT_MAX_THREADS, DEFAULT_TASK_TIME_BUDGET_S
from amde_actn.sanitize import collect_minimal_environment, sanitize_report, sanitize_text, write_json_atomic
from amde_actn.tasks import EXECUTOR_REGISTRY, ActnTaskError, TaskSpec, resolve_suite_tasks


class CancellationToken:
    """Thread-safe cooperative cancellation flag."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


def detect_amde_version() -> str:
    try:
        return md.version("amde-automl")
    except md.PackageNotFoundError:
        pass
    try:
        import amde_v8

        return str(getattr(amde_v8, "__version__", "unknown"))
    except Exception:
        return "not_installed"


def _sample_memory_mb() -> tuple[float | None, str]:
    try:
        import psutil  # type: ignore[import-not-found]

        rss = psutil.Process(os.getpid()).memory_info().rss
        return round(rss / (1024.0 * 1024.0), 2), "psutil_rss"
    except Exception:
        if tracemalloc.is_tracing():
            _, peak = tracemalloc.get_traced_memory()
            return round(peak / (1024.0 * 1024.0), 2), "tracemalloc_python_heap"
        return None, "unavailable"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_suite(
    suite: str,
    *,
    task_ids: list[str] | None = None,
    time_budget_s: float = DEFAULT_TASK_TIME_BUDGET_S,
    max_threads: int = DEFAULT_MAX_THREADS,
    seed_override: int | None = None,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[str], None] | None = None,
    output_path: Path | None = None,
    install_sigint_handler: bool = False,
) -> dict[str, Any]:
    """Execute an allowlisted ACTN suite offline, returning a sanitized v1.0.0 report."""
    if isinstance(time_budget_s, bool) or time_budget_s <= 0.0:
        raise ValueError(f"time_budget_s must be > 0, got {time_budget_s!r}")
    if isinstance(max_threads, bool) or max_threads < 1:
        raise ValueError(f"max_threads must be >= 1, got {max_threads!r}")

    tasks: list[TaskSpec] = resolve_suite_tasks(suite, task_ids)
    token = cancel_token or CancellationToken()
    prev_handler = None
    if install_sigint_handler and threading.current_thread() is threading.main_thread():
        def _handle_sigint(_signum: int, _frame: Any) -> None:
            token.cancel()
        prev_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_sigint)

    started_at = _utc_iso()
    run_id = f"actn-{suite}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    amde_version = detect_amde_version()
    env = collect_minimal_environment()
    started_tm = not tracemalloc.is_tracing()
    if started_tm:
        tracemalloc.start()

    task_results: list[dict[str, Any]] = []
    failure_details: list[dict[str, Any]] = []
    peak_mem_mb: float | None = None
    mem_backend = "unavailable"
    t_suite_start = time.perf_counter()

    try:
        for spec in tasks:
            if token.is_cancelled:
                task_results.append({
                    "task_id": spec.task_id,
                    "task_version": spec.task_version,
                    "category": spec.category,
                    "status": "CANCELLED",
                    "duration_s": 0.0,
                    "metrics": {},
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "memory_delta_mb": None,
                    "notes": "Cancelled prior to task start",
                })
                failure_details.append({
                    "task_id": spec.task_id,
                    "category": "CANCELLED",
                    "stage": "scheduler",
                    "message": "Run cancelled cooperatively before task execution",
                    "amde_version": amde_version,
                    "actn_runner_version": __version__,
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "sanitized_traceback": "",
                    "repeatable": None,
                })
                continue

            if progress_cb:
                progress_cb(f"[ACTN] running {spec.task_id} ({spec.category})...")

            mem_before, mem_backend = _sample_memory_mb()
            t0 = time.perf_counter()
            executor = EXECUTOR_REGISTRY.get(spec.executor_key)
            if executor is None:
                task_results.append({
                    "task_id": spec.task_id,
                    "task_version": spec.task_version,
                    "category": spec.category,
                    "status": "FAILED",
                    "duration_s": 0.0,
                    "metrics": {},
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "memory_delta_mb": None,
                    "notes": "Executor not in allowlist",
                })
                failure_details.append({
                    "task_id": spec.task_id,
                    "category": "INFRASTRUCTURE_FAILURE",
                    "stage": "registry_lookup",
                    "message": f"Executor key {spec.executor_key!r} is not allowlisted",
                    "amde_version": amde_version,
                    "actn_runner_version": __version__,
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "sanitized_traceback": "",
                    "repeatable": True,
                })
                continue

            ctx = {
                "time_budget_s": float(time_budget_s),
                "max_threads": int(max_threads),
                "seed_override": seed_override,
            }
            try:
                metrics = executor(spec, ctx)
                dur = round(time.perf_counter() - t0, 4)
                mem_after, mb_after = _sample_memory_mb()
                mem_backend = mb_after if mb_after != "unavailable" else mem_backend
                if mem_after is not None:
                    peak_mem_mb = mem_after if peak_mem_mb is None else max(peak_mem_mb, mem_after)
                mem_delta = round(mem_after - mem_before, 2) if (mem_before is not None and mem_after is not None) else None

                # Cooperative resource check (honest post-task wall/memory observation)
                if dur > spec.max_wall_s:
                    raise ActnTaskError(
                        "PERFORMANCE_REGRESSION",
                        "resource_limit",
                        f"Task exceeded max_wall_s ({dur:.2f}s > {spec.max_wall_s:.2f}s)",
                    )
                if mem_after is not None and mem_after > spec.max_memory_mb:
                    raise ActnTaskError(
                        "RESOURCE_EXHAUSTION",
                        "resource_limit",
                        f"Process memory exceeded limit ({mem_after:.1f} MB > {spec.max_memory_mb:.1f} MB)",
                    )
                if token.is_cancelled:
                    status = "CANCELLED"
                    failure_details.append({
                        "task_id": spec.task_id,
                        "category": "CANCELLED",
                        "stage": "post_task",
                        "message": "Run cancelled during task execution",
                        "amde_version": amde_version,
                        "actn_runner_version": __version__,
                        "seed": seed_override if seed_override is not None else spec.seed,
                        "sanitized_traceback": "",
                        "repeatable": None,
                    })
                else:
                    status = "PASSED"

                task_results.append({
                    "task_id": spec.task_id,
                    "task_version": spec.task_version,
                    "category": spec.category,
                    "status": status,
                    "duration_s": dur,
                    "metrics": metrics,
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "memory_delta_mb": mem_delta,
                    "notes": "",
                })
                if progress_cb:
                    progress_cb(f"[ACTN] {status} {spec.task_id} ({dur:.2f}s)")
            except ActnTaskError as exc:
                dur = round(time.perf_counter() - t0, 4)
                msg, _ = sanitize_text(exc.message)
                tb, _ = sanitize_text(traceback.format_exc())
                task_results.append({
                    "task_id": spec.task_id,
                    "task_version": spec.task_version,
                    "category": spec.category,
                    "status": "FAILED",
                    "duration_s": dur,
                    "metrics": {},
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "memory_delta_mb": None,
                    "notes": msg[:200],
                })
                failure_details.append({
                    "task_id": spec.task_id,
                    "category": exc.category,
                    "stage": exc.stage,
                    "message": msg,
                    "amde_version": amde_version,
                    "actn_runner_version": __version__,
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "sanitized_traceback": tb,
                    "repeatable": None,
                })
                if progress_cb:
                    progress_cb(f"[ACTN] FAILED {spec.task_id}: {exc.category}")
            except Exception as exc:
                dur = round(time.perf_counter() - t0, 4)
                msg, _ = sanitize_text(f"{type(exc).__name__}: {exc}")
                tb, _ = sanitize_text(traceback.format_exc())
                task_results.append({
                    "task_id": spec.task_id,
                    "task_version": spec.task_version,
                    "category": spec.category,
                    "status": "FAILED",
                    "duration_s": dur,
                    "metrics": {},
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "memory_delta_mb": None,
                    "notes": msg[:200],
                })
                failure_details.append({
                    "task_id": spec.task_id,
                    "category": "RUNTIME_EXCEPTION",
                    "stage": "execute",
                    "message": msg,
                    "amde_version": amde_version,
                    "actn_runner_version": __version__,
                    "seed": seed_override if seed_override is not None else spec.seed,
                    "sanitized_traceback": tb,
                    "repeatable": None,
                })
                if progress_cb:
                    progress_cb(f"[ACTN] FAILED {spec.task_id}: RUNTIME_EXCEPTION")
    finally:
        if started_tm and tracemalloc.is_tracing():
            tracemalloc.stop()
        if prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)

    total_wall = round(time.perf_counter() - t_suite_start, 4)
    n_passed = sum(1 for r in task_results if r["status"] == "PASSED")
    n_failed = sum(1 for r in task_results if r["status"] == "FAILED")
    n_cancelled = sum(1 for r in task_results if r["status"] == "CANCELLED")
    if n_cancelled > 0 and n_failed == 0:
        exec_status = "CANCELLED"
    elif n_failed == 0 and n_cancelled == 0 and n_passed == len(task_results):
        exec_status = "PASSED"
    elif n_passed > 0 and (n_failed > 0 or n_cancelled > 0):
        exec_status = "PARTIAL"
    else:
        exec_status = "FAILED"

    raw_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "actn_runner_version": __version__,
        "amde_version": amde_version,
        "benchmark_suite": suite,
        "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
        "run_id": run_id,
        "started_at": started_at,
        "duration": total_wall,
        "execution_status": exec_status,
        "verification_status": "LOCAL_ONLY",
        "environment": env,
        "resource_measurements": {
            "total_wall_s": total_wall,
            "peak_memory_mb": peak_mem_mb,
            "memory_backend": mem_backend,
            "max_threads_requested": int(max_threads),
            "os_hard_rss_enforced": False,
        },
        "task_results": task_results,
        "failure_details": failure_details,
        "reproducibility_metadata": {
            "seed": seed_override,
            "offline_mode": True,
            "automatic_upload": False,
            "report_digest_sha256": "0" * 64,
        },
        "consent": {
            "local_execution_only": True,
            "diagnostics_sharing_approved": False,
            "benchmark_sharing_approved": False,
        },
        "privacy": {
            "sanitized": True,
            "redactions_applied": [],
        },
    }
    report, _ = sanitize_report(raw_report)
    if output_path is not None:
        write_json_atomic(output_path, report)
    return report
