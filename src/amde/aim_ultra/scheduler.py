"""Unified Priority + Dependency-DAG Job Scheduler & Observability Telemetry (M4).

Integrates:
- `ResourceControllerV2` (`reserve`, `check_heavy_ram_headroom`, `snapshot_totals`)
  for strict thread, process, disk, API token, cost, heavy-RAM, and non-pooled per-GPU VRAM caps.
- Optional `KaggleProviderAdapter` (`inspect_auth_status`) for honest
  `BLOCKED_BY_ENVIRONMENT` / opt-in mutation gating without leaking secrets or
  performing unapproved external mutations.
- Optional `WalEventLedger` and `FailureAtlas` for durable outcome custody.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Mapping

from .contracts import (
    AimUltraError,
    AuthorityRole,
    CanonicalRecord,
    ContractValidationError,
    ResourceLimitError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    scan_forbidden_keys,
    sha256_canonical,
    strict_canonical_json,
    utc_now_iso,
)
from .failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from .ledger_wal import WalEventLedger
from .providers.base import ProviderAuthError, ProviderQuotaError, ProviderUnavailableError
from .providers.kaggle import KaggleProviderAdapter
from .resource_v2 import ResourceControllerV2


class DuplicateJobError(AimUltraError, ValueError):
    """Raised when a duplicate job_id is submitted to UnifiedJobScheduler."""


class SchedulerCycleError(AimUltraError, ValueError):
    """Raised fail-closed when a dependency cycle is detected in the job DAG."""


class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    DEFERRED = "DEFERRED"
    BLOCKED_BY_ENVIRONMENT = "BLOCKED_BY_ENVIRONMENT"
    CANCELLED = "CANCELLED"


_TERMINAL_OR_HALTED: frozenset[JobStatus] = frozenset(
    {
        JobStatus.COMPLETED,
        JobStatus.FAILED,
        JobStatus.DEFERRED,
        JobStatus.BLOCKED_BY_ENVIRONMENT,
        JobStatus.CANCELLED,
    }
)


@dataclass(frozen=True)
class ScheduledJobSpec(CanonicalRecord):
    """Immutable job specification for priority + dependency-DAG scheduling."""

    job_id: str
    component: str = "scheduler_job"
    priority: int = 0
    dependencies: tuple[str, ...] = ()
    threads: int = 1
    processes: int = 0
    disk_mib: float = 0.0
    api_tokens: int = 0
    cost_usd: float = 0.0
    heavy: bool = False
    require_gpu: bool = False
    gpu_device_index: int | None = None
    vram_mib: float = 0.0
    backend: str = "local"  # local | kaggle
    kaggle_kernel_id: str | None = None
    allow_external_mutation: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.job_id, "job_id", max_len=128)
        require_non_empty_str(self.component, "component", max_len=64)
        require_int_not_bool(self.priority, "priority", min_value=-1_000_000, max_value=1_000_000)
        require_int_not_bool(self.threads, "threads", min_value=0, max_value=16)
        require_int_not_bool(self.processes, "processes", min_value=0, max_value=64)
        require_finite_float(self.disk_mib, "disk_mib", min_value=0.0)
        require_int_not_bool(self.api_tokens, "api_tokens", min_value=0)
        require_finite_float(self.cost_usd, "cost_usd", min_value=0.0)
        require_finite_float(self.vram_mib, "vram_mib", min_value=0.0)
        if not isinstance(self.heavy, bool):
            raise ContractValidationError("heavy must be bool")
        if not isinstance(self.require_gpu, bool):
            raise ContractValidationError("require_gpu must be bool")
        if not isinstance(self.allow_external_mutation, bool):
            raise ContractValidationError("allow_external_mutation must be bool")
        if self.gpu_device_index is not None:
            require_int_not_bool(self.gpu_device_index, "gpu_device_index", min_value=0, max_value=15)
        if self.backend not in ("local", "kaggle"):
            raise ContractValidationError(f"Unsupported scheduler backend: {self.backend!r}")
        if self.kaggle_kernel_id is not None:
            kid = require_non_empty_str(self.kaggle_kernel_id, "kaggle_kernel_id", max_len=256)
            if kid.startswith("-") or ".." in kid or any(ord(ch) < 32 for ch in kid):
                raise ContractValidationError(f"Unsafe kaggle_kernel_id: {kid!r}")
        deps: list[str] = []
        seen: set[str] = set()
        for d in self.dependencies:
            ds = require_non_empty_str(d, "dependency", max_len=128)
            if ds not in seen:
                seen.add(ds)
                deps.append(ds)
        object.__setattr__(self, "dependencies", tuple(deps))
        meta = dict(self.metadata)
        scan_forbidden_keys(meta)
        object.__setattr__(self, "metadata", meta)


@dataclass(frozen=True)
class JobExecutionResult(CanonicalRecord):
    """Structured outcome for a scheduled job."""

    job_id: str
    status: JobStatus
    backend: str
    priority: int
    wait_seconds: float
    run_seconds: float
    reason: str = ""
    output: Any = None
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


@dataclass
class _JobState:
    spec: ScheduledJobSpec
    runner: Callable[[ScheduledJobSpec], Any] | None
    submit_seq: int
    submitted_mono: float
    status: JobStatus = JobStatus.PENDING
    wait_seconds: float = 0.0
    run_seconds: float = 0.0
    reason: str = ""
    output: Any = None


_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _validate_non_symlink_path(path: Path, *, label: str) -> None:
    """Reject traversal, NUL/reserved names, and symlinks on ANY ancestor or leaf."""
    raw = str(path)
    if "\x00" in raw:
        raise ContractValidationError(f"NUL byte rejected in {label}: {raw!r}")
    for part in path.parts:
        if part == "..":
            raise TamperDetectedError(f"Path traversal ('..') rejected in {label}: {path}")
        if part not in ("", "/", "\\") and not part.endswith((":", ":\\", ":/")):
            stem = part.rstrip(" .").split(".", 1)[0].upper()
            if stem in _WINDOWS_RESERVED_NAMES:
                raise ContractValidationError(f"Reserved Windows name rejected in {label}: {part!r}")

    if path.is_absolute():
        anchor = path.anchor
        cur = Path(anchor) if anchor else Path("/")
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at {label} root: {cur}")
        for part in path.parts[1:]:
            if part in ("", "."):
                continue
            cur = cur / part
            if cur.is_symlink():
                raise TamperDetectedError(f"Symlink rejected in {label}: {cur}")
    else:
        cwd_cur = Path.cwd()
        rel_cur = Path()
        for part in path.parts:
            if part in ("", "."):
                continue
            rel_cur = rel_cur / part
            cwd_cur = cwd_cur / part
            if rel_cur.is_symlink() or cwd_cur.is_symlink():
                raise TamperDetectedError(f"Symlink rejected in {label}: {rel_cur}")
    if path.is_symlink():
        raise TamperDetectedError(f"Symlink rejected at {label}: {path}")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _validate_non_symlink_path(path, label="scheduler state_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = strict_canonical_json(dict(payload)) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_sched_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class UnifiedJobScheduler:
    """Thread-safe priority + dependency-DAG scheduler over `ResourceControllerV2` & optional Kaggle."""

    def __init__(
        self,
        resource_controller: ResourceControllerV2,
        *,
        kaggle_adapter: KaggleProviderAdapter | None = None,
        ledger: WalEventLedger | None = None,
        failure_atlas: FailureAtlas | None = None,
        max_concurrent_jobs: int = 4,
        max_queue_depth: int = 1024,
        state_path: str | Path | None = None,
    ) -> None:
        self.resource_controller = resource_controller
        self.kaggle_adapter = kaggle_adapter
        self.ledger = ledger
        self.failure_atlas = failure_atlas
        self.max_concurrent_jobs = require_int_not_bool(max_concurrent_jobs, "max_concurrent_jobs", min_value=1, max_value=64)
        self.max_queue_depth = require_int_not_bool(max_queue_depth, "max_queue_depth", min_value=1, max_value=100_000)
        self.state_path = Path(state_path) if state_path is not None else None
        if self.state_path is not None:
            _validate_non_symlink_path(self.state_path, label="scheduler state_path")

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, _JobState] = {}
        self._submit_counter = 0
        self._total_wait_s = 0.0
        self._total_run_s = 0.0
        self._running_count = 0

    def _detect_cycle_unlocked(self) -> list[str] | None:
        """Return cycle path if any cycle exists in `self._jobs`, else None."""
        # 0 = unvisited, 1 = visiting, 2 = visited
        state: dict[str, int] = {}
        parent: dict[str, str | None] = {}

        def _dfs(node: str) -> list[str] | None:
            state[node] = 1
            job_st = self._jobs.get(node)
            if job_st is not None:
                for dep in job_st.spec.dependencies:
                    if dep == node:
                        return [node, node]
                    if dep not in self._jobs:
                        continue
                    dstate = state.get(dep, 0)
                    if dstate == 1:
                        cycle = [dep, node]
                        cur = parent.get(node)
                        while cur is not None and cur != dep:
                            cycle.append(cur)
                            cur = parent.get(cur)
                        cycle.append(dep)
                        cycle.reverse()
                        return cycle
                    if dstate == 0:
                        parent[dep] = node
                        found = _dfs(dep)
                        if found is not None:
                            return found
            state[node] = 2
            return None

        for jid in sorted(self._jobs.keys()):
            if state.get(jid, 0) == 0:
                parent[jid] = None
                cyc = _dfs(jid)
                if cyc is not None:
                    return cyc
        return None

    def validate_dag(self) -> dict[str, Any]:
        """Fail closed on dependency cycles or missing dependencies."""
        with self._lock:
            cycle = self._detect_cycle_unlocked()
            if cycle is not None:
                raise SchedulerCycleError(f"Dependency cycle detected: {' -> '.join(cycle)}")
            missing: dict[str, list[str]] = {}
            for jid, st in sorted(self._jobs.items()):
                miss = [d for d in st.spec.dependencies if d not in self._jobs]
                if miss:
                    missing[jid] = miss
            if missing:
                raise ContractValidationError(f"Unresolved job dependencies: {missing}")
            return {"valid": True, "job_count": len(self._jobs)}

    def submit(
        self,
        job: ScheduledJobSpec,
        *,
        runner: Callable[[ScheduledJobSpec], Any] | None = None,
    ) -> str:
        """Enqueue a job after checking duplicate IDs, queue capacity, and DAG acyclicity."""
        if not isinstance(job, ScheduledJobSpec):
            raise ContractValidationError("job must be a ScheduledJobSpec instance")
        if runner is not None and not callable(runner):
            raise ContractValidationError("runner must be callable or None")
        with self._lock:
            if job.job_id in self._jobs:
                raise DuplicateJobError(f"Duplicate job_id rejected: {job.job_id!r}")
            if job.job_id in job.dependencies:
                raise SchedulerCycleError(f"Self-dependency cycle detected for job_id={job.job_id!r}")
            pending_depth = sum(1 for s in self._jobs.values() if s.status == JobStatus.PENDING)
            if pending_depth >= self.max_queue_depth:
                raise ResourceLimitError(
                    f"Scheduler queue depth limit reached ({pending_depth} >= {self.max_queue_depth})"
                )
            self._submit_counter += 1
            self._jobs[job.job_id] = _JobState(
                spec=job,
                runner=runner,
                submit_seq=self._submit_counter,
                submitted_mono=time.perf_counter(),
            )
            cycle = self._detect_cycle_from_unlocked(job.job_id)
            if cycle is not None:
                del self._jobs[job.job_id]
                self._submit_counter -= 1
                raise SchedulerCycleError(f"Dependency cycle detected: {' -> '.join(cycle)}")
            try:
                self._persist_state_unlocked()
            except BaseException:
                del self._jobs[job.job_id]
                self._submit_counter -= 1
                raise
            return job.job_id

    def cancel(self, job_id: str, *, reason: str = "cancelled_by_caller") -> JobExecutionResult:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                raise ContractValidationError(f"Unknown job_id: {job_id!r}")
            if st.status != JobStatus.PENDING:
                raise ContractValidationError(f"Cannot cancel job {job_id!r} in status {st.status.value}")
            prev_status, prev_reason = st.status, st.reason
            st.status = JobStatus.CANCELLED
            st.reason = reason
            try:
                self._persist_state_unlocked()
            except BaseException:
                st.status = prev_status
                st.reason = prev_reason
                raise
            res = JobExecutionResult(
                job_id=job_id,
                status=st.status,
                backend=st.spec.backend,
                priority=st.spec.priority,
                wait_seconds=0.0,
                run_seconds=0.0,
                reason=reason,
            )
        self._record_outcome_custody(st.spec, res)
        return res

    def _persist_state_unlocked(self) -> None:
        if self.state_path is None:
            return
        _atomic_write_json(self.state_path, self._metrics_unlocked())

    def _detect_cycle_from_unlocked(self, start_id: str) -> list[str] | None:
        # Incremental reachability DFS checking if start_id is reachable from its dependencies (O(reached)).
        visiting: dict[str, int] = {}
        stack: list[str] = []

        def _dfs(node: str) -> list[str] | None:
            st = visiting.get(node, 0)
            if st == 1:
                idx = stack.index(node)
                return stack[idx:] + [node]
            if st == 2:
                return None
            jstate = self._jobs.get(node)
            if jstate is None:
                return None
            visiting[node] = 1
            stack.append(node)
            for dep in jstate.spec.dependencies:
                cyc = _dfs(dep)
                if cyc is not None:
                    return cyc
            stack.pop()
            visiting[node] = 2
            return None

        return _dfs(start_id)

    @staticmethod
    def _bounded_custody_id(job_id: str, status: JobStatus) -> str:
        # Always include a content digest suffix & allowlist [A-Za-z0-9_.-] (G-18).
        import re

        digest = sha256_canonical({"job_id": job_id, "status": status.value})[:12]
        safe_job = re.sub(r"[^A-Za-z0-9_.-]", "_", job_id)[:64]
        return f"sched:{safe_job}:{status.value}:{digest}"

    def _record_outcome_custody(self, spec: ScheduledJobSpec, result: JobExecutionResult) -> None:
        custody_id = self._bounded_custody_id(spec.job_id, result.status)
        if self.failure_atlas is not None and result.status in (
            JobStatus.FAILED,
            JobStatus.DEFERRED,
            JobStatus.BLOCKED_BY_ENVIRONMENT,
        ):
            cat_map = {
                JobStatus.FAILED: FailureCategory.FAILED,
                JobStatus.DEFERRED: FailureCategory.SKIPPED,
                JobStatus.BLOCKED_BY_ENVIRONMENT: FailureCategory.BLOCKED_PLATFORM,
            }
            self.failure_atlas.record(
                FailureRecord(
                    failure_id=custody_id,
                    category=cat_map[result.status],
                    component=f"scheduler.{spec.component}",
                    error_type=result.status.value,
                    summary=(result.reason or result.status.value)[:1000],
                    metadata={"job_id": spec.job_id, "backend": spec.backend, "priority": spec.priority},
                ),
                actor_role=AuthorityRole.CANDIDATE_RUNNER,
            )
        if self.ledger is not None:
            self.ledger.append(
                f"SCHEDULER_JOB_{result.status.value}",
                {
                    "job_id": result.job_id,
                    "status": result.status.value,
                    "backend": result.backend,
                    "priority": result.priority,
                    "wait_seconds": result.wait_seconds,
                    "run_seconds": result.run_seconds,
                    "reason": result.reason[:500],
                },
                actor_role=AuthorityRole.CANDIDATE_RUNNER,
                event_id=custody_id,
            )

    def _finalize_job_unlocked(
        self,
        st: _JobState,
        *,
        status: JobStatus,
        wait_s: float,
        run_s: float,
        reason: str,
        output: Any = None,
    ) -> None:
        st.status = status
        st.wait_seconds = wait_s
        st.run_seconds = run_s
        st.reason = reason
        st.output = output
        self._total_wait_s += wait_s
        self._total_run_s += run_s
        self._running_count = max(0, self._running_count - 1)
        self._cond.notify_all()

    def _execute_single_job(self, st: _JobState) -> JobExecutionResult:
        spec = st.spec
        wait_s = round(max(0.0, time.perf_counter() - st.submitted_mono), 6)
        decremented = False

        try:
            # Check Kaggle environment honesty & opt-in mutation rules BEFORE reserving local compute.
            if spec.backend == "kaggle":
                pre_status: JobStatus | None = None
                pre_reason = ""
                if self.kaggle_adapter is None:
                    pre_status = JobStatus.BLOCKED_BY_ENVIRONMENT
                    pre_reason = "BLOCKED_BY_ENVIRONMENT: KaggleProviderAdapter not configured"
                else:
                    try:
                        auth = self.kaggle_adapter.inspect_auth_status()
                        if not auth.configured or not auth.cli_available:
                            pre_status = JobStatus.BLOCKED_BY_ENVIRONMENT
                            pre_reason = (
                                f"BLOCKED_BY_ENVIRONMENT: Kaggle auth/CLI unavailable "
                                f"(configured={auth.configured}, cli_available={auth.cli_available})"
                            )
                        elif not spec.allow_external_mutation:
                            pre_status = JobStatus.DEFERRED
                            pre_reason = "kaggle_external_mutation_not_opted_in: set allow_external_mutation=True explicitly"
                    except (ProviderAuthError, ProviderQuotaError, ProviderUnavailableError) as exc:
                        pre_status = JobStatus.BLOCKED_BY_ENVIRONMENT
                        pre_reason = f"BLOCKED_BY_ENVIRONMENT:{type(exc).__name__}:{exc}"
                    except Exception as exc:
                        pre_status = JobStatus.FAILED
                        pre_reason = f"{type(exc).__name__}:{exc}"

                if pre_status is not None:
                    res = JobExecutionResult(
                        job_id=spec.job_id,
                        status=pre_status,
                        backend=spec.backend,
                        priority=spec.priority,
                        wait_seconds=wait_s,
                        run_seconds=0.0,
                        reason=pre_reason,
                    )
                    with self._lock:
                        self._finalize_job_unlocked(
                            st,
                            status=res.status,
                            wait_s=wait_s,
                            run_s=0.0,
                            reason=res.reason,
                            output=None,
                        )
                        decremented = True
                        self._persist_state_unlocked()
                    self._record_outcome_custody(spec, res)
                    return res

            t_run0 = time.perf_counter()
            output: Any = None
            final_status = JobStatus.COMPLETED
            reason = "completed"

            try:
                with self.resource_controller.reserve(
                    spec.component,
                    threads=spec.threads,
                    processes=spec.processes,
                    disk_mib=spec.disk_mib,
                    api_tokens=spec.api_tokens,
                    cost_usd=spec.cost_usd,
                    heavy=spec.heavy,
                    require_gpu=spec.require_gpu,
                    gpu_device_index=spec.gpu_device_index,
                    vram_mib=spec.vram_mib,
                ):
                    if st.runner is not None:
                        output = st.runner(spec)
                    else:
                        output = {"job_id": spec.job_id, "backend": spec.backend, "noop_runner": True}
            except ResourceLimitError as exc:
                final_status = JobStatus.DEFERRED
                reason = f"resource_deferred:{exc}"
            except (ProviderAuthError, ProviderQuotaError, ProviderUnavailableError) as exc:
                final_status = JobStatus.BLOCKED_BY_ENVIRONMENT
                reason = f"BLOCKED_BY_ENVIRONMENT:{type(exc).__name__}:{exc}"
            except Exception as exc:
                final_status = JobStatus.FAILED
                reason = f"{type(exc).__name__}:{exc}"

            run_s = round(max(0.0, time.perf_counter() - t_run0), 6)
            res = JobExecutionResult(
                job_id=spec.job_id,
                status=final_status,
                backend=spec.backend,
                priority=spec.priority,
                wait_seconds=wait_s,
                run_seconds=run_s,
                reason=reason,
                output=output,
            )
            with self._lock:
                self._finalize_job_unlocked(
                    st,
                    status=final_status,
                    wait_s=wait_s,
                    run_s=run_s,
                    reason=reason,
                    output=output,
                )
                decremented = True
                self._persist_state_unlocked()
            self._record_outcome_custody(spec, res)
            return res
        finally:
            if not decremented:
                with self._lock:
                    if st.status == JobStatus.RUNNING:
                        st.status = JobStatus.FAILED
                        if not st.reason:
                            st.reason = "scheduler_worker_aborted"
                    self._running_count = max(0, self._running_count - 1)
                    self._cond.notify_all()

    def _collect_ready_and_blocked_unlocked(self) -> tuple[list[_JobState], list[JobExecutionResult]]:
        """Identify ready PENDING jobs (sorted by priority desc) and propagate upstream halts."""
        blocked_results: list[JobExecutionResult] = []
        changed = True
        while changed:
            changed = False
            for jid in sorted(self._jobs.keys()):
                st = self._jobs[jid]
                if st.status != JobStatus.PENDING:
                    continue
                for dep in st.spec.dependencies:
                    if dep not in self._jobs:
                        raise ContractValidationError(f"Job {jid!r} depends on unknown job {dep!r}")
                    dst = self._jobs[dep].status
                    if dst in (
                        JobStatus.FAILED,
                        JobStatus.DEFERRED,
                        JobStatus.BLOCKED_BY_ENVIRONMENT,
                        JobStatus.CANCELLED,
                    ):
                        wait_s = round(max(0.0, time.perf_counter() - st.submitted_mono), 6)
                        st.status = JobStatus.DEFERRED
                        st.wait_seconds = wait_s
                        st.reason = f"upstream_dependency_{dst.value.lower()}:{dep}"
                        self._total_wait_s += wait_s
                        blocked_results.append(
                            JobExecutionResult(
                                job_id=jid,
                                status=st.status,
                                backend=st.spec.backend,
                                priority=st.spec.priority,
                                wait_seconds=wait_s,
                                run_seconds=0.0,
                                reason=st.reason,
                            )
                        )
                        changed = True
                        break

        ready: list[_JobState] = []
        for st in self._jobs.values():
            if st.status != JobStatus.PENDING:
                continue
            if all(self._jobs[d].status == JobStatus.COMPLETED for d in st.spec.dependencies):
                ready.append(st)
        ready.sort(key=lambda s: (-s.spec.priority, s.submit_seq, s.spec.job_id))
        return ready, blocked_results

    def run_next(self) -> JobExecutionResult | None:
        """Execute the highest-priority ready job whose DAG dependencies are satisfied."""
        chosen: _JobState | None = None
        early_result: JobExecutionResult | None = None
        blocked_specs: list[tuple[ScheduledJobSpec, JobExecutionResult]] = []

        with self._lock:
            self.validate_dag()
            ready, blocked_results = self._collect_ready_and_blocked_unlocked()
            if blocked_results:
                self._persist_state_unlocked()
                blocked_specs = [(self._jobs[bres.job_id].spec, bres) for bres in blocked_results]
            if not ready:
                early_result = blocked_results[0] if blocked_results else None
            elif self._running_count >= self.max_concurrent_jobs:
                top = ready[0]
                early_result = JobExecutionResult(
                    job_id=top.spec.job_id,
                    status=JobStatus.DEFERRED,
                    backend=top.spec.backend,
                    priority=top.spec.priority,
                    wait_seconds=0.0,
                    run_seconds=0.0,
                    reason=f"concurrency_cap_reached:{self._running_count}>={self.max_concurrent_jobs}",
                )
            else:
                chosen = ready[0]
                chosen.status = JobStatus.RUNNING
                self._running_count += 1
                self._persist_state_unlocked()

        for bspec, bres in blocked_specs:
            self._record_outcome_custody(bspec, bres)
        if chosen is None:
            return early_result
        return self._execute_single_job(chosen)

    def run_all(self, *, parallel: bool = False) -> list[JobExecutionResult]:
        """Execute all runnable jobs in priority + dependency-DAG order until quiescent."""
        self.validate_dag()
        results: list[JobExecutionResult] = []
        while True:
            blocked_specs: list[tuple[ScheduledJobSpec, JobExecutionResult]] = []
            batch: list[_JobState] = []
            should_break = False
            should_wait = False
            with self._lock:
                ready, blocked_results = self._collect_ready_and_blocked_unlocked()
                if blocked_results:
                    self._persist_state_unlocked()
                for bres in blocked_results:
                    blocked_specs.append((self._jobs[bres.job_id].spec, bres))
                    results.append(bres)
                if not ready:
                    has_pending = any(s.status == JobStatus.PENDING for s in self._jobs.values())
                    if self._running_count > 0 and has_pending:
                        should_wait = True
                    else:
                        should_break = True
                else:
                    slots = max(0, self.max_concurrent_jobs - self._running_count)
                    if slots <= 0:
                        should_wait = True
                    else:
                        batch = ready[:slots] if parallel else ready[:1]
                        for st in batch:
                            st.status = JobStatus.RUNNING
                            self._running_count += 1
                        self._persist_state_unlocked()

            for bspec, bres in blocked_specs:
                self._record_outcome_custody(bspec, bres)
            if should_break:
                break
            if should_wait:
                with self._lock:
                    has_pending = any(s.status == JobStatus.PENDING for s in self._jobs.values())
                    if self._running_count >= self.max_concurrent_jobs or (self._running_count > 0 and has_pending):
                        self._cond.wait(timeout=0.5)
                continue

            if parallel and len(batch) > 1:
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    futs = [pool.submit(self._execute_single_job, st) for st in batch]
                    for fut in as_completed(futs):
                        results.append(fut.result())
            else:
                for st in batch:
                    results.append(self._execute_single_job(st))
        return results

    def job_status(self, job_id: str) -> JobStatus:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                raise ContractValidationError(f"Unknown job_id: {job_id!r}")
            return st.status

    def _metrics_unlocked(self) -> dict[str, Any]:
        counts = {s: 0 for s in JobStatus}
        jobs_summary: list[dict[str, Any]] = []
        for st in sorted(self._jobs.values(), key=lambda x: x.submit_seq):
            counts[st.status] += 1
            jobs_summary.append(
                {
                    "job_id": st.spec.job_id,
                    "component": st.spec.component,
                    "priority": st.spec.priority,
                    "backend": st.spec.backend,
                    "dependencies": list(st.spec.dependencies),
                    "status": st.status.value,
                    "wait_s": round(st.wait_seconds, 6),
                    "run_s": round(st.run_seconds, 6),
                    "reason": st.reason,
                }
            )
        res_totals = self.resource_controller.snapshot_totals()
        res_live = self.resource_controller.snapshot()
        return {
            "schema_version": SCHEMA_VERSION,
            "queue_depth": counts[JobStatus.PENDING],
            "running": counts[JobStatus.RUNNING],
            "completed": counts[JobStatus.COMPLETED],
            "failed": counts[JobStatus.FAILED],
            "deferred": counts[JobStatus.DEFERRED],
            "blocked_by_environment": counts[JobStatus.BLOCKED_BY_ENVIRONMENT],
            "cancelled": counts[JobStatus.CANCELLED],
            "total_submitted": len(self._jobs),
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "total_wait_s": round(self._total_wait_s, 6),
            "total_run_s": round(self._total_run_s, 6),
            "resource_snapshot": {
                **res_totals,
                "live": res_live,
            },
            "jobs": jobs_summary,
        }

    def metrics(self) -> dict[str, Any]:
        """Return structured scheduler & resource observability metrics."""
        with self._lock:
            return self._metrics_unlocked()

    def snapshot(self) -> dict[str, Any]:
        """Alias for `metrics()` matching engine/controller conventions."""
        return self.metrics()


__all__ = [
    "DuplicateJobError",
    "JobExecutionResult",
    "JobStatus",
    "ScheduledJobSpec",
    "SchedulerCycleError",
    "UnifiedJobScheduler",
]
