"""Central Resource Controller, hardened environment scrubbing, and honest telemetry."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator, Mapping

import psutil

from .contracts import (
    CanonicalRecord,
    MetricStatus,
    ResourceBudget,
    ResourceLimitError,
    ResourceSnapshot,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
)

THREAD_LIMIT_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)

_SECRET_ENV_SUBSTRINGS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTH",
    "CREDENTIAL",
    "COOKIE",
    "SESSION",
    "AWS_",
    "AZURE_",
    "GCP_",
    "GOOGLE_APPLICATION_",
    "OPENAI",
    "ANTHROPIC",
    "GEMINI",
    "HF_TOKEN",
    "HUGGING_FACE",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "PRIVATE",
    "DATABASE_URL",
)

_ALLOWED_BASELINE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "OS",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "LANG",
        "LC_ALL",
    }
)


def scrub_environment(
    base_env: Mapping[str, str] | None = None,
    *,
    worker_threads: int = 1,
    allow_gpu: bool = False,
    allow_network: bool = False,
    temp_dir: str | Path | None = None,
    pythonpath: str | None = None,
    strict_allowlist: bool = True,
) -> dict[str, str]:
    """Build a scrubbed, thread-capped worker environment closing AIM V3 RR-08."""
    require_int_not_bool(worker_threads, "worker_threads", min_value=1, max_value=4)
    src = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for k, v in src.items():
        uk = k.upper()
        if any(tok in uk for tok in _SECRET_ENV_SUBSTRINGS):
            continue
        if strict_allowlist and uk not in _ALLOWED_BASELINE_ENV_KEYS:
            continue
        cleaned[k] = str(v)

    t_val = str(worker_threads)
    for var in THREAD_LIMIT_ENV_VARS:
        cleaned[var] = t_val

    cleaned["PYTHONUTF8"] = "1"
    cleaned["PYTHONIOENCODING"] = "utf-8"
    cleaned["PYTHONDONTWRITEBYTECODE"] = "1"
    cleaned["PYTHONNOUSERSITE"] = cleaned.get("PYTHONNOUSERSITE", "0")

    if not allow_gpu:
        cleaned["CUDA_VISIBLE_DEVICES"] = ""
        cleaned["HIP_VISIBLE_DEVICES"] = ""
        cleaned["ROCR_VISIBLE_DEVICES"] = ""

    if not allow_network:
        # Defense-in-depth hints; NOT a kernel network firewall (documented in isolation.py).
        cleaned["HF_HUB_OFFLINE"] = "1"
        cleaned["TRANSFORMERS_OFFLINE"] = "1"
        cleaned["PIP_NO_INDEX"] = "1"
        cleaned["NO_PROXY"] = "*"
        for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            cleaned.pop(proxy_key, None)

    if temp_dir is not None:
        td = str(Path(temp_dir))
        cleaned["TMP"] = td
        cleaned["TEMP"] = td
        cleaned["TMPDIR"] = td

    if pythonpath is not None:
        cleaned["PYTHONPATH"] = pythonpath

    return cleaned


@dataclass(frozen=True)
class HostResourceState(CanonicalRecord):
    """Snapshot of host resources collected without importing torch/CUDA."""

    logical_cpus: int
    total_ram_gib: float
    free_ram_gib: float
    disk_free_gib: float | None
    gpu_vram_total_mib: float | None
    gpu_status: str
    schema_version: str = SCHEMA_VERSION


def probe_host_resources(disk_path: str | Path | None = None) -> HostResourceState:
    vm = psutil.virtual_memory()
    disk_free_gib: float | None = None
    if disk_path is not None:
        try:
            du = psutil.disk_usage(str(disk_path))
            disk_free_gib = round(du.free / (1024.0**3), 3)
        except OSError:
            disk_free_gib = None
    return HostResourceState(
        logical_cpus=int(psutil.cpu_count(logical=True) or 1),
        total_ram_gib=round(vm.total / (1024.0**3), 3),
        free_ram_gib=round(vm.available / (1024.0**3), 3),
        disk_free_gib=disk_free_gib,
        gpu_vram_total_mib=None,
        gpu_status="NOT_PROBED_CPU_FIRST",
    )


def sample_process_memory_mib(pid: int | None = None) -> tuple[float | None, float | None, str]:
    """Return (rss_mib, commit_or_private_mib, commit_label). Never invents missing metrics."""
    try:
        proc = psutil.Process(pid) if pid is not None else psutil.Process(os.getpid())
        mi = proc.memory_info()
        rss_mib = round(mi.rss / (1024.0**2), 3)
        if os.name == "nt" and hasattr(mi, "private"):
            return rss_mib, round(mi.private / (1024.0**2), 3), "windows_private_commit"
        if hasattr(mi, "vms"):
            return rss_mib, round(mi.vms / (1024.0**2), 3), "virtual_vms"
        return rss_mib, None, "UNAVAILABLE"
    except (psutil.Error, OSError):
        return None, None, "UNAVAILABLE"


@dataclass
class ResourceUsageTotals:
    """Cumulative accounting across all leases sharing a CentralResourceController."""

    leases_granted: int = 0
    leases_rejected: int = 0
    active_threads: int = 0
    active_processes: int = 0
    reserved_disk_mib: float = 0.0
    total_wall_seconds: float = 0.0
    total_cpu_seconds: float = 0.0
    peak_rss_mib: float | None = None
    peak_commit_mib: float | None = None
    min_free_ram_gib: float | None = None
    total_gpu_vram_mib: float | None = None
    total_api_tokens: int = 0
    total_cost_usd: float = 0.0
    by_component: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "leases_granted": self.leases_granted,
            "leases_rejected": self.leases_rejected,
            "active_threads": self.active_threads,
            "active_processes": self.active_processes,
            "reserved_disk_mib": round(self.reserved_disk_mib, 3),
            "total_wall_seconds": round(self.total_wall_seconds, 6),
            "total_cpu_seconds": round(self.total_cpu_seconds, 6),
            "peak_rss_mib": self.peak_rss_mib,
            "peak_commit_mib": self.peak_commit_mib,
            "min_free_ram_gib": self.min_free_ram_gib,
            "total_gpu_vram_mib": self.total_gpu_vram_mib,
            "total_api_tokens": self.total_api_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "by_component": {k: dict(v) for k, v in sorted(self.by_component.items())},
        }


class CentralResourceController:
    """Thread-safe shared resource budget coordinator for all AIM ULTRA subsystems."""

    def __init__(self, budget: ResourceBudget | None = None, *, disk_root: str | Path | None = None) -> None:
        self.budget = budget or ResourceBudget()
        self.disk_root = Path(disk_root) if disk_root is not None else Path.cwd()
        self._lock = threading.Lock()
        self._totals = ResourceUsageTotals()

    def check_heavy_ram_headroom(self) -> HostResourceState:
        state = probe_host_resources(self.disk_root)
        with self._lock:
            if self._totals.min_free_ram_gib is None or state.free_ram_gib < self._totals.min_free_ram_gib:
                self._totals.min_free_ram_gib = state.free_ram_gib
        if state.free_ram_gib < self.budget.min_free_ram_gib:
            with self._lock:
                self._totals.leases_rejected += 1
            raise ResourceLimitError(
                f"Free physical RAM {state.free_ram_gib:.2f} GiB < required floor {self.budget.min_free_ram_gib:.2f} GiB"
            )
        return state

    @contextmanager
    def reserve(
        self,
        component: str,
        *,
        threads: int = 1,
        processes: int = 0,
        disk_mib: float = 0.0,
        api_tokens: int = 0,
        cost_usd: float = 0.0,
        heavy: bool = False,
        require_gpu: bool = False,
    ) -> Iterator[str]:
        require_int_not_bool(threads, "threads", min_value=0, max_value=self.budget.max_logical_threads)
        require_int_not_bool(processes, "processes", min_value=0, max_value=self.budget.max_processes)
        require_finite_float(disk_mib, "disk_mib", min_value=0.0)
        require_int_not_bool(api_tokens, "api_tokens", min_value=0)
        require_finite_float(cost_usd, "cost_usd", min_value=0.0)

        if require_gpu and not self.budget.allow_gpu:
            with self._lock:
                self._totals.leases_rejected += 1
            raise ResourceLimitError(f"Component {component!r} requested GPU but budget.allow_gpu=False")

        if heavy:
            self.check_heavy_ram_headroom()

        with self._lock:
            if self._totals.active_threads + threads > self.budget.max_logical_threads:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Thread budget exceeded for {component!r}: "
                    f"{self._totals.active_threads}+{threads} > {self.budget.max_logical_threads}"
                )
            if self._totals.active_processes + processes > self.budget.max_processes:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Process budget exceeded for {component!r}: "
                    f"{self._totals.active_processes}+{processes} > {self.budget.max_processes}"
                )
            if self._totals.reserved_disk_mib + disk_mib > self.budget.max_disk_mib:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Disk budget exceeded for {component!r}: "
                    f"{self._totals.reserved_disk_mib}+{disk_mib} > {self.budget.max_disk_mib} MiB"
                )
            if self._totals.total_api_tokens + api_tokens > self.budget.max_api_tokens:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"API token budget exceeded for {component!r}: "
                    f"{self._totals.total_api_tokens}+{api_tokens} > {self.budget.max_api_tokens}"
                )
            if self._totals.total_cost_usd + cost_usd > self.budget.max_cost_usd + 1e-12:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Cost budget exceeded for {component!r}: "
                    f"{self._totals.total_cost_usd}+{cost_usd} > ${self.budget.max_cost_usd:.4f}"
                )

            self._totals.active_threads += threads
            self._totals.active_processes += processes
            self._totals.reserved_disk_mib += disk_mib
            self._totals.total_api_tokens += api_tokens
            self._totals.total_cost_usd += cost_usd
            self._totals.leases_granted += 1
            comp = self._totals.by_component.setdefault(
                component,
                {"leases": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "peak_rss_mib": None, "peak_commit_mib": None},
            )
            comp["leases"] += 1

        t0 = time.perf_counter()
        try:
            yield component
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            with self._lock:
                self._totals.active_threads = max(0, self._totals.active_threads - threads)
                self._totals.active_processes = max(0, self._totals.active_processes - processes)
                self._totals.reserved_disk_mib = max(0.0, self._totals.reserved_disk_mib - disk_mib)
                self._totals.total_wall_seconds += elapsed
                comp = self._totals.by_component[component]
                comp["wall_seconds"] = round(comp["wall_seconds"] + elapsed, 6)

    def record_snapshot(self, component: str, snap: ResourceSnapshot) -> None:
        """Record measured snapshot values honestly (None values never overwrite or get fabricated)."""
        with self._lock:
            comp = self._totals.by_component.setdefault(
                component,
                {"leases": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "peak_rss_mib": None, "peak_commit_mib": None},
            )
            if snap.cpu_seconds is not None:
                self._totals.total_cpu_seconds += snap.cpu_seconds
                comp["cpu_seconds"] = round(comp["cpu_seconds"] + snap.cpu_seconds, 6)
            if snap.peak_rss_mib is not None:
                if self._totals.peak_rss_mib is None or snap.peak_rss_mib > self._totals.peak_rss_mib:
                    self._totals.peak_rss_mib = snap.peak_rss_mib
                if comp["peak_rss_mib"] is None or snap.peak_rss_mib > comp["peak_rss_mib"]:
                    comp["peak_rss_mib"] = snap.peak_rss_mib
            if snap.peak_commit_mib is not None:
                if self._totals.peak_commit_mib is None or snap.peak_commit_mib > self._totals.peak_commit_mib:
                    self._totals.peak_commit_mib = snap.peak_commit_mib
                if comp["peak_commit_mib"] is None or snap.peak_commit_mib > comp["peak_commit_mib"]:
                    comp["peak_commit_mib"] = snap.peak_commit_mib
            for free_val in (snap.free_ram_gib_before, snap.free_ram_gib_after):
                if free_val is not None:
                    if self._totals.min_free_ram_gib is None or free_val < self._totals.min_free_ram_gib:
                        self._totals.min_free_ram_gib = free_val
            if snap.gpu_vram_mib is not None:
                self._totals.total_gpu_vram_mib = (self._totals.total_gpu_vram_mib or 0.0) + snap.gpu_vram_mib

    def check_compliance(
        self,
        snap: ResourceSnapshot,
        *,
        require_job_object_on_windows: bool = True,
        require_measured_memory: bool = True,
    ) -> tuple[bool, tuple[str, ...]]:
        violations: list[str] = []
        if require_measured_memory:
            if snap.peak_rss_mib is None:
                violations.append("peak_rss_mib unavailable")
            if snap.wall_seconds is None:
                violations.append("wall_seconds unavailable")
        if snap.peak_rss_mib is not None and snap.peak_rss_mib > self.budget.max_rss_mib:
            violations.append(f"peak_rss_mib={snap.peak_rss_mib:.2f} > {self.budget.max_rss_mib:.2f}")
        if snap.peak_commit_mib is not None and snap.peak_commit_mib > self.budget.max_commit_mib:
            violations.append(f"peak_commit_mib={snap.peak_commit_mib:.2f} > {self.budget.max_commit_mib:.2f}")
        if snap.wall_seconds is not None and snap.wall_seconds > self.budget.max_wall_seconds:
            violations.append(f"wall_seconds={snap.wall_seconds:.3f} > {self.budget.max_wall_seconds:.3f}")
        if snap.cpu_seconds is not None and snap.cpu_seconds > self.budget.max_cpu_seconds:
            violations.append(f"cpu_seconds={snap.cpu_seconds:.3f} > {self.budget.max_cpu_seconds:.3f}")
        if snap.disk_written_mib is not None and snap.disk_written_mib > self.budget.max_disk_mib:
            violations.append(f"disk_written_mib={snap.disk_written_mib:.2f} > {self.budget.max_disk_mib:.2f}")
        if snap.peak_process_count is not None and snap.peak_process_count > self.budget.max_processes:
            violations.append(f"peak_process_count={snap.peak_process_count} > {self.budget.max_processes}")
        if snap.gpu_vram_mib is not None and snap.gpu_vram_mib > self.budget.max_vram_mib:
            violations.append(f"gpu_vram_mib={snap.gpu_vram_mib:.2f} > {self.budget.max_vram_mib:.2f}")
        if snap.api_tokens_used > self.budget.max_api_tokens:
            violations.append(f"api_tokens_used={snap.api_tokens_used} > {self.budget.max_api_tokens}")
        if snap.cost_usd > self.budget.max_cost_usd + 1e-12:
            violations.append(f"cost_usd={snap.cost_usd:.6f} > {self.budget.max_cost_usd:.6f}")
        if os.name == "nt" and require_job_object_on_windows:
            if snap.job_object_assigned is not True:
                violations.append("Windows Job Object was not assigned to isolated worker")
            if snap.metric_status.get("peak_commit_mib") != MetricStatus.MEASURED.value:
                violations.append("Windows peak_commit_mib was not measured")
        return (len(violations) == 0, tuple(violations))

    def snapshot_totals(self) -> dict[str, Any]:
        with self._lock:
            return self._totals.to_dict()
