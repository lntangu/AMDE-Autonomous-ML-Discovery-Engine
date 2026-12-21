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
    """Deprecated compatibility facade delegating 100% to canonical `ResourceControllerV2`.

    Retains legacy API (`budget`, `disk_root`, `reserve`, `check_heavy_ram_headroom`,
    `record_snapshot`, `check_compliance`, `snapshot_totals`) without maintaining a
    second lock, counter set, or competing resource-control authority.
    """

    def __init__(self, budget: ResourceBudget | None = None, *, disk_root: str | Path | None = None) -> None:
        from .resource_v2 import ResourceControllerV2

        self._delegate = ResourceControllerV2.from_budget(budget, disk_root=disk_root, profile_id="LEGACY_FACADE")

    @property
    def canonical_controller(self) -> Any:
        return self._delegate

    @property
    def budget(self) -> ResourceBudget:
        return self._delegate.budget

    @property
    def disk_root(self) -> Path:
        return self._delegate.disk_root

    @property
    def profile(self) -> Any:
        return self._delegate.profile

    def check_heavy_ram_headroom(self) -> HostResourceState:
        return self._delegate.check_heavy_ram_headroom()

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
    ) -> Any:
        return self._delegate.reserve(
            component,
            threads=threads,
            processes=processes,
            disk_mib=disk_mib,
            api_tokens=api_tokens,
            cost_usd=cost_usd,
            heavy=heavy,
            require_gpu=require_gpu,
        )

    def record_snapshot(self, component: str, snap: ResourceSnapshot) -> None:
        self._delegate.record_snapshot(component, snap)

    def check_compliance(
        self,
        snap: ResourceSnapshot,
        *,
        require_job_object_on_windows: bool = True,
        require_measured_memory: bool = True,
    ) -> tuple[bool, tuple[str, ...]]:
        return self._delegate.check_compliance(
            snap,
            require_job_object_on_windows=require_job_object_on_windows,
            require_measured_memory=require_measured_memory,
        )

    def snapshot_totals(self) -> dict[str, Any]:
        return self._delegate.snapshot_totals()

    def snapshot(self) -> dict[str, Any]:
        return self._delegate.snapshot()
