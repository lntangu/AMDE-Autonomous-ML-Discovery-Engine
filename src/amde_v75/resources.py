"""Canonical `ResourceControllerV2` with reality-based enforcement contract (C5 / PR-022).

Explicit enforcement states:
- `ENFORCED`: OS kernel hard limit is active and verified for the current process/cgroup.
- `MONITORED`: Runtime telemetry/polling only; OS is NOT enforcing a hard RAM cap.
- `ESTIMATED`: Heuristic projection without direct kernel measurement.
- `UNSUPPORTED`: Platform provides no supported unprivileged hard-RAM enforcement backend.

Never sets `memory_limit_enforced=True` from RSS polling alone.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import platform
import threading
from typing import Any, Iterator

try:
    import resource as _posix_resource  # type: ignore[import-not-found]
except ImportError:
    _posix_resource = None  # type: ignore[assignment]

from amde_v75.core import AmdeV75Error, ValidationError


class EnforcementLevel(str, Enum):
    ENFORCED = "ENFORCED"
    MONITORED = "MONITORED"
    ESTIMATED = "ESTIMATED"
    UNSUPPORTED = "UNSUPPORTED"


class HardMemoryEnforcementUnavailableError(AmdeV75Error):
    """Raised (fail-closed) when `require_hard_limit=True` but OS hard RAM enforcement is unavailable."""


@dataclass(frozen=True)
class ResourceProfile:
    max_threads: int = 4
    requested_memory_mb: float = 2048.0
    configured_limit_mb: float = 2048.0
    max_disk_reserve_mb: float = 512.0
    require_hard_limit: bool = False

    def __post_init__(self) -> None:
        if self.max_threads < 1:
            raise ValidationError("max_threads must be >= 1")
        if self.requested_memory_mb <= 0 or self.configured_limit_mb <= 0:
            raise ValidationError("memory limits must be > 0")


@dataclass(frozen=True)
class MemoryReport:
    platform_system: str
    backend: str
    requested_memory_mb: float
    configured_limit_mb: float
    os_enforced_limit_mb: float | None
    observed_rss_mb: float | None
    peak_rss_mb: float | None
    cgroup_usage_mb: float | None
    cgroup_v2_writable: bool
    enforcement_level: EnforcementLevel
    memory_limit_enforced: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform_system": self.platform_system,
            "backend": self.backend,
            "requested_memory_mb": self.requested_memory_mb,
            "configured_limit_mb": self.configured_limit_mb,
            "os_enforced_limit_mb": self.os_enforced_limit_mb,
            "observed_rss_mb": round(self.observed_rss_mb, 2) if self.observed_rss_mb is not None else None,
            "peak_rss_mb": round(self.peak_rss_mb, 2) if self.peak_rss_mb is not None else None,
            "cgroup_usage_mb": round(self.cgroup_usage_mb, 2) if self.cgroup_usage_mb is not None else None,
            "cgroup_v2_writable": self.cgroup_v2_writable,
            "enforcement_level": self.enforcement_level.value,
            "memory_limit_enforced": self.memory_limit_enforced,
            "reason": self.reason,
        }


def _read_rss_mb() -> tuple[float | None, float | None]:
    sys_name = platform.system()
    if sys_name == "Linux":
        status = Path("/proc/self/status")
        if status.is_file():
            rss = None
            hwm = None
            for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    if line.startswith("VmRSS:"):
                        rss = int(parts[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        hwm = int(parts[1]) / 1024.0
            if rss is not None or hwm is not None:
                return rss, hwm
    if sys_name in ("Linux", "Darwin") and _posix_resource is not None:
        raw = _posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        peak = raw / (1024.0 * 1024.0) if sys_name == "Darwin" else raw / 1024.0
        return None, float(peak)
    return None, None


def _probe_cgroup_v2() -> tuple[bool, float | None, float | None, str]:
    cg = Path("/sys/fs/cgroup")
    if not (cg / "cgroup.controllers").is_file():
        return False, None, None, "cgroup_v2_not_mounted"
    controllers = (cg / "cgroup.controllers").read_text(encoding="utf-8", errors="ignore")
    if "memory" not in controllers.split():
        return False, None, None, "cgroup_v2_memory_controller_absent"
    writable = os.access(cg / "cgroup.procs", os.W_OK)
    usage_mb: float | None = None
    max_mb: float | None = None
    cur_f = cg / "memory.current"
    if cur_f.is_file():
        raw = cur_f.read_text(encoding="utf-8", errors="ignore").strip()
        if raw.isdigit():
            usage_mb = int(raw) / (1024.0 * 1024.0)
    max_f = cg / "memory.max"
    if max_f.is_file():
        raw = max_f.read_text(encoding="utf-8", errors="ignore").strip()
        if raw.isdigit():
            max_mb = int(raw) / (1024.0 * 1024.0)
    if not writable:
        return False, usage_mb, None, "NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged"
    if max_mb is None:
        return True, usage_mb, None, "cgroup_v2_writable_but_memory_max_unset"
    return True, usage_mb, max_mb, "cgroup_v2_memory_max_active"


class ResourceControllerV2:
    """Thread-safe admission controller & truthful OS-capability memory reporter."""

    def __init__(self, profile: ResourceProfile | None = None) -> None:
        self.profile = profile or ResourceProfile()
        self._lock = threading.Lock()
        self._threads_in_use = 0
        self._peak_threads = 0

    def verify_enforcement(self, *, require_hard_limit: bool | None = None) -> MemoryReport:
        must_enforce = self.profile.require_hard_limit if require_hard_limit is None else require_hard_limit
        sys_name = platform.system()
        rss_mb, peak_mb = _read_rss_mb()
        if sys_name == "Linux":
            cg_writable, cg_usage, cg_max, reason = _probe_cgroup_v2()
            enforced = bool(cg_writable and cg_max is not None)
            level = EnforcementLevel.ENFORCED if enforced else EnforcementLevel.MONITORED
            backend = "linux_cgroup_v2" if enforced else "linux_proc_rss_monitor"
            report = MemoryReport(
                platform_system=sys_name,
                backend=backend,
                requested_memory_mb=self.profile.requested_memory_mb,
                configured_limit_mb=self.profile.configured_limit_mb,
                os_enforced_limit_mb=cg_max if enforced else None,
                observed_rss_mb=rss_mb,
                peak_rss_mb=peak_mb,
                cgroup_usage_mb=cg_usage,
                cgroup_v2_writable=cg_writable,
                enforcement_level=level,
                memory_limit_enforced=enforced,
                reason=reason,
            )
        elif sys_name == "Windows":
            # Win32 Job Objects cap commit charge (not physical RSS) and are not wired into V7.5 core yet.
            report = MemoryReport(
                platform_system=sys_name,
                backend="windows_no_rss_backend",
                requested_memory_mb=self.profile.requested_memory_mb,
                configured_limit_mb=self.profile.configured_limit_mb,
                os_enforced_limit_mb=None,
                observed_rss_mb=rss_mb,
                peak_rss_mb=peak_mb,
                cgroup_usage_mb=None,
                cgroup_v2_writable=False,
                enforcement_level=EnforcementLevel.UNSUPPORTED,
                memory_limit_enforced=False,
                reason="win32_job_object_caps_commit_not_physical_rss_and_not_initialized",
            )
        else:
            # macOS and other POSIX systems: do not emulate cgroups.
            report = MemoryReport(
                platform_system=sys_name,
                backend="posix_rusage_monitor" if peak_mb is not None else "none",
                requested_memory_mb=self.profile.requested_memory_mb,
                configured_limit_mb=self.profile.configured_limit_mb,
                os_enforced_limit_mb=None,
                observed_rss_mb=rss_mb,
                peak_rss_mb=peak_mb,
                cgroup_usage_mb=None,
                cgroup_v2_writable=False,
                enforcement_level=EnforcementLevel.UNSUPPORTED,
                memory_limit_enforced=False,
                reason=f"hard_ram_enforcement_unsupported_on_{sys_name.lower()}",
            )

        if must_enforce and not report.memory_limit_enforced:
            raise HardMemoryEnforcementUnavailableError(
                f"Hard memory enforcement requested (require_hard_limit=True) but unavailable on "
                f"{report.platform_system}: backend={report.backend}, level={report.enforcement_level.value}, "
                f"reason={report.reason}"
            )
        return report

    @contextmanager
    def reserve_threads(self, component: str, threads: int = 1) -> Iterator[None]:
        if threads < 1:
            raise ValidationError("threads must be >= 1")
        with self._lock:
            if self._threads_in_use + threads > self.profile.max_threads:
                raise RuntimeError(
                    f"Thread admission denied for {component}: requested={threads}, "
                    f"in_use={self._threads_in_use}, max={self.profile.max_threads}"
                )
            self._threads_in_use += threads
            if self._threads_in_use > self._peak_threads:
                self._peak_threads = self._threads_in_use
        try:
            yield
        finally:
            with self._lock:
                self._threads_in_use -= threads

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            t_cur, t_peak = self._threads_in_use, self._peak_threads
        return {
            "threads_in_use": t_cur,
            "peak_threads": t_peak,
            "max_threads": self.profile.max_threads,
            "memory": self.verify_enforcement().to_dict(),
        }
