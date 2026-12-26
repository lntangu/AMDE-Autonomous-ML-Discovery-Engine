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
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Iterator, Sequence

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


def _read_self_cgroup_v2_rel() -> str | None:
    cg_file = Path("/proc/self/cgroup")
    if not cg_file.is_file():
        return None
    for line in cg_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("0::"):
            return line[3:].strip().lstrip("/")
    return None


def _probe_cgroup_v2() -> tuple[bool, float | None, float | None, str]:
    cg_root = Path("/sys/fs/cgroup")
    if not (cg_root / "cgroup.controllers").is_file():
        return False, None, None, "cgroup_v2_not_mounted"
    controllers = (cg_root / "cgroup.controllers").read_text(encoding="utf-8", errors="ignore")
    if "memory" not in controllers.split():
        return False, None, None, "cgroup_v2_memory_controller_absent"

    # Walk from the process's actual delegated cgroup v2 directory up to the cgroup root.
    rel = _read_self_cgroup_v2_rel()
    dirs: list[Path] = []
    if rel:
        cur = (cg_root / rel).resolve()
        root_res = cg_root.resolve()
        if str(cur).startswith(str(root_res)):
            while True:
                dirs.append(cur)
                if cur == root_res:
                    break
                cur = cur.parent
    if not dirs:
        dirs = [cg_root]

    writable = any(os.access(d / "cgroup.procs", os.W_OK) for d in dirs)
    usage_mb: float | None = None
    best_max_mb: float | None = None
    best_max_path: str | None = None
    for d in dirs:
        if usage_mb is None:
            cur_f = d / "memory.current"
            if cur_f.is_file():
                try:
                    raw = cur_f.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw.isdigit():
                        usage_mb = int(raw) / (1024.0 * 1024.0)
                except OSError:
                    pass
        max_f = d / "memory.max"
        if max_f.is_file():
            try:
                raw = max_f.read_text(encoding="utf-8", errors="ignore").strip()
                if raw.isdigit():
                    val_mb = int(raw) / (1024.0 * 1024.0)
                    if best_max_mb is None or val_mb < best_max_mb:
                        best_max_mb = val_mb
                        best_max_path = str(d)
            except OSError:
                pass

    if best_max_mb is not None:
        return writable, usage_mb, best_max_mb, f"cgroup_v2_memory_max_active:{best_max_path}"
    if not writable:
        return False, usage_mb, None, "NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged"
    return True, usage_mb, None, "cgroup_v2_writable_but_memory_max_unset"


@dataclass(frozen=True)
class ScopedRunResult:
    """Structured outcome of an isolated subprocess executed via `ResourceControllerV2`."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    enforcement_level: EnforcementLevel
    memory_limit_enforced: bool
    requested_memory_mb: int
    os_enforced_limit_mb: float | None
    elapsed_ms: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "oom_killed": self.oom_killed,
            "enforcement_level": self.enforcement_level.value,
            "memory_limit_enforced": self.memory_limit_enforced,
            "requested_memory_mb": self.requested_memory_mb,
            "os_enforced_limit_mb": self.os_enforced_limit_mb,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "reason": self.reason,
        }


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
            enforced = bool(cg_max is not None)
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

    @staticmethod
    def build_scoped_memory_command(
        command: Sequence[str],
        *,
        memory_mb: int,
        cpu_quota_pct: int | None = None,
        swap_max_mb: int = 0,
    ) -> list[str]:
        """Wrap a subprocess command in a delegated Linux systemd-run cgroup v2 scope.

        Fails closed with `HardMemoryEnforcementUnavailableError` on platforms without
        `systemd-run` (Windows Job Objects are not yet wired into V7.5 core).
        """
        if not command:
            raise ValidationError("command must be non-empty")
        if int(memory_mb) < 16:
            raise ValidationError("memory_mb must be >= 16")
        if int(swap_max_mb) < 0:
            raise ValidationError("swap_max_mb must be >= 0")
        if platform.system() != "Linux":
            raise HardMemoryEnforcementUnavailableError(
                f"Delegated cgroup v2 scoping unavailable on {platform.system()}"
            )
        sr = shutil.which("systemd-run")
        if not sr:
            raise HardMemoryEnforcementUnavailableError(
                "systemd-run not found; cannot enforce delegated cgroup v2 MemoryMax"
            )
        wrapped = [
            sr,
            "--user",
            "--scope",
            "-q",
            "-p",
            "OOMPolicy=kill",
            "-p",
            f"MemoryMax={int(memory_mb)}M",
            "-p",
            f"MemorySwapMax={int(swap_max_mb)}M",
        ]
        if cpu_quota_pct is not None:
            if int(cpu_quota_pct) < 1:
                raise ValidationError("cpu_quota_pct must be >= 1")
            wrapped.extend(["-p", f"CPUQuota={int(cpu_quota_pct)}%"])
        wrapped.extend(str(part) for part in command)
        return wrapped

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        if platform.system() != "Windows":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except OSError:
                proc.kill()
        else:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    @classmethod
    def run_scoped_subprocess(
        cls,
        command: Sequence[str],
        *,
        memory_mb: int,
        timeout_s: float = 30.0,
        cpu_quota_pct: int | None = None,
        swap_max_mb: int = 0,
        require_hard_limit: bool = True,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> ScopedRunResult:
        """Execute a subprocess under real OS cgroup v2 containment with safe cleanup.

        Never reports simulated enforcement: if delegated cgroup v2 (`systemd-run --user --scope`)
        is unavailable, raises `HardMemoryEnforcementUnavailableError` when `require_hard_limit=True`,
        or runs truthfully as `MONITORED`/`UNSUPPORTED` (`memory_limit_enforced=False`) otherwise.
        On Linux/POSIX, runs in a new process session so timeout kills the entire process group
        and leaves zero orphan child workers.
        """
        if not command:
            raise ValidationError("command must be non-empty")
        if int(memory_mb) < 16 or timeout_s <= 0:
            raise ValidationError("memory_mb must be >= 16 and timeout_s > 0")

        enforced = False
        reason = ""
        argv: list[str]
        level: EnforcementLevel
        os_limit: float | None = None
        if platform.system() == "Linux" and shutil.which("systemd-run"):
            candidate = cls.build_scoped_memory_command(
                command,
                memory_mb=memory_mb,
                cpu_quota_pct=cpu_quota_pct,
                swap_max_mb=swap_max_mb,
            )
            # Probe delegated user bus availability without running the payload yet.
            probe = subprocess.run(
                cls.build_scoped_memory_command(["/bin/true"], memory_mb=max(16, int(memory_mb))),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if probe.returncode == 0:
                argv = candidate
                enforced = True
                level = EnforcementLevel.ENFORCED
                os_limit = float(int(memory_mb))
                reason = f"systemd_run_user_scope_memory_max_{int(memory_mb)}M_swap_{int(swap_max_mb)}M"
            else:
                reason = f"NOT_AVAILABLE_IN_RUNNER:systemd_user_scope_failed:{probe.stderr.strip()[:120]}"
                if require_hard_limit:
                    raise HardMemoryEnforcementUnavailableError(reason)
                argv = [str(p) for p in command]
                level = EnforcementLevel.MONITORED
        else:
            sys_name = platform.system()
            reason = (
                "win32_job_object_backend_not_implemented_or_verified"
                if sys_name == "Windows"
                else f"delegated_cgroup_v2_unavailable_on_{sys_name.lower()}"
            )
            if require_hard_limit:
                raise HardMemoryEnforcementUnavailableError(reason)
            argv = [str(p) for p in command]
            level = EnforcementLevel.MONITORED if sys_name == "Linux" else EnforcementLevel.UNSUPPORTED

        t0 = time.perf_counter()
        timed_out = False
        stdout_s = ""
        stderr_s = ""
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "cwd": str(cwd) if cwd is not None else None,
            "env": env,
        }
        if platform.system() != "Windows":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(argv, **popen_kwargs)
        try:
            stdout_s, stderr_s = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            cls._terminate_process_group(proc)
            try:
                stdout_s, stderr_s = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                stdout_s, stderr_s = "", ""
        except BaseException:
            cls._terminate_process_group(proc)
            raise

        el_ms = (time.perf_counter() - t0) * 1000.0
        rc = proc.returncode
        oom = bool(enforced and not timed_out and rc in (-9, 137))
        return ScopedRunResult(
            returncode=rc,
            stdout=stdout_s,
            stderr=stderr_s,
            timed_out=timed_out,
            oom_killed=oom,
            enforcement_level=level,
            memory_limit_enforced=enforced,
            requested_memory_mb=int(memory_mb),
            os_enforced_limit_mb=os_limit,
            elapsed_ms=el_ms,
            reason=reason,
        )
