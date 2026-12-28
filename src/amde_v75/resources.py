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
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Sequence
import uuid

_UNIT_NAME_RE = re.compile(r"^[A-Za-z0-9._:@-]+\.scope$")
_MAX_RECEIPT_BYTES = 16 * 1024
_MAX_STDIO_BYTES = 4 * 1024 * 1024


def _start_capped_reader(stream: Any, max_bytes: int) -> tuple[threading.Thread, list[bytes], list[bool]]:
    """Drain a binary pipe into memory up to `max_bytes`, discarding overflow so child never blocks."""
    chunks: list[bytes] = []
    truncated = [False]

    def _run() -> None:
        kept = 0
        try:
            while True:
                data = stream.read(65536)
                if not data:
                    break
                if kept < max_bytes:
                    take = min(len(data), max_bytes - kept)
                    chunks.append(data[:take])
                    kept += take
                    if take < len(data):
                        truncated[0] = True
                else:
                    truncated[0] = True
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t, chunks, truncated


def _finalize_stream(chunks: list[bytes], truncated: list[bool]) -> str:
    txt = b"".join(list(chunks)).decode("utf-8", errors="replace")
    if truncated[0]:
        txt += "\n...[truncated by amde_v75 ResourceControllerV2]\n"
    return txt


def _run_proc_stdio_capped(
    proc: Any,
    timeout_s: float,
    max_bytes: int,
    on_timeout: Any,
    on_abort: Any,
) -> tuple[bool, str, str]:
    """Wait on `proc` while bounding captured stdout/stderr to `max_bytes` per stream."""
    p_out = getattr(proc, "stdout", None)
    p_err = getattr(proc, "stderr", None)
    timed_out = False
    if p_out is not None and p_err is not None:
        out_t, out_chunks, out_trunc = _start_capped_reader(p_out, max_bytes)
        err_t, err_chunks, err_trunc = _start_capped_reader(p_err, max_bytes)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            on_timeout()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        except BaseException:
            on_abort()
            raise
        finally:
            out_t.join(timeout=1.5)
            err_t.join(timeout=1.5)
        return timed_out, _finalize_stream(out_chunks, out_trunc), _finalize_stream(err_chunks, err_trunc)

    # Compatibility path for test doubles that implement only communicate().
    raw_out: Any = ""
    raw_err: Any = ""
    try:
        raw_out, raw_err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        on_timeout()
        try:
            raw_out, raw_err = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            raw_out, raw_err = "", ""
    except BaseException:
        on_abort()
        raise

    def _norm(val: Any) -> str:
        if isinstance(val, (bytes, bytearray)):
            trunc = len(val) > max_bytes
            s = bytes(val[:max_bytes]).decode("utf-8", errors="replace")
        else:
            s_all = str(val or "")
            trunc = len(s_all) > max_bytes
            s = s_all[:max_bytes]
        return s + ("\n...[truncated by amde_v75 ResourceControllerV2]\n" if trunc else "")

    return timed_out, _norm(raw_out), _norm(raw_err)

try:
    import resource as _posix_resource  # type: ignore[import-not-found]
except ImportError:
    _posix_resource = None  # type: ignore[assignment]

from amde_v75.core import AmdeV75Error, ValidationError


class EnforcementLevel(str, Enum):
    ENFORCED = "ENFORCED"
    ENFORCED_COMMIT_ONLY = "ENFORCED_COMMIT_ONLY"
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
        if cur.is_relative_to(root_res):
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
    termination_cause: str = "unknown"
    scope_verified: bool = False
    systemd_result: str | None = None
    verified_cgroup_limits: dict[str, Any] | None = None
    unit_name: str | None = None
    limit_kind: str = "none"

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
            "termination_cause": self.termination_cause,
            "scope_verified": self.scope_verified,
            "systemd_result": self.systemd_result,
            "verified_cgroup_limits": self.verified_cgroup_limits,
            "unit_name": self.unit_name,
            "limit_kind": self.limit_kind,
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
            # Win32 Job Objects cap commit charge (not physical RSS). Physical-RSS enforcement stays
            # UNSUPPORTED here; commit-charge containment is opt-in via allow_win32_commit_limit=True.
            from amde_v75._win32_job import probe_win32_job_available

            win_ok, win_reason = probe_win32_job_available()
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
                reason=(
                    "win32_job_object_caps_commit_not_physical_rss:opt_in_via_allow_win32_commit_limit"
                    if win_ok
                    else f"win32_job_object_unavailable:{win_reason}"
                ),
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
        unit_name: str | None = None,
    ) -> list[str]:
        """Wrap a subprocess command in a delegated Linux systemd-run cgroup v2 scope.

        Fails closed with `HardMemoryEnforcementUnavailableError` on platforms without
        `systemd-run` (Windows Job Objects are not yet wired into V7.5 core).
        """
        if not command:
            raise ValidationError("command must be non-empty")
        if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb < 16:
            raise ValidationError("memory_mb must be an integer >= 16")
        if isinstance(swap_max_mb, bool) or not isinstance(swap_max_mb, int) or swap_max_mb < 0:
            raise ValidationError("swap_max_mb must be an integer >= 0")
        if unit_name is not None and not _UNIT_NAME_RE.match(unit_name):
            raise ValidationError(f"Invalid systemd scope unit_name: {unit_name!r}")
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
        ]
        if unit_name:
            wrapped.append(f"--unit={unit_name}")
        wrapped.extend(
            [
                "-p",
                "OOMPolicy=kill",
                "-p",
                f"MemoryMax={int(memory_mb)}M",
                "-p",
                f"MemorySwapMax={int(swap_max_mb)}M",
            ]
        )
        if cpu_quota_pct is not None:
            if isinstance(cpu_quota_pct, bool) or not isinstance(cpu_quota_pct, int) or cpu_quota_pct < 1:
                raise ValidationError("cpu_quota_pct must be an integer >= 1")
            wrapped.extend(["-p", f"CPUQuota={int(cpu_quota_pct)}%"])
        wrapped.append("--")
        wrapped.extend(str(part) for part in command)
        return wrapped

    @staticmethod
    def _stop_systemd_unit(unit_name: str) -> None:
        sc = shutil.which("systemctl")
        if not sc or not unit_name:
            return
        try:
            subprocess.run(
                [sc, "--user", "stop", unit_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    @staticmethod
    def _query_systemd_unit_result(unit_name: str) -> str | None:
        sc = shutil.which("systemctl")
        if not sc or not unit_name:
            return None
        try:
            proc = subprocess.run(
                [sc, "--user", "show", unit_name, "-p", "Result", "--value"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            val = proc.stdout.strip()
            return val if (proc.returncode == 0 and val) else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    @staticmethod
    def _reset_failed_systemd_unit(unit_name: str) -> None:
        sc = shutil.which("systemctl")
        if not sc or not unit_name:
            return
        try:
            subprocess.run(
                [sc, "--user", "reset-failed", unit_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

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
        allow_win32_commit_limit: bool = False,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> ScopedRunResult:
        """Execute a subprocess under real OS cgroup v2 containment with verified cause attribution.

        Key invariants:
        - Uses the exact requested `memory_mb`, `swap_max_mb`, `cpu_quota_pct`, and `OOMPolicy=kill`
          properties in an in-cgroup exec trampoline that reads `/proc/self/cgroup` (`memory.max`,
          `memory.swap.max`, `cpu.max`) to a sideband receipt file before `os.execvp(command)`.
        - Never sets `memory_limit_enforced=True` from configuration intent alone: requires receipt
          verification of the actual payload PID's cgroup limits.
        - Never infers `oom_killed=True` from `returncode in (-9, 137)` alone: requires authoritative
          systemd/kernel `Result=oom-kill` (distinguishing external `SIGKILL` from kernel OOM).
        - Fails closed with `HardMemoryEnforcementUnavailableError` when `require_hard_limit=True`
          and delegated cgroup v2 is unavailable.
        """
        if not command:
            raise ValidationError("command must be non-empty")
        if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb < 16:
            raise ValidationError("memory_mb must be an integer >= 16")
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValidationError("timeout_s must be a finite number > 0")
        if isinstance(swap_max_mb, bool) or not isinstance(swap_max_mb, int) or swap_max_mb < 0:
            raise ValidationError("swap_max_mb must be an integer >= 0")
        if cpu_quota_pct is not None and (isinstance(cpu_quota_pct, bool) or not isinstance(cpu_quota_pct, int) or cpu_quota_pct < 1):
            raise ValidationError("cpu_quota_pct must be an integer >= 1")

        req_mem_bytes = int(memory_mb) * 1024 * 1024
        req_swap_bytes = int(swap_max_mb) * 1024 * 1024
        req_cpu_pct = int(cpu_quota_pct) if cpu_quota_pct is not None else 0
        target_cmd = [str(p) for p in command]
        enforced_mode = False
        reason = ""
        unit_name: str | None = None
        r_fd: int | None = None
        w_fd: int | None = None
        argv: list[str]
        level: EnforcementLevel
        os_limit: float | None = None

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": False,
            "cwd": str(cwd) if cwd is not None else None,
            "env": env,
        }
        if platform.system() != "Windows":
            popen_kwargs["start_new_session"] = True

        if platform.system() == "Linux" and shutil.which("systemd-run"):
            unit_name = f"amde-rc-{uuid.uuid4().hex[:12]}.scope"
            # Write-once O_CLOEXEC pipe closed strictly BEFORE os.execvp so untrusted child code
            # can never read, truncate, flood, or forge cgroup verification receipts!
            r_fd, w_fd = os.pipe()
            trampoline = (
                "import errno,json,os,pathlib,sys\n"
                "wfd=int(sys.argv[1]); req_m=int(sys.argv[2]); req_s=int(sys.argv[3]); req_c=int(sys.argv[4]); cmd=sys.argv[5:]\n"
                "def _emit(d):\n"
                " try: os.write(wfd, json.dumps(d).encode('utf-8'))\n"
                " except OSError: pass\n"
                "cg_rel=None\n"
                "for ln in pathlib.Path('/proc/self/cgroup').read_text(errors='ignore').splitlines():\n"
                " if ln.startswith('0::'): cg_rel=ln[3:].strip().lstrip('/')\n"
                "info={'cg_rel':cg_rel,'memory_max':None,'memory_swap_max':None,'swap_absent':False,'cpu_max':None,'memory_events_before':None,'exec_attempted':False,'exec_error':None,'limits_ok':False}\n"
                "if cg_rel:\n"
                " d=pathlib.Path('/sys/fs/cgroup')/cg_rel\n"
                " for k,fn in (('memory_max','memory.max'),('memory_swap_max','memory.swap.max'),('cpu_max','cpu.max'),('memory_events_before','memory.events')):\n"
                "  p=d/fn\n"
                "  try: info[k]=p.read_text(errors='ignore').strip()\n"
                "  except OSError as exc:\n"
                "   if fn=='memory.swap.max' and exc.errno==errno.ENOENT: info['swap_absent']=True\n"
                "rm=str(info['memory_max'] or ''); rs=str(info['memory_swap_max'] or ''); rc_parts=str(info['cpu_max'] or '').split()\n"
                "mm_ok=rm.isdigit() and int(rm)<=req_m\n"
                "ms_ok=True if info['swap_absent'] else (rs.isdigit() and int(rs)<=req_s)\n"
                "cpu_ok=(len(rc_parts)==2 and rc_parts[0].isdigit() and rc_parts[1].isdigit() and int(rc_parts[0])>0 and int(rc_parts[1])>0 and int(rc_parts[0])*100<=req_c*int(rc_parts[1])) if req_c>0 else True\n"
                "info['limits_ok']=bool(mm_ok and ms_ok and cpu_ok)\n"
                "if not info['limits_ok']:\n"
                " _emit(info)\n"
                " try: os.close(wfd)\n"
                " except OSError: pass\n"
                " sys.stderr.write('AMDE_SCOPE_LIMIT_MISMATCH\\n')\n"
                " sys.exit(126)\n"
                "info['exec_attempted']=True\n"
                "_emit(info)\n"
                "try: os.close(wfd)\n"
                "except OSError: pass\n"
                "try: os.execvp(cmd[0],cmd)\n"
                "except OSError as exc:\n"
                " sys.stderr.write(f'AMDE_EXEC_ERROR:{type(exc).__name__}:{exc}\\n')\n"
                " sys.exit(127)\n"
            )
            try:
                argv = cls.build_scoped_memory_command(
                    [sys.executable, "-c", trampoline, str(w_fd), str(req_mem_bytes), str(req_swap_bytes), str(req_cpu_pct), *target_cmd],
                    memory_mb=memory_mb,
                    cpu_quota_pct=cpu_quota_pct,
                    swap_max_mb=swap_max_mb,
                    unit_name=unit_name,
                )
            except BaseException:
                os.close(r_fd)
                os.close(w_fd)
                raise
            popen_kwargs["pass_fds"] = (w_fd,)
            enforced_mode = True
            level = EnforcementLevel.ENFORCED
            os_limit = float(int(memory_mb))
            reason = f"systemd_run_user_scope_memory_max_{int(memory_mb)}M_swap_{int(swap_max_mb)}M" + (
                f"_cpu_{int(cpu_quota_pct)}pct" if cpu_quota_pct is not None else ""
            )
        elif platform.system() == "Windows" and allow_win32_commit_limit:
            from amde_v75._win32_job import run_win32_job_subprocess

            w_res = run_win32_job_subprocess(
                target_cmd,
                memory_mb=int(memory_mb),
                timeout_s=float(timeout_s),
                cpu_quota_pct=cpu_quota_pct,
                max_stdio_bytes=_MAX_STDIO_BYTES,
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                start_capped_reader=_start_capped_reader,
                finalize_stream=_finalize_stream,
            )
            limits_ok = bool(w_res["verified_limits"].get("limits_ok"))
            preserve_kill = bool(limits_ok and (w_res["oom_killed"] or w_res["timed_out"]))
            if require_hard_limit and not w_res["scope_verified"] and not preserve_kill:
                raise HardMemoryEnforcementUnavailableError(
                    f"Win32 Job Object commit containment could not be verified: {w_res['verified_limits']}"
                )
            eff_enforced = bool(w_res["scope_verified"] or preserve_kill)
            return ScopedRunResult(
                returncode=w_res["returncode"],
                stdout=w_res["stdout"],
                stderr=w_res["stderr"],
                timed_out=w_res["timed_out"],
                oom_killed=w_res["oom_killed"],
                enforcement_level=(
                    EnforcementLevel.ENFORCED_COMMIT_ONLY
                    if eff_enforced
                    else EnforcementLevel.UNSUPPORTED
                ),
                memory_limit_enforced=eff_enforced,
                requested_memory_mb=int(memory_mb),
                os_enforced_limit_mb=w_res["os_enforced_limit_mb"] if eff_enforced else None,
                elapsed_ms=w_res["elapsed_ms"],
                reason=(
                    f"win32_job_object_commit_limit_{int(memory_mb)}M"
                    + (f"_cpu_{int(cpu_quota_pct)}pct" if cpu_quota_pct is not None else "")
                    + ":commit_charge_not_physical_rss"
                    + ("" if w_res["active_process_zero_observed"] else ":active_process_zero_unobserved")
                ),
                termination_cause=w_res["termination_cause"],
                scope_verified=bool(w_res["scope_verified"]),
                systemd_result=None,
                verified_cgroup_limits=w_res["verified_limits"],
                unit_name=None,
                limit_kind="win32_job_commit_bytes" if eff_enforced else "none",
            )
        else:
            sys_name = platform.system()
            reason = (
                "win32_job_object_caps_commit_not_physical_rss:pass_allow_win32_commit_limit_true"
                if sys_name == "Windows"
                else f"delegated_cgroup_v2_unavailable_on_{sys_name.lower()}"
            )
            if require_hard_limit:
                raise HardMemoryEnforcementUnavailableError(reason)
            argv = target_cmd
            level = EnforcementLevel.MONITORED if sys_name == "Linux" else EnforcementLevel.UNSUPPORTED

        t0 = time.perf_counter()
        timed_out = False
        stdout_s = ""
        stderr_s = ""
        receipt_chunks: list[bytes] = []
        reader_thread: threading.Thread | None = None

        def _drain_receipt(fd: int) -> None:
            total = 0
            try:
                while total < _MAX_RECEIPT_BYTES:
                    chunk = os.read(fd, min(4096, _MAX_RECEIPT_BYTES - total))
                    if not chunk:
                        break
                    receipt_chunks.append(chunk)
                    total += len(chunk)
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

        try:
            proc = subprocess.Popen(argv, **popen_kwargs)
        except BaseException:
            if w_fd is not None:
                try:
                    os.close(w_fd)
                except OSError:
                    pass
            if r_fd is not None:
                try:
                    os.close(r_fd)
                except OSError:
                    pass
            if unit_name is not None:
                cls._stop_systemd_unit(unit_name)
                cls._reset_failed_systemd_unit(unit_name)
            raise

        # Close parent's write end immediately so EOF arrives as soon as trampoline closes w_fd before execvp!
        if w_fd is not None:
            os.close(w_fd)
            w_fd = None
        if r_fd is not None:
            reader_thread = threading.Thread(target=_drain_receipt, args=(r_fd,), daemon=True)
            r_fd = None
            reader_thread.start()

        def _abort_main() -> None:
            if unit_name is not None:
                cls._stop_systemd_unit(unit_name)
            cls._terminate_process_group(proc)
            if unit_name is not None:
                cls._reset_failed_systemd_unit(unit_name)

        def _timeout_main() -> None:
            if unit_name is not None:
                cls._stop_systemd_unit(unit_name)
            cls._terminate_process_group(proc)

        timed_out, stdout_s, stderr_s = _run_proc_stdio_capped(
            proc, timeout_s, _MAX_STDIO_BYTES, _timeout_main, _abort_main
        )

        el_ms = (time.perf_counter() - t0) * 1000.0
        rc = proc.returncode

        if reader_thread is not None:
            reader_thread.join(timeout=2.0)
        receipt_info: dict[str, Any] | None = None
        if receipt_chunks:
            try:
                parsed = json.loads(b"".join(receipt_chunks).decode("utf-8", errors="ignore").strip())
                if isinstance(parsed, dict):
                    receipt_info = parsed
            except json.JSONDecodeError:
                receipt_info = None

        systemd_res: str | None = None
        if unit_name is not None:
            systemd_res = cls._query_systemd_unit_result(unit_name)
            # Bounded settle retry when waitpid() wins the race against systemd --user recording Result=oom-kill.
            if rc in (-9, 137) and systemd_res in (None, "success"):
                for _ in range(5):
                    time.sleep(0.05)
                    systemd_res = cls._query_systemd_unit_result(unit_name)
                    if systemd_res not in (None, "success"):
                        break
            cls._reset_failed_systemd_unit(unit_name)

        # Verify actual cgroup v2 limits observed inside the payload PID BEFORE os.execvp!
        scope_verified = False
        actual_mem_mb: float | None = os_limit
        if enforced_mode and receipt_info is not None:
            raw_mm = str(receipt_info.get("memory_max") or "")
            raw_ms = str(receipt_info.get("memory_swap_max") or "")
            mm_ok = raw_mm.isdigit() and int(raw_mm) <= req_mem_bytes
            ms_ok = True if receipt_info.get("swap_absent") else (raw_ms.isdigit() and int(raw_ms) <= req_swap_bytes)
            cpu_ok = True
            if req_cpu_pct > 0:
                raw_cpu = str(receipt_info.get("cpu_max") or "").split()
                cpu_ok = (
                    len(raw_cpu) == 2
                    and raw_cpu[0].isdigit()
                    and raw_cpu[1].isdigit()
                    and int(raw_cpu[0]) > 0
                    and int(raw_cpu[1]) > 0
                    and int(raw_cpu[0]) * 100 <= req_cpu_pct * int(raw_cpu[1])
                )
            scope_verified = bool(mm_ok and ms_ok and cpu_ok and receipt_info.get("limits_ok") is True)
            if raw_mm.isdigit():
                actual_mem_mb = int(raw_mm) / (1024.0 * 1024.0)

        actual_enforced = bool(enforced_mode and scope_verified)
        exec_attempted = bool(receipt_info is not None and receipt_info.get("exec_attempted") is True)
        if not actual_enforced and enforced_mode:
            # Because the trampoline validates limits and closes the pipe BEFORE os.execvp,
            # target_cmd NEVER ran when exec_attempted is False!
            if (
                not require_hard_limit
                and not timed_out
                and systemd_res != "oom-kill"
                and not exec_attempted
            ):
                fb_kwargs = {k: v for k, v in popen_kwargs.items() if k != "pass_fds"}
                fb_reason = f"NOT_AVAILABLE_IN_RUNNER:systemd_user_scope_failed:{stderr_s.strip()[:120]}"
                t_fb = time.perf_counter()
                fb_timed_out = False
                try:
                    fb_proc = subprocess.Popen(target_cmd, **fb_kwargs)
                except OSError as exc:
                    return ScopedRunResult(
                        returncode=127,
                        stdout="",
                        stderr=f"AMDE_EXEC_ERROR:{type(exc).__name__}:{exc}\n",
                        timed_out=False,
                        oom_killed=False,
                        enforcement_level=EnforcementLevel.MONITORED,
                        memory_limit_enforced=False,
                        requested_memory_mb=int(memory_mb),
                        os_enforced_limit_mb=None,
                        elapsed_ms=(time.perf_counter() - t_fb) * 1000.0,
                        reason=fb_reason,
                        termination_cause="exec_error",
                        scope_verified=False,
                        systemd_result=systemd_res,
                        verified_cgroup_limits=receipt_info,
                        unit_name=unit_name,
                    )
                fb_timed_out, fb_out, fb_err = _run_proc_stdio_capped(
                    fb_proc,
                    timeout_s,
                    _MAX_STDIO_BYTES,
                    lambda: cls._terminate_process_group(fb_proc),
                    lambda: cls._terminate_process_group(fb_proc),
                )
                fb_el = (time.perf_counter() - t_fb) * 1000.0
                fb_rc = fb_proc.returncode
                fb_cause = (
                    "timeout"
                    if fb_timed_out
                    else ("success" if fb_rc == 0 else ("external_sigkill" if fb_rc in (-9, 137) else ("external_signal" if fb_rc is not None and fb_rc < 0 else "nonzero_exit")))
                )
                return ScopedRunResult(
                    returncode=fb_rc,
                    stdout=fb_out,
                    stderr=fb_err,
                    timed_out=fb_timed_out,
                    oom_killed=False,
                    enforcement_level=EnforcementLevel.MONITORED,
                    memory_limit_enforced=False,
                    requested_memory_mb=int(memory_mb),
                    os_enforced_limit_mb=None,
                    elapsed_ms=fb_el,
                    reason=fb_reason,
                    termination_cause=fb_cause,
                    scope_verified=False,
                    systemd_result=systemd_res,
                    verified_cgroup_limits=receipt_info,
                    unit_name=unit_name,
                )
            level = EnforcementLevel.MONITORED
            actual_mem_mb = None
            reason = f"scope_setup_or_limit_verification_failed:{reason}"

        # Authoritative termination cause attribution (NEVER infer OOM solely from rc in (-9, 137)!).
        is_exec_err = exec_attempted and rc == 127 and "AMDE_EXEC_ERROR:" in stderr_s
        if timed_out:
            cause = "timeout"
            oom = False
        elif enforced_mode and not scope_verified:
            cause = "scope_setup_error"
            oom = False
        elif systemd_res == "oom-kill":
            cause = "oom_killed"
            oom = True
        elif is_exec_err:
            cause = "exec_error"
            oom = False
        elif rc == 0:
            cause = "success"
            oom = False
        elif rc in (-9, 137):
            cause = "external_sigkill"
            oom = False
        elif rc is not None and rc < 0:
            cause = "external_signal"
            oom = False
        elif rc is not None and rc > 0:
            cause = "nonzero_exit"
            oom = False
        else:
            cause = "unknown"
            oom = False

        if enforced_mode and not actual_enforced and require_hard_limit:
            raise HardMemoryEnforcementUnavailableError(
                f"Requested hard limit scope was not verified inside payload PID: unit={unit_name}, receipt={receipt_info}, stderr={stderr_s[:160]}"
            )

        return ScopedRunResult(
            returncode=rc,
            stdout=stdout_s,
            stderr=stderr_s,
            timed_out=timed_out,
            oom_killed=oom,
            enforcement_level=level,
            memory_limit_enforced=actual_enforced,
            requested_memory_mb=int(memory_mb),
            os_enforced_limit_mb=actual_mem_mb,
            elapsed_ms=el_ms,
            reason=reason,
            termination_cause=cause,
            scope_verified=scope_verified,
            systemd_result=systemd_res,
            verified_cgroup_limits=receipt_info,
            unit_name=unit_name,
            limit_kind="cgroup_v2_rss_max" if actual_enforced else "none",
        )
