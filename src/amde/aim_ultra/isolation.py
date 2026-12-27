"""Least-privilege subprocess isolation, bounded JSON IPC, OS containment, and honest capability matrix."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping

import psutil

from .contracts import (
    CanonicalRecord,
    IpcValidationError,
    IsolationError,
    MetricStatus,
    ResourceBudget,
    ResourceSnapshot,
    SCHEMA_VERSION,
    strict_canonical_json,
    strict_json_loads,
)
from .resource_v2 import ResourceControllerV2, probe_host_resources, scrub_environment

if TYPE_CHECKING:
    from .resources import CentralResourceController

# Win32 Job Object extended limit flags (wrapping V7.1.1 amde.runtime.job.WindowsJobObject structs)
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9


def get_isolation_capabilities() -> dict[str, Any]:
    """Return honest, platform-accurate isolation guarantees (never overclaim!)."""
    is_nt = os.name == "nt"
    return {
        "platform": "windows" if is_nt else os.name,
        "cwd_temp_isolation": True,
        "env_strict_allowlist": True,
        "thread_pool_env_cap": True,
        "gpu_hidden_by_default": True,
        "offline_env_hints": True,
        "bounded_ipc_stream_read": True,
        "wall_timeout_kill": True,
        "process_tree_cleanup": True,
        "python_safe_path_flag": True,
        "user_site_packages_disabled": False,  # Host dependencies (numpy/psutil) may reside in user site-packages.
        "job_object_commit_limit": is_nt,
        "job_object_active_process_limit": is_nt,
        "job_object_kill_on_close": is_nt,
        "job_object_assign_timing": "post_popen_pre_stdin_write" if is_nt else "not_applicable",
        "job_object_hard_rss_limit": False,  # Win32 JobMemoryLimit caps virtual commit, NOT working-set RSS.
        "posix_rlimit_as_cpu_fsize": not is_nt,
        "posix_process_group_kill": not is_nt,
        "kernel_network_namespace_block": False,  # Requires OS container / netns / gVisor / VM.
        "syscall_seccomp_filter": False,
        "hostile_native_code_sandbox": False,
        "threat_model_note": (
            "Defense-in-depth containment for bounded data-only AlgIR payloads. "
            "NOT a hardened sandbox for arbitrary hostile Python or untrusted native binaries."
        ),
    }


class _ContainedJob:
    """Thin wrapper over amde.runtime.job.WindowsJobObject adding commit/process caps & peak query."""

    def __init__(self, *, commit_limit_bytes: int, max_processes: int) -> None:
        self.commit_limit_bytes = int(commit_limit_bytes)
        self.max_processes = max(1, int(max_processes))
        self._lock = threading.Lock()
        self._job: Any = None
        self.assigned = False

    def create(self) -> bool:
        if os.name != "nt":
            return False
        try:
            from amde.runtime.job import (
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                WindowsJobObject,
            )
            from ctypes import wintypes

            job = WindowsJobObject()
            if not job.create(kill_on_close=True):
                return False
            assigned_ok = False
            try:
                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = (
                    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    | _JOB_OBJECT_LIMIT_JOB_MEMORY
                    | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                )
                info.BasicLimitInformation.ActiveProcessLimit = self.max_processes
                info.JobMemoryLimit = self.commit_limit_bytes
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                set_info = kernel32.SetInformationJobObject
                set_info.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
                set_info.restype = wintypes.BOOL
                assigned_ok = bool(set_info(job.handle, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)))
                if assigned_ok:
                    self._job = job
                return assigned_ok
            finally:
                if not assigned_ok:
                    job.close()
        except Exception:
            self._job = None
            return False

    def assign(self, pid: int) -> bool:
        if self._job is None:
            return False
        self.assigned = bool(self._job.assign_process(pid))
        return self.assigned

    def query_peak_commit_mib(self) -> float | None:
        with self._lock:
            job = self._job
            if os.name != "nt" or job is None or not job.is_active():
                return None
            try:
                from amde.runtime.job import JOBOBJECT_EXTENDED_LIMIT_INFORMATION
                from ctypes import wintypes

                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                ret_len = wintypes.DWORD(0)
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                query_info = kernel32.QueryInformationJobObject
                query_info.argtypes = (
                    wintypes.HANDLE,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    wintypes.DWORD,
                    ctypes.POINTER(wintypes.DWORD),
                )
                query_info.restype = wintypes.BOOL
                ok = bool(
                    query_info(
                        job.handle,
                        _JobObjectExtendedLimitInformation,
                        ctypes.byref(info),
                        ctypes.sizeof(info),
                        ctypes.byref(ret_len),
                    )
                )
                if not ok:
                    return None
                return round(info.PeakJobMemoryUsed / (1024.0**2), 3)
            except Exception:
                return None

    def active_pids(self) -> list[int]:
        with self._lock:
            job = self._job
            if job is None or not job.is_active():
                return []
            try:
                return list(job.get_process_ids())
            except Exception:
                return []

    def terminate_and_close(self) -> None:
        with self._lock:
            job = self._job
            self._job = None
            if job is None:
                return
            try:
                job.terminate(exit_code=1)
            except Exception:
                pass
            try:
                job.close()
            except Exception:
                pass


@dataclass(frozen=True)
class IsolatedExecutionResult(CanonicalRecord):
    ok: bool
    timed_out: bool
    exit_code: int | None
    response: dict[str, Any] | None
    error: str | None
    stderr_excerpt: str
    resource_snapshot: ResourceSnapshot
    orphan_pids_after_exit: tuple[int, ...] = ()
    temp_dir_cleaned: bool = True
    isolation_capabilities: dict[str, Any] = None  # type: ignore[assignment]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.isolation_capabilities is None:
            object.__setattr__(self, "isolation_capabilities", get_isolation_capabilities())


# Minimal pure-stdlib+numpy worker script launched via `-c` (zero heavy ML imports!).
_CANDIDATE_WORKER_CODE = r"""
import json, math, os, sys, time, traceback
from pathlib import Path

# Strip cwd and empty path entries so untrusted files in tempdir cannot shadow modules.
cwd_res = str(Path.cwd().resolve())
sys.path = [p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != cwd_res]

MAX_IPC_BYTES = int(sys.argv[1])
raw_in = sys.stdin.buffer.read(MAX_IPC_BYTES + 1)
if len(raw_in) > MAX_IPC_BYTES:
    sys.stdout.write(json.dumps({"ok": False, "error": "IPC_INPUT_LIMIT_EXCEEDED"}) + "\n")
    sys.exit(2)

def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-RFC8259 constant rejected: {token}")

try:
    req = json.loads(raw_in.decode("utf-8"), parse_constant=_reject_nonfinite_json)
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error": f"IPC_JSON_INVALID:{type(exc).__name__}"}) + "\n")
    sys.exit(2)

if not isinstance(req, dict):
    sys.stdout.write(json.dumps({"ok": False, "error": "IPC_NOT_DICT"}) + "\n")
    sys.exit(2)

import numpy as np
import psutil

from amde.aim_ultra.ir import AlgIRProgram, OptimizerState, negotiate_backend, validate_program

t0_cpu = time.process_time()
action = req.get("action")
try:
    if action == "ping":
        out = {
            "ok": True,
            "cwd": os.getcwd(),
            "env_keys_sample": sorted(k for k in os.environ if k.endswith("_NUM_THREADS") or k in ("RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")),
            "env_secret_present": any(k in os.environ for k in ("OPENAI_API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY")),
            "torch_loaded": "torch" in sys.modules,
            "sklearn_loaded": "sklearn" in sys.modules,
        }
    elif action == "step":
        prog = AlgIRProgram.from_dict(req["program"])
        validate_program(prog)
        backend_rec, fn = negotiate_backend(str(req.get("backend", "compiled_numpy")))
        x0 = np.asarray(req["x"], dtype=np.float64)
        m0 = np.asarray(req["m"], dtype=np.float64)
        v0 = np.asarray(req["v"], dtype=np.float64)
        pg = np.asarray(req["prev_g"], dtype=np.float64)
        px = np.asarray(req["prev_x"], dtype=np.float64)
        g = np.asarray(req["grad"], dtype=np.float64)
        st = OptimizerState(x=x0, m=m0, v=v0, prev_g=pg, prev_x=px, t=int(req.get("t", 0)))
        nxt = fn(prog, st, g, float(req["lr"]))
        out = {
            "ok": True,
            "backend": backend_rec.to_dict(),
            "state": {
                "x": [float(v) for v in nxt.x],
                "m": [float(v) for v in nxt.m],
                "v": [float(v) for v in nxt.v],
                "t": int(nxt.t),
            },
            "executed_steps": 1,
        }
    elif action == "eval_quad":
        prog = AlgIRProgram.from_dict(req["program"])
        validate_program(prog)
        backend_rec, fn = negotiate_backend(str(req.get("backend", "compiled_numpy")))
        weights = np.asarray(req["weights"], dtype=np.float64)
        target = np.asarray(req["target"], dtype=np.float64)
        x0 = np.asarray(req["x0"], dtype=np.float64)
        if weights.ndim != 1 or target.shape != weights.shape or x0.shape != weights.shape:
            raise ValueError("weights, target, and x0 must be 1D vectors with matching shape")
        if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(target)) and np.all(np.isfinite(x0))):
            raise ValueError("weights, target, and x0 must be finite")
        steps = int(req["steps"])
        lr = float(req["lr"])
        if steps < 1 or steps > 2000:
            raise ValueError("steps out of bounds 1..2000")
        st = OptimizerState.zeros_like(x0)
        def loss_fn(xv):
            d = xv - target
            return float(0.5 * np.sum(weights * d * d))
        init_loss = loss_fn(st.x)
        if not math.isfinite(init_loss):
            raise RuntimeError("non-finite initial loss")
        losses = [init_loss]
        for _ in range(steps):
            g = weights * (st.x - target)
            st = fn(prog, st, g, lr)
            lv = loss_fn(st.x)
            if not math.isfinite(lv):
                raise RuntimeError("non-finite loss")
            losses.append(lv)
        out = {
            "ok": True,
            "backend": backend_rec.to_dict(),
            "program_hash": prog.structural_hash(),
            "initial_loss": init_loss,
            "final_loss": losses[-1],
            "best_loss": min(losses),
            "executed_steps": int(st.t),
            "final_x": [float(v) for v in st.x],
            "losses": losses,
        }
    elif action == "eval_landscape":
        from amde.aim_ultra.challenger import reconstruct_diverse_landscape

        prog = AlgIRProgram.from_dict(req["program"])
        validate_program(prog)
        backend_rec, fn = negotiate_backend(str(req.get("backend", "compiled_numpy")))
        landscape_kind = str(req["landscape_kind"])
        task_seed = req["task_seed"]
        if isinstance(task_seed, bool) or not isinstance(task_seed, int):
            raise ValueError("task_seed must be an int (bool rejected)")
        params = req.get("params")
        if not isinstance(params, dict):
            raise ValueError("params must be a dict")
        raw_x0 = req.get("x0")
        if not isinstance(raw_x0, list) or not raw_x0 or len(raw_x0) > 256:
            raise ValueError("x0 must be a non-empty list with 1 <= dim <= 256")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_x0):
            raise ValueError("x0 entries must be finite numbers (bool/str rejected)")
        x0 = np.asarray(raw_x0, dtype=np.float64)
        if not np.all(np.isfinite(x0)):
            raise ValueError("x0 must be finite")
        raw_steps = req.get("steps")
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or raw_steps < 1 or raw_steps > 2000:
            raise ValueError("steps must be an int in 1..2000")
        raw_lr = req.get("lr")
        if isinstance(raw_lr, bool) or not isinstance(raw_lr, (int, float)) or not math.isfinite(float(raw_lr)) or float(raw_lr) < 0.0:
            raise ValueError("lr must be a finite number >= 0.0")
        steps = raw_steps
        lr = float(raw_lr)
        built = reconstruct_diverse_landscape(
            landscape_kind,
            dim=int(x0.size),
            seed=task_seed,
            params=params,
        )
        loss_fn = built["loss_fn"]
        grad_fn = built["grad_fn"]
        st = OptimizerState.zeros_like(x0)
        init_loss = float(loss_fn(st.x))
        if not math.isfinite(init_loss):
            raise RuntimeError("non-finite initial loss")
        losses = [init_loss]
        for _ in range(steps):
            g = np.asarray(grad_fn(st.x), dtype=np.float64)
            st = fn(prog, st, g, lr)
            lv = float(loss_fn(st.x))
            if not math.isfinite(lv):
                raise RuntimeError("non-finite loss")
            losses.append(lv)
        out = {
            "ok": True,
            "backend": backend_rec.to_dict(),
            "program_hash": prog.structural_hash(),
            "landscape_kind": landscape_kind,
            "initial_loss": init_loss,
            "final_loss": losses[-1],
            "best_loss": min(losses),
            "executed_steps": int(st.t),
            "final_x": [float(v) for v in st.x],
            "losses": losses,
        }
    else:
        out = {"ok": False, "error": f"UNSUPPORTED_ACTION:{action!r}"}
except Exception as exc:
    out = {"ok": False, "error": f"{type(exc).__name__}:{exc}"}

proc = psutil.Process(os.getpid())
mi = proc.memory_info()
out["worker_cpu_seconds"] = round(time.process_time() - t0_cpu, 6)
out["worker_rss_mib"] = round(mi.rss / (1024.0 ** 2), 3)
out["worker_commit_mib"] = round(mi.private / (1024.0 ** 2), 3) if (os.name == "nt" and hasattr(mi, "private")) else None
try:
    payload = (json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
except Exception as exc:
    payload = (json.dumps({"ok": False, "error": f"IPC_SERIALIZE_ERROR:{type(exc).__name__}"}) + "\n").encode("utf-8")
if len(payload) > MAX_IPC_BYTES:
    sys.stdout.write(json.dumps({"ok": False, "error": "IPC_OUTPUT_LIMIT_EXCEEDED"}) + "\n")
    sys.exit(2)
sys.stdout.buffer.write(payload)
sys.stdout.buffer.flush()
"""


def _source_root_for_worker() -> str:
    # src/amde/aim_ultra/isolation.py -> parents[2] is src/
    return str(Path(__file__).resolve().parents[2])


def _record_pid_identity(tracked: dict[int, float | None], pid: int) -> None:
    if pid in tracked:
        return
    try:
        tracked[pid] = psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        tracked[pid] = None


def _alive_tracked_pids(tracked: Mapping[int, float | None]) -> list[int]:
    """Return tracked PIDs genuinely still alive (avoids PID-reuse and POSIX zombie false positives)."""
    alive: list[int] = []
    for pid, expected_ct in tracked.items():
        if not psutil.pid_exists(pid):
            continue
        try:
            ps = psutil.Process(pid)
            if ps.status() == psutil.STATUS_ZOMBIE:
                continue
            if expected_ct is not None and abs(ps.create_time() - expected_ct) >= 0.5:
                continue
            alive.append(pid)
        except (psutil.Error, OSError):
            continue
    return sorted(alive)


def _kill_process_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.Error:
        return
    children = []
    try:
        children = parent.children(recursive=True)
    except psutil.Error:
        pass
    for p in children + [parent]:
        try:
            p.kill()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(children + [parent], timeout=2.0)
    for p in alive:
        try:
            p.terminate()
        except psutil.Error:
            pass


def _make_posix_preexec(budget: ResourceBudget) -> Any:
    if os.name == "nt":
        return None
    import resource

    def _limits() -> None:
        os.setsid()
        cpu_s = max(1, int(budget.max_cpu_seconds) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        mem_b = int(budget.max_commit_mib * 1024 * 1024)
        resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
        disk_b = max(1024 * 1024, int(budget.max_disk_mib * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (disk_b, disk_b))

    return _limits


def _dir_size_mib(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return round(total / (1024.0**2), 6)


def _read_stream_bounded(
    stream: Any,
    limit: int,
    out_buf: bytearray,
    overflow_evt: threading.Event,
    *,
    drain_after_limit: bool = False,
    max_discard_bytes: int = 4 * 1024 * 1024,
) -> None:
    """Incrementally read subprocess pipe up to `limit` bytes; optionally drain excess without closing pipe."""
    discarded = 0
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            remaining = (limit + 1) - len(out_buf)
            if remaining <= 0:
                overflow_evt.set()
                if not drain_after_limit or discarded >= max_discard_bytes:
                    break
                discarded += len(chunk)
                continue
            if len(chunk) > remaining:
                out_buf.extend(chunk[:remaining])
                overflow_evt.set()
                if not drain_after_limit or discarded >= max_discard_bytes:
                    break
                discarded += len(chunk) - remaining
                continue
            out_buf.extend(chunk)
    except (OSError, ValueError):
        pass
    except Exception as exc:
        logging.getLogger(__name__).warning("Unexpected error draining subprocess pipe: %s", exc)
    finally:
        try:
            stream.close()
        except Exception:
            pass


def start_bounded_drain_thread(
    stream: Any,
    limit_bytes: int,
    out_buf: bytearray,
    overflow_evt: threading.Event | None = None,
    *,
    drain_after_limit: bool = False,
) -> threading.Thread:
    """Start a daemon thread draining a subprocess pipe up to `limit_bytes` bytes."""
    evt = overflow_evt if overflow_evt is not None else threading.Event()
    t = threading.Thread(
        target=_read_stream_bounded,
        args=(stream, limit_bytes, out_buf, evt),
        kwargs={"drain_after_limit": drain_after_limit},
        daemon=True,
    )
    t.start()
    return t


class ContainedSubprocess:
    """Shared ISO-001 OS-process containment guard (Win32 JobObject / POSIX setsid + tree kill).

    Declares honest OS-process scope only: NOT a VM, gVisor, seccomp-bpf, or AppContainer sandbox.
    """

    def __init__(
        self,
        cmd: list[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        stdin_pipe: bool = False,
        commit_limit_bytes: int = 1024 * 1024 * 1024,
        max_processes: int = 8,
        posix_preexec: Any = None,
        fail_closed_job_object: bool = True,
    ) -> None:
        if not cmd or not all(isinstance(c, str) for c in cmd):
            raise IsolationError("cmd must be non-empty list[str]")
        self.cmd = list(cmd)
        self.cwd = str(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.stdin_pipe = bool(stdin_pipe)
        self.commit_limit_bytes = int(commit_limit_bytes)
        self.max_processes = max(1, int(max_processes))
        self.posix_preexec = posix_preexec
        self.fail_closed_job_object = bool(fail_closed_job_object)
        self.job = _ContainedJob(commit_limit_bytes=self.commit_limit_bytes, max_processes=self.max_processes)
        self._lock = threading.Lock()
        self._closed = False
        self._terminated = False
        self.job_created = False
        self.proc: subprocess.Popen[bytes] | None = None
        self.tracked_pids: dict[int, float | None] = {}

    def __enter__(self) -> "ContainedSubprocess":
        self.job_created = self.job.create() if os.name == "nt" else False
        if os.name == "nt" and self.fail_closed_job_object and not self.job_created:
            raise IsolationError("Failed to create Windows Job Object for contained subprocess (fail-closed)")
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE if self.stdin_pipe else None,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": self.cwd,
            "env": self.env,
            "shell": False,
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["preexec_fn"] = self.posix_preexec if self.posix_preexec is not None else os.setsid
        try:
            self.proc = subprocess.Popen(self.cmd, **kwargs)
            if self.job_created:
                assigned = self.job.assign(self.proc.pid)
                if self.fail_closed_job_object and not assigned:
                    _kill_process_tree(self.proc.pid)
                    self.job.terminate_and_close()
                    self.job_created = False
                    raise IsolationError("Failed to assign contained subprocess PID to Windows Job Object (fail-closed)")
            _record_pid_identity(self.tracked_pids, self.proc.pid)
            return self
        except Exception:
            self.close()
            raise

    def _track_descendants_unlocked(self) -> None:
        if self.job_created:
            for apid in self.job.active_pids():
                _record_pid_identity(self.tracked_pids, apid)
        if self.proc is not None:
            try:
                for kid in psutil.Process(self.proc.pid).children(recursive=True):
                    _record_pid_identity(self.tracked_pids, kid.pid)
            except (psutil.Error, OSError):
                pass

    def track_descendants(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._track_descendants_unlocked()

    def terminate(self) -> None:
        with self._lock:
            if self._closed or self._terminated:
                return
            self._terminated = True
            self._track_descendants_unlocked()
            if self.job_created:
                self.job.terminate_and_close()
                self.job_created = False
            elif os.name != "nt" and self.proc is not None and self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            if self.proc is not None and self.proc.poll() is None:
                _kill_process_tree(self.proc.pid)
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass

    def alive_pids_after(self) -> list[int]:
        with self._lock:
            snapshot = dict(self.tracked_pids)
        return _alive_tracked_pids(snapshot)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.job_created:
                self.job.terminate_and_close()
                self.job_created = False
            if self.proc is not None and self.proc.poll() is None:
                _kill_process_tree(self.proc.pid)
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def run_isolated_candidate_worker(
    request_payload: Mapping[str, Any],
    *,
    budget: ResourceBudget | None = None,
    resource_controller: ResourceControllerV2 | CentralResourceController | None = None,
    timeout_s: float | None = None,
    work_base_dir: str | Path | None = None,
    extra_pythonpath: str | None = None,
    fail_closed_job_object: bool = True,
) -> IsolatedExecutionResult:
    """Execute a bounded data-only AlgIR request inside an isolated least-privilege subprocess."""
    eff_budget = budget or (resource_controller.budget if resource_controller is not None else ResourceBudget())
    eff_timeout = float(timeout_s if timeout_s is not None else eff_budget.max_wall_seconds)
    raw_req = strict_canonical_json(dict(request_payload)).encode("utf-8")
    if len(raw_req) > eff_budget.max_ipc_bytes:
        raise IpcValidationError(f"IPC request size {len(raw_req)} > max_ipc_bytes={eff_budget.max_ipc_bytes}")

    base_dir = Path(work_base_dir) if work_base_dir is not None else None
    tmp_dir = Path(tempfile.mkdtemp(prefix="aim_ultra_worker_", dir=str(base_dir) if base_dir else None))
    py_path = _source_root_for_worker()
    if extra_pythonpath:
        py_path = f"{py_path}{os.pathsep}{extra_pythonpath}"

    env = scrub_environment(
        os.environ,
        worker_threads=eff_budget.worker_threads,
        allow_gpu=eff_budget.allow_gpu,
        allow_network=eff_budget.allow_network,
        temp_dir=tmp_dir,
        pythonpath=py_path,
        strict_allowlist=True,
    )

    free_before = probe_host_resources(tmp_dir).free_ram_gib
    job = _ContainedJob(
        commit_limit_bytes=int(eff_budget.max_commit_mib * 1024 * 1024),
        max_processes=max(1, eff_budget.max_processes),
    )
    job_created = job.create() if os.name == "nt" else False
    if os.name == "nt" and fail_closed_job_object and not job_created:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise IsolationError("Failed to create Windows Job Object for isolated worker (fail-closed)")

    proc: subprocess.Popen[bytes] | None = None
    timed_out = False
    overflowed = False
    peak_rss_mib: float | None = None
    peak_commit_mib: float | None = None
    peak_procs: int | None = None
    cpu_seconds: float | None = None
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    exit_code: int | None = None
    orphan_pids: list[int] = []
    t0 = time.perf_counter()

    def _poll_proc(p: subprocess.Popen[bytes], stop_evt: threading.Event, acc: list[float], pacc: list[int]) -> None:
        while not stop_evt.is_set():
            try:
                ps = psutil.Process(p.pid)
                kids = ps.children(recursive=True)
                pcount = 1 + len(kids)
                if not pacc or pcount > pacc[0]:
                    pacc[:] = [pcount]
                rss = ps.memory_info().rss / (1024.0**2)
                if not acc or rss > acc[0]:
                    acc[:] = [round(rss, 3)]
            except (psutil.Error, OSError):
                break
            stop_evt.wait(0.05)

    try:
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": str(tmp_dir),
            "env": env,
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["preexec_fn"] = _make_posix_preexec(eff_budget)

        proc = subprocess.Popen(
            [sys.executable, "-P", "-c", _CANDIDATE_WORKER_CODE, str(eff_budget.max_ipc_bytes)],
            **popen_kwargs,
        )
        if job_created:
            assigned = job.assign(proc.pid)
            if fail_closed_job_object and not assigned:
                _kill_process_tree(proc.pid)
                job.terminate_and_close()
                job_created = False
                raise IsolationError("Failed to assign isolated worker PID to Windows Job Object (fail-closed)")

        tracked_pids: dict[int, float | None] = {}
        _record_pid_identity(tracked_pids, proc.pid)
        overflow_evt = threading.Event()
        stop_evt = threading.Event()
        rss_acc: list[float] = []
        proc_acc: list[int] = [1]
        t_out = threading.Thread(target=_read_stream_bounded, args=(proc.stdout, eff_budget.max_ipc_bytes, stdout_buf, overflow_evt), daemon=True)
        t_err = threading.Thread(target=_read_stream_bounded, args=(proc.stderr, 64 * 1024, stderr_buf, overflow_evt), daemon=True)
        poller = threading.Thread(target=_poll_proc, args=(proc, stop_evt, rss_acc, proc_acc), daemon=True)
        t_out.start()
        t_err.start()
        poller.start()

        # Worker blocks on stdin before executing any payload, so sending stdin AFTER job.assign() closes work-before-assign!
        try:
            assert proc.stdin is not None
            proc.stdin.write(raw_req)
            proc.stdin.flush()
            proc.stdin.close()
        except OSError:
            pass

        deadline = t0 + eff_timeout
        while proc.poll() is None:
            if overflow_evt.is_set():
                overflowed = True
                break
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            time.sleep(0.02)

        if timed_out or overflowed:
            # Query peak commit & tracked PIDs BEFORE terminating/closing the job handle!
            if job_created:
                peak_commit_mib = job.query_peak_commit_mib()
                for apid in job.active_pids():
                    _record_pid_identity(tracked_pids, apid)
                job.terminate_and_close()
                job_created = False
            elif os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            _kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            orphan_pids = _alive_tracked_pids(tracked_pids)
        exit_code = proc.returncode
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        # Re-check after pipe readers finish so fast children cannot race past the poll loop.
        if overflow_evt.is_set():
            overflowed = True
        stop_evt.set()
        poller.join(timeout=1.0)
        if rss_acc:
            peak_rss_mib = rss_acc[0]
        if proc_acc:
            peak_procs = proc_acc[0]

        if job_created:
            peak_commit_mib = job.query_peak_commit_mib()
            for apid in job.active_pids():
                _record_pid_identity(tracked_pids, apid)
            orphan_pids = _alive_tracked_pids(tracked_pids)
        elif (not timed_out) and (not overflowed):
            orphan_pids = _alive_tracked_pids(tracked_pids)
    finally:
        if job_created:
            job.terminate_and_close()
        if proc is not None and proc.poll() is None:
            _kill_process_tree(proc.pid)
        disk_mib = _dir_size_mib(tmp_dir)
        temp_cleaned = True
        try:
            shutil.rmtree(tmp_dir, ignore_errors=False)
        except OSError:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            temp_cleaned = not tmp_dir.exists()

    stdout_bytes = bytes(stdout_buf)
    stderr_bytes = bytes(stderr_buf)
    wall_s = round(max(0.0, time.perf_counter() - t0), 6)
    free_after = probe_host_resources(Path.cwd()).free_ram_gib
    stderr_excerpt = stderr_bytes.decode("utf-8", errors="replace")[:512]

    response: dict[str, Any] | None = None
    ok = False
    error: str | None = None
    executed_steps: int | None = None

    if overflowed:
        error = f"IPC_OUTPUT_EXCEEDED: stream overflowed cap ({eff_budget.max_ipc_bytes} bytes)"
    elif timed_out:
        error = f"TIMEOUT after {eff_timeout:.2f}s"
    elif len(stdout_bytes) > eff_budget.max_ipc_bytes:
        error = f"IPC_OUTPUT_EXCEEDED: {len(stdout_bytes)} > {eff_budget.max_ipc_bytes}"
    elif stdout_bytes.strip():
        try:
            parsed = strict_json_loads(stdout_bytes.decode("utf-8"), max_bytes=eff_budget.max_ipc_bytes)
            if not isinstance(parsed, dict):
                error = "IPC_RESPONSE_NOT_DICT"
            else:
                response = parsed
                ok = bool(parsed.get("ok")) and exit_code == 0
                error = None if ok else str(parsed.get("error") or f"exit_code={exit_code}")
                w_cpu = parsed.get("worker_cpu_seconds")
                if isinstance(w_cpu, (int, float)) and not isinstance(w_cpu, bool):
                    cpu_seconds = float(w_cpu)
                w_rss = parsed.get("worker_rss_mib")
                if isinstance(w_rss, (int, float)) and not isinstance(w_rss, bool):
                    peak_rss_mib = max(peak_rss_mib or 0.0, float(w_rss))
                # Do NOT substitute worker-self-reported commit charge as authoritative Windows JobObject peak_commit_mib!
                ex_s = parsed.get("executed_steps")
                if isinstance(ex_s, int) and not isinstance(ex_s, bool):
                    executed_steps = ex_s
        except Exception as exc:
            error = f"IPC_PARSE_FAILED:{type(exc).__name__}:{exc}"
    else:
        error = f"EMPTY_STDOUT(exit_code={exit_code})"

    snap = ResourceSnapshot(
        wall_seconds=wall_s,
        cpu_seconds=cpu_seconds,
        peak_rss_mib=peak_rss_mib,
        peak_commit_mib=peak_commit_mib,
        disk_written_mib=disk_mib,
        free_ram_gib_before=free_before,
        free_ram_gib_after=free_after,
        peak_process_count=peak_procs,
        gpu_vram_mib=None,
        executed_steps=executed_steps,
        job_object_assigned=job.assigned if os.name == "nt" else None,
        metric_status={
            "wall_seconds": MetricStatus.MEASURED.value,
            "cpu_seconds": MetricStatus.MEASURED.value if cpu_seconds is not None else MetricStatus.UNAVAILABLE.value,
            "peak_rss_mib": MetricStatus.MEASURED.value if peak_rss_mib is not None else MetricStatus.UNAVAILABLE.value,
            "peak_commit_mib": MetricStatus.MEASURED.value if peak_commit_mib is not None else MetricStatus.UNAVAILABLE.value,
            "gpu_vram_mib": MetricStatus.NOT_APPLICABLE.value,
            "executed_steps": MetricStatus.MEASURED.value if executed_steps is not None else MetricStatus.UNAVAILABLE.value,
        },
    )
    if resource_controller is not None:
        resource_controller.record_snapshot("isolated_worker", snap)

    return IsolatedExecutionResult(
        ok=ok,
        timed_out=timed_out,
        exit_code=exit_code,
        response=response,
        error=error,
        stderr_excerpt=stderr_excerpt,
        resource_snapshot=snap,
        orphan_pids_after_exit=tuple(orphan_pids),
        temp_dir_cleaned=temp_cleaned,
    )


def run_bounded_subprocess_command(
    cmd: list[str],
    *,
    timeout_s: float = 5.0,
    max_output_bytes: int = 256 * 1024,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    fail_closed_job_object: bool = True,
) -> dict[str, Any]:
    """Safe bounded helper for cancellation/timeout/cleanup tests (bounded pipes + JobObject on Windows)."""
    t0 = time.perf_counter()
    timed_out = False
    overflowed = False
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    with ContainedSubprocess(
        cmd,
        cwd=cwd,
        env=env,
        commit_limit_bytes=1024 * 1024 * 1024,
        max_processes=8,
        fail_closed_job_object=fail_closed_job_object,
    ) as guard:
        assert guard.proc is not None
        proc = guard.proc
        overflow_evt = threading.Event()
        t_out = start_bounded_drain_thread(proc.stdout, max_output_bytes, stdout_buf, overflow_evt)
        t_err = start_bounded_drain_thread(proc.stderr, max_output_bytes, stderr_buf, overflow_evt)
        deadline = t0 + timeout_s
        while proc.poll() is None:
            guard.track_descendants()
            if overflow_evt.is_set():
                overflowed = True
                break
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            time.sleep(0.02)
        if timed_out or overflowed:
            guard.terminate()
        else:
            guard.track_descendants()
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        # Re-check after pipe readers finish so fast children cannot race past the poll loop.
        if overflow_evt.is_set():
            overflowed = True
        alive_after = guard.alive_pids_after()
        return {
            "exit_code": proc.returncode,
            "timed_out": timed_out,
            "output_overflow": overflowed,
            "wall_seconds": round(time.perf_counter() - t0, 6),
            "stdout": bytes(stdout_buf)[:max_output_bytes].decode("utf-8", errors="replace"),
            "stderr": bytes(stderr_buf)[:max_output_bytes].decode("utf-8", errors="replace"),
            "job_object_assigned": guard.job.assigned if os.name == "nt" else None,
            "pid_alive_after": len(alive_after) > 0,
            "alive_pids_after": alive_after,
        }
