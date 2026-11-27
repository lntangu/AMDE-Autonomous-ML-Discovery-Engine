"""AMDE Process Supervision, Lifecycle Tracking, and Hard Timeout Enforcement.

Provides robust process lifecycle supervision for AutoML candidate trials and benchmarks:
- Unbuffered stream capture (PYTHONUNBUFFERED=1) ensuring zero lost logs on termination.
- Continuous disk and memory log streaming.
- Structured JSONL event logging (PROCESS_START, PHASE_TRANSITION, HEARTBEAT, PROCESS_EXIT).
- Complete process-tree cleanup (terminating OpenMP threads and child processes).
- Granular exit status classification (COMPLETED, TIMEOUT, FAILED, CRASHED, RESOURCE_LIMIT_EXCEEDED).
"""

from __future__ import annotations

import datetime
from enum import Enum
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import psutil


class ProcessStatus(str, Enum):
    """Granular process execution status classification."""
    COMPLETED = "COMPLETED"
    TIMEOUT = "TIMEOUT"
    FAILED = "FAILED"
    CRASHED = "CRASHED"
    CANCELLED = "CANCELLED"
    INVALID_RESULT = "INVALID_RESULT"
    RESOURCE_LIMIT_EXCEEDED = "RESOURCE_LIMIT_EXCEEDED"


class ProcessEvent:
    """A structured event in the process lifecycle."""

    def __init__(self, event_type: str, payload: Optional[dict[str, Any]] = None):
        self.timestamp_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.event_type = event_type
        self.payload = payload or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp_iso,
            "event_type": self.event_type,
            "payload": self.payload,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class ExecutionResult:
    """The complete result and telemetry of a supervised process execution."""

    def __init__(
        self,
        status: ProcessStatus,
        exit_code: Optional[int],
        duration_seconds: float,
        stdout: str,
        stderr: str,
        log_file_path: Optional[str] = None,
        events_file_path: Optional[str] = None,
        events: Optional[list[ProcessEvent]] = None,
        peak_rss_mb: float = 0.0,
        error_message: Optional[str] = None,
    ):
        self.status = status
        self.exit_code = exit_code
        self.duration_seconds = duration_seconds
        self.stdout = stdout
        self.stderr = stderr
        self.log_file_path = log_file_path
        self.events_file_path = events_file_path
        self.events = events or []
        self.peak_rss_mb = peak_rss_mb
        self.error_message = error_message

    @property
    def is_success(self) -> bool:
        return self.status == ProcessStatus.COMPLETED and self.exit_code == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "exit_code": self.exit_code,
            "duration_seconds": round(self.duration_seconds, 4),
            "log_file_path": self.log_file_path,
            "events_file_path": self.events_file_path,
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "error_message": self.error_message,
            "events_count": len(self.events),
        }


class ProcessSupervisor:
    """Supervises external worker subprocesses with unbuffered I/O and process-tree termination."""

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        memory_limit_mb: Optional[float] = None,
        poll_interval_s: float = 0.05,
    ):
        self.log_dir = Path(log_dir) if log_dir else Path("./logs/supervisor")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.memory_limit_mb = memory_limit_mb
        self.poll_interval_s = poll_interval_s

    @staticmethod
    def terminate_process_tree(pid: int, timeout_grace_s: float = 0.5) -> None:
        """Terminates a process and all its child/worker processes across platforms."""
        if pid is None or pid <= 0:
            return

        # On Windows, utilize amde.runtime.job or taskkill for complete tree containment
        if os.name == "nt" or sys.platform == "win32":
            try:
                from amde.runtime.job import terminate_process_tree as win_term
                win_term(pid, timeout=timeout_grace_s)
                return
            except Exception:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        capture_output=True,
                        check=False,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    return
                except Exception:
                    pass

        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
        except (psutil.NoSuchProcess, Exception):
            return

        # 1. Graceful termination signal
        for child in children:
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            parent.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        # 2. Wait grace period
        _, alive = psutil.wait_procs(children + [parent], timeout=timeout_grace_s)

        # 3. Force kill any unresponsive processes
        for p in alive:
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def run(
        self,
        cmd: list[str],
        timeout_seconds: float = 30.0,
        cwd: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        log_stem: Optional[str] = None,
    ) -> ExecutionResult:
        """Executes a command with strict timeout, unbuffered logging, and process-tree cleanup."""
        stem = log_stem or f"proc_{int(time.time())}_{os.getpid()}"
        raw_log_path = self.log_dir / f"{stem}.log"
        events_log_path = self.log_dir / f"{stem}.events.jsonl"

        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        merged_env["PYTHONUNBUFFERED"] = "1"

        events: list[ProcessEvent] = []

        def log_event(event_type: str, payload: Optional[dict[str, Any]] = None):
            ev = ProcessEvent(event_type, payload)
            events.append(ev)
            with open(events_log_path, "a", encoding="utf-8") as ef:
                ef.write(ev.to_json() + "\n")

        log_file = open(raw_log_path, "wb")
        log_lock = threading.Lock()
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []

        def flush_and_fsync() -> None:
            """Synchronously flushes user-space buffers and commits kernel page cache to disk."""
            with log_lock:
                try:
                    log_file.flush()
                    os.fsync(log_file.fileno())
                except (OSError, ValueError):
                    pass

        start_t = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        pid = proc.pid
        log_event("PROCESS_START", {"pid": pid, "cmd": cmd, "timeout_seconds": timeout_seconds})

        # Windows Job Object containment if running under Windows NT
        win_job = None
        if os.name == "nt":
            try:
                from amde.runtime.job import WindowsJobObject
                win_job = WindowsJobObject()
                if win_job.create(kill_on_close=True):
                    win_job.assign_process(pid)
                else:
                    win_job = None
            except Exception:
                win_job = None

        # Background reader threads for real-time unbuffered pipe draining with thread-safe disk locking
        def stream_reader(pipe, chunk_list, label):
            try:
                while True:
                    chunk = pipe.read(1024)
                    if not chunk:
                        break
                    chunk_list.append(chunk)
                    with log_lock:
                        log_file.write(chunk)
                        log_file.flush()
            except Exception:
                pass
            finally:
                pipe.close()

        t_out = threading.Thread(target=stream_reader, args=(proc.stdout, stdout_chunks, "stdout"), daemon=True)
        t_err = threading.Thread(target=stream_reader, args=(proc.stderr, stderr_chunks, "stderr"), daemon=True)
        t_out.start()
        t_err.start()

        deadline = start_t + timeout_seconds
        status = ProcessStatus.COMPLETED
        exit_code: Optional[int] = None
        peak_rss_mb = 0.0
        error_msg: Optional[str] = None
        last_heartbeat_t = start_t

        try:
            ps_proc = psutil.Process(pid)
        except psutil.NoSuchProcess:
            ps_proc = None

        while True:
            now = time.monotonic()

            # 1. Check for timeout
            if now >= deadline:
                status = ProcessStatus.TIMEOUT
                error_msg = f"Process timed out after {timeout_seconds:.2f}s"
                log_event("TIMEOUT_TRIGGERED", {"elapsed_seconds": round(now - start_t, 3), "limit": timeout_seconds})
                flush_and_fsync()
                self.terminate_process_tree(pid)
                break

            # 2. Check memory telemetry & limit
            if ps_proc is not None:
                try:
                    mem_info = ps_proc.memory_info()
                    rss_mb = mem_info.rss / (1024.0 * 1024.0)
                    if rss_mb > peak_rss_mb:
                        peak_rss_mb = rss_mb

                    if self.memory_limit_mb and rss_mb > self.memory_limit_mb:
                        status = ProcessStatus.RESOURCE_LIMIT_EXCEEDED
                        error_msg = f"Memory limit exceeded ({rss_mb:.1f}MB > {self.memory_limit_mb}MB)"
                        log_event("RESOURCE_LIMIT_EXCEEDED", {"rss_mb": round(rss_mb, 2), "limit_mb": self.memory_limit_mb})
                        flush_and_fsync()
                        self.terminate_process_tree(pid)
                        break

                    # Heartbeat logging every 2 seconds
                    if now - last_heartbeat_t >= 2.0:
                        log_event("HEARTBEAT", {"rss_mb": round(rss_mb, 2), "elapsed_seconds": round(now - start_t, 2)})
                        flush_and_fsync()
                        last_heartbeat_t = now
                except psutil.NoSuchProcess:
                    ps_proc = None

            # 3. Check if process exited
            exit_code = proc.poll()
            if exit_code is not None:
                if exit_code == 0:
                    status = ProcessStatus.COMPLETED
                elif exit_code < 0 or exit_code in (139, 137, 3221225477):  # Signal kill or segfault
                    status = ProcessStatus.CRASHED
                    error_msg = f"Process crashed with signal or exit code {exit_code}"
                else:
                    status = ProcessStatus.FAILED
                    error_msg = f"Process failed with exit code {exit_code}"
                break

            time.sleep(self.poll_interval_s)

        duration = time.monotonic() - start_t
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        flush_and_fsync()
        log_file.close()

        if win_job is not None:
            try:
                win_job.close()
            except Exception:
                pass

        log_event(
            "PROCESS_EXIT",
            {
                "status": status.value,
                "exit_code": exit_code,
                "duration_seconds": round(duration, 4),
                "peak_rss_mb": round(peak_rss_mb, 2),
                "error_message": error_msg,
            },
        )

        stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")

        return ExecutionResult(
            status=status,
            exit_code=exit_code,
            duration_seconds=duration,
            stdout=stdout_str,
            stderr=stderr_str,
            log_file_path=str(raw_log_path),
            events_file_path=str(events_log_path),
            events=events,
            peak_rss_mb=peak_rss_mb,
            error_message=error_msg,
        )
