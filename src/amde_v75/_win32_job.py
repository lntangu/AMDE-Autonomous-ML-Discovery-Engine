"""Self-contained race-free Win32 Job Objects subprocess containment backend.

Design invariants (see `docs/architecture/WINDOWS_JOB_OBJECT_DESIGN.md`):
- Win32 `JobMemoryLimit` enforces **committed virtual memory (pagefile-backed commit charge)**,
  NOT Linux cgroup v2 `memory.max` (physical working-set RSS). Callers MUST label receipts
  `limit_kind="win32_job_commit_bytes"` and `enforcement_level="ENFORCED_COMMIT_ONLY"`.
- Eliminates the `Popen -> AssignProcessToJobObject` race by spawning with
  `CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT`,
  restricting inherited handles strictly via `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`,
  calling `AssignProcessToJobObject` BEFORE `ResumeThread`, and terminating immediately
  if assignment fails.
- Attributes memory-limit kills strictly via IOCP notifications
  (`JOB_OBJECT_MSG_JOB_MEMORY_LIMIT`, `JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT`), never from
  `exit_code` alone.
- Not a filesystem/network sandbox against hostile native code.
"""

from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
from typing import Any, Callable, Sequence

_WAIT_TIMEOUT = 258
_STILL_ACTIVE = 259
_ERROR_INSUFFICIENT_BUFFER = 122

_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_CREATE_NO_WINDOW = 0x08000000

_STARTF_USESTDHANDLES = 0x00000100
_HANDLE_FLAG_INHERIT = 0x00000001
_PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080

_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x00000001
_JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x00000004

_JOB_OBJECT_ASSOCIATE_COMPLETION_PORT_INFORMATION = 7
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15

_JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO = 4
_JOB_OBJECT_MSG_EXIT_PROCESS = 7
_JOB_OBJECT_MSG_ABNORMAL_EXIT_PROCESS = 8
_JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT = 9
_JOB_OBJECT_MSG_JOB_MEMORY_LIMIT = 10


def probe_win32_job_available() -> tuple[bool, str]:
    """Return `(available, reason)` for stdlib Win32 Job Object commit containment."""
    if platform.system() != "Windows":
        return False, "not_windows"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        h_job = k32.CreateJobObjectW(None, None)
        if not h_job:
            return False, f"create_job_object_failed:{ctypes.get_last_error()}"
        k32.CloseHandle(h_job)
        return True, "win32_job_object_commit_available"
    except Exception as exc:
        return False, f"win32_job_probe_error:{type(exc).__name__}:{exc}"


def _build_env_block(env: dict[str, str] | None) -> tuple[Any, int]:
    if env is None:
        return None, 0
    import ctypes

    for k, v in env.items():
        ks, vs = str(k), str(v)
        if not ks or "=" in ks or "\x00" in ks or "\x00" in vs:
            raise ValueError(f"Invalid Win32 environment entry key={ks!r}")
    merged = "".join(f"{k}={v}\0" for k, v in sorted(env.items())) + "\0"
    return ctypes.create_unicode_buffer(merged), _CREATE_UNICODE_ENVIRONMENT


def run_win32_job_subprocess(
    target_cmd: Sequence[str],
    *,
    memory_mb: int,
    timeout_s: float,
    cpu_quota_pct: int | None,
    max_stdio_bytes: int,
    cwd: str | None,
    env: dict[str, str] | None,
    start_capped_reader: Callable[[Any, int], tuple[threading.Thread, list[bytes], list[bool]]],
    finalize_stream: Callable[[list[bytes], list[bool]], str],
    active_process_limit: int = 64,
) -> dict[str, Any]:
    """Execute `target_cmd` inside a suspended-assigned Win32 Job Object with commit caps."""
    if platform.system() != "Windows":
        raise RuntimeError("run_win32_job_subprocess is only supported on Windows")
    import math

    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb < 1:
        raise ValueError("memory_mb must be a non-bool integer >= 1")
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError("timeout_s must be finite and > 0")
    if isinstance(active_process_limit, bool) or not isinstance(active_process_limit, int) or active_process_limit < 1:
        raise ValueError("active_process_limit must be a non-bool integer >= 1")

    import ctypes
    from ctypes import wintypes
    import msvcrt

    class SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class JOBOBJECT_ASSOCIATE_COMPLETION_PORT(ctypes.Structure):
        _fields_ = [
            ("CompletionKey", ctypes.c_void_p),
            ("CompletionPort", wintypes.HANDLE),
        ]

    class JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("ControlFlags", wintypes.DWORD),
            ("CpuRate", wintypes.DWORD),
        ]

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", STARTUPINFOW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateIoCompletionPort.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_size_t, wintypes.DWORD]
    k32.CreateIoCompletionPort.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL
    k32.GetQueuedCompletionStatus.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.DWORD,
    ]
    k32.GetQueuedCompletionStatus.restype = wintypes.BOOL
    k32.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(SECURITY_ATTRIBUTES),
        wintypes.DWORD,
    ]
    k32.CreatePipe.restype = wintypes.BOOL
    k32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    k32.SetHandleInformation.restype = wintypes.BOOL
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(SECURITY_ATTRIBUTES),
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    k32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    k32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    k32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    k32.DeleteProcThreadAttributeList.restype = None
    k32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(STARTUPINFOEXW),
        ctypes.POINTER(PROCESS_INFORMATION),
    ]
    k32.CreateProcessW.restype = wintypes.BOOL
    k32.ResumeThread.argtypes = [wintypes.HANDLE]
    k32.ResumeThread.restype = wintypes.DWORD
    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    invalid_handle = wintypes.HANDLE(-1).value
    mem_bytes = int(memory_mb) * 1024 * 1024
    h_job: Any = None
    h_iocp: Any = None
    h_out_r: Any = None
    h_out_w: Any = None
    h_err_r: Any = None
    h_err_w: Any = None
    h_in: Any = None
    attr_buf: Any = None
    attr_initialized = False
    pi = PROCESS_INFORMATION()
    out_r_owned = False
    err_r_owned = False
    out_fd: int | None = None
    err_fd: int | None = None
    out_stream: Any = None
    err_stream: Any = None
    out_thread: threading.Thread | None = None
    err_thread: threading.Thread | None = None
    out_chunks: list[bytes] = []
    out_trunc: list[bool] = [False]
    err_chunks: list[bytes] = []
    err_trunc: list[bool] = [False]
    zero_seen = False

    def _safe_close(h: Any) -> None:
        if h and h != invalid_handle:
            k32.CloseHandle(h)

    t0 = time.perf_counter()
    try:
        h_job = k32.CreateJobObjectW(None, None)
        if not h_job:
            raise OSError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")

        h_iocp = k32.CreateIoCompletionPort(wintypes.HANDLE(-1), None, 0, 1)
        if not h_iocp:
            raise OSError(f"CreateIoCompletionPort failed: {ctypes.get_last_error()}")

        assoc = JOBOBJECT_ASSOCIATE_COMPLETION_PORT(CompletionKey=ctypes.c_void_p(1), CompletionPort=h_iocp)
        if not k32.SetInformationJobObject(
            h_job,
            _JOB_OBJECT_ASSOCIATE_COMPLETION_PORT_INFORMATION,
            ctypes.byref(assoc),
            ctypes.sizeof(assoc),
        ):
            raise OSError(f"SetInformationJobObject(IOCP) failed: {ctypes.get_last_error()}")

        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_JOB_MEMORY
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        ext.BasicLimitInformation.ActiveProcessLimit = int(active_process_limit)
        ext.ProcessMemoryLimit = mem_bytes
        ext.JobMemoryLimit = mem_bytes
        if not k32.SetInformationJobObject(
            h_job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(ext),
            ctypes.sizeof(ext),
        ):
            raise OSError(f"SetInformationJobObject(ExtendedLimit) failed: {ctypes.get_last_error()}")

        cpu_rate_total_pct: int | None = None
        if cpu_quota_pct is not None:
            n_cpus = max(1, os.cpu_count() or 1)
            cpu_rate_val = max(1, min(10000, int((int(cpu_quota_pct) * 100) // n_cpus)))
            cpu_info = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(
                ControlFlags=_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | _JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                CpuRate=cpu_rate_val,
            )
            if not k32.SetInformationJobObject(
                h_job,
                _JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                ctypes.byref(cpu_info),
                ctypes.sizeof(cpu_info),
            ):
                raise OSError(f"SetInformationJobObject(CpuRateControl) failed: {ctypes.get_last_error()}")
            cpu_rate_total_pct = cpu_rate_val

        # Read back configured Job limits from kernel as authoritative verification receipt.
        q_ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ret_len = wintypes.DWORD(0)
        if not k32.QueryInformationJobObject(
            h_job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(q_ext),
            ctypes.sizeof(q_ext),
            ctypes.byref(ret_len),
        ):
            raise OSError(f"QueryInformationJobObject failed: {ctypes.get_last_error()}")

        job_mem_verified = int(q_ext.JobMemoryLimit)
        proc_mem_verified = int(q_ext.ProcessMemoryLimit)
        active_limit_verified = int(q_ext.BasicLimitInformation.ActiveProcessLimit)
        flags_verified = int(q_ext.BasicLimitInformation.LimitFlags)
        cpu_verified_ok = True
        cpu_rate_verified: int | None = None
        if cpu_rate_total_pct is not None:
            q_cpu = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
            cpu_ret_len = wintypes.DWORD(0)
            if not k32.QueryInformationJobObject(
                h_job,
                _JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                ctypes.byref(q_cpu),
                ctypes.sizeof(q_cpu),
                ctypes.byref(cpu_ret_len),
            ):
                cpu_verified_ok = False
            else:
                cpu_rate_verified = int(q_cpu.CpuRate)
                cpu_verified_ok = (
                    bool(int(q_cpu.ControlFlags) & _JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP)
                    and cpu_rate_verified == cpu_rate_total_pct
                )
        limits_ok = (
            job_mem_verified == mem_bytes
            and proc_mem_verified == mem_bytes
            and active_limit_verified == int(active_process_limit)
            and bool(flags_verified & _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
            and bool(flags_verified & _JOB_OBJECT_LIMIT_JOB_MEMORY)
            and bool(flags_verified & _JOB_OBJECT_LIMIT_PROCESS_MEMORY)
            and bool(flags_verified & _JOB_OBJECT_LIMIT_ACTIVE_PROCESS)
            and cpu_verified_ok
        )
        if not limits_ok:
            raise RuntimeError(
                f"Win32 Job Object read-back mismatch: job_mem={job_mem_verified}, proc_mem={proc_mem_verified}, flags={flags_verified:#x}"
            )

        sa = SECURITY_ATTRIBUTES(nLength=ctypes.sizeof(SECURITY_ATTRIBUTES), lpSecurityDescriptor=None, bInheritHandle=True)
        out_r_h, out_w_h = wintypes.HANDLE(), wintypes.HANDLE()
        err_r_h, err_w_h = wintypes.HANDLE(), wintypes.HANDLE()
        if not k32.CreatePipe(ctypes.byref(out_r_h), ctypes.byref(out_w_h), ctypes.byref(sa), 0):
            raise OSError(f"CreatePipe(stdout) failed: {ctypes.get_last_error()}")
        h_out_r, h_out_w = out_r_h.value, out_w_h.value
        out_r_owned = True
        if not k32.CreatePipe(ctypes.byref(err_r_h), ctypes.byref(err_w_h), ctypes.byref(sa), 0):
            raise OSError(f"CreatePipe(stderr) failed: {ctypes.get_last_error()}")
        h_err_r, h_err_w = err_r_h.value, err_w_h.value
        err_r_owned = True

        if not k32.SetHandleInformation(h_out_r, _HANDLE_FLAG_INHERIT, 0):
            raise OSError(f"SetHandleInformation(stdout_r) failed: {ctypes.get_last_error()}")
        if not k32.SetHandleInformation(h_err_r, _HANDLE_FLAG_INHERIT, 0):
            raise OSError(f"SetHandleInformation(stderr_r) failed: {ctypes.get_last_error()}")

        h_in = k32.CreateFileW(
            "NUL",
            _GENERIC_READ,
            _FILE_SHARE_READ | _FILE_SHARE_WRITE,
            ctypes.byref(sa),
            _OPEN_EXISTING,
            _FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if not h_in or h_in == invalid_handle:
            raise OSError(f"CreateFileW(NUL) failed: {ctypes.get_last_error()}")

        # Restrict inherited handles exclusively to stdin(NUL), stdout_w, stderr_w.
        attr_size = ctypes.c_size_t(0)
        k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
        if attr_size.value == 0:
            raise OSError(f"InitializeProcThreadAttributeList sizing failed: {ctypes.get_last_error()}")
        attr_buf = ctypes.create_string_buffer(attr_size.value)
        if not k32.InitializeProcThreadAttributeList(attr_buf, 1, 0, ctypes.byref(attr_size)):
            raise OSError(f"InitializeProcThreadAttributeList failed: {ctypes.get_last_error()}")
        attr_initialized = True

        inherit_arr = (wintypes.HANDLE * 3)(h_in, h_out_w, h_err_w)
        if not k32.UpdateProcThreadAttribute(
            attr_buf,
            0,
            _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            inherit_arr,
            ctypes.sizeof(inherit_arr),
            None,
            0,
        ):
            raise OSError(f"UpdateProcThreadAttribute(HANDLE_LIST) failed: {ctypes.get_last_error()}")

        si_ex = STARTUPINFOEXW()
        si_ex.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
        si_ex.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
        si_ex.StartupInfo.hStdInput = h_in
        si_ex.StartupInfo.hStdOutput = h_out_w
        si_ex.StartupInfo.hStdError = h_err_w
        si_ex.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)

        cmd_line = ctypes.create_unicode_buffer(subprocess.list2cmdline([str(x) for x in target_cmd]))
        env_buf, env_flag = _build_env_block(env)
        flags = (
            _EXTENDED_STARTUPINFO_PRESENT
            | _CREATE_SUSPENDED
            | _CREATE_NEW_PROCESS_GROUP
            | _CREATE_NO_WINDOW
            | env_flag
        )
        ok = k32.CreateProcessW(
            None,
            cmd_line,
            None,
            None,
            True,
            flags,
            env_buf,
            cwd,
            ctypes.byref(si_ex),
            ctypes.byref(pi),
        )
        if not ok:
            raise OSError(f"CreateProcessW failed: {ctypes.get_last_error()}")

        # Close child ends in parent immediately so pipe EOF triggers cleanly on exit.
        _safe_close(h_out_w)
        h_out_w = None
        _safe_close(h_err_w)
        h_err_w = None
        _safe_close(h_in)
        h_in = None

        # CRITICAL: assign suspended process to Job Object strictly BEFORE ResumeThread!
        if not k32.AssignProcessToJobObject(h_job, pi.hProcess):
            err = ctypes.get_last_error()
            k32.TerminateProcess(pi.hProcess, 1)
            k32.WaitForSingleObject(pi.hProcess, 2000)
            raise OSError(f"AssignProcessToJobObject failed before resume: {err}")

        if k32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            k32.TerminateJobObject(h_job, 1)
            k32.WaitForSingleObject(pi.hProcess, 2000)
            raise OSError(f"ResumeThread failed: {err}")

        out_fd = msvcrt.open_osfhandle(int(h_out_r), os.O_RDONLY)
        out_r_owned = False
        err_fd = msvcrt.open_osfhandle(int(h_err_r), os.O_RDONLY)
        err_r_owned = False
        out_stream = os.fdopen(out_fd, "rb", buffering=0)
        out_fd = None
        err_stream = os.fdopen(err_fd, "rb", buffering=0)
        err_fd = None
        out_thread, out_chunks, out_trunc = start_capped_reader(out_stream, max_stdio_bytes)
        out_stream = None
        err_thread, err_chunks, err_trunc = start_capped_reader(err_stream, max_stdio_bytes)
        err_stream = None

        deadline = time.monotonic() + float(timeout_s)
        timed_out = False
        oom_commit_limit = False
        mem_msg_kind: str | None = None
        zero_seen = False

        msg_id = wintypes.DWORD(0)
        comp_key = ctypes.c_size_t(0)
        overlapped = ctypes.c_void_p(0)

        def _drain_until_zero(grace_s: float = 2.0) -> None:
            nonlocal zero_seen, oom_commit_limit, mem_msg_kind
            grace_end = time.monotonic() + grace_s
            while not zero_seen and time.monotonic() < grace_end:
                rem_ms = max(1, int((grace_end - time.monotonic()) * 1000))
                got = k32.GetQueuedCompletionStatus(
                    h_iocp,
                    ctypes.byref(msg_id),
                    ctypes.byref(comp_key),
                    ctypes.byref(overlapped),
                    min(rem_ms, 200),
                )
                if not got:
                    if ctypes.get_last_error() == _WAIT_TIMEOUT:
                        continue
                    break
                mid = int(msg_id.value)
                if mid in (_JOB_OBJECT_MSG_JOB_MEMORY_LIMIT, _JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT):
                    oom_commit_limit = True
                    mem_msg_kind = "job_memory_limit" if mid == _JOB_OBJECT_MSG_JOB_MEMORY_LIMIT else "process_memory_limit"
                elif mid == _JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO:
                    zero_seen = True

        while not zero_seen:
            rem_s = deadline - time.monotonic()
            if rem_s <= 0.0:
                timed_out = True
                k32.TerminateJobObject(h_job, 124)
                _drain_until_zero(2.5)
                break
            slice_ms = max(1, min(200, int(rem_s * 1000)))
            got = k32.GetQueuedCompletionStatus(
                h_iocp,
                ctypes.byref(msg_id),
                ctypes.byref(comp_key),
                ctypes.byref(overlapped),
                slice_ms,
            )
            if not got:
                if ctypes.get_last_error() == _WAIT_TIMEOUT:
                    continue
                break
            mid = int(msg_id.value)
            if mid in (_JOB_OBJECT_MSG_JOB_MEMORY_LIMIT, _JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT):
                oom_commit_limit = True
                mem_msg_kind = "job_memory_limit" if mid == _JOB_OBJECT_MSG_JOB_MEMORY_LIMIT else "process_memory_limit"
                k32.TerminateJobObject(h_job, 137)
                _drain_until_zero(2.5)
                break
            if mid == _JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO:
                zero_seen = True

        k32.WaitForSingleObject(pi.hProcess, 2000)
        exit_code_dw = wintypes.DWORD(_STILL_ACTIVE)
        rc: int | None = None
        if k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code_dw)):
            rc = int(exit_code_dw.value)
        if out_thread is not None:
            out_thread.join(timeout=1.5)
        if err_thread is not None:
            err_thread.join(timeout=1.5)

        q_after = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        peak_job_bytes: int | None = None
        peak_proc_bytes: int | None = None
        if k32.QueryInformationJobObject(
            h_job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(q_after),
            ctypes.sizeof(q_after),
            ctypes.byref(ret_len),
        ):
            peak_job_bytes = int(q_after.PeakJobMemoryUsed)
            peak_proc_bytes = int(q_after.PeakProcessMemoryUsed)

        if timed_out:
            cause = "timeout"
        elif oom_commit_limit:
            cause = "oom_commit_limit"
        elif rc == 0:
            cause = "success"
        elif rc is not None and rc != 0:
            cause = "nonzero_exit"
        else:
            cause = "unknown"

        el_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "returncode": rc,
            "stdout": finalize_stream(out_chunks, out_trunc),
            "stderr": finalize_stream(err_chunks, err_trunc),
            "timed_out": timed_out,
            "oom_killed": oom_commit_limit,
            "termination_cause": cause,
            "elapsed_ms": el_ms,
            "scope_verified": bool(limits_ok and zero_seen),
            "active_process_zero_observed": zero_seen,
            "os_enforced_limit_mb": float(job_mem_verified) / (1024.0 * 1024.0),
            "verified_limits": {
                "limit_kind": "win32_job_commit_bytes",
                "job_memory_limit_bytes": job_mem_verified,
                "process_memory_limit_bytes": proc_mem_verified,
                "peak_job_memory_bytes": peak_job_bytes,
                "peak_process_memory_bytes": peak_proc_bytes,
                "active_process_limit": int(active_process_limit),
                "cpu_rate_total_pct_units": cpu_rate_total_pct,
                "cpu_rate_verified_units": cpu_rate_verified,
                "swap_max_mb_ignored_win32": True,
                "iocp_memory_message": mem_msg_kind,
                "active_process_zero_observed": zero_seen,
                "limits_ok": limits_ok,
            },
        }
    finally:
        if attr_initialized and attr_buf is not None:
            k32.DeleteProcThreadAttributeList(attr_buf)
        if h_job and not zero_seen:
            # Ensure no surviving grandchild if an unexpected exception interrupted execution.
            k32.TerminateJobObject(h_job, 1)
        _safe_close(pi.hThread)
        _safe_close(pi.hProcess)
        _safe_close(h_in)
        _safe_close(h_out_w)
        _safe_close(h_err_w)
        if out_stream is not None:
            try:
                out_stream.close()
            except OSError:
                pass
        if err_stream is not None:
            try:
                err_stream.close()
            except OSError:
                pass
        if out_fd is not None:
            try:
                os.close(out_fd)
            except OSError:
                pass
        if err_fd is not None:
            try:
                os.close(err_fd)
            except OSError:
                pass
        if out_r_owned:
            _safe_close(h_out_r)
        if err_r_owned:
            _safe_close(h_err_r)
        _safe_close(h_iocp)
        _safe_close(h_job)
