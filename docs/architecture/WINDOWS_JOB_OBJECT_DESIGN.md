# Windows Job Objects Hard-Resource Containment Design (Opt-In Commit Charge)

- **Status:** `VERIFIED_ON_WINDOWS_CI` (`src/amde_v75/_win32_job.py`, wired via `ResourceControllerV2.run_scoped_subprocess(..., allow_win32_commit_limit=True)`; live-verified on `windows-latest / py3.12`, workflow run `52051116226`, `5/5 SUCCESS`).
- **Current Runtime Behavior (`src/amde_v75/resources.py`):** `verify_enforcement()` continues to report `EnforcementLevel.UNSUPPORTED` for physical RSS (`backend="windows_no_rss_backend"`, `memory_limit_enforced=False`), and calling `run_scoped_subprocess(..., require_hard_limit=True)` with default `allow_win32_commit_limit=False` still fails closed with `HardMemoryEnforcementUnavailableError`. Passing `allow_win32_commit_limit=True` on Windows invokes the race-free suspended-assigned Win32 Job Object backend, labeling verified results `EnforcementLevel.ENFORCED_COMMIT_ONLY` and `limit_kind="win32_job_commit_bytes"` (`swap_max_mb_ignored_win32=True`).

## Why Commit Charge ≠ Physical RSS
Win32 `JOBOBJECT_EXTENDED_LIMIT_INFORMATION.JobMemoryLimit` enforces **committed virtual memory (pagefile-backed commit charge)**, not Linux cgroup v2 `memory.max` (physical working-set RSS + kernel slab). Receipts on Windows must therefore distinguish:
- `limit_kind: "win32_job_commit_bytes"` (never reported as `"cgroup_v2_rss_max"`).
- `enforcement_level: "ENFORCED_COMMIT_ONLY"` (or keep `MONITORED` unless explicitly mapped).

## Race-Free Process Creation & Containment Architecture
1. **Create Job Object before spawning:**
   - `CreateJobObjectW(None, None)`
   - Set `JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS` (and optionally `JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP` via `JobObjectCpuRateControlInformation`).
   - Disable `JOB_OBJECT_LIMIT_BREAKAWAY_OK` and `JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK`.
2. **Spawn suspended (eliminates pre-assignment race):**
   - `CreateProcessW(..., creationflags=CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW, inherit_handles=False)` (explicit handle list via `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` for stdin/stdout/stderr pipes only).
3. **Assign before resuming:**
   - `AssignProcessToJobObject(hJob, hProcess)`. If assignment fails, `TerminateProcess(hProcess, 1)`, close handles, and fail closed without ever running user code.
   - Only after `AssignProcessToJobObject` succeeds, call `ResumeThread(hThread)`.
4. **Capped I/O, Timeout & Termination Attribution:**
   - Reuse 4 MiB capped binary pipe readers to prevent parent OOM.
   - Listen to `JobObjectAssociateCompletionPortInformation` notifications (`JOB_OBJECT_MSG_JOB_MEMORY_LIMIT`, `JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT`, `JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO`) — **never** infer OOM from `exit_code` alone!
   - Distinguish `timeout` (`TerminateJobObject`), `oom_commit_limit` (completion-port memory-limit message), `external_termination`, `nonzero_exit`, and `success`.
5. **Cleanup:**
   - Wait for `JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO` after `TerminateJobObject(hJob, 1)` and close `hJob`, `hProcess`, `hThread` in `finally`.

## Required Windows CI Acceptance Before Enabling
- Run on `windows-2022` / `windows-latest` Python 3.12+:
  1. Child allocating above `JobMemoryLimit` triggers `JOB_OBJECT_MSG_JOB_MEMORY_LIMIT` and dies cleanly with `0` leaked grandchildren.
  2. External `TerminateProcess` without memory message sets `oom_killed=False`.
  3. Timeout terminates entire grandchild tree within grace window.
  4. Parent survives all failure modes and cleans temp dirs.
  5. Receipt explicitly marks `limit_kind="win32_job_commit_bytes"`.
  6. Note explicitly in docs: Win32 Job Objects are **not** a hostile-native-code filesystem/network sandbox.
