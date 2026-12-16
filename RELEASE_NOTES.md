# AMDE Release Notes Index

**Current Stable Release:** AMDE V7.1 Stable (`7.1.1`) — [Official V7.1.1 Release Notes](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md) | [7.1.0 Notes](docs/releases/AMDE_7.1.0_RELEASE_NOTES.md) | [Full Changelog](CHANGELOG.md)
**PyPI Distributions:** `amde-automl==7.1.1` | Optional native extension: `amde-v7-native==7.1.1`
**Official Web Portal:** <https://amde-autonomous-ml-discovery-engine.pages.dev/>

---

## Current Release — Version 7.1.1 (Stable)

AMDE V7.1 (`7.1.1`) is a patch stabilization release hardening core tabular AutoML reliability, parallel orchestration, native runtime safety, and reproducibility on top of the preserved `v6.0.0`, `v7.0.0a1`, and `v7.1.0` releases:

- **Runtime & Hard-Deadline Reliability (`src/amde/runtime/amde2.py`):** Monotonic remaining-time recalculation across Guardian/Manager sleep branches, bounded monotonic fault backoff (`0.05s`..`0.50s`), failure-atomic `AMDE2Manager._begin_shutdown()`, hard-deadline worker termination retries before `"stopped"`, and synchronized `needs_attention` recovery state.
- **Confirmatory OOD Scientific Hygiene:** Freezes `fixed_lr` strictly from validation before held-out OOD/confirmatory evaluation across `AMDEV7DiscoveryEngine` and all 9 human reference baselines (`reports/v7/omega_confirmatory_v2_frozen_lr.json`, superseding `omega_confirmatory_v1.json`).
- **Native Rust/PyO3 & C99 Qualification:** Verifies CUDA-free CPU-first `_amde_v7_native` (`amde-v7-native==7.1.1`) and portable C99 (`amde.v6._algir_native` / `_algir_core`) across CPython `3.10`–`3.14` on Windows AMD64 and Linux x86_64, with documented pure-Python fallback.
- **Public Documentation & Release Index:** See [`docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md), [`docs/releases/AMDE_7.1.0_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.0_RELEASE_NOTES.md), [`CHANGELOG.md`](CHANGELOG.md), [`docs/INSTALLATION.md`](docs/INSTALLATION.md), and [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

### Historical Release Notes Archive
- **AMDE V7.0 Alpha (`7.0.0a1`):** [`docs/ANNOUNCEMENT_V7_ALPHA_INFINITY.md`](docs/ANNOUNCEMENT_V7_ALPHA_INFINITY.md), [`docs/V7_ALPHA_COMPARISON.md`](docs/V7_ALPHA_COMPARISON.md)
- **AMDE V6.0.0 Stable (`6.0.0`):** [`docs/AMDE_V6_RELEASE_NOTES.md`](docs/AMDE_V6_RELEASE_NOTES.md), [`CHANGELOG.md`](CHANGELOG.md)
- **AMDE V5.x Releases:** [`docs/releases/AMDE_5.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_5.1.1_RELEASE_NOTES.md), [`docs/releases/AMDE_5.1.0_RELEASE_NOTES.md`](docs/releases/AMDE_5.1.0_RELEASE_NOTES.md), [`docs/releases/AMDE_5.0.1_RELEASE_NOTES.md`](docs/releases/AMDE_5.0.1_RELEASE_NOTES.md), [`docs/releases/AMDE_5.0.0_RELEASE_NOTES.md`](docs/releases/AMDE_5.0.0_RELEASE_NOTES.md)

---

## Historical Archive — Version 2.0.1 (October 31, 2026)

*Preserved below verbatim for historical audit traceability.*

### AMDE Release Notes — Version 2.0.1
**Release Date**: October 31, 2026
**Status**: Historical Archived Release (`2.0.1`)
**Previous Version**: 2.0.0  

---

## Executive Summary

AMDE 2.0.1 is an engineering reliability and hardening release addressing critical runtime bugs discovered during multi-hour soak testing on Windows 11 with NVIDIA CUDA acceleration. This release introduces a cooperative persistent deadline governor, robust NTFS file-sharing synchronization, granular failure classification, worker startup deadline protection, and configurable execution modes while maintaining 100% backward compatibility with all existing campaign ledgers and checkpoints.

---

## Key Bug Fixes & Improvements

### BUG-01: Windows NTFS File-Lock Sharing Violations (WinError 5 / WinError 32)
- **Problem**: Concurrent reads by the campaign manager during atomic writes/renames of worker heartbeat files (`heartbeat.json`) and state files on Windows NTFS raised `PermissionError: [WinError 5] Access is denied` or `OSError: [WinError 32] The process cannot access the file because it is being used by another process`.
- **Impact**: In AMDE 2.0.0, the quantum worker caught `OSError` during heartbeat flush and aborted execution with exit code 2.
- **Solution**: Implemented `robust_replace(src, dst)` in `src/amde/util.py` utilizing exponential backoff with randomized jitter (up to 12 retries over 3.5 seconds) and reset of write permissions. Hardened worker `_write_heartbeat` in both classical and quantum campaign scripts with retry handling.

### BUG-02: Campaign Directory Pre-Creation Collision (WinError 183)
- **Problem**: When PowerShell test harnesses or orchestration tools pre-created log directories (`reports/amde2/<CampaignId>/logs/`) before invoking `amde2 start`, `paths["base"].mkdir(parents=True, exist_ok=False)` raised `FileExistsError: [WinError 183] Cannot create a file when that file already exists`.
- **Impact**: Campaigns failed to start if the log directory was created ahead of time.
- **Solution**: Updated `start_campaign` in `src/amde/runtime/amde2.py` to allow pre-existing directories (`exist_ok=True`) while strictly enforcing that `plan.json` does not exist.

### BUG-03: Missing Persistent Deadline Governor in Runtime
- **Problem**: The 6-hour test harness relied on an external, detached PowerShell process executing `Start-Sleep 21600`. A terminal closure, system sleep, or process kill orphaned the running campaign or destroyed the stop timer.
- **Solution**: Added `--duration-hours` to `amde2 start`. The manager persists `duration_hours` and `deadline_utc` inside `plan.json` and `state.json`. Both Manager and Guardian event loops check the persistent deadline cooperatively and initiate a graceful shutdown when elapsed.

### BUG-04: False Positive Verification on Missing Checkpoints
- **Problem**: In `verify_campaign`, the checkpoint validation logic used `if latest.exists() and not valid:`, which evaluated to PASS if `latest.json` was completely missing.
- **Impact**: Campaigns with zero written checkpoints were erroneously marked as passing verification.
- **Solution**: Enforced that any run with completed rounds must possess an extant, uncorrupted, checksummed checkpoint.

### BUG-05: Non-Verifying Windows Sleep Guard Preflight
- **Problem**: `amde2 doctor` hardcoded `checks.append(("windows_sleep_guard", True, ...))` without exercising the Win32 API.
- **Solution**: Implemented active verification in `doctor` that calls `ctypes.windll.kernel32.SetThreadExecutionState` on Windows, confirming execution state manipulation before resetting it.

### BUG-06: Configurable Execution Modes
- **Problem**: AMDE 2.0.0 only supported hybrid (simultaneous Classical + Quantum) execution.
- **Solution**: Added `--mode {hybrid, classical, quantum}` CLI flag to `amde2 start`. Allows isolated classical CPU runs or dedicated quantum CUDA benchmarking.

### BUG-07 & BUG-08: Exit Code Classification & In-Flight Recovery
- **Problem**: Any uncaught runtime exception in workers exited with code 2, which the manager treated as an unrecoverable configuration error, immediately shutting down the campaign.
- **Solution**:
  - Differentiated `ConfigError` (exit code 2) from general runtime exceptions (exit code 1) in `scripts/research_campaign.py` and `scripts/quantum_research_campaign.py`.
  - In `amde2.py`, only exit code 2 occurring immediately upon startup (<10 seconds, round 0, 0 restarts) triggers fatal `needs_attention`. In-flight code 2 occurrences follow the standard retry budget with exponential backoff.

### BUG-09: Unmonitored Worker Startup Hangs
- **Problem**: If a worker process deadlocked or hung before emitting its initial heartbeat, the manager had no startup timeout and waited indefinitely.
- **Solution**: Added a 180-second startup deadline check in `_monitor_worker_heartbeats`. Unresponsive workers are terminated and rescheduled under the retry budget.

### BUG-10 & BUG-11: Transient File Lock Collisions in SingleInstanceLock & JSON Reads
- **Problem**: SingleInstanceLock archival and `read_json` were vulnerable to concurrent Windows file access.
- **Solution**: Replaced raw `os.replace` in `src/amde/runtime/lock.py` with `robust_replace`. Added `read_json_safe` with retry semantics to `src/amde/util.py`.

### BUG-12: Monotonic Clock Mismatch in Worker Restart Scheduling
- **Problem**: `_schedule_restart` set `worker.next_start_at = time.time() + delay` (wall clock, ~1.79e9), but the manager loop checked `time.monotonic() >= worker.next_start_at` (~5000s).
- **Impact**: Crashed workers were never restarted.
- **Solution**: Corrected to `worker.next_start_at = time.monotonic() + delay`.

### BUG-13: Test Harness Fragility
- **Problem**: `AMDE2_Run_6Hour_Test.ps1` failed strict version checks on minor revisions and pre-created folders causing collision errors.
- **Solution**: Updated regex to accept `amde 2.0.x`, passed `--duration-hours` to CLI, and organized directory initialization safely.

---

## Verification Summary

All 233 unit and integration tests pass cleanly under Python 3.14 on Linux/WSL with full Windows NTFS/Win32 cross-platform validation:
- `tests/unit/test_amde2_runtime.py`: 12/12 PASS
- Full Unit Test Suite (`tests/unit/`): 219/219 PASS
- Full Integration Test Suite (`tests/integration/`): 14/14 PASS
- Total Tests: 233 passed, 0 failed.
