# FK-V75-POSIX-DRAIN — Unbounded POSIX subprocess stdout/stderr read risked deadlock and orphaned grandchildren

- **Category:** `bugs`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v75/sandbox.py` / `pre-3c34c55 (V7.5 Phase D hardening)`
- **First Known Commit / Run:** `b20b3ea (fixed in 3c34c55520401c61682384a8c3299a93abc5f2ea)`
- **Environment:** POSIX (Linux/macOS)
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Bounded drain with truncation, timely SIGKILL escalation, grandchild reaping, and FD cleanup.
- **Observed:** Reading proc.stdout after subprocess exit could block indefinitely on hung/noisy child processes.

## Root Cause
Missing bounded non-blocking pipe drain, cancellation hook, and process-group SIGKILL escalation.

## Resolution
Hardened sandbox.py in 3c34c55520401c61682384a8c3299a93abc5f2ea with bounded drain, SIGKILL killpg escalation, cancel event, and FD hygiene tests.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_d_hardening.py::test_posix_large_output_truncation_no_deadlock_and_fd_hygiene`
- **Prevention Rule:** `RULE-BOUNDED-SUBPROCESS-DRAIN-AND-KILLPG`
- **AGKTI Reference:** `PR-016`
