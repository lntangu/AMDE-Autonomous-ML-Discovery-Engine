# FK-MEM-HARD-LIMIT — Physical RSS hard memory limit not enforced on unprivileged POSIX/Windows (advisory only)

- **Category:** `compatibility-failures`
- **Evidence Class:** `EXPECTED_LIMITATION`
- **Lifecycle State:** `DEFERRED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v75/resources.py (ResourceControllerV2)` / `v7.5.0-foundation-freeze .. v8.0.0rc1`
- **First Known Commit / Run:** `b20b3ea (PR #3 closeout audit)`
- **Environment:** Unprivileged Linux/WSL2, macOS, Windows
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Honest enforcement reporting; fail closed when hard memory limit is strictly required.
- **Observed:** memory_limit_enforced reports false; polling/RLIMIT_AS cannot truthfully guarantee hard physical RSS caps.

## Root Cause
Unprivileged POSIX lacks cgroup v2 write permissions and Windows Job Object hard cap is not wired into this foundation runtime.

## Resolution
Exposed accurate capability telemetry and enforced fail-closed HardMemoryEnforcementUnavailableError when require_hard_limit=True.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_kaggle_example_and_hard_limit.py::test_hard_memory_limit_fails_closed_when_unavailable`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
