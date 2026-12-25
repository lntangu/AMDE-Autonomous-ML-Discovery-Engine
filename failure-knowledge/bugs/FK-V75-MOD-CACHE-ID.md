# FK-V75-MOD-CACHE-ID — Native module cache keyed by id(mod) risked stale hit on object-address reuse

- **Category:** `bugs`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v75/compute.py` / `pre-3c34c55 (V7.5 Phase D hardening)`
- **First Known Commit / Run:** `b20b3ea (fixed in 3c34c55520401c61682384a8c3299a93abc5f2ea)`
- **Environment:** CPython native extension module reload/replacement
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Cache keyed strictly by live module lifetime without stale hits after reload.
- **Observed:** Raw integer id(mod) key did not bind cache lifetime to the module object itself.

## Root Cause
Using non-owning id(mod) as cache key instead of weakref-backed reference with explicit reset.

## Resolution
Replaced id(mod) cache with weakref cache + explicit reset in 3c34c55520401c61682384a8c3299a93abc5f2ea.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_d_hardening.py::test_native_core_cache_uses_weakref_and_supports_reset`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
