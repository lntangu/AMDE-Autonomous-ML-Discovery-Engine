# FK-V75-AGKTI-LEGACY-PATHS — Legacy AGKTI probes.py targeted V6/V7 paths, yielding executable_passed=0 on V7.5

- **Category:** `compatibility-failures`
- **Evidence Class:** `EXPECTED_LIMITATION`
- **Lifecycle State:** `CLOSED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `AGKTI probes integration (vendor/agkti_eng_pkg_v1.1.0)` / `v7.5.0-foundation-freeze (resolved in AGKTI 1.1.0)`
- **First Known Commit / Run:** `35921bf`
- **Environment:** AMDE V7.5 Foundation + AGKTI 1.0.0 probes
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Probes inspect actual V7.5/V8 source layout.
- **Observed:** agkti check --subsystem all returned executable_passed: 0 because probes looked for src/amde/v6/egraph.py and rust/crates/...

## Root Cause
Legacy AGKTI 1.0.0 probes hardcoded V6/V7 file paths instead of V7.5/V8 package layout.

## Resolution
Updated AGKTI probes in package 1.1.0 (c90abbb8b4ee5bcd8562746301da4b68d3d3a568; 10/10 probes pass on V8).

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_agkti_pin.py::test_vendored_agkti_package_matches_exact_pin`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `agkti-eng-pkg/1.1.0`
