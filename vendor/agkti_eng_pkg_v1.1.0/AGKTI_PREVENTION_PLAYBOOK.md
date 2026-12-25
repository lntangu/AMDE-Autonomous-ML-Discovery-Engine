# AGKTI Prevention Playbook

Run this workflow **before** implementing or modifying any AMDE V7.5/V8 subsystem:

```bash
PYTHONPATH=src python3 -m agkti check --subsystem <name> --repo <target_repo> --record --json
```

Supported subsystems: `egraph`, `algir_eval`, `json_serde`, `native_loader`, `subprocess`, `resources`, `security`, `classic_ml`, `data_io`, `manifest`, `architecture`, `all`.

## Defect Resolution Cycle

`DETECT -> REPRODUCE -> ROOT_CAUSE -> FIX -> REGRESSION_TEST -> PREVENTION_RULE -> VERIFY`

## Enforcement Legend

- **`EXECUTABLE_PROBE` (9 rules):** automated read-only check in `src/agkti/probes.py` (`PROBE-001`–`PROBE-009`). Returns exit code `2` on failure.
- **`ADVISORY_REVIEW` (19 rules):** must be verified via unit/property/differential tests or code review; docs alone do NOT count as automated enforcement.
