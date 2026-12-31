# ACTN Report Schema v1.0.0

Formal JSON Schema Draft 2020-12: `src/amde_actn/schemas/actn_report_schema_v1.json`.

## Required Top-Level Fields

`schema_version` (`"1.0.0"`), `actn_runner_version`, `amde_version`, `benchmark_suite`, `benchmark_suite_version`, `run_id`, `started_at`, `duration`, `execution_status`, `verification_status`, `environment`, `resource_measurements`, `task_results`, `failure_details`, `reproducibility_metadata`.

## Resource Measurement Semantics (`resource_measurements`)

- `total_wall_s`: total suite wall-clock duration in seconds.
- `max_observed_memory_mb`: highest memory sample observed (NOT guaranteed to be the exact continuous OS peak; short spikes between samples may be missed).
- `memory_backend`: `"psutil_rss_sampled"` (when `psutil` is installed) or `"tracemalloc_python_heap"` (Python heap fallback only, not native process RSS) or `"unavailable"`.
- `memory_sampling_mode`: `"periodic_psutil_rss"` (periodic background sampler, default `100 ms`), `"boundary_tracemalloc_heap"`, or `"unavailable"`.
- `sampling_interval_ms`: `100.0` when periodic RSS sampling is active; `null` otherwise.
- `os_hard_rss_enforced`: always `false` in ACTN MVP (limits are cooperative/observational, not hard OS isolation).

## Status Enums

- **`execution_status`:** `PASSED`, `FAILED`, `PARTIAL`, `CANCELLED`
- **`verification_status`:** `LOCAL_ONLY`, `SCHEMA_VALIDATED`, `REPRODUCED`, `UNVERIFIED`, `QUARANTINED`

## Duplicate Task ID Policy

- Every entry in `task_results` must have a **unique** `task_id`.
- Schema validation (`validate_report_dict`) rejects duplicates as hard **errors** (not warnings).
- `report inspect` surfaces `valid: false`; `report validate` recommends `QUARANTINED`.
- `verify-rerun` checks duplicates across the entire report **before** building any task dictionary, returns `QUARANTINED` with `matched_digest: null`, and never silently deduplicates.

## Independent Reproduction Evidence & Digest Semantics

Four distinct concepts are intentionally separated:

1. **Full-report digest integrity (`reproducibility_metadata.report_digest_sha256`):** SHA-256 over the full report payload (excluding itself and `privacy`). Detects post-creation edits to the JSON file; changes across runs due to `run_id`, timestamps, and timings.
2. **Exact evidence equality:** `claimed_result_digest == rerun_result_digest`, where each digest is a canonical SHA-256 over normalized `(task_id, task_version, status, seed, comparable_metrics)` (floats rounded to 6 decimals; excludes `run_id`, timestamps, and non-comparable runtime metrics).
3. **Metric-policy reproduction within tolerance (`REPRODUCED`):** `verify-rerun` checks suite version, task version, task-to-suite membership, AMDE version compatibility, task seed, missing/extra comparable metrics, and **all** comparable metrics (`accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`, `log_loss`, `brier`, `ece`, `rmse`, `mae`, `r2`, plus exact booleans/counts/statuses). Runtime/wall/memory metrics are explicitly `non_comparable`. A report may be `REPRODUCED` within accepted numeric tolerance **even when `claimed_result_digest != rerun_result_digest`**.
4. **Independent rerun identity:** `rerun_id`, `suite_version`, and `task_versions` uniquely identify the independent rerun execution. `matched_digest` equals `rerun_result_digest` **only** when `verification_status == "REPRODUCED"`; otherwise it is `null`.

- Schema validation never implies independent reproduction (`SCHEMA_VALIDATED` ≠ `REPRODUCED`).
- Schema validation rejects `REPRODUCED` unless `rerun_id`, `suite_version`, `matched_digest`, `claimed_result_digest`, `rerun_result_digest`, and non-empty `compared_metric_keys` are all present and valid.
- The browser inspector (`web/actn.html` / `web/actn.js`) performs a **basic structure check only** — never authoritative full validation and never independent reproduction.
- `reproducibility_metadata.automatic_upload` must be `false`.
- `reproducibility_metadata.time_budget_s` (optional positive finite number; emitted automatically by `run_suite` for backward compatibility with legacy v1.0.0 reports): used by `report verify-rerun` when `--time-budget-s` is omitted (falling back to `DEFAULT_QUICK_TEST_BUDGET_S = 12.0s` for legacy `quick_test` reports and `DEFAULT_TASK_TIME_BUDGET_S = 10.0s` otherwise). Incomplete executions (`PARTIAL_BUDGET_EXHAUSTED` / `INCOMPLETE`) are never relabeled `REPRODUCED`.

## Safe Path & Symlink Policy

- Every existing component from filesystem root/anchor down to the leaf (ancestors, intermediate parents, immediate parent, and final file) is validated via `os.lstat` **before** path resolution. Only macOS's immutable system root aliases (`/var`, `/tmp`, `/etc` → `private/*`) are exempt on `darwin`.
- On POSIX, `read_bytes_safe` and `write_json_atomic` open the parent chain component-by-component with `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` and use `O_NOFOLLOW` / `O_CREAT | O_EXCL` + `fsync` + `os.replace` relative to the parent directory handle to reduce TOCTOU exposure.
- On Windows (without POSIX `dir_fd` handles), pre-resolution ancestor checks plus `O_CREAT | O_EXCL` and atomic `os.replace` are used; complete kernel-level TOCTOU race elimination is **not** guaranteed on Windows.
