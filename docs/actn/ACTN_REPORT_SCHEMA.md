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

## Independent Reproduction Evidence (`reproduction_evidence`)

- `verify-rerun` verifies suite version, task version, task-to-suite membership, AMDE version compatibility, task seed, and **all** comparable metrics (`accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`, `log_loss`, `brier`, `ece`, `rmse`, `mae`, `r2`, plus exact booleans/counts/statuses). Runtime/wall/memory metrics are explicitly classified `non_comparable`.
- `claimed_result_digest` and `rerun_result_digest` are canonical SHA-256 digests computed strictly over normalized comparable task evidence (independent of `run_id`, timestamps, and durations).
- `matched_digest` equals `rerun_result_digest` **only** when `verification_status == "REPRODUCED"`; otherwise it is `null`.
- Schema validation rejects `REPRODUCED` unless `rerun_id`, `suite_version`, `matched_digest`, `claimed_result_digest`, `rerun_result_digest`, and non-empty `compared_metric_keys` are all present and valid.
- The browser inspector (`web/actn.html` / `web/actn.js`) performs a **basic structure check only** — never authoritative full validation and never independent reproduction.
- `reproducibility_metadata.automatic_upload` must be `false`.
