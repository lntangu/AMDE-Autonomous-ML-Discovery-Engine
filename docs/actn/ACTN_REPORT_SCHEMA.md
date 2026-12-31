# ACTN Report Schema v1.0.0

Formal JSON Schema Draft 2020-12: `src/amde_actn/schemas/actn_report_schema_v1.json`.

## Required Top-Level Fields

`schema_version` (`"1.0.0"`), `actn_runner_version`, `amde_version`, `benchmark_suite`, `benchmark_suite_version`, `run_id`, `started_at`, `duration`, `execution_status`, `verification_status`, `environment`, `resource_measurements`, `task_results`, `failure_details`, `reproducibility_metadata`.

## Status Enums

- **`execution_status`:** `PASSED`, `FAILED`, `PARTIAL`, `CANCELLED`
- **`verification_status`:** `LOCAL_ONLY`, `SCHEMA_VALIDATED`, `REPRODUCED`, `UNVERIFIED`, `QUARANTINED`

## Trust Separation

- Schema validity checks syntax, RFC 8259 strict JSON (no `NaN`/`Infinity`), size cap (`5 MiB`), metric ranges, and status consistency.
- `REPRODUCED` is rejected by `validate_report_dict()` unless `reproduction_evidence` contains both `rerun_id` and `matched_digest`.
- `reproducibility_metadata.automatic_upload` must be `false`.
