# Before vs After Recovery Findings Comparison

| Finding ID | Before State (Baseline / v5.1.0) | After State (AMDE v5.1.1) | Verification Proof |
| :--- | :--- | :--- | :--- |
| `REC-01` | FAIL (ValueError: float32 overflow on baseline) | **RESOLVED** | `tests/unit/test_v5_1_1_recovery.py::test_numerical_boundary_telemetry_and_nullable_dtypes; scripts/audit/stress_test_runner.py (G04, G12)` |
| `REC-02` | FAIL (Leakage / OOM / TypeError on string labels) | **RESOLVED** | `tests/unit/test_v5_1_1_recovery.py::test_high_card_oof_target_encoding_zero_leakage, test_max_ohe_columns_memory_guard; scripts/audit/stress_test_runner.py (G02)` |
| `REC-03` | FAIL (65-80s+ hang / O(N^2) scaling) | **RESOLVED (~2.2s on 464k mixed Covertype rows)** | `tests/unit/test_v5_1_1_recovery.py::test_large_split_scaling_no_quadratic_hang; tests/unit/test_duplicate_aware_split.py` |
| `REC-04` | FAIL (Covertype F1 0.66779; XGB crashes on string targets) | **RESOLVED** | `tests/unit/test_v5_1_1_recovery.py::test_medium_large_val_subsampling_boundary; scripts/audit/run_recovery_benchmarks.py` |
| `REC-05` | FAIL (+46% to +263% wall-clock overruns) | **RESOLVED** | `tests/unit/test_budget_accounting.py; scripts/audit/stress_test_runner.py` |
| `REC-06` | OPEN | **RESOLVED** | `tests/unit/test_v5_1_1_recovery.py::test_sparse_matrix_rejection_and_canonical_json_escaping, test_no_cwd_ledger_clutter_and_budget_respected` |
| `REC-07` | FAIL (GitHub Actions v5.1.0 CI red) | **RESOLVED** | `CI package-smoke venv wheel verification; scripts/verify_manifest.py` |
