# fix(ci): complete AMDE v5.1.1 cross-platform CI recovery

## Original CI Failures
- **Failed run:** https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/46100700700 (`bd92f4b27dc267e32e27004bf6691f267beddc8a`)
- `test (ubuntu-22.04, 3.10)` and `test (windows-2022, 3.10)` failed while `3.11` and `3.12` jobs passed.
- Confirmed failures:
  1. **Defect A:** `tests/unit/test_amde4_hardening_regressions.py::test_def16_version_alignment` raised `ModuleNotFoundError: No module named 'tomllib'` on Python 3.10.
  2. **Defect B:** `tests/unit/test_amde4_sota_upgrades.py::test_dynamic_stacking_ensemble` asserted `clf.is_stacking_active_ == True` under a 10s wall-clock budget, failing on slower Windows 2022 Python 3.10 execution.
  3. **Defect C:** Windows `tempfile.TemporaryDirectory` cleanup emitted `NotADirectoryError: [WinError 267]` on SQLite `.db` ledger paths.

## Root Causes Established
1. **Python 3.10 TOML support:** Stdlib `tomllib` was introduced in Python 3.11 and `pyproject.toml` omitted `"tomli>=2; python_version < '3.11'"` from `[project.optional-dependencies].dev`.
2. **Dynamic Stacking budget + latent refit alignment bug:** Local profiling on `time_budget=10` showed `search=5.97s` vs `effective_search_budget_s=3.50s` (`total=6.79s`), leaving tight margin before `remaining_for_stacking >= 1.5` / `rem_fold >= 0.35` / `rem_refit >= 0.4` guards legitimately trigger incumbent fallback on slower Windows runners. Inspection also uncovered a real bug where partial full-refit completion (`M < K` refitted base models) passed a `K`-column `meta_learner` to `DynamicStackingEnsemble`.
3. **Windows `TemporaryDirectory` / SQLite lifecycle:** `AMDE4Engine.close()` deleted `_temp_ledger_dir` without closing `self.ledger` first and registered `weakref.finalize(self, _temp_ledger_dir.cleanup)` directly; meanwhile `EventLedger.__init__` kept a strong `atexit` reference to `self.close`. On Windows, locked `.db` files raise `PermissionError` on `unlink`, and `TemporaryDirectory._rmtree` fallback/re-attempt hits `NotADirectoryError: [WinError 267]`.

## Files Changed
- `pyproject.toml`
- `tests/unit/test_amde4_hardening_regressions.py`
- `src/amde/ledger/event_ledger.py`
- `src/amde/engine.py`
- `src/amde/wrapper.py`
- `tests/unit/test_amde4_sota_upgrades.py`
- `tests/unit/test_v5_1_1_ci_repair.py`
- `reports/AMDE_V511_CI_FORENSIC_RECOVERY_REPORT.md`
- `reports/v5_1_1_ci_repair/openml_6_amde_rerun.json`
- `reports/v5_1_1_ci_repair/PR_DESCRIPTION.md`
- `SHA256SUMS.txt`

## Regression Tests Added (`tests/unit/test_v5_1_1_ci_repair.py`)
- `test_version_alignment_supports_python310_tomli_fallback`
- `test_deterministic_stacking_activation_success` (`STACKING_SUCCESS`)
- `test_low_budget_incumbent_fallback_due_to_budget` (`VALID_INCUMBENT_FALLBACK_DUE_TO_BUDGET`)
- `test_partial_refit_slice_aligns_stacking_meta_learner`
- `test_engine_explicit_and_repeated_close_lifecycle`
- `test_engine_external_ledger_path_closed_not_deleted`
- `test_engine_gc_finalizer_cleans_up_without_warnings`
- `test_cleanup_refuses_directory_removal_when_worker_fails_to_stop`
- `test_flush_does_not_deadlock_when_writer_dead`

## Local Verification Results (Ubuntu WSL2 / Python 3.14.4)
- Focused suite + 3x determinism repeat on `test_v5_1_1_ci_repair.py`: `60 passed` (`50.74s`); `9/9 passed` x3 (`10.68s`, `10.60s`).
- `scripts/run_full_test_suite.py`: `FULL_TEST_GATE PASS` (`[compileall] PASS`, `[sha256_manifest] PASS`, `UNIT_GATE tests=411 failures=0 errors=0 skipped=2 elapsed=353.77s`, `INTEGRATION_GATE range=1-14 total=14 failed=0 elapsed=549.24s`). Skipped unit tests: `test_job_object_grandchild_containment`, `test_job_object_lifecycle` (Windows-only NT Job Objects).
- 12-case stress suite (`G01`–`G12`): `12/12 PASS`.
- Notebook headless smoke (`scripts/test_execute_notebook.py`): `PASS` (`11/11` cells, version `5.1.1`).
- Packaging: `python3 -m build` + `twine check --strict dist/*` `PASSED`; isolated extracted wheel smoke (`fit`/`predict`/`predict_proba`/`pickle`) `PASSED`.
- OpenML-6 AMDE-only rerun (60s budget): `6/6 PASS` (`budget_exceeded=false`, 5-model stacking active on all 6 datasets).

## Remaining Limitations
- Python 3.10 and Windows 2022 environments are not available locally with full ML dependencies and require GitHub Actions CI matrix validation on this PR branch.
