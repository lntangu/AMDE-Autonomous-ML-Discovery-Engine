# AMDE v5.1.1 Post-Push CI Forensic Recovery Report

- **Campaign ID**: `AMDE-V511-CI-FORENSIC-RECOVERY`
- **Repository**: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- **Target Branch**: `release-amde-automl`
- **Repair Branch**: `maintenance/amde-v5.1.1-ci-repair`
- **Baseline Commit SHA**: `bd92f4b27dc267e32e27004bf6691f267beddc8a`
- **Code & Test Repair Commit SHA**: `bb35fca904e22f5291ce4f283342ce4799ddf4a2`
- **Pull Request**: Pending manual PR creation via compare URL (no `gh` CLI or GitHub API token on host): `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/compare/release-amde-automl...maintenance/amde-v5.1.1-ci-repair?expand=1` (body staged in `reports/v5_1_1_ci_repair/PR_DESCRIPTION.md`)
- **Verified GitHub Actions CI Run (`bb35fca`)**: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138` (`completed` / `success`, `8/8` jobs)
- **Final Status**: `CI_RECOVERY_COMPLETE`

---

## 1. Original GitHub Actions Failure Evidence

- **Failed Workflow Run**: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/46100700700`
- **Matrix Summary at Baseline (`bd92f4b`)**: `6/8` jobs passed; `2/8` failed:
  - Passed: `test (ubuntu-22.04, 3.11)`, `test (ubuntu-22.04, 3.12)`, `test (windows-2022, 3.11)`, `test (windows-2022, 3.12)`, `Clean Wheel Build and Installation Smoke Test`, `Notebook Headless Execution Smoke Test`.
  - Failed: `test (ubuntu-22.04, 3.10)` (job `140842261516`), `test (windows-2022, 3.10)` (job `140842261277`) — both failed at step `Full qualification (parallel unit + integration)`.
- **Log Retrieval Note**: Anonymous `curl` downloads of raw GitHub Actions job logs (`.../jobs/140842261277/logs` and `.../jobs/140842261516/logs`) returned `HTTP/2 403` without an authenticated GitHub token, so raw remote job text could not be fetched directly via unauthenticated API calls. Confirmed defect traces documented in the work order and reproduced/verified locally against codebase inspection at `bd92f4b`:
  1. `test_def16_version_alignment` (`tests/unit/test_amde4_hardening_regressions.py`): `ModuleNotFoundError: No module named 'tomllib'`.
  2. `test_dynamic_stacking_ensemble` (`tests/unit/test_amde4_sota_upgrades.py`): `AssertionError: False is not true` on Windows Python 3.10 (`clf.is_stacking_active_`).
  3. Windows `tempfile.TemporaryDirectory` finalization exceptions (`NotADirectoryError: [WinError 267]`) referencing SQLite `.db` paths during ledger cleanup.

---

## 2. Root-Cause Analysis

### Defect A — Python 3.10 `tomllib` Incompatibility
- **File**: `tests/unit/test_amde4_hardening_regressions.py`, `pyproject.toml`
- **Root Cause**: `test_def16_version_alignment` unconditionally executed `import tomllib`. `tomllib` was added to the Python standard library in Python 3.11, so Python 3.10 raises `ModuleNotFoundError`. In addition, `[project.optional-dependencies].dev` in `pyproject.toml` did not declare a conditional `tomli` dependency for `python_version < '3.11'`.

### Defect B — Dynamic Stacking Test & Refit Alignment
- **Files**: `tests/unit/test_amde4_sota_upgrades.py`, `src/amde/wrapper.py`
- **Root Cause (Test Timing vs Production Budget Guards)**: `test_dynamic_stacking_ensemble` ran `AMDEClassifier(time_budget=10, seed=42, use_stacking=True, stacking_k=3)` on Breast Cancer. Local profiling of that `time_budget=10` call measured `effective_search_budget_s=3.5003s`, actual `hyperparameter_search=5.9743s`, `ensemble_stacking=0.5806s`, `total_wallclock_duration_s=6.7898s`, and `stacking_models_count_=2`. Under slower/contended GitHub Actions Windows 2022 Python 3.10 runners (where unit and integration run concurrently), search consumes more of the 10-second wall-clock budget, leaving `remaining_for_stacking < 1.5s` or `rem_fold < 0.35s` / `rem_refit < 0.4s`, which legitimately triggers incumbent fallback (`is_stacking_active_ = False`, `stacking_models_count_ = 1`).
- **Latent Production Defect Found During Audit**: In `src/amde/wrapper.py`, when OOF stacking selected $K$ valid candidates (`valid_cands`) and fitted `LogisticRegression` (`meta_learner`) on `K * n_classes_` OOF columns, if a candidate failed or hit `rem_refit < 0.4` during the subsequent full-data refit loop leaving $M < K$ pipelines (`len(final_pipes) >= 2`), `DynamicStackingEnsemble` was still constructed with the $K$-candidate `meta_learner` while base features had $M \cdot C$ columns. Calling `predict()` / `predict_proba()` then failed inside `meta_learner` and fell back to unweighted mean averaging while keeping `is_stacking_active_ = True`. Also, `StratifiedKFold` lacked a fallback when `refit_full=False` left fewer than 2 samples in a class.

### Defect C — Windows `TemporaryDirectory` / SQLite `EventLedger` Cleanup (`NotADirectoryError: [WinError 267]`)
- **Files**: `src/amde/engine.py`, `src/amde/ledger/event_ledger.py`, `src/amde/wrapper.py`
- **Root Cause Chain**:
  1. `AMDE4Engine.close()` called `self._temp_ledger_dir.cleanup()` **without** closing `self.ledger` first, and swallowed `OSError`.
  2. `AMDE4Engine.__init__` registered `weakref.finalize(self, self._temp_ledger_dir.cleanup)` directly on the `TemporaryDirectory`, bypassing `self.ledger.close()` on garbage collection.
  3. `EventLedger.__init__` registered `atexit.register(self.close)` (holding a strong reference to `self` until interpreter exit), pinning the live background SQLite writer thread and open `.db` / `-wal` / `-shm` handles.
  4. **CPython Mechanism (`tempfile.TemporaryDirectory._rmtree` inspected locally)**: On Windows, attempting to unlink an open SQLite `.db` file inside `TemporaryDirectory` raises `PermissionError`. Inside CPython's `TemporaryDirectory._rmtree.onexc`, the `PermissionError` handler attempts `_os.unlink(path)`; when that fails (or falls through to recursive `_rmtree(path)` on older Python 3.10 `onerror` handlers lacking the bpo-43153 guard), calling directory removal on the locked `.db` file raises `NotADirectoryError: [WinError 267]` with the `.db` filename in the path. Because old `AMDE4Engine.close()` swallowed `OSError` and left the directory on disk, `TemporaryDirectory`'s own finalizer re-attempted cleanup later and emitted repeated tracebacks.
  5. Additionally, `EventLedger.flush()` used an unbounded `self._write_queue.join()` that could deadlock if the background writer exited prematurely or failed initialization.

---

## 3. Exact Remediation & Files Changed

| File | Summary of Changes |
| :--- | :--- |
| `pyproject.toml` | Added `"tomli>=2; python_version < '3.11'"` under `[project.optional-dependencies].dev` (no unnecessary runtime dependency). |
| `tests/unit/test_amde4_hardening_regressions.py` | Updated `test_def16_version_alignment` to use stdlib `tomllib` on Python `>= 3.11` and `tomli` on `< 3.11`. |
| `src/amde/ledger/event_ledger.py` | Replaced strong `atexit` binding with `weakref.ref` callback unregistered on `close()`; added `_closing`, `_worker_stopped` event, `is_closed` and `is_worker_alive` properties; hardened `flush()` with liveness-aware wait + queue drain raising `RuntimeError` instead of deadlocking if writer dies; enforced sentinel+join (5s) + worker-dead assertion in `close()`; guarded `append_event` after close. |
| `src/amde/engine.py` | Extracted `_cleanup_engine_resources(ledger, temp_dir, raise_on_failure)` ensuring `ledger.close()` completes before `temp_dir.cleanup()` and refusing directory deletion if `ledger.close()` fails or writer remains alive; attached single `weakref.finalize` to `_cleanup_engine_resources`; made `AMDE4Engine.close()` idempotent; added `__enter__`/`__exit__`; ensured external `ledger_path` files are closed cleanly without deletion. |
| `src/amde/wrapper.py` | Added `refitted_indices` tracking so partial refits re-fit `meta_learner` strictly on matching OOF slices; added `KFold` fallback when a class has `< 2` samples in `fit_y`; invoked `self.engine_.close()` unconditionally after `fit()` so SQLite handles close even for caller-owned `ledger_path`. |
| `tests/unit/test_amde4_sota_upgrades.py` | Updated `test_dynamic_stacking_ensemble` to `time_budget=30, max_evaluations=12` for reproducible cross-platform `STACKING_SUCCESS` coverage without removing assertions. |
| `tests/unit/test_v5_1_1_ci_repair.py` | Added 9 focused regression tests covering Defects A, B, and C. |
| `SHA256SUMS.txt` | Regenerated and verified (`785/785` entries + updated entries after final report/PR notes). |

---

## 4. Regression Tests Added (`tests/unit/test_v5_1_1_ci_repair.py`)

1. `test_version_alignment_supports_python310_tomli_fallback` — Verifies conditional `tomli>=2; python_version < '3.11'` in `pyproject.toml` and exercises `test_def16_version_alignment` under simulated Python `3.10.14` with `tomli`.
2. `test_deterministic_stacking_activation_success` (`STACKING_SUCCESS`) — Uses valid `SearchSpace`-sampled `linear` and `random_forest` candidates (`select_top_diverse_candidates` patched, `max_evaluations=3`, `time_budget=60`) verifying `is_stacking_active_`, `stacking_models_count_ >= 2`, `DynamicStackingEnsemble`, matching `meta_learner.n_features_in_`, and finite row-normalized probabilities.
3. `test_low_budget_incumbent_fallback_due_to_budget` (`VALID_INCUMBENT_FALLBACK_DUE_TO_BUDGET`) — Verifies tight-budget / single-candidate fallback sets `is_fitted_=True`, `is_stacking_active_=False`, `stacking_models_count_=1`, and valid normalized predictions.
4. `test_partial_refit_slice_aligns_stacking_meta_learner` — Simulates 3rd candidate refit returning `None` and unconditionally verifies `stacking_models_count_ == 2`, `meta_learner.n_features_in_ == 2 * n_classes_`, and `meta_learner.predict_proba(meta_feats)` succeeds.
5. `test_engine_explicit_and_repeated_close_lifecycle` — Verifies `engine.close()` flushes, sets `is_closed=True`, stops worker (`is_worker_alive=False`), deletes temporary dir, and is idempotent on repeat calls.
6. `test_engine_external_ledger_path_closed_not_deleted` — Verifies `ledger_path` DB is closed and persisted intact (`verify_chain()` passes) without deletion.
7. `test_engine_gc_finalizer_cleans_up_without_warnings` — Verifies GC finalization removes temp directory with zero `ResourceWarning` / `NotADirectoryError` / `WinError 267`.
8. `test_cleanup_refuses_directory_removal_when_worker_fails_to_stop` — Verifies `_cleanup_engine_resources` raises `RuntimeError` and preserves the directory if `ledger.close()` fails.
9. `test_flush_does_not_deadlock_when_writer_dead` — Stops the writer worker manually, appends an event, and verifies `flush()` and `close()` return within timeout raising `RuntimeError` instead of hanging.

---

## 5. Verification Results (Linux Ubuntu WSL2 / Python 3.14.4)

> **Cross-Platform Matrix Note**: Local host has Python 3.14.4 on Linux (`python3`). Python 3.10 is not installed locally, and global Windows Python 3.11/3.12 lacks full optional ML dependencies (`pandas`, `lightgbm`, `catboost`, `scikit-learn`) and was not mutated. Multi-version Ubuntu & Windows (3.10, 3.11, 3.12) qualification rests on GitHub Actions CI.

- **Focused CI Repair + Core Unit Tests** (`python3 -m pytest -v ...`): **60 passed** (`50.74s`), plus `test_v5_1_1_ci_repair.py` passed **9/9** across **3 consecutive runs** (`10.70s`, `10.68s`, `10.60s`).
- **Full Qualification Suite** (`python3 scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200`, report `reports/test_runs/full_suite_20261206T125211Z/REPORT.md`):
  - `[compileall] PASS`
  - `[sha256_manifest] PASS` (`785/785` entries verified)
  - `UNIT_GATE tests=411 failures=0 errors=0 skipped=2 elapsed=353.77s`
  - **Skipped Tests Reported Separately (2/411)**: `tests.unit.test_amde2_job.WindowsJobObjectTests.test_job_object_grandchild_containment` and `test_job_object_lifecycle` (`'Windows Job Objects are native to Windows NT'`).
  - `INTEGRATION_GATE range=1-14 total=14 failed=0 elapsed=549.24s`
  - `FULL_TEST_GATE PASS`
- **12-Case Stress Suite** (`G01`–`G12`, `time_budget=12s`): **12/12 PASS** (`G01` 9.18s, `G02` 11.04s, `G03` 8.40s, `G04` 5.70s, `G05` 6.93s, `G06` 6.40s, `G07` 8.46s, `G08` 6.54s, `G09` 8.25s, `G10` 7.84s, `G11` 13.91s, `G12` 10.95s).
- **Notebook Headless Execution** (`python3 scripts/test_execute_notebook.py`): **PASS** (`11/11` code cells, `AMDE Version: 5.1.1 (Super Learner Edition)`).
- **Package Build & Wheel Smoke**:
  - `python3 -m build`: Built `dist/amde_automl-5.1.1.tar.gz` and `dist/amde_automl-5.1.1-py3-none-any.whl`.
  - `python3 -m twine check --strict dist/*`: **PASSED** on both distributions.
  - Isolated extracted wheel check (`/tmp/amde_whl_smoke`, outside repo): `ISOLATED_WHEEL_SMOKE PASS version=5.1.1` (`fit`, `predict`, `predict_proba`, `pickle.dumps`/`loads` roundtrip). *(Fresh `python3 -m venv` unavailable on this host due to missing `ensurepip`.)*
- **OpenML-6 AMDE-Only Benchmark Rerun vs Baseline (`reports/v5_1_1_ci_repair/openml_6_amde_rerun.json`)**:
  - `credit-g` (31): Weighted F1 `0.70691` (`44.98s`, 5-model stack) vs baseline `0.71920` (`45.58s`)
  - `diabetes` (37): Weighted F1 `0.72822` (`46.35s`, 5-model stack) vs baseline `0.71428` (`44.93s`)
  - `sick` (38): Weighted F1 `0.99197` (`50.37s`, 5-model stack) vs baseline `0.98918` (`48.85s`)
  - `vehicle` (54): Weighted F1 `0.81889` (`52.66s`, 5-model stack) vs baseline `0.84461` (`59.46s`)
  - `blood-transfusion` (1464): Weighted F1 `0.76856` (`45.41s`, 5-model stack) vs baseline `0.77398` (`44.06s`)
  - `car` (40975): Weighted F1 `0.99707` (`49.07s`, 5-model stack) vs baseline `0.99707` (`48.22s`)
  - All 6/6 completed within the 60s budget (`overrun_pct=0.0%`, `budget_exceeded=false`).

---

## 6. Cross-Platform CI Matrix & Delivery Status

| Job | Platform / Python | Job ID / Run `47653596138` (`bb35fca`) | Status |
| :--- | :--- | :--- | :--- |
| `test (ubuntu-22.04, 3.10)` | Ubuntu 22.04 / Python 3.10 | [`146094877618`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877618) | **success** |
| `test (ubuntu-22.04, 3.11)` | Ubuntu 22.04 / Python 3.11 | [`146094877534`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877534) | **success** |
| `test (ubuntu-22.04, 3.12)` | Ubuntu 22.04 / Python 3.12 | [`146094877626`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877626) | **success** |
| `test (windows-2022, 3.10)` | Windows 2022 / Python 3.10 | [`146094877589`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877589) | **success** |
| `test (windows-2022, 3.11)` | Windows 2022 / Python 3.11 | [`146094877498`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877498) | **success** |
| `test (windows-2022, 3.12)` | Windows 2022 / Python 3.12 | [`146094877576`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877576) | **success** |
| `Clean Wheel Build and Installation Smoke Test` | Ubuntu 22.04 / Python 3.10 | [`146094877522`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877522) | **success** |
| `Notebook Headless Execution Smoke Test` | Ubuntu 22.04 / Python 3.11 | [`146094877349`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47653596138/job/146094877349) | **success** |

---

## 7. Remaining Limitations & Release Guardrails

- Python 3.10 and Windows 2022 runtime verification were completed remotely via GitHub Actions CI run `47653596138` (`8/8` jobs passed); locally only Ubuntu WSL2 Python 3.14.4 was executed.
- Fresh `python -m venv` creation failed locally because `python3.14-venv` (`ensurepip`) is absent on the host; wheel verification used isolated wheel extraction to `/tmp/amde_whl_smoke`, and `Clean Wheel Build and Installation Smoke Test` passed cleanly on Ubuntu Python 3.10 in CI.
- Pull request opening requires GitHub Web UI or authenticated `gh` / API token (absent locally); ready at the compare URL above with `reports/v5_1_1_ci_repair/PR_DESCRIPTION.md`.
- No `v5.1.1` Git tag was created, no PR was merged, and no PyPI publication was triggered.
