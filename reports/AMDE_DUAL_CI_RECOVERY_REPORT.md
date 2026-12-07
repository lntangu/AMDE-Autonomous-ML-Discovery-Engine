# AMDE Dual CI Root-Cause Recovery & Release Gate Report

- **Campaign ID**: `AMDE-DUAL-CI-FORENSIC-RECOVERY`
- **Repository**: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- **Branches Covered**:
  - `maintenance/amde-v5.1.1-ci-repair`: `a9ac22be62dac88074efa390917b6000fc1801a2`
  - `release-amde-automl` (merged PR #16): `9a147e7f792370d25e988fdafcb7f48920fccb1e`
  - `research/amde-v6-public-beta`: `cf7a6bca48e01f0461c687aa809dd5955647375a` (plus this report commit)
- **TestPyPI Candidate Tag**: `testpypi-v6.0.0b1` (`a6e07909f04bfd9eb80207af5dfe2a8097105e03` -> `cf7a6bca48e01f0461c687aa809dd5955647375a`)

---

## 1. Executive Summary

Both confirmed Windows Python 3.12 GitHub Actions failures—Phase A (`test_amde2_runtime.py:120` on `maintenance/amde-v5.1.1-ci-repair`) and Phase B (`test_openml_cc18_suite.py` `WinError 10060` on `research/amde-v6-public-beta`)—were diagnosed to their root causes, repaired cleanly in code and tests, verified across repeated local stress runs, and proven green across full 8/8 GitHub Actions matrices:

1. **V5.1.1 (`maintenance/amde-v5.1.1-ci-repair`, commit `a9ac22be`)**: **8/8 PASS** on both `pull_request` (run `47774223289`) and `push` (run `47774217558`).
2. **PR #16 Merge Gate**: Reviewed diff (`0` v6 contamination), merged `maintenance/amde-v5.1.1-ci-repair` into `release-amde-automl` (`9a147e7f`), and confirmed PR #16 closed as `merged: true` at `2026-12-07T07:54:07Z`. Post-merge `release-amde-automl` push run `47775619470` achieved **7/8 PASS** (Windows 3.12, Windows 3.11, Ubuntu 3.10–3.12, Clean Wheel, Notebook Smoke passed; Windows 3.10 failed because V5.1.1 intentionally excluded the V6 OpenML offline fixture). `v5.1.1` was NOT published to PyPI.
3. **V6 Public Beta (`research/amde-v6-public-beta`, commit `cf7a6bca`, PR #17)**: Synchronized with merged `release-amde-automl` (`--no-ff`), regenerated `SHA256SUMS.txt` strictly via `scripts/generate_manifest.py`, and achieved **8/8 PASS** across `pull_request` (run `47776133941`), `push` (run `47776127914`), tag `testpypi-v6.0.0b1` (run `47777259827`), and `Validate and Mirror Free Web Beta` (run `47776133912`).
4. **Honest Blocked External Auth Gates**:
   - **TestPyPI (`testpypi-v6.0.0b1`, run `47777259967`)**: `Build and Verify TestPyPI Distribution` passed (`twine check --strict`, unit tests, SHA-256 manifest), while `Publish Prerelease to TestPyPI (OIDC)` failed because TestPyPI Trusted Publisher OIDC (`testpypi` environment) is not yet configured on `test.pypi.org`. Real PyPI `6.0.0b1` was therefore **not** triggered.
   - **Cloudflare Pages Free (`web/`)**: Local host has no authenticated Wrangler session (`NO_WRANGLER_DIR`); awaits owner browser OAuth.

---

## 2. Phase A Root-Cause Analysis & Repair (`amde2` Shutdown Race)

### Failed Baseline
- Branch `maintenance/amde-v5.1.1-ci-repair` (`faec7b05d3603e0943711052c905d24c0aef7ef7`), push run `47763323163`, Windows 3.12 job `146442682900`.
- Failing check: `tests/integration/test_amde2_runtime.py:120` — `AssertionError: 'running' != 'stopped'` (`classical_state.get("status")` remained `'running'` after `amde2.py stop` returned exit code `0`).

### Root Causes Found
1. **Windows NTFS Sharing Violation in `FAKE_WORKER` (`tests/integration/test_amde2_runtime.py`)**: Unlike production workers (`scripts/research_campaign.py` and `scripts/quantum_research_campaign.py`), which write state through `amde.util.atomic_write_json` -> `robust_replace`, the test fixture `FAKE_WORKER` wrote `state.json` every `0.2s` and on exit using a single `.tmp` file with unretried `os.replace(tmp, state)`, while the test harness polled with raw `Path.read_text()`. Under concurrent manager/test reads on Windows NTFS, `os.replace` could raise `PermissionError` (`WinError 5`/`32`), terminating the worker before `'stopped'` was written.
2. **Cooperative vs. Stale Recovery Clock Conflation (`src/amde/runtime/amde2.py`)**: `_request_worker_stops` used `worker.stale_stop_requested_at` for intentional shutdown timeouts, causing `_handle_worker_exit` (`stale_recovery = worker.stale_stop_requested_at is not None`) to treat normal shutdown as stale-heartbeat recovery and unlink `worker.stop_path`.
3. **Silent Acceptance of Unclean Shutdowns & Missing Grandchild Lock Checks (`src/amde/runtime/amde2.py`)**:
   - `_handle_worker_exit` cleared shutdown silently when `code != 0` with `campaign_status == "running"` during stop, without logging a warning or setting `worker.last_error`.
   - `AMDE2Manager.run()` and `stop_campaign()` checked relay/cached PIDs without verifying campaign-matched child lock PIDs (`_worker_child_alive` / `_worker_paths(... )["lock"]`).

### Fixes Implemented
- `src/amde/runtime/amde2.py`:
  - Added `Worker.stale_recovery_requested: bool = False` (set only on stale-heartbeat / startup-timeout triggers) while keeping `stale_stop_requested_at` as the shared monotonic grace clock expected by `test_amde2_forced_termination.py` scenarios B, E, and G.
  - Added `AMDE2Manager._worker_child_alive(worker)` using `_pid_matches` against `worker.lock_path`.
  - Updated `_handle_worker_exit` with a bounded `0.5s` Windows filesystem visibility settle poll on `code == 0`, explicit warning logging + `worker.last_error` population when exiting without a terminal stopped state during shutdown, and clean separation of `stale_recovery`.
  - Updated `AMDE2Manager.run()` and `stop_campaign()` to enforce campaign-matched child lock exit (with post-grace grandchild termination fallback).
- `tests/integration/test_amde2_runtime.py`: Updated `FAKE_WORKER` to use `amde.util.atomic_write_json`, updated polling to `read_json_safe`, preserved every original assertion, and added full diagnostic state/log dumps on failure.
- `tests/unit/test_amde2_runtime.py`: Added 3 regression tests (`test_request_worker_stops_does_not_conflate_stale_recovery`, `test_worker_unclean_exit_during_shutdown_records_error`, `test_stop_campaign_waits_for_live_child_lock_pid`).

---

## 3. Phase B Root-Cause Analysis & Repair (OpenML Offline Determinism)

### Failed Baseline & Secondary Manifest Discovery
1. **Primary Failure (`779f9c37`)**: Push run `47767273478`, Windows 3.12 job `146455240858` failed in `tests.unit.test_openml_cc18_suite.OpenMLCC18SuiteTests.test_parallel_suite_execution` with `WinError 10060` because `run_benchmark_suite(dataset_ids=[31], ...)` omitted `cache_dir` and performed live network `fetch_openml(data_id=31)` inside `ProcessPoolExecutor`. Additionally, `.github/workflows/ci.yml` installs `.[dev,tabular]` (without `pyarrow`/`fastparquet`), so `.parquet`-only cache loading fell back to `fetch_openml()` via `ImportError`.
2. **Transient Manifest Mismatch Caught During Fix (`e2177a72`)**: Commit `e2177a72` failed CI all-6 `test` jobs (`47774361313` / `47774367487`) in ~50s at `[sha256_manifest]` because `SHA256SUMS.txt` was generated via raw `read_bytes()` instead of `scripts/generate_manifest.py` (which uses canonical LF hashing for text files, matching fresh CI checkouts of `research/v6/artifacts/exp1_ablation_raw.csv` whose git blob is LF `dd0f599cdf3f...` while local disk retains CRLF `da11e36146d9...`). Resolved cleanly in `cf7a6bca` using `python3 scripts/generate_manifest.py` without touching raw Campaign 2 artifacts.

### Fixes Implemented
- `scripts/run_openml_cc18_suite.py`: Extended `load_cached_openml_dataset` to support companion CSV cache (`dataset_<id>.csv`) alongside `.parquet` when parquet engines (`pyarrow`/`fastparquet`) are not installed, and added test-scoped `AMDE_OPENML_DISABLE_NETWORK` enforcement while keeping default production `fetch_openml` and `dataset_fetch_error` semantics identical.
- `tests/unit/test_openml_cc18_suite.py`: Added deterministic `_write_synthetic_openml_cache(cache_dir, data_id=31)`, passed `cache_dir=cache_dir`, enabled `AMDE_OPENML_DISABLE_NETWORK=1` + patched `fetch_openml` in `test_parallel_suite_execution`, and added `test_local_cache_loads_without_network` and `test_missing_dataset_records_dataset_fetch_error`.

---

## 4. Local Reproduction & Verification Evidence

| Scope | Command / Verification | Result | Notes |
|---|---|---|---|
| V5.1.1 AMDE2 Unit Tests | `unittest test_amde2_{runtime,scheduler_recovery,forced_termination,job}` | **PASS** (39 tests, 2 Windows-only skipped) | Executed on `/tmp/amde-v511-dual` |
| V5.1.1 10x Lifecycle Stress | `10x unittest tests/integration/test_amde2_runtime.py` | **10/10 PASS** | Commit `a9ac22be` codebase |
| V5.1.1 Full Qualification | `scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200` | **PASS** | 789/789 SHA-256 + unit + 14/14 integration (`431.74s`) |
| V6 OpenML 5x Offline | `5x unittest tests/unit/test_openml_cc18_suite.py` | **5/5 PASS** (7 tests/run) | Zero network calls |
| V6 AMDE2 5x Lifecycle Stress | `5x unittest tests/integration/test_amde2_runtime.py` | **5/5 PASS** | 3 tests/run |
| V6 Full Qualification | `scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200` | **PASS** | 841/841 SHA-256 + 447 unit (2 skipped) + 14/14 integration (`602.89s`) |
| V6 Post-Sync + Blob Check | `verify_manifest.py` + git blob check + 51 targeted unit tests | **PASS** (`cf7a6bca`) | All 841 git blobs verified |
| V6 Notebook, PWA & Wheel | `test_execute_notebook.py`, `verify_web_pwa.py`, `build && twine check --strict` | **PASS** | 11/11 cells, 12 routes HTTP 200 (67.2 KiB), `amde_automl-6.0.0b1` |

---

## 5. GitHub Actions Verification Matrices

### A. V5.1.1 (`maintenance/amde-v5.1.1-ci-repair` @ `a9ac22be62dac88074efa390917b6000fc1801a2`) — **8/8 PASS** (Both `pull_request` and `push`)
- **PR #16 (`pull_request`) Run `47774223289`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47774223289 — **8/8 `success`**
- **Branch `push` Run `47774217558`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47774217558 — **8/8 `success`**

| Job | `pull_request` (`47774223289`) | `push` (`47774217558`) |
|---|---|---|
| `test (ubuntu-22.04, 3.10)` | `success` | `success` |
| `test (ubuntu-22.04, 3.11)` | `success` | `success` |
| `test (ubuntu-22.04, 3.12)` | `success` | `success` |
| `test (windows-2022, 3.10)` | `success` | `success` |
| `test (windows-2022, 3.11)` | `success` | `success` |
| `test (windows-2022, 3.12)` | `success` | `success` |
| `Clean Wheel Build and Installation Smoke Test` | `success` | `success` |
| `Notebook Headless Execution Smoke Test` | `success` | `success` |

### B. V6 (`research/amde-v6-public-beta` @ `cf7a6bca48e01f0461c687aa809dd5955647375a`) — **8/8 PASS** (All Triggers)
- **PR #17 (`pull_request`) Run `47776133941`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47776133941 — **8/8 `success`**
- **Branch `push` Run `47776127914`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47776127914 — **8/8 `success`**
- **Tag `testpypi-v6.0.0b1` (`push`) Run `47777259827`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47777259827 — **8/8 `success`**
- **Web Beta (`pull_request`) Run `47776133912`**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47776133912 — **`success`**

| Job | `pull_request` (`47776133941`) | `push` (`47776127914`) | Tag `testpypi-v6.0.0b1` (`47777259827`) |
|---|---|---|---|
| `test (ubuntu-22.04, 3.10)` | `success` | `success` | `success` |
| `test (ubuntu-22.04, 3.11)` | `success` | `success` | `success` |
| `test (ubuntu-22.04, 3.12)` | `success` | `success` | `success` |
| `test (windows-2022, 3.10)` | `success` | `success` | `success` |
| `test (windows-2022, 3.11)` | `success` | `success` | `success` |
| `test (windows-2022, 3.12)` | `success` | `success` | `success` |
| `Clean Wheel Build and Installation Smoke Test` | `success` | `success` | `success` |
| `Notebook Headless Execution Smoke Test` | `success` | `success` | `success` |

---

## 6. PR #16 Merge Proof & `release-amde-automl` Status

- **PR #16**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/16
- **Status**: `closed`, `merged: True`, `merged_at: 2026-12-07T07:54:07Z`
- **Merged Commit on `release-amde-automl`**: `9a147e7f792370d25e988fdafcb7f48920fccb1e` (strictly `--no-ff` from `a9ac22be`, zero v6 files modified).
- **Post-Merge CI Run (`47775619470`)**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47775619470 — **7/8 `success`** (`test (windows-2022, 3.12)` and `3.11` passed; `test (windows-2022, 3.10)` job `146482073605` failed because `release-amde-automl` does not yet contain PR #17's offline OpenML fixture fix).
- **v5.1.1 PyPI Gate**: `v5.1.1` was **NOT** published to PyPI, per directive.

---

## 7. V6 Pull Request Status (PR #17)

- **PR #17 (`research/amde-v6-public-beta` -> `release-amde-automl`)**: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/17
- **State**: `open`, `mergeable_state: clean` at verified commit `cf7a6bca` (contains merged `release-amde-automl` + both Phase A and Phase B fixes). Ready for maintainer merge once review sign-off is given.

---

## 8. TestPyPI / PyPI `6.0.0b1` & Cloudflare Pages Free Gates

| Gate | Status | Evidence / Exact Owner Action Needed |
|---|---|---|
| TestPyPI (`testpypi-v6.0.0b1`) | **BUILD PASS / OIDC BLOCKED** | Run `47777259967`: `Build and Verify TestPyPI Distribution` passed; `Publish Prerelease to TestPyPI (OIDC)` (`146488789460`) failed (`TestPyPI HTTP 404`) because Trusted Publisher for GitHub environment `testpypi` (`workflow: publish-testpypi.yml`) must be registered in TestPyPI account settings. |
| PyPI `amde-automl==6.0.0b1` | **HELD (DO NOT PUBLISH)** | Intentionally blocked until TestPyPI succeeds and verifies clean installation (`https://pypi.org/pypi/amde-automl/json` remains untouched from this campaign). |
| Cloudflare Pages Free (`web/`) | **BLOCKED ON OAUTH** | Local PWA bundle verified (`67.2 KiB`, 12 routes HTTP 200; CI `47776133912` passed), zero `wrangler` session on host (`NO_WRANGLER_DIR`). Run once in owner browser: `npx wrangler login && npx wrangler pages deploy web --project-name amde-v6-beta`. |

---

## 9. Cryptographic Manifest & Campaign 2 Artifact Integrity

- **Repository Manifest (`SHA256SUMS.txt`)**: Generated cleanly via `python3 scripts/generate_manifest.py` (`841` tracked entries) and verified against both disk (`python3 scripts/verify_manifest.py`) and Git tree blobs (`git cat-file blob`).
- **Campaign 2 Artifacts (`research/v6/artifacts/*`)**: Unmodified and SHA-256 verified 4/4 against `research/v6/artifacts/campaign_manifest.json`:
  - `exp1_ablation_raw.csv`: `da11e36146d93622a6af40f32e1b36ad8079b206b8753073466d5cc7f19b6ecb`
  - `exp1_ablation_summary.json`: `00f231e8a6593fc671ea6358fc468951fd3e78f9683f5e644e2305641bd11731`
  - `exp2_sealed_ood_results.json`: `1c5b68ab1ebb72bd5944fbec7c8133db0e621b7d151b860b1170134966fe9c5e`
  - `exp3_meta_discovery_results.json`: `8dffe0d21f7d8a6c8064c11cf191f29f9b1ab931092653e73c888a24109d6873`

---

## 10. Honest Residual Risks & Next Owner Actions

1. **PR #17 Merge**: Once reviewed, merge PR #17 (`research/amde-v6-public-beta` -> `release-amde-automl`), which will also bring the offline OpenML-CC18 fix onto `release-amde-automl` (eliminating `windows-2022, 3.10` OpenML network timeouts on the base branch).
2. **TestPyPI -> PyPI `6.0.0b1`**: Configure Trusted Publisher on `https://test.pypi.org` (repo `lntangu/AMDE-Autonomous-ML-Discovery-Engine`, workflow `publish-testpypi.yml`, environment `testpypi`), re-run `Publish Prerelease to TestPyPI`, confirm clean TestPyPI install passes, and only then configure/trigger PyPI `6.0.0b1`.
3. **Cloudflare Pages Free Deployment**: Authenticate `wrangler` locally and deploy static `web/` (`$0`, zero Workers).
