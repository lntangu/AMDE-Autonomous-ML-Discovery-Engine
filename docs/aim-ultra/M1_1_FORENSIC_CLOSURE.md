# AIM ULTRA — M1.1 Forensic Closure Report

**Date:** 2026-12-21  
**Audited Commit:** `f32df06aae1c95340347029593c92248ad40b7a6` (`research/aim-ultra-completion`)  
**Audit Method:** Direct line-by-line adversarial inspection + real (non-mocked) regression tests + GitHub Actions CI trace inspection  
**Pre-Fix M1.1 Status:** **FAIL (5 concrete contract-hardening defects found in adversarial re-audit)**  
**Post-Fix Phase A Status:** **PASS (all 5 findings remediated with regression tests)**

## 1. Exact GitHub Workflow Trace Inspection (`f32df06`)

- **`AIM ULTRA Foundation` run `50705298474`:** `6/6 success` (`ubuntu-22.04` & `windows-2022` × Python `3.11`, `3.12`, `3.14`), each `90 passed, 1 skipped` (sole skip: `test_optional_v6_cross_check_parity`). Manifest check: `release=1274`, `research=4806`, `tracked=6082`, `overlap=0`, `missing=0`, `extra=0`.
- **`AMDE CI` run `50705298403`:** `Clean Wheel Build` `success`, `Notebook Smoke` `success`; `10/10` OS × Python test jobs identically `sha1274=PASS`, `INTEGRATION_GATE 15/15 failed=0`, `UNIT_GATE tests=672 failures=1 errors=0`, where the single unit failure across all 10 jobs is the unmodified `test_manifest_covers_all_git_tracked_files` tracked-file diff (`EXPECTED_CONTRACT_CONFLICT`, NOT green, NOT suppressed).

## 2. Adversarial Findings & Remediations

| ID | Severity | File & Original Lines (`f32df06`) | Defect Found | Remediation Applied | Regression Test |
|---|---|---|---|---|---|
| `FA-01` | **HIGH** | `src/amde/aim_ultra/failure_atlas.py:198-209, 275-285, 309-335` | `query()` and `reconcile_pending()` checked `record_sha256` against `record_json`, NOT denormalized SQL columns (`failure_id`, `category`, `component`, `task_family`, `recorded_at`). Mutating `UPDATE failures SET category='SKIPPED'` silently poisoned `query()`, `summary()`, and WAL reconciliation. `record()` retry checked `ex_sha == rec_sha` without verifying stored `record_json`/columns. | Added `_verify_row_integrity()` cross-checking canonical JSON digest **and** all 5 SQL index columns; invoked in `record()` retry, `reconcile_pending()`, and `query()`. | `test_phase_a_failure_atlas_sql_index_column_tamper_rejected` |
| `FA-02` | **MEDIUM** | `src/amde/aim_ultra/data.py:863-888, 1077-1080` | (a) `SealedHoldoutVault.seal()` accepted any `DatasetFingerprint` object without recomputing `ordering_sha256`/`materialized_sha256` from `x_fp`/`y_fp`, allowing forged digests to be tagged `verified_dataset_fingerprint`. (b) `verify_custody_receipt()` coerced non-string JSON scalars (`12345`, `True`) via `str()`. | (a) Recompute and verify `ordering_sha256` and `materialized_sha256` in `seal()` + type-check `isinstance(fingerprint, DatasetFingerprint)`. (b) Reject non-`str` `materialized_sha256` / `generator_family` before `validate_custody_metadata()`. | `test_phase_a_forged_dataset_fingerprint_and_non_string_receipt_rejected` |
| `FA-03` | **MEDIUM** | `src/amde/aim_ultra/resource_v2.py:219-262, 318-330` | (a) Public `verify_enforcement(cgroup_dir_override=...)` allowed callers to pass a fake directory and obtain indistinguishable `CGROUP_V2_ENFORCED`. (b) Linux hosts lacking cgroup v2 (`::` missing or dir absent) returned `SOFTWARE_SELF_CAP_ONLY` instead of `UNVERIFIED_CGROUP_V2_UNAVAILABLE`. | Added `cgroup_source` field (`KERNEL_PROC_SELF_CGROUP` / `TEST_OVERRIDE_NOT_KERNEL` / `UNAVAILABLE` / `NOT_LINUX`), rejected `cgroup_dir_override` unless `allow_test_override=True`, emitted `CGROUP_V2_TEST_OVERRIDE` (never `CGROUP_V2_ENFORCED`) on overrides, rejected symlink override dirs, and returned `UNVERIFIED_CGROUP_V2_UNAVAILABLE` on non-v2 Linux. | `test_resource_v2_memory_and_swap_cgroup_matrix` (updated + new assertion `0`) |
| `FA-04` | **MEDIUM** | `src/amde/aim_ultra/cas_cache.py:160, 172, 345-397` | (a) `self.root_dir.exists() and self.root_dir.is_symlink()` missed dangling symlinks. (b) `put_json()` wrote blob bytes **before** checking existing key conflict, leaving orphaned blobs on `CacheConflictError`. (c) `self.max_entries` was stored but never enforced. | Check `self.root_dir.is_symlink()` directly; move key-conflict check inside `BEGIN IMMEDIATE` before writing new blobs; enforce `max_entries` via oldest-`last_hit_at` LRU eviction + unreferenced-blob unlink. | `test_phase_a_cas_conflict_leaves_no_orphan_and_enforces_max_entries` |
| `FA-05` | **MEDIUM** | `src/amde/aim_ultra/ledger_wal.py:145, 279, 396-405, 468-505` | (a) `_connection()` opened a new connection even when `_closed=True` before failing. (b) Explicit `ts` lacked non-empty validation (`""` / whitespace accepted). (c) `verify_chain_streaming()` didn't wrap corrupt `payload_json` as `BrokenChainError`. (d) `export_jsonl()` lacked a `BEGIN ... COMMIT` snapshot, `ledger_meta` cross-check, and anchor symlink check. | Check `self._closed` first; validate `ts` with `require_non_empty_str`; wrap `strict_json_loads` -> `BrokenChainError`; wrap `export_jsonl()` in consistent `BEGIN ... COMMIT` snapshot + `ledger_meta` verification; reject symlink anchors in `export_anchor()` and `export_jsonl()`. | `test_phase_a_wal_ts_validation_and_snapshot_export` |

## 3. Verification Executed

- `python -m compileall -q src/amde/aim_ultra tests/aim_ultra` → exit `0`.
- `pytest tests/aim_ultra/test_m1_spine.py tests/aim_ultra/test_m1_1_hardening.py -v --tb=short` → **`32 passed, 1 skipped in 7.42s`** (sole skip: local Windows symlink privilege; verified on Ubuntu/Windows CI).
- Protected V7.1.1 release manifest, refs, and frozen VCFE v2 evidence (`4,487/4,487`) remain untouched.

## 4. Residual Limits Preserved Honestly

- Physical Linux cgroup v2 live execution of full integrated system awaits **Track B (post-M6)** (`WSL2` host capability verified earlier; Kaggle `NOT_CHECKED_NO_SESSION`).
- `ResourceControllerV2` thread leases remain `SOFTWARE_RESERVATION_ONLY`, not OS-level hard thread caps.
- `Q-10` external independent audit remains `PENDING_EXTERNAL`.
- `AMDE CI` stays red solely on unmodified `test_manifest_covers_all_git_tracked_files` (`EXPECTED_CONTRACT_CONFLICT`).
