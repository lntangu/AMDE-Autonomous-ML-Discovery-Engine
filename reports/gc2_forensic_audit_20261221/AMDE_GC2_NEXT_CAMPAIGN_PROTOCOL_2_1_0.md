# AMDE Global Championship II — Replacement Campaign Blueprint (`AMDE-GC2-ULTIMATE-002`, Protocol `2.1.0`)

**Status:** Design specification only (**NOT yet launched**). Passing unit or regression tests does **NOT** authorize campaign launch.  
**Predecessor:** `AMDE-GC2-ULTIMATE-001` (Protocol `2.0.0`, `SELF_HOSTED_LOCAL`, qualification verdict **`NO-GO`**).  
**Rule:** Original `AMDE-GC2-ULTIMATE-001` records, D1/R2 snapshots, event-chain head, frozen artifact hashes, `amde-automl==7.1.1` (`v7.1.1`), and Protocol `2.0.0` Docker images remain permanently preserved and unmodified. Corrected runs MUST execute under a new campaign ID (`AMDE-GC2-ULTIMATE-002`) and versioned protocol (`2.1.0`), never overwriting historical results.

---

## 1. Implementation & Readiness Status Legend

Every component in this blueprint carries exactly one explicit status tag:

- **Implemented & Tested:** Code exists on `audit/gc2-forensic-qualification-20261221` (PR #39) and passes unit/regression tests.
- **Specified (Not Implemented):** Design contract is documented here, but executable production code does NOT yet exist.
- **Requires Live Qualification:** Requires live container (`runsc`/gVisor), hardware, or Control Plane execution before launch.
- **Requires Campaign-Level Validation:** Can only be validated once the replacement campaign executes across cohorts.

---

## 2. Pre-Launch Readiness Matrix

| ID | Component | Status | Notes / Gate |
|---|---|---|---|
| `GC2-FIX-001` | Strict classification label domain integrity (`_reconcile_classification_labels`, `_restore_original_labels`, `_align_and_validate_proba`, `verify_proba_prediction_consistency`, unseen `y_test` policy) | **Implemented & Tested** | Collision-free typed keys; distinct strings (`"001"`, `"1"`, `"1.0"`, `"1."`) preserved verbatim; collisions fail closed; unseen `y_test` labels are preserved and never misclassified as malformed artifacts. |
| `GC2-FIX-002` | Stage C immutable condition contract & independent Referee verifier hook; Stage D replay provenance contract (`protocol.py`, `remote_referee.py`) | **Implemented & Tested** | Contract and fail-closed Referee enforcement are implemented. Empty default production registry blocks Stage C until transforms are implemented & registered. |
| `GC2-FIX-002b` | Production implementations of the 8 Stage C perturbation transforms | **Specified (Not Implemented)** | All 8 entries in `STAGE_C_CONDITION_IMPLEMENTATION_STATUS` are explicitly `"SPECIFIED_NOT_IMPLEMENTED"`. Must be implemented, unit-tested, and registered before enabling Stage C. |
| `GC2-FIX-003` | Strict `split_kind` allowlist (`iid`, `temporal`, `grouped`, `shift`) in `derive_split_kind()`, `datasets.py`, `gc2_local_supervisor.py`, and fail-closed check in `statistics.py` | **Implemented & Tested** | Zero silent fallback to `"iid"`; missing/empty/unknown/contradictory values raise `InvalidSplitKindError` or fail closed to `INCOMPLETE`. Verified against all 62 staged datasets (22 beyond-IID: 12 Stage A + 10 Stage B). |
| `GC2-AUD-003` | Rebuild `amde/gc2-autogluon_tabular:2.1.0` with `[lightgbm,xgboost,catboost]` and `amde/gc2-h2o_automl_oss:2.1.0` with tier-scaled JVM heap | **Requires Live Qualification** | Original `2.0.0` Dockerfiles remain untouched to preserve historical provenance. |
| `GC2-AUD-004` | Neutral balanced interleaved scheduler (`2.2.0-neutral-balanced-latin`, PR #36) | **Implemented & Tested** (code) / **Requires Campaign-Level Validation** (live run) | Must verify `schedule_provenance == "NEUTRAL_PROVENANCE_VERIFIED"`, contiguous `order_index 1..1350`, `max-min <= 1` overall (`== 0` in Stage B), and independent stdlib check via `scripts/verify_gc2_schedule_independently.py`. |
| `GC2-AUD-008` | Standardized `(X_train, y_train, X_val, y_val)` and pre-fit target-encoding / column-sanitization adapter contract across all 10 entrants | **Requires Live Qualification** | Do NOT modify `amde-automl==7.1.1` source code. Run 10-entrant container smoke matrix on binary string-target, `'0'/'1'`, `'1'/'2'`, and multiclass float-string-target (`oml_satimage`). |
| `GC2-AUD-005..010` | Worker `leakage_audit_passed` propagation, exit code `125` reclassification as `HARDWARE_INTERRUPT`, cgroup `cpu_pct` + separate `fit_time_s`/`host_wall_time_s` telemetry | **Implemented & Tested** (partial code fixes on PR #39) / **Requires Live Qualification** | Live end-to-end verification under `runsc` required before `OFFICIAL_OPEN`. |
| `GC2-HW-001` | Dedicated Linux host (16 vCPU, 64 GiB RAM, >= 100 GiB free disk) | **Requires Live Qualification** | Windows host `C:\` has ~17.5 GiB free (97% full) — **do NOT launch `AMDE-GC2-ULTIMATE-002` on `C:\`.** |
| `GC2-STAT-001` | Single preregistered primary endpoint & sensitivity plan | **Specified (Not Implemented)** (requires formal preregistration freeze commit before launch) | See Section 4 below. |

---

## 3. Stage C Perturbation Specifications (8 Planned Families — All `SPECIFIED_NOT_IMPLEMENTED`)

All 8 conditions reuse **strictly `stage_a_screening` source datasets** (Stage B confirmatory dataset reuse is hard-blocked as `RemoteLeakageViolationError`). No condition may execute in `AMDE-GC2-ULTIMATE-002` until its deterministic transform is implemented, registered in `RemoteRefereeClient.stage_c_verifiers`, and verified against an independent dry-run.

### Common Provenance & Failure Contract (Implemented & Tested)

Every Stage C task manifest and worker artifact MUST carry matching values for all 8 immutable fields (`StageCConditionContract`):

1. `condition_id` (must be in `APPROVED_STAGE_C_CONDITION_IDS`)
2. `perturbation_id` (stable transform identifier)
3. `perturbation_version` (semantic version string)
4. `perturbation_seed` (deterministic integer derived as `sha256(f"{campaign_id}:{condition_id}:{source_dataset_id}:{base_seed}")` truncated to unsigned 31-bit integer)
5. `source_dataset_sha256` (must equal staged Stage A `content_sha256`)
6. `perturbed_content_sha256` (canonical SHA-256 via `compute_split_content_sha256(transformed_splits)`; **MUST differ** from `source_dataset_sha256`)
7. `transformation_scope` (`train_only`, `test_only`, `features_all_splits`, or `train_and_test_stratified`)
8. `transformation_config_digest` (canonical SHA-256 of frozen transform hyperparameter dict via `compute_transformation_config_digest`)

**Cross-Entrant Consistency:** A single frozen transformed split bundle (or deterministic regeneration from `(source_dataset_sha256, perturbation_id, perturbation_version, perturbation_seed, transformation_config_digest)`) is applied identically to all 10 entrants within a cohort.  
**Independent Referee Verification:** Worker-supplied hashes are **never** accepted on their own. The Referee invokes the registered deterministic verifier to recompute `perturbed_content_sha256` and `transformation_config_digest`, scores against verifier-produced `y_train`/`y_test`, and fails closed (`RemoteArtifactIntegrityError`) on any missing field, unregistered condition, unchanged source hash, or digest mismatch.  
**Leakage Policy:** Test-split labels `y_test` are never transmitted to workers. Any transform touching `test` uses strictly feature-only or frozen index-level deterministic rules computed prior to worker dispatch.

### Per-Condition Deterministic Specifications

| # | `condition_id` | Input Columns & Target Handling | Split Scope | Seed Derivation | Expected Invariants | Leakage Policy | Failure Behavior |
|---:|---|---|---|---|---|---|---|
| 1 | `missing_values_mcar_mar_30pct` | Inject 30% missing values (`NaN`) across feature columns (15% MCAR + 15% MAR conditioned on observed column quantiles); target `y` untouched. | `features_all_splits` (same MAR quantile thresholds fit on `X_train` and applied to `X_val`/`X_test`) | `derive_seed(campaign_id, condition_id, dataset_id, base_seed)` | Exact row counts preserved; observed missing fraction in `[0.28, 0.32]` per split; `y` identical to source. | Quantile thresholds fit on `X_train` only; no `y_test` read. | Fail closed if missingness rate out of range or `perturbed_content_sha256 == source_dataset_sha256`. |
| 2 | `class_imbalance_10_to_1` | Binary classification only: deterministically subsample minority class to 10:1 majority:minority ratio; feature values untouched; target preserved for retained rows. | `train_and_test_stratified` (exact indices frozen before dispatch) | Same deterministic derivation | Majority:minority ratio within `[9.5, 10.5]` (min >= 20 minority rows in `test`); disjoint row indices across splits. | Subsampling indices computed solely by trusted Referee/builder; no overlap created. | Fail closed if source task is non-binary or minority count falls below threshold. |
| 3 | `label_noise_10pct_train_only` | Uniformly flip 10% of `y_train` labels to a distinct valid training class; feature columns untouched; `y_val` and `y_test` strictly untouched. | `train_only` | Same deterministic derivation | Exact 10% (`round(0.10 * n_train)`) flips in `y_train`; `X_*`, `y_val`, `y_test` byte-identical to source. | Zero modification to `y_val`/`y_test`; Referee scores against clean `y_test`. | Fail closed if flip count deviates or `y_test` changes. |
| 4 | `outliers_5pct_8iqr_train_only` | Select 5% of numeric feature cells in `X_train` and add `±8 * IQR_train` spikes (random sign); non-numeric features and target `y` untouched. | `train_only` | Same deterministic derivation | Zero NaN/Inf introduced; `X_val`, `X_test`, `y_*` byte-identical to source; only numeric columns with `IQR > 0` modified. | IQR computed on `X_train` only. | Fail closed if dataset has zero numeric columns with `IQR > 0` or any non-finite value introduced. |
| 5 | `high_dimensional_plus500_noise` | Append 500 independent noise columns (250 standard Gaussian + 250 random low-cardinality categorical) named `__gc2_noise_000..499`; target `y` untouched. | `features_all_splits` (same schema & column order across splits) | Same deterministic derivation (independent RNG substreams per split) | `n_cols_out == n_cols_in + 500`; identical column names/dtypes across `train`/`val`/`test`; original columns & `y_*` unchanged. | Independent noise drawn per split; zero correlation target leakage. | Fail closed on column-count/dtype mismatch or name collision. |
| 6 | `high_cardinality_1000_levels` | Append 3 synthetic categorical columns (`__gc2_hcard_0..2`), each drawing from 1,000 fixed string levels (`lvl_0000..0999`); target `y` untouched. | `features_all_splits` | Same deterministic derivation | Exactly 3 appended string/categorical columns; vocab size <= 1,000 levels; original columns & `y_*` unchanged. | No target encoding or label-dependent level mapping. | Fail closed on vocab overflow or OOM (tracked as `ENTRANT_OOM` if entrant crashes inside container). |
| 7 | `near_duplicate_15pct_jitter` | Append 15% near-duplicate copies of `X_train` rows with Gaussian jitter `1e-3 * std_train` on numeric features (categoricals/target copied); `val`/`test` untouched. | `train_only` | Same deterministic derivation | `n_train_out == n_train + round(0.15 * n_train)`; `val`/`test` strictly disjoint and byte-identical to source. | Zero train-test duplicate leakage verified by exact row hash check. | Fail closed if any train row collides with `val`/`test`. |
| 8 | `distribution_shift_covariate` | Apply monotonic covariate shift (`x -> x + delta_sign * 1.5 * std_train`) to top-3 numeric features selected using **training-only** univariate score (`X_train, y_train`); `X_train`, `X_val`, `y_*` untouched. | `test_only` (feature transformation only; `y_test` untouched) | Same deterministic derivation | Exact row counts preserved; `X_train`/`y_train`/`y_val`/`y_test` identical to source; monotonic shift verified on shifted columns. | Feature selection fit strictly on `X_train, y_train`; never inspects `y_test`. | Fail closed if fewer than 3 numeric features with `std_train > 0` exist. |

---

## 4. Stage D Independent Replay Provenance Contract (Implemented & Tested)

Stage D (`stage_d_independent_replay`) reuses strictly `stage_a_screening` datasets across the 3 approved cases (`clean_worker_replay_iid_classification`, `clean_worker_replay_iid_regression`, `clean_worker_replay_beyond_iid_temporal`). Every task and artifact MUST satisfy `StageDReplayContract`:

- `replay_case_id` in `APPROVED_STAGE_D_REPLAY_CASES`, exact match between task manifest and worker artifact.
- `source_dataset_sha256` matches staged Stage A `content_sha256`.
- `replay_clean_worker_verified is True` (clean worker image/volume provenance verified).
- Stage B confirmatory dataset reuse remains hard-blocked (`RemoteLeakageViolationError`).

---

## 5. Statistical Analysis Plan & Single Preregistered Primary Endpoint (`2.1.0`)

**Preregistered Primary Ordering Endpoint (EXACTLY ONE):**

- **Primary endpoint:** Stage B confirmatory **dataset-level mean fixed-baseline skill score** (`mean_score`, equal weight per dataset across the 30 frozen Stage B datasets after averaging the 2 seeds within each `(entrant, dataset)` cell).
  - Binary classification skill: `2 * ROC_AUC - 1` (random = 0.0, perfect = 1.0).
  - Multiclass classification skill: `1 - log_loss / train_prior_dummy_log_loss` (clipped to `[-1, 1]`).
  - Regression skill: `1 - RMSE / train_mean_dummy_RMSE` (clipped to `[-1, 1]`).
- **Primary decision rule:** `VERIFIED_WINNER` requires beating every other qualified entrant via paired cluster sign-flip test with **Holm-Bonferroni** adjusted `p_adj <= 0.05`, 95% paired cluster bootstrap CI lower bound `> 0`, `mean_diff >= ROPE (0.01)`, and paired coverage `>= 0.75`.

**Secondary & Sensitivity Analyses (Explicitly Non-Primary):**

The following metrics are reported strictly for transparency and robustness sensitivity — they MUST **never** be promoted post-hoc to replace the primary endpoint:

1. Ordinal `mean_rank` (common cohort).
2. 5-component `overall_complete_automl` composite score (descriptive summary only; never renormalized over missing components).
3. Bradley-Terry ratings (pairwise summary only; not an independent universal score).
4. Failure-aware sensitivity imputations (`0.0` baseline skill and `-1.0` worst-case skill for entrant failures/timeouts).
5. Leave-one-dataset-out sensitivity analysis (specifically checking multiclass temporal shift outliers).
6. Wilcoxon signed-rank test alongside paired sign-flip + Holm-Bonferroni.
7. Separate reporting of `< 80%` completion entrants without suppressing them from any table or blocking pairwise inference between complete entrants.

---

## 6. Stacked PR Integration Sequence

Because PR #39 (`audit/gc2-forensic-qualification-20261221`) is stacked on PR #36 (`gc2/neutral-interleaved-scheduler`), **do NOT merge PR #39 directly before PR #36**:

1. **Step 1 — Review & merge PR #36** (`gc2/neutral-interleaved-scheduler` → `main` after verifying all required checks pass and protected `v7.1.1` / `AMDE-GC2-ULTIMATE-001` references remain unchanged).
2. **Step 2 — Retarget PR #39 base branch** from `gc2/neutral-interleaved-scheduler` to `main` (only after PR #36 is merged, and confirm diff contains solely the forensic audit & hardening commits).
3. **Step 3 — Re-run full CI & manifest verification** on the retargeted PR #39.
4. **Step 4 — Review & merge PR #39** → `main`.
5. **Step 5 — Keep `AMDE-GC2-ULTIMATE-001` verdict as `NO-GO`**; do **NOT** create a GC2 championship release tag or launch `AMDE-GC2-ULTIMATE-002` until every row in Section 2 reaches **Implemented & Tested** + **Requires Live Qualification** passed.
