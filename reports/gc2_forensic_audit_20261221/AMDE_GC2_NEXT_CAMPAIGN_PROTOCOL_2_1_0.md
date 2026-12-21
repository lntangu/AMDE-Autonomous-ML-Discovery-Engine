# AMDE Global Championship II — Replacement Campaign Blueprint (`AMDE-GC2-ULTIMATE-002`, Protocol `2.1.0`)

**Status:** Design specification only (NOT yet launched).  
**Predecessor:** `AMDE-GC2-ULTIMATE-001` (Protocol `2.0.0`, `SELF_HOSTED_LOCAL`, qualification verdict **`NO-GO`**).  
**Rule:** Original `AMDE-GC2-ULTIMATE-001` records remain permanently preserved and unmodified. Corrected runs MUST execute under a new campaign ID and versioned protocol (`2.1.0`), never overwriting historical results.

---

## 1. Mandatory Pre-Launch Remediation Checklist (All Must PASS Before Enqueue)

1. **Referee Label-Type Normalization & Adapter Label Restoration (`GC2-AUD-001`)**
   - Included on branch `audit/gc2-forensic-qualification-20261221` (`_reconcile_classification_labels()` in `statistics.py`, `_restore_original_labels()` in `adapters.py`).
   - Run cross-entrant container smoke matrix on **1 binary string-target** (`oml_credit_g`), **1 binary `'0'/'1'` string-target** (`oml_blood_transfusion`), **1 binary `'1'/'2'` string-target**, and **1 multiclass float-string-target** (`oml_satimage`) across all 10 entrants before launching Stage A.
2. **Stage C Deterministic Perturbation Implementation + Stage C/D Referee Fix (`GC2-AUD-002`)**
   - Referee fix (`remote_referee.py:1265-1274`) allows Stage C/D to reuse `stage_a_screening` datasets while blocking `stage_b_confirmatory`.
   - Implement and unit-test all 8 deterministic perturbations before enabling Stage C:
     1. `missing_values_mcar_mar_30pct`
     2. `class_imbalance_10_to_1`
     3. `label_noise_10pct_train_only`
     4. `outliers_5pct_8iqr_train_only`
     5. `high_dimensional_plus500_noise`
     6. `high_cardinality_1000_levels`
     7. `near_duplicate_15pct_jitter`
     8. `distribution_shift_covariate`
   - Store `condition_id` + perturbation seed + `perturbed_content_sha256` inside every Stage C worker artifact and fail closed if missing.
3. **Symmetric Entrant Image & Preset Parity (`GC2-AUD-003`, `GC2-AUD-008`, `GC2-AUD-011`)**
   - Rebuild and re-qualify `amde/gc2-autogluon_tabular:2.1.0` with `autogluon.tabular[lightgbm,xgboost,catboost]==1.6.3`; verify zero `ImportError` warnings for LightGBM, XGBoost, and CatBoost. Decide and pre-register preset (`medium_quality` with vs. without bagging/stacking).
   - Rebuild and re-qualify `amde/gc2-h2o_automl_oss:2.1.0` without hardcoded `JAVA_TOOL_OPTIONS="-Xmx1536m"`; pass tier-scaled heap (`3g` small / `6g` medium+large).
   - Document `lightautoml` preset decision (`use_algos` default vs. restricted `linear_l2/lgb/lgb_tuned`).
   - Standardize `(X_train, y_train, X_val, y_val)` access contract across **all 10 adapters** (resolving `AMDE` omitting `X_val/y_val` while 6 competitors used it; do NOT alter `amde-automl==7.1.1` source code).
   - Standardize pre-fit target encoding / column-name sanitization contract uniformly across all adapters (so BlueCast 1.6.4 either runs under the same shared adapter wrapper as competitors or its native limitation is explicitly pre-registered).
4. **Neutral Balanced Interleaved Scheduler (`GC2-AUD-004`)**
   - Enqueue via PR #36 Control Plane (`2.2.0-neutral-balanced-latin`), verifying `schedule_provenance == "NEUTRAL_PROVENANCE_VERIFIED"`, contiguous `order_index 1..1350`, `max-min <= 1` overall (`== 0` in Stage B), and independent stdlib check via `scripts/verify_gc2_schedule_independently.py`.
5. **Corrected `split_kind`, Fail-Closed Leakage Propagation & Telemetry (`GC2-AUD-005`, `GC2-AUD-006`, `GC2-AUD-007`, `GC2-AUD-009`, `GC2-AUD-010`)**
   - Confirm `derive_split_kind()` populates `temporal` / `grouped` / `shift` / `iid` in frozen task manifest (`22` beyond-IID datasets across A+B).
   - Confirm Worker `index.mjs` propagates `leakage_audit_passed` into `runs.payload_json` and reports `COMPLETED_PENDING_FINALIZATION` when all tasks reach terminal states.
   - Reclassify Docker exit code `125` daemon gRPC cancel as `HARDWARE_INTERRUPT` (contingency-eligible).
   - Record container cgroup `cpu_pct`, in-container `fit_time_s`, and `host_wall_time_s` separately; add timeout-aware wall-time metric alongside valid-only fit time.
6. **Hardware Capacity & Disk Headroom**
   - Recommended: dedicated Linux host (16 vCPU, 64 GiB RAM, >= 100 GiB free disk) running 2–4 serial-per-slot workers (~14–28 hours wall clock for 1,350 tasks vs. 66.5 hours on single laptop WSL2 host).
   - Current Windows host `C:\` has ~17.5 GiB free (97% full) — **do NOT launch a replacement campaign on `C:\` without freeing >= 50 GiB or relocating persistent runtime to WSL2 ext4 / dedicated Linux volume.**
7. **Statistical Analysis Plan Additions (`2.1.0`)**
   - Pre-register primary endpoint clearly (Stage B dataset-level `mean_score` fixed-baseline skill vs. `mean_rank` ordinal vs. 5-component `overall_complete_automl` composite — ONE primary ordering rule).
   - Pre-register sensitivity analyses: complete-case, failure-aware (`0` / `-1`), leave-one-dataset-out (e.g., multiclass temporal shift outliers), and Wilcoxon signed-rank alongside paired sign-flip + Holm-Bonferroni.
   - Separate marginal `< 80%` entrants from blocking `min_multi_seed_rate` between complete entrants while keeping all 10 entrants visible on all leaderboards.
