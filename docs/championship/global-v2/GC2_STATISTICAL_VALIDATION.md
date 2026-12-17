# AMDE Global Championship II (Protocol 2.0.0) — Statistical Validation & Data Integrity Evidence

**Protocol Version:** `2.0.0` (`AMDE-GC2-ULTIMATE-001`)
**Estimand Scope:** Option A — Frozen `62`-Task Finite OpenML Benchmark Suite (`32` Stage A screening + `30` Stage B confirmatory)

---

## 1. Option A Finite-Suite Estimand & Confirmatory Denominator

- **Frozen Suite Constants (`src/amde/arena/gc2/datasets.py`):**
  - `FROZEN_STAGE_A_DATASET_IDS`: `32` screening datasets (`640` scheduled runs across `10` entrants × `2` seeds `[101, 202]`). Exploratory only; `compute_gc2_leaderboards_and_verdict` never promotes Stage A/C/D runs to `VERIFIED_WINNER` or `VERIFIED_TIE`.
  - `FROZEN_STAGE_B_DATASET_IDS`: `30` confirmatory datasets (`600` scheduled runs across `10` entrants × `2` seeds `[303, 404]`). Zero dataset ID, OpenML task/data ID, or `dataset_family_key` overlap with Stage A (`verified` in `test_gc2_datasets.py` and `preflight`).
- **Denominator Preservation (`src/amde/arena/gc2/statistics.py`):**
  - `compute_gc2_leaderboards_and_verdict(..., expected_stage_b_datasets=None)` defaults `eff_expected_primary_ds` to `FROZEN_STAGE_B_DATASET_IDS` (`30` datasets), while `ObservatoryStore.compute_leaderboards_and_statistics(...)` passes explicit campaign scope (`campaign_id`) and `bootstrap_reps=2000`.
  - Partial Stage B submissions (e.g., `15/30` or `20/30` datasets, or custom non-frozen IDs) keep `expected_datasets = 30`, lowering `completion_rate` below `min_completion_rate=0.75` (`>= 23/30`) and returning `GC2Verdict.INCOMPLETE` even when pairwise differences are large.

---

## 2. Cohort-Independent Metrics, Validation & Failure Accounting

1. **Fixed-Baseline Skill Normalization (`[-1, 1]`):**
   - Binary `roc_auc`: `2 * (auc - 0.5)`.
   - Binary `pr_auc`: normalized against fixed positive class prevalence baseline.
   - Multiclass `neg_log_loss`: normalized against `y_train` empirical prior dummy predictor (supports absent rare classes cleanly using `y_train` class vocabulary).
   - Regression `rmse`: normalized against `y_train` training-mean baseline (`1 - rmse / rmse_dummy`, clipped at `-1`).
2. **Strict Prediction & Referee Guards (`evaluate_gc2_predictions`):**
   - Rejects shape mismatches, non-finite (`NaN`/`Inf`) predictions or probabilities, probabilities `< -1e-6`, `> 1 + 1e-6`, or row sums deviating from `1.0` beyond `1e-2` as `status="invalid_artifact"` (`failure_class="INVALID_ARTIFACT"`) without silent clipping.
   - In referee mode (`require_train_baseline=True`), rejects missing `y_train` on regression/multiclass tasks so `y_test` summary statistics are never used as a fallback baseline.
3. **Two-Part Failure Accounting & Verdicts:**
   - Entrant-caused failures (`MODEL_FAILURE`, `TIMEOUT`, `ENTRANT_OOM`, `MISSING_PROBABILITIES`, `INVALID_ARTIFACT`) lower `completion_rate` (against expected denominator) and receive ordinal bottom ranks in paired rank comparisons without injecting fake numeric scores into valid mean skill.
   - Infrastructure faults (`HARDWARE_INTERRUPT`, etc.) count under `infra_invalid_runs` and up to `17` contingency retries without penalizing entrant reliability.
   - Pairwise comparisons use dataset-level paired seed means, randomized exact/Monte-Carlo sign-flip p-values with Holm-Bonferroni correction, `±0.01` ROPE check, and clustered bootstrap (`2000` reps). Ambiguous differences overlapping zero/ROPE return `GC2Verdict.INCONCLUSIVE`.

---

## 3. Dataset Integrity, Public Disclosure & Contamination Policy

- **Staged SHA-256 & Leakage Checks:** All `62` staged datasets in [dataset_staging_manifest.json](file:///home/lnta/teamwork_projects/AMDE-GC2-ANTIGRAVITY/docs/championship/global-v2/dataset_staging_manifest.json) preserve native dtypes (`Categorical`, nullable integer with `NA`, `string`), disclose `holdout_status="PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED"`, and verify `exact_train_test_row_overlap == 0` at staging and `runtime_leakage_audit` in `runner.py`.
- **Contamination Rule ([04_MASTER_RULEBOOK.md](file:///home/lnta/teamwork_projects/AMDE-GC2-ANTIGRAVITY/docs/championship/global-v2/04_MASTER_RULEBOOK.md) Rule 8):** Bans post-freeze task-specific hyperparameter tuning on Stage B tasks and requires pretraining cutoff + offline checkpoint disclosure for foundation models (`tabicl_v2` excluded as `INELIGIBLE` due to missing cached offline HuggingFace weights).
- **Open Infrastructure Item (`RT-10`):** Cloudflare Worker D1 `/api/v2/leaderboards` (`infra/cloudflare-gc2/src/index.mjs`) is owned by Codex and still requires alignment with Python Option-A statistics or serving verified `statistics.py` snapshots.
