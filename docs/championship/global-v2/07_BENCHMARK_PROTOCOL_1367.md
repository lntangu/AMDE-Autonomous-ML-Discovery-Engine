# 07 — Benchmark Protocol: The 1,367-Execution Scientific Design

**Machine-Readable Manifests:** [`benchmark_campaign_1367.yaml`](./benchmark_campaign_1367.yaml), [`dataset_staging_manifest.json`](./dataset_staging_manifest.json)  
**Validators & Stager:** `src/amde/arena/gc2/budget.py`, `src/amde/arena/gc2/datasets.py`

## 1. Exact Budget Allocation (`1,367` Maximum Attempts)

| Stage | Formula (`K=10` entrants) | Executions | Official Role |
|---|---|---:|---|
| **A — Screening** | `10 × 32 datasets × 2 seeds ([101, 202])` | `640` | Exploratory compatibility, failure-mode & runtime profiling (cannot declare winner) |
| **B — Confirmatory** | `10 × 30 disjoint datasets × 2 seeds ([303, 404])` | `600` | Official primary inference & champion qualification |
| **C — Robustness** | `10 × 8 perturbation conditions` | `80` | Separate stress-test leaderboard |
| **D — Independent Replay** | `10 × 3 clean worker cases` | `30` | Clean-worker replay verification |
| **Contingency Reserve** | Reserved (`auto_consume: false`) | `17` | Infrastructure failures only (`WORKER_OOM_HOST`, `INFRA_CORRUPTION`, `ARTIFACT_TRANSFER_FAILURE`, `HARDWARE_INTERRUPT`) |
| **Hard Cap** | `640 + 600 + 80 + 30 + 17` | **`1,367`** | Attempt #1,368 raises `BudgetExceededError` |

If `K != 10`, `compute_fair_budget_allocation(K, cap=1367)` redistributes Stage A/B dataset counts equally while preserving Stage C (`8K`), Stage D (`3K`), and contingency reserve.

## 2. Dataset Verification, Stratification & Holdout Integrity (`62` OpenML Tasks)
- **Stage A (32 datasets):** `10` IID classification + `10` IID regression + `4` temporal + `4` grouped + `4` distribution shift (`12 small`, `19 medium`, `1 large`).
- **Stage B (30 datasets):** `10` IID classification + `10` IID regression + `4` temporal + `3` grouped + `3` distribution shift (`17 small`, `11 medium`, `2 large`).
- **Zero Disjointness Leakage:** Enforced by `validate_campaign_budget_spec()` and `test_gc2_datasets.py` across ALL four keys: `dataset_id`, `external_id` (`openml_task:<tid>`), `openml_data_id`, and `dataset_family_key` (excluding all duplicate variants like `abalone`/`wine`/`electricity`/`brazilian_houses`/`superconduct`/`credit-default`).
- **Open Licenses Only:** Restricted strictly to `Public`, `CC0`, `CC BY 4.0`, `public domain`, and `GPL (>= 2)`. Native categorical/string/boolean dtypes are preserved in Parquet + explicit dtype schema JSON without silent float coercion.
- **Feature-Group-Disjoint & Strict Tie-Snapped Splits (0/62 Test Overlap):** Per [`DATASET_DUPLICATE_FORENSIC_AUDIT.md`](./DATASET_DUPLICATE_FORENSIC_AUDIT.md), `33/62` authentic OpenML datasets contain repeated upstream feature rows (`exact_duplicate_row_rate > 0`). Zero upstream source rows are deleted (`content_sha256` intact); instead, all `40` IID tasks use feature-hash group-disjoint splits (`StratifiedGroupKFold` / `GroupShuffleSplit`) and all `7` `distribution_shift` tasks snap threshold boundaries to strict inequalities (`<` vs `>=` / `<=` vs `>`), achieving `exact_train_test_row_overlap == 0` across all `62/62` datasets.
- **Verified Non-IID Splits:**
  - `temporal_forward`: monotonic chronological columns (`electricity [date, period]`, `Bike_Sharing_Demand [year, month, hour]`, `house_sales [date_year, date_month, date_day]`, `wind [year, month, day]`, `BitcoinHeist [day]`, `eucalyptus [Year]`, `OnlineNewsPopularity [timedelta desc]`, `appliances_energy [__row_order__]`). Note `oml_bitcoin_heist_temporal` exhibits 3 chronological train/val boundary overlaps with `0` test overlap.
  - `group_disjoint`: zero group overlap verified across all 7 grouped datasets (`MGR_ID`, `Speaker_Number`, `Neighborhood`, `nationality_name`, `user_id`, `location`, `Sector`).
  - `covariate_shift_quantile`: measured OOD standardized mean shift `2.72–21.56` across all 7 shift datasets (`age`, `x1`, `medianIncome`, `experience`, `P1`).
- **Holdout & Pre-Fit Evaluation Boundary (`PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`):** All 62 datasets derive from public OpenML tasks whose raw labels exist publicly upstream. Therefore, Stage B labels are **evaluator-gated** at runtime (adapters never receive `y_test` or ground-truth files in container inputs), not cryptographically secret from public upstream URLs. Additionally, all GC2 adapters defer converting/inspecting `X_test` until strictly AFTER `.fit()` / `.train()` completes so transductive pre-fit feature inspection cannot occur; per [`FROZEN_TIER_RESOURCE_POLICY`](./15_RESOURCE_AND_COST_MODEL.md), container runs execute with minimal whitelisted `/opt/amde` payloads (`--network=none`, `--read-only`, `--memory-swap == --memory`, `4` vCPU, `4` threads).

## 3. Stage C Eight Pre-Registered Robustness Perturbations & Stage D Replay
1. `missing_values_mcar_mar_30pct` · 2. `class_imbalance_10_to_1` · 3. `label_noise_10pct_train_only` · 4. `outliers_5pct_8iqr_train_only` · 5. `high_dimensional_plus500_noise` · 6. `high_cardinality_1000_levels` · 7. `near_duplicate_15pct_jitter` · 8. `distribution_shift_covariate`.
- Task tiers: `small` (`60s`), `medium` (`180s`), `large` (`300s`), identical across entrants.
- Stage D clean-worker replay (`10 × 3` runs) is labeled clean-worker replay unless executed independently by an external third-party institution.
