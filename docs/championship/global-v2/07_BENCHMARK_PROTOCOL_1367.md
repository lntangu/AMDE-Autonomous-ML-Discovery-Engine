# 07 — Benchmark Protocol: The 1,367-Execution Scientific Design

**Machine-Readable Manifest:** [`benchmark_campaign_1367.yaml`](./benchmark_campaign_1367.yaml)  
**Validator:** `validate_campaign_budget_spec()` & `CampaignBudgetEnforcer` (`src/amde/arena/gc2/budget.py`)

## 1. Exact Budget Allocation (`1,367` Maximum Attempts)

| Stage | Formula (`K=10` entrants) | Executions | Official Role |
|---|---|---:|---|
| **A — Screening** | `10 × 32 datasets × 2 seeds ([101, 202])` | `640` | Exploratory compatibility, failure-mode & runtime profiling (cannot declare winner) |
| **B — Confirmatory** | `10 × 30 disjoint datasets × 2 seeds ([303, 404])` | `600` | Official primary inference & champion qualification |
| **C — Robustness** | `10 × 8 perturbation conditions` | `80` | Separate stress-test leaderboard |
| **D — Independent Replay** | `10 × 3 clean worker cases` | `30` | Clean-environment replay verification |
| **Contingency Reserve** | Reserved (`auto_consume: false`) | `17` | Infrastructure failures only (`WORKER_OOM_HOST`, `INFRA_CORRUPTION`, `ARTIFACT_TRANSFER_FAILURE`, `HARDWARE_INTERRUPT`) |
| **Hard Cap** | `640 + 600 + 80 + 30 + 17` | **`1,367`** | Attempt #1,368 raises `BudgetExceededError` |

If `K != 10`, `compute_fair_budget_allocation(K, cap=1367)` redistributes Stage A/B dataset counts equally while preserving Stage C (`8K`), Stage D (`3K`), and contingency reserve.

## 2. Dataset Stratification & Disjointness
- **Stage A (32 datasets):** `10` IID classification + `10` IID regression + `4` temporal + `4` grouped + `4` distribution shift.
- **Stage B (30 datasets):** `10` IID classification + `10` IID regression + `4` temporal + `3` grouped + `3` distribution shift — verified 100% disjoint from Stage A on both `dataset_id` and `external_id`. Confirmatory test labels remain sealed inside the referee vault until post-freeze evaluation.

## 3. Stage C Eight Pre-Registered Robustness Perturbations
1. `missing_values_mcar_mar_30pct` (30% missingness)
2. `class_imbalance_10_to_1` (10:1 minority subsampling)
3. `label_noise_10pct_train_only` (10% symmetric train-split label noise)
4. `outliers_5pct_8iqr_train_only` (5% ±8 IQR numerical outliers on train)
5. `high_dimensional_plus500_noise` (+500 noise features)
6. `high_cardinality_1000_levels` (3 categorical columns × 1,000 IDs)
7. `near_duplicate_15pct_jitter` (15% near-duplicate train rows; test remains disjoint)
8. `distribution_shift_covariate` (monotonic shift on top 3 features)

## 4. Tiered Compute Budgets & Deterministic Replay vs Independent Reproduction
- Task tiers: `small` (`60s`), `medium` (`180s`), `large` (`300s`), identical across all entrants.
- Stage D distinguishes **deterministic replay** (same artifact/harness re-run in clean container) from **independent reproduction** (external non-author host verification).
