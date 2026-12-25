# AMDE V8 — Phase AB Validation & Acceptance Report

**Base commit (Phase AA preserved unchanged):** `18fcb0eb8a1ac883f123bfbbc7a23356a4f6fe44`
**Scope:** Private repository `lntangu/amde-v8-foundation` (`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`). No public release, no PyPI upload, no changes to frozen `v7.5.0-foundation-freeze` (`980b7d5`), `v7.5.1` (`37b0eb8`), protected upstream (`05cda258`), `aim-ultra-ga-20261224` (`8122a33`), or AGKTI (`c90abbb`).

## 1. AB1–AB2: Curated Real-World Multi-Domain Corpus (17 Datasets)

Full provenance, URLs, upload dates, versions, duplicate counts, missing-value counts, individual licenses, and SHA-256 hashes are recorded in [phase_ab_corpus_manifest.json](../../evidence/phase_ab_corpus_manifest.json).

- **17 included real datasets (0 synthetic):** 11 classification + 6 regression.
  - **5 sklearn built-in (`BSD-3-Clause`):** `breast_cancer_wisconsin` (569×30), `wine_uci` (178×13), `iris_uci` (150×4, 1 dup), `digits_uci` (1797×64), `diabetes_efron2004` (442×10).
  - **7 OpenML classification (`Public`):** `diabetes_oml37` (768×8, clearly distinct from `diabetes_efron2004`), `spambase` (4601×57, **394 dups**), `blood-transfusion-service-center` (748×4, **246 dups**), `ilpd` (583×10, **13 dups**), `phoneme` (5404×5, **9 dups**), `qsar-biodeg` (1055×41, **3 dups**), `steel-plates-fault` (1941×27, 7 classes, 0 dups).
  - **5 OpenML regression (`Public` / `CC BY 4.0`):** `autoMpg` (398×7, **6 missing values**, `Public`), `energy_efficiency` (768×9, `CC BY 4.0`), `space_ga` (3107×6, `Public`), `cpu_small` (8192×12, `Public`), `kin8nm` (8192×8, `Public`).
- **Leakage controls:** `GroupKFold(n_splits=5)` + `assert_zero_duplicate_leakage` verified across every fold; `SimpleImputer(strategy="median")` and `StandardScaler` fit strictly inside each training fold.
- **License & metadata note:** OpenML metadata licenses were checked individually (never inferred from host). Eight OpenML entries had blank upstream `citation` strings. OpenML raw ARFFs are cached under `/tmp/amde_ab_datasets` (not committed to Git).

## 2. AB3–AB4: Pre-Registered Cluster Calibration & Tight-Budget VOI Policy Benchmark

Pre-registration frozen before execution in [phase_ab_preregistration.json](../../evidence/phase_ab_preregistration.json). Raw results in [phase_ab_results.json](../../evidence/phase_ab_results.json).

### 2.1 Cluster-Level LODO Calibration (`P(rf_dnone_n32 > logreg_c1.0)`)

- **Verdict:** **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`** (`pre_registered_pass: false`)
- `n_clusters`: **`11`** (below pre-registered floor of `12`)
- `brier_score`: **`0.3000`** (worse than coin flip `0.25`)
- `brier_cluster_bootstrap_ci95` (2000 resamples, seed `2026`): **`[0.2700, 0.3300]`**
- `ece_4bin`: **`0.5455`** (above pre-registered `<= 0.12`)
- **Reliability bins:** `[0.25,0.50]` (`n=5`, mean pred `0.40`, emp freq `1.00`); `[0.50,0.75]` (`n=6`, mean pred `0.50`, emp freq `0.00`).
- **Diagnosis:** Classic LODO anti-correlation on a near-50/50 split (`5` RF wins, `6` LR wins): holding out a win pulls the constant `N-1` base rate down to `0.40`, and holding out a loss pulls it up to `0.50`. A constant unconditioned base rate cannot calibrate heterogeneous datasets.

### 2.2 Phase AA Tie Root Cause & Zero-Leakage Tight-Budget Comparison

- **Phase AA tie root cause:** `budget_ms=45.0` permitted VOI, lowest-cost, and highest-uncertainty to all select cheap `logreg_c0.2` (10 ms) + `logreg_c1.0` (25 ms), tying at `0.0` regret on both target datasets.
- **AB4 tight-budget benchmark (`35%` = `2789.18 ms`, best possible single gain `0.1558` on `phoneme`):**
  - Decision-time inputs used **only** cheap-baseline headroom `1 - logreg_c1_mean` (zero peeking at `rf_dnone_mean`; `is_calibrated=False`). Measured `rf_ms` was used as execution cost (limitation noted).

| Policy | Cost (ms) | Total IG (bits) | Realized Value | Best-Single Regret |
|---|---:|---:|---:|---:|
| `voi_utility_per_cost` | 2449.37 | 0.9679 | 0.0623 | **0.0935** |
| `random` (20-seed mean; seed 42 = 0.1539) | — | — | — | 0.1111 (min `0.0`, max `0.1558`) |
| `highest_uncertainty_first` | 2697.70 | 1.8949 | 0.0351 | 0.1226 |
| `lowest_cost_first` | 2593.24 | 2.1658 | 0.0000 | 0.1558 |
| `no_additional_experiment` | 0.00 | 0.0000 | 0.0000 | 0.1558 |

**Interpretation:** Single-pool VOI beat simple heuristics and the 20-seed random mean, but is classified **`PASS_WITH_LIMITATIONS`** (not universal superiority) due to single 11-dataset pool, uncalibrated heuristic prior, measured cost proxy, and overlapping random min–max range `[0.0, 0.1558]`.

## 3. AB5–AB7: Train-Only Geometry & Nested-LODO 7-Arm Optimizer Selection (13 Tasks)

Seven binary classification datasets (L2 logistic loss) + six regression datasets (standardized Ridge MSE), evaluated with 5-fold `GroupKFold` and strict nested LODO (`ObjectiveAwareSelector` in [optimizer_selector.py](../../src/amde_v8/optimizer_selector.py), train-only diagnostics in [geometry.py](../../src/amde_v8/geometry.py), `uses_heldout=False`, step-0.5 `nonlinearity_ratio`, zero hard-coded dataset names). The 4 multiclass classification datasets (`wine`, `iris`, `digits`, `steel-plates-fault`) were excluded from the binary logistic suite.

### 3.1 Aggregate Summary Across 13 Real Tasks

| Arm | Mean Regret vs Oracle | Max Regret vs Oracle | Negative Transfer vs `sgd_base` (`> +1e-4`) |
|---|---:|---:|---:|
| `oracle_upper_bound` | 0.00000 | 0.00000 | 0 / 13 |
| `best_fixed_inner` (`norm_mom_rms`) | 0.00016 | 0.00126 | 1 / 13 |
| `fixed_norm_mom_rms` | 0.00016 | 0.00126 | 1 / 13 |
| `simple_heuristic` (`nl > 0.01`) | 0.00531 | 0.03075 | 0 / 13 |
| `objective_aware_selector` | **0.00562** | 0.03075 | **0 / 13** |
| `fixed_momentum` | 0.01302 | 0.04227 | — |
| `fixed_sgd` | 0.01350 | 0.04354 | — |

Selector decisions: **`5 SELECTED`**, **`8 NO_SAFE_ADVANTAGE`**, **`0 UNCERTAIN`**.
Oracle best counts: `norm_mom_rms` **6**, `rms_comm_a` **5**, `hybrid_blend_a` **1**, `momentum_0.7` **1**.

### 3.2 Per-Task Results (Never Collapsed Into One Transfer Claim)

| Task | Objective | `nonlinearity_ratio` | Selector Status / Pick | Oracle Best | Regret SGD | Regret `norm_mom_rms` | Regret Selector | NT `norm_mom_rms` |
|---|---|---:|---|---|---:|---:|---:|---|
| `breast_cancer_wisconsin` | logistic | 0.563113 | `SELECTED` / `norm_mom_rms` | `norm_mom_rms` | 0.03345 | 0.00000 | 0.00000 | no |
| `diabetes_oml37` | logistic | 0.106273 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `hybrid_blend_a` | 0.00342 | 0.00049 | 0.00342 | no |
| `spambase` | logistic | 0.433730 | `SELECTED` / `norm_mom_rms` | `rms_comm_a` | 0.04354 | 0.00026 | 0.00026 | no |
| `blood-transfusion-service-center` | logistic | 0.268140 | `SELECTED` / `norm_mom_rms` | `rms_comm_a` | 0.00178 | 0.00004 | 0.00004 | no |
| `ilpd` | logistic | 0.275441 | `SELECTED` / `norm_mom_rms` | `norm_mom_rms` | 0.00051 | 0.00000 | 0.00000 | no |
| `phoneme` | logistic | 0.054550 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `rms_comm_a` | 0.00116 | 0.00002 | 0.00116 | no |
| `qsar-biodeg` | logistic | 0.409697 | `SELECTED` / `norm_mom_rms` | `rms_comm_a` | 0.02346 | 0.00006 | 0.00006 | no |
| `diabetes_efron2004` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `momentum_0.7` | 0.00003 | 0.00126 | 0.00003 | **yes (+0.00123)** |
| `autoMpg` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `norm_mom_rms` | 0.01681 | 0.00000 | 0.01681 | no |
| `energy_efficiency` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `norm_mom_rms` | 0.01342 | 0.00000 | 0.01342 | no |
| `space_ga` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `norm_mom_rms` | 0.03075 | 0.00000 | 0.03075 | no |
| `cpu_small` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `rms_comm_a` | 0.00642 | 0.00001 | 0.00642 | no |
| `kin8nm` | mse | 0.000000 | `NO_SAFE_ADVANTAGE` / `sgd_base` | `norm_mom_rms` | 0.00075 | 0.00000 | 0.00075 | no |

**Key scientific finding:** `ObjectiveAwareSelector` achieved **-58.4%** lower mean regret than `fixed_sgd` (`0.00562` vs `0.01350`, strictly better on 5/13, tied on 8/13, worse on 0/13) and **0/13** negative transfer (avoiding `norm_mom_rms`'s lone regression on `diabetes_efron2004`). However, it **trailed `best_fixed_inner` (`0.00016`) and `simple_heuristic` (`0.00531`)** because `nonlinearity_ratio` is `0.0` for *all* quadratic MSE tasks, conservatively falling back to `sgd_base` even on `autoMpg`, `energy_efficiency`, `space_ga`, `cpu_small`, and `kin8nm` where `norm_mom_rms` strongly outperformed SGD.

## 4. AB8–AB11: Domain Packs, Performance, CI Scope & Independent Verdict Matrix

- **AB8 Domain Packs:** `tabular_ml`, `numerical_optimization`, and `scientific_experimentation` remain **`VALIDATED`** (not promoted to `VERIFIED`/`QUALIFIED`).
- **AB9 Performance:** Full 17-dataset script completed in **`86.81s`** (`peak_rss_mb: 241.63 MB`, `native_rust_core_used: true`). Local `pytest` suite: **`56 passed, 1 skipped` in `7.80s`**.
- **AB10 Distinction:** 3-OS CI verifies software behavior, packaging, wheel checksums, and unit tests; scientific calibration, VOI, transfer, and selector conclusions come strictly from [phase_ab_results.json](../../evidence/phase_ab_results.json) (real datasets, nested LODO).
- **AB11 Acceptance Matrix:** See [phase_ab_acceptance_matrix.json](../../evidence/phase_ab_acceptance_matrix.json) (13 separate verdicts: `4 PASS`, `7 PASS_WITH_LIMITATIONS`, `2 INSUFFICIENT_EVIDENCE`, `0 NO_GO`).
