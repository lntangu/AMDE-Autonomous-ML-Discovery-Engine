# AMDE V8 — Phase AA Real-World Validation, Cross-Domain Transfer & Acceptance Report

**Date:** `2026-12-25`
**Prior Qualified Code Commit:** `f93126e1e646d61d9f5f185cb5ef6164c18a16d0` (CI `51736810198` `5/5` PASS)
**Baseline Bundle:** [`evidence/phase_aa_baseline_bundle.json`](../../evidence/phase_aa_baseline_bundle.json)
**Full Results:** [`evidence/phase_aa_validation_results.json`](../../evidence/phase_aa_validation_results.json)
**Acceptance Matrix:** [`evidence/phase_aa_acceptance_matrix.json`](../../evidence/phase_aa_acceptance_matrix.json)

## 1. Real Datasets & Leakage Audit (AA2 / AA3)

All 5 datasets are peer-reviewed, BSD-3-Clause, zero-PII public datasets shipped via `scikit-learn 1.9.1` (`3,136` real rows total; `0` missing/non-finite values):

| Dataset | Task | Shape | SHA-256 (prefix) | Real Duplicates Caught | 5-Fold `GroupKFold` Leakage Check |
|---|---|---:|---|---:|---|
| `breast_cancer_wisconsin` | classification | `569 × 30` | `25e2eb7b7a8745b1...` | `0` | `PASS (0 overlap)` |
| `wine_uci` | classification | `178 × 13` | `3a28849ef2366c4b...` | `0` | `PASS (0 overlap)` |
| `iris_uci` | classification | `150 × 4` | `aa06b8008ceba42e...` | **`1` (isolated!)** | `PASS (0 overlap)` |
| `digits_uci` | classification | `1797 × 64` | `f6d9e39f37dc45d3...` | `0` | `PASS (0 overlap)` |
| `diabetes_efron2004` | regression | `442 × 10` | `84ec38030d0ff6df...` | `0` | `PASS (0 overlap)` |

## 2. World Model (AA4) & VOI LODO Calibration (AA5)

- **World Model (`AA4`):** `8` real entities, `16` relations, `105/105` events replayed, `consistent: true`, **`deterministic_snapshot_sha256_match: true`**. Real `breast_cancer_wisconsin` `DiscoveryPipeline` (`AA7`): `VERIFIED`, `0.977193` CV accuracy, dummy margin `+0.349775`, `0.0` replay diff.
- **VOI LODO Calibration (`AA5`):** **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`** (`n_domains = 4 < 12` power floor, `0` production field logs).
  - Leave-one-dataset-out `P(rf_dnone_n32 > logreg_c1.0)`: `brier_score = 0.224444` (95% CI `[0.120444, 0.342444]`), `ece_5bin = 0.233333`.
  - Reliability bins show clear cross-dataset miscalibration (`[0.0,0.2]`: pred `0.1333` vs actual `0.6000`; `[0.2,0.4]`: pred `0.2889` vs actual `0.1333`).
  - 5-policy VOI replay (10 seeds): `voi_utility_per_cost`, `lowest_cost_first`, and `highest_uncertainty_first` tied at `0.0` regret vs `random` (`0.0153 [0.0, 0.051]`) and `no_additional_experiment` (`0.9727`).

## 3. Cross-Domain Transfer (AA6 — Mixed / Task-Dependent!)

Frozen Slice 2 IR optimizers transferred **zero-retuning** onto real-world medical training objectives (5-fold `GroupKFold`, 40 steps, held-out validation metrics):

| Optimizer (from Slice 2) | Breast Cancer L2 LogReg `val_loss` (mean) | `val_acc` (mean / max) | Transfer | Diabetes Ridge `val_std_mse` (mean) | Transfer |
|---|---:|---:|---|---:|---|
| `sgd_base` (baseline) | `0.1147` | `0.9684 / 0.9825` | baseline | **`0.5010`** | baseline |
| `momentum_0.7` | `0.1106` (`+0.0041`) | `0.9684 / 0.9825` | `POSITIVE_TRANSFER` | `0.5010` (`0.0`) | `NEGATIVE_TRANSFER` |
| **`norm_mom_rms`** | **`0.0813` (`+0.0334`, `-29.1%` loss)** | **`0.9807 / 1.0000`** | **`POSITIVE_TRANSFER`** | `0.5023` (`-0.0013`) | `NEGATIVE_TRANSFER` |
| **`rms_comm_a`** | **`0.0813` (`+0.0334`, `-29.1%` loss)** | **`0.9807 / 1.0000`** | **`POSITIVE_TRANSFER`** | `0.5028` (`-0.0018`) | `NEGATIVE_TRANSFER` |
| `hybrid_blend_a` | `0.0883` (`+0.0264`) | `0.9825 / 1.0000` | `POSITIVE_TRANSFER` | `0.5024` (`-0.0014`) | `NEGATIVE_TRANSFER` |

- **Ranking Transfer (`6B`):** `{iris, wine}` top rank `logreg_c1.0` matched target oracle on `breast_cancer` (`0.9772`) and was `-0.0011` from oracle `logreg_c0.2` (`0.9694`) on `digits`.
- **Honest verdict:** Cross-domain transfer is **strongly positive on real binary logistic classification loss**, **slightly negative on standardized Ridge MSE** — NOT universally established (`PASS_WITH_LIMITATIONS`).

## 4. Repeated 5-Trial Performance (AA9)

- Fresh standalone `VmRSS` (no heavy ML): **`11.61 MB`** · Peak RSS after 5 real datasets (`sklearn`): `525.84 MB`
- `wm_250_write_ms`: median **`80.43 ms`** (`[74.53, 86.52]`) · `wm_250_replay_ms`: median **`4.87 ms`** (`[4.52, 7.40]`)
- `voi_500_select_ms`: median **`1.73 ms`** (`[1.62, 1.92]`) · `cas_50_verify_ms`: **`3.31 ms`**
- `posix_cancel_latency_ms` (150 ms timer + kill/reap/drain): median **`172.20 ms`** (~`22 ms` actual teardown overhead!)

## 5. Independent Acceptance Matrix (AA10)

| Dimension | Verdict |
|---|---|
| Engineering correctness | `PASS` |
| Real-data validity | `PASS_WITH_LIMITATIONS` |
| VOI calibration | **`INSUFFICIENT_EVIDENCE`** |
| World Model predictive performance | `PASS_WITH_LIMITATIONS` |
| Cross-domain transfer | `PASS_WITH_LIMITATIONS` (task-dependent: positive on BC logreg, slight negative on Diabetes Ridge) |
| Domain Pack maturity (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`) | `PASS_WITH_LIMITATIONS` (all 3 remain `VALIDATED`) |
| Product usability (12-step clean-install CLI) | `PASS` |
| Security | `PASS` |
| Reproducibility | `PASS` |
| Performance | `PASS` |
