# AIM V3 — VOI Failure Diagnosis, Source-Boundary Confirmation & Protocol Update

**Diagnosis artifact:** [`evidence/aim_voi_cal_diagnosis_v1.json`](../../evidence/aim_voi_cal_diagnosis_v1.json)
**Inventory & shortfall:** [`evidence/aim_v3_candidate_inventory_and_shortfall.json`](../../evidence/aim_v3_candidate_inventory_and_shortfall.json)
**Preserved V1/V2 evidence (untouched):**
- V1 (47 families): [`evidence/voi_world_model_calibration_v1.json`](../../evidence/voi_world_model_calibration_v1.json)
- V2 (116 raw / 101 strictly deduplicated): [`evidence/voi_world_model_calibration_v2_104plus.json`](../../evidence/voi_world_model_calibration_v2_104plus.json)

> [!IMPORTANT]
> **Historical-only diagnosis (ZERO holdout peeking):** All feature correlations and LOOCV comparisons below ran strictly inside the **`23` historical `CAL` clusters**. No model was tuned against V2 holdout outcomes. VOI remains **`UNCALIBRATED`**.

## 1. Root Cause of V2 VOI Failure (`CAL`-Only Diagnosis, `n = 23`)

| Feature | Mean | Std | Pearson `r` with VOI outcome | Finding |
|---|---:|---:|---:|---|
| **`log_n`** | `2.997` | `0.500` | **`+0.5753`** | **Strongest informative signal** |
| `zero_var_frac` | `0.026` | `0.094` | `+0.2031` | Weak / sparse outlier |
| `base_train_score` | `0.734` | `0.242` | `-0.1930` | Weak |
| `mean_cv_ratio` | `7.693` | `15.812` | `+0.1468` | Heavy-tailed noise (capped at `50.0`) |
| `log_d` | `1.251` | `0.424` | `-0.0508` | Near-zero linear signal |

Additionally, `CAL` task prevalence and gain magnitude diverged substantially (`classification`: `n=15`, `pos_rate=0.467`, `gain_mean=+0.0194`; `regression`: `n=8`, `pos_rate=0.625`, `gain_mean=+0.1909` — `~10×` larger).

## 2. Strict Leave-One-Out CV Comparison Inside `CAL` (`n = 23`)

| Model | LOOCV Brier (lower = better) | LOOCV ECE (5 bins) | Prediction Range |
|---|---:|---:|---|
| `task_stratified_beta_binomial` | `0.28417` | `0.18086` | `[0.4375, 0.6667]` |
| `beta_binomial_prevalence` | `0.27076` | `0.00181` | `[0.5000, 0.5417]` |
| `logreg_5feat_v1_v2` | `0.24984` | `0.16636` | `[0.0375, 0.8745]` |
| `logreg_2feat_log_n_base_tr` | `0.20050` | `0.14687` | `[0.0330, 0.9159]` |
| **`logreg_1feat_log_n`** | **`0.19025`** | **`0.10321`** | `[0.0462, 0.9007]` |

**Conclusion & V3 Hypothesis:** Fitting `5` features (`4` weak/noisy) on `n = 23` clusters overfit and lost on V2 holdout (`0.25382` vs `0.24972`). **Pre-registered hypothesis for future V3:** compare parsimonious `1`-feature `log_n` LogReg vs Beta-Binomial prevalence baseline — **only** after sourcing the missing `56` independent generating families.

## 3. OpenML Catalog Ceiling Confirmed

Direct pagination probe `openml.datasets.list_datasets(offset=10000, size=5000)` returned **`0` active datasets**. The entire `7,495`-dataset active OpenML catalog has been scanned under strict independence rules, leaving:
- **`85`** verified clean brand-new families (`33` clf, `52` reg)
- **`56`** exact shortfall vs the **`141`-family target** (`37` new `CAL` + `104` new untouched `HOLDOUT`, reusing `23` historical `CAL`)

Closing the remaining `56` families requires **non-OpenML verified public repositories** (e.g., direct UCI ML Repository entries, Zenodo/Dryad CC-BY/CC0 tabular scientific benchmarks).

## 4. World Model All-4-Directions Status (Unchanged; All Outliers Retained)

- `CAL_CLF → HOLDOUT_CLF` (`5`-feat, V2 `n=60`): `0.09253` vs mean baseline `0.09466` (marginal win).
- `CAL_REG → HOLDOUT_REG` (`2`-feat clipped `[-0.2, 0.7]`, V2 `n=56`): **`0.21349`** vs `0.22917` (improves over `5`-feat `0.22266`).
- `CAL_CLF → HOLDOUT_REG` (OOD, scale-mixed): `0.20904` vs `0.22230` (do not generalize across incompatible metric scales).
- `CAL_REG → HOLDOUT_CLF` (OOD, `n=8→60`): `0.16875` vs `0.16724` (**negative result — lost to baseline**).
