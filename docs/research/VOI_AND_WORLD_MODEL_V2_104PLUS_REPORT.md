# AIM Profile: Prospective 116-Holdout (101 Strictly Deduplicated) VOI & World Model Study v2

**Pre-registration:** [`evidence/voi_calibration_preregistration_v2.json`](../../evidence/voi_calibration_preregistration_v2.json)
**Results artifact:** [`evidence/voi_world_model_calibration_v2_104plus.json`](../../evidence/voi_world_model_calibration_v2_104plus.json)
**Runner script:** [`scripts/run_voi_world_model_v2_104plus.py`](../../scripts/run_voi_world_model_v2_104plus.py)
**Preserved v1 baseline:** [`evidence/voi_world_model_calibration_v1.json`](../../evidence/voi_world_model_calibration_v1.json) (47 clusters, untouched)

> [!WARNING]
> **Critical negative result:** On `116` untouched holdout datasets (`92` newly collected + `24` v1 holdout, `0` failed, `0` overlap with `23` `CAL`), the 5-feature LogReg VOI meta-predictor fitted on `23` `CAL` clusters **lost to the constant base-rate baseline** (`Brier = 0.25382` vs `0.24972`; **`0.26489` vs `0.25047`** on the `92` strictly new prospective datasets). **VOI remains `UNCALIBRATED` and must NOT be claimed reliable for prospective generalization.**

## 1. Cohort & Post-Hoc Family-Deduplication Audit

- **Calibration cohort (frozen from v1):** `23` clusters (`15` classification, `8` regression). Zero refitting against holdout.
- **Raw prospective holdout:** `116` datasets (`24` v1 + `92` newly evaluated from OpenML suites `99`/`353`/`269`/`336`/`337` and curated active OpenML datasets; zero synthetic generators; `cohort_overlap = 0`).
- **Strict residual shared-family audit (reported transparently):** Post-collection inspection flagged `15` suspected shared-family rows missed by simple root-prefix filtering:
  - `openml_1510` (`wdbc`) vs `sklearn_breast_cancer_wisconsin` (`CAL`)
  - `openml_294` (`satellite_image`) vs `openml_182` (`satimage`, `HOLDOUT`)
  - `openml_561` (`cpu`) and `openml_230` (`machine_cpu`) vs `openml_227` (`cpu_small`, `CAL`)
  - `openml_44989` (`kings_county`) vs `openml_44066` (`house_sales`, `HOLDOUT`)
  - `7` additional NASA MDP software-defect datasets (`openml_1049/1050/1053/1056/1065/1067/1068`) vs v1 `openml_1063` (`kc2`)
  - `3` additional ordinal-evaluation datasets (`openml_1028/1029/1030`) vs `openml_1027` (`ESL`)
- **Strictly deduplicated holdout count:** **`101` independent families** (`77` new + `24` v1) — **3 short** of the strict `104` count once shared families are rigorously removed. Neither `101` nor `116` attains the `385`-sample target for `±0.05` worst-case binomial CI half-width.

## 2. VOI Prospective Holdout Results (Negative Result Preserved)

| Evaluation Subset | `n` | Constant Base-Rate Brier (`p0=0.5217`) | LogReg Brier | `CalibratedPredictor` Brier | 95% CI | ECE (5 bins) | Beats Constant? |
|---|---:|---:|---:|---:|---:|---:|---|
| All holdout (`24` v1 + `92` new) | `116` | **`0.24972`** | `0.25382` | `0.25382` (`REJECTED_WORSENED_BRIER`) | `[0.20896, 0.30294]` | `0.15147` | **No** |
| New prospective only | `92` | **`0.25047`** | — | `0.26489` | — | `0.16859` | **No** |

**Interpretation:** The earlier apparent advantage on `n = 24` (`0.21141` vs `0.24685`) did **not** generalize to the broader `116`-dataset prospective corpus. Training a 5-feature meta-predictor on only `23` datasets is insufficient to beat prevalence under broad domain shift. `CalibratedPredictor` correctly declined to apply an overfit Platt curve (`REJECTED_WORSENED_BRIER`).

## 3. World Model In-Domain vs Out-of-Domain (All Outliers Retained)

No outliers were removed (retaining `openml_201` `pol` `gain = +0.6174` in `CAL` and extreme high-gain/negative-gain tasks in `HOLDOUT`):

| Regime / Variant | Train → Test (`n`) | WM RMSE | Mean-Baseline RMSE | Beats Baseline? | Abs Residual 95% CI |
|---|---:|---:|---:|---|---|
| `CAL_CLF → ALL_HOLDOUT_CLF` (`5`-feat) | `15 → 60` | **`0.09253`** | `0.09466` | Yes (`-0.00213`) | `[0.03980, 0.07719]` |
| `CAL_REG → ALL_HOLDOUT_REG` (`5`-feat v1) | `8 → 56` | `0.22266` | `0.22917` | Yes (`-0.00651`) | `[0.16355, 0.22309]` |
| **`CAL_REG → ALL_HOLDOUT_REG` (`2`-feat clipped `[-0.2, 0.7]`)** | `8 → 56` | **`0.21349`** | `0.22917` | **Yes (`-0.01568`)** | `[0.14926, 0.21107]` |
| `CAL_CLF → ALL_HOLDOUT_REG` (`5`-feat, OOD) | `15 → 56` | `0.20904` | `0.22230` | Yes (scale-mixed) | `[0.10208, 0.18794]` |
| `CAL_REG → ALL_HOLDOUT_CLF` (`5`-feat, OOD) | `8 → 60` | `0.16875` | `0.16724` | **No (negative result)** | `[0.13464, 0.17031]` |

**Key finding on `REG → REG`:** Reducing overfitting from `5` features (`p/n = 0.625`) to the pre-registered parsimonious `2`-feature clipped model (`log_n`, `base_train_score`, clipped `[-0.2, 0.7]`) improved regression RMSE from `0.22266` to **`0.21349`** (beating the `0.22917` mean baseline by `-0.01568`) without discarding any outliers. However, `n_train = 8` remains far too small for general `REG` qualification, and cross-domain `REG → CLF` lost to baseline.

## 4. Next Requirement Before Qualifying VOI or World Model

- Expand the **calibration cohort itself** from `23` to `>= 60` strictly deduplicated independent families (using separate train/cal/holdout generating-family splits, leaving `>= 104` strictly deduplicated holdout families untouched).
- Keep VOI and World Model regression explicitly flagged as **not prospectively calibrated** in the qualification matrix.
