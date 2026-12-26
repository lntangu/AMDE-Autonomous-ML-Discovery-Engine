# AIM Profile: 47-Cluster Prospective VOI & World Model Calibration Report

**Pre-registration:** [`evidence/voi_calibration_preregistration_v1.json`](../../evidence/voi_calibration_preregistration_v1.json)
**Results artifact:** [`evidence/voi_world_model_calibration_v1.json`](../../evidence/voi_world_model_calibration_v1.json)
**Runner script:** [`scripts/run_voi_world_model_calibration.py`](../../scripts/run_voi_world_model_calibration.py)
**Schema:** `amde-v8-voi-world-model-calibration/1.0.0`

> [!IMPORTANT]
> **Overall status:** `EMPIRICALLY_AUDITED_INITIAL_47_CLUSTERS_STRICT_TARGET_REQUIRES_104_HOLDOUT`.
> Forty-seven independent dataset families (`23` calibration, `24` untouched prospective holdout; `0` failures, `0` overlap) satisfy the initial `>= 42`-cluster empirical audit, **not** the stricter `104`-holdout-cluster target for narrow worst-case binomial confidence bounds.

## 1. Cohort Isolation & Leakage Prevention

- **Generating-family deduplication:** Combines the `35` Phase AC dataset families with `12` distinct OpenML families (`29` credit-approval, `38` sick, `46` splice, `12` mfeat-factors, `32` pendigits, `182` satimage, `188` eucalyptus, `307` vowel, `201` pol, `560` bodyfat, `558` bank32nh, `505` tecator). Explicitly excludes `cpu_act` (related to `cpu_small`), `optdigits` (related to `digits_uci`), and duplicate `mfeat-*` views.
- **Pre-registered split:** `23` `CAL` clusters and `24` untouched `HOLDOUT` clusters (`cohort_overlap = 0`).
- **Train-only meta-features:** `log_n`, `log_d`, `zero_var_frac`, `mean_cv_ratio`, and linear-baseline `base_train_score` — zero test labels enter feature extraction.
- **Zero code duplication:** Uses [`CalibratedPredictor`](../../src/amde_v8/calibration.py) (`fit_oof`, `n_folds=4`, Platt scaling) and [`compute_brier_score`](../../src/amde_v8/voi.py) / [`compute_ece`](../../src/amde_v8/voi.py).
- **Pre-registered binary VOI outcome:**
  - Classification: `accuracy(HGB) - accuracy(LogReg) > 0.01`
  - Regression: `norm_rmse(Ridge) - norm_rmse(HGB) > 0.05`
- **No held-out tuning:** All fits, OOF calibration, and rejection-gate decisions occur strictly inside the `23` `CAL` clusters.

## 2. VOI Prospective Holdout Results (`n = 24` untouched clusters)

| Predictor | Brier Score (lower = better) | ECE (5 bins) | Notes |
|---|---:|---:|---|
| Constant base-rate (`p0 = 0.5217`) | `0.24685` | — | Calibration cohort prevalence |
| Uncalibrated LogReg meta-predictor | **`0.21141`** | `0.11118` | Beats constant baseline (`-0.03544`) |
| `CalibratedPredictor` (OOF Platt, `n=23`) | **`0.21141`** | `0.11118` | **Rejection gate fired** (`REJECTED_WORSENED_BRIER`) |

- **Bootstrap 95% CI on holdout Brier:** `[0.12115, 0.31177]` (half-width `0.09531`).
- **Why calibration was rejected (honest finding):** On the `23` `CAL` clusters, the candidate 4-fold OOF Platt fit yielded Brier `0.227985` vs pre-calibration `0.218880` (`ECE` `0.295481` vs `0.274262`). `CalibratedPredictor` correctly declined to apply a harmful calibration curve rather than overfitting `2` Platt parameters to `23` clusters.
- **Holdout positive rate:** `0.5833` vs calibration prevalence `0.5217`.

## 3. World Model In-Domain vs Out-of-Domain Results

Ridge (`alpha=10.0`) predicting continuous `realized_gain` from the 5 train-only meta-features:

| Transfer Regime | Train → Test (`n`) | World Model RMSE | Train-Mean Baseline RMSE | Beats Baseline? | Abs Residual 95% CI |
|---|---:|---:|---:|---|---|
| **In-domain** `CAL_CLF → HOLDOUT_CLF` | `15 → 16` | **`0.09569`** | `0.10917` | **Yes** | `[0.02823, 0.10071]` |
| **In-domain** `CAL_REG → HOLDOUT_REG` | `8 → 8` | **`0.19721`** | `0.15540` | **No (negative result)** | `[0.12684, 0.23038]` |
| **Out-of-domain** `CAL_CLF → HOLDOUT_REG` | `15 → 8` | `0.09251` | `0.09421` | Marginal (`-0.00170`) | `[0.03844, 0.11275]` |
| **Out-of-domain** `CAL_REG → HOLDOUT_CLF` | `8 → 16` | `0.15800` | `0.16406` | Marginal (`-0.00606`) | `[0.10303, 0.17529]` |

**Negative result & domain-scale caveat:** Regression in-domain prediction **lost** to the constant mean baseline (`0.19721` vs `0.15540`) due to small sample size (`n_train = 8`) and heavy-tailed outlier `openml_201` (`pol`, `gain = +0.6174`). Cross-domain comparisons also mix accuracy deltas (classification) and normalized-RMSE deltas (regression), so cross-domain reliability is **NOT** established.

## 4. Analytical Power Analysis

Formula: $n = \lceil z_{0.975}^2 \cdot p(1-p) / d^2 \rceil$ with worst-case $p = 0.5$:
- Holdout clusters evaluated in this study: **`24`** (`47` total independent families).
- Stricter target (`d = ±0.096` half-width): **`104` holdout clusters**.
- High-precision target (`d = ±0.05` half-width): **`385` holdout clusters**.

## 5. Licensing Caveat

Five sklearn datasets are `BSD-3-Clause`, `openml_43918` is `CC-BY-4.0`, and `openml_44066` is `CC0-1.0`. The remaining OpenML datasets record `licence_field: "Public"` (platform visibility metadata, **not** an SPDX license). Raw OpenML datasets are never committed to Git.
