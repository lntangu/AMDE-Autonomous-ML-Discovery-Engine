# External AutoML Benchmark v2 — Methodology & Results Report

**Evidence artifact:** [`evidence/external_automl_benchmark_v2.json`](../../evidence/external_automl_benchmark_v2.json)
**Runner script:** [`scripts/run_external_benchmark_v2.py`](../../scripts/run_external_benchmark_v2.py)
**Schema:** `amde-v8-external-automl-benchmark/2.0.0`
**Base commit:** `f9201a313c4b669911fb380e3e8b315a4eb227ee`

> [!IMPORTANT]
> Six tabular datasets (4 classification, 2 regression) with `n = 5` seeds do **not** establish universal superiority over any external AutoML framework. Three requested competitors (`AutoGluon`, `auto-sklearn`, `H2O`) were **not installed** in the benchmark environment and have **no results claimed**.

## 1. Execution Environment & Fairness Controls

- **Platform:** `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`cpu_count = 6`)
- **Python:** `3.14.4`
- **Thread cap per worker:** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`; estimator `n_jobs=2` / `thread_count=2`
- **OpenMP runtime (`libgomp.so.1`):** loaded from bundled `torch/lib/libgomp.so.1` via `LD_LIBRARY_PATH` with **zero host OS modification**
- **Process isolation & hard timeout:** every `(dataset, seed, candidate)` runs in a dedicated subprocess with `start_new_session=True`. On exceeding `hard_process_timeout_s = 10.0s`, the entire process group receives `SIGTERM` (1.0 s grace) followed by `SIGKILL`, and the run is logged as `TIMEOUT`
- **Fit budget (`flaml`):** `time_budget = 6.0s`, `eval_method = "cv"`, `n_splits = 3`, `n_jobs = 2`
- **Seeds & split:** `[11, 22, 33, 44, 55]`, `train_test_split(..., test_size=0.3, random_state=seed)` (stratified for classification)
- **Uncertainty reporting:** mean, median, sample std, and bootstrap 95% CI (`B = 500`, `seed = 42`) over completed (`OK`) runs only. *(Note: the runner module docstring says `B=1000`, while the executed `_bootstrap_ci95` default is `reps=500`; `n = 5` seeds yields coarse CI bounds.)*
- **Measurement boundaries (explicit):**
  - `startup_ms` measures in-worker JSON config + `.npz` load + setup **after** Python interpreter startup and `numpy`/`sklearn.metrics` imports (not cold Python launch).
  - `fit_ms` includes candidate module import (e.g., `lightgbm`, `xgboost`, `catboost`, `flaml`, `sklearn.ensemble`), estimator instantiation, and `.fit()`.
  - `predict_ms` measures `model.predict(Xte)` wall time; `total_ms` is `startup_ms + fit_ms + predict_ms` plus metric/overhead inside the worker.
  - `peak_rss_mb` is `resource.getrusage(RUSAGE_SELF).ru_maxrss / 1024.0`; `cpu_time_s` sums user + system CPU deltas over fit + predict.
  - Fixed-hyperparameter single models (`logistic_regression`, `ridge`, `elastic_net`, `random_forest`, `hist_gradient_boosting`, `lightgbm`, `xgboost`, `catboost`) and `amde_ensemble_lr_rf_et` (classification only) are compared against `flaml`'s 6 s CV search (`total_ms ~ 6.4–7.5 s`), so latency and tuning budgets are **not** matched across single-model baselines and AutoML search.

## 2. Competitor Availability

| Competitor | Version / Status |
|---|---|
| `flaml` | `2.8.0` (measured) |
| `lightgbm` | `4.7.0` (measured; see optional-provider CVE note in security audit) |
| `xgboost` | `2.1.4` (measured) |
| `catboost` | `1.2.10` (measured) |
| `autogluon` | `UNAVAILABLE` — not installed, no result claimed |
| `autosklearn` | `UNAVAILABLE` — not installed, no result claimed |
| `h2o` | `UNAVAILABLE` — not installed, no result claimed |

## 3. Dataset Provenance & Licensing

Raw OpenML datasets are cached externally under `/tmp/amde_openml_cache` and are **not** committed to Git. OpenML's `licence: "Public"` field reflects platform visibility metadata, **not** a verified SPDX license identifier.

| Dataset | Source / ID | Task | Shape (`rows × cols`) | License / Metadata Field | Array SHA-256 (first 16 hex) |
|---|---|---|---:|---|---|
| `openml_31_credit-g` | OpenML `31` | classification | `1000 × 20` | `openml_licence_field: Public` | `21c3c25e765a6c86` |
| `openml_37_diabetes` | OpenML `37` | classification | `768 × 8` | `openml_licence_field: Public` | `193eceed7fa7e7b5` |
| `openml_1464_blood-transfusion-service-center` | OpenML `1464` | classification | `748 × 4` | `openml_licence_field: Public` | `d3b1926aaf688d7b` |
| `openml_1489_phoneme` | OpenML `1489` | classification | `5404 × 5` | `openml_licence_field: Public` | `1c4db757a359227b` |
| `openml_189_kin8nm` | OpenML `189` | regression | `8192 × 8` | `openml_licence_field: Public` | `62724b272be0bfde` |
| `sklearn_diabetes_efron2004` | scikit-learn | regression | `442 × 10` | `BSD-3-Clause` | `84ec38030d0ff6df` |

*(Full 64-hex SHA-256 digests are recorded in [`evidence/external_automl_benchmark_v2.json`](../../evidence/external_automl_benchmark_v2.json).)*

## 4. Results Summary (`240` isolated subprocess runs)

Across all 6 datasets × 5 seeds × 8 candidates (`240` total runs), **every non-FLAML candidate completed `5/5` (`0` timeouts, `0` crashes)**. `flaml` completed `5/5` on 5 datasets and hit the hard `10.0s` process-group timeout **`4/5` times on `openml_189_kin8nm`**.

### 4.1 Classification (Accuracy higher = better; secondary = macro-F1)

#### `openml_31_credit-g` (`1000 × 20`)
| Candidate | ok / to / cr | Accuracy (mean ± std) | 95% CI | Macro-F1 | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` | 5 / 0 / 0 | 0.76000 ± 0.02369 | [0.74267, 0.77600] | 0.69299 | 208.08 | 203.31 | 2.45 | 256.01 | 0.2525 |
| `catboost` | 5 / 0 / 0 | 0.75800 ± 0.01017 | [0.75067, 0.76667] | 0.68711 | 292.53 | 289.28 | 1.12 | 256.01 | 0.2896 |
| `random_forest` | 5 / 0 / 0 | 0.75467 ± 0.01464 | [0.74600, 0.76800] | 0.68044 | 391.62 | 341.90 | 47.50 | 256.01 | 0.4212 |
| `amde_ensemble_lr_rf_et` | 5 / 0 / 0 | 0.75333 ± 0.01491 | [0.74067, 0.76400] | 0.67477 | 564.45 | 477.29 | 85.15 | 256.01 | 0.7333 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 0.75333 ± 0.01616 | [0.74267, 0.76800] | 0.68470 | 356.52 | 351.77 | 2.84 | 256.01 | 0.5393 |
| `xgboost` | 5 / 0 / 0 | 0.74600 ± 0.01535 | [0.73533, 0.75933] | 0.67948 | 958.62 | 954.91 | 1.47 | 291.85 | 0.3163 |
| `logistic_regression` | 5 / 0 / 0 | 0.74400 ± 0.01479 | [0.73333, 0.75667] | 0.67774 | 148.36 | 145.50 | 0.83 | 256.01 | 0.1394 |
| `flaml` | 5 / 0 / 0 | 0.72067 ± 0.03353 | [0.70267, 0.75133] | 0.51097 | 6461.82 | 6431.49 | 14.44 | 346.16 | 7.3127 |

#### `openml_37_diabetes` (`768 × 8`)
| Candidate | ok / to / cr | Accuracy (mean ± std) | 95% CI | Macro-F1 | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flaml` | 5 / 0 / 0 | 0.76883 ± 0.02993 | [0.74545, 0.79307] | 0.72428 | 6371.68 | 6354.92 | 13.86 | 344.73 | 7.1388 |
| `catboost` | 5 / 0 / 0 | 0.76710 ± 0.03455 | [0.73766, 0.79307] | 0.73310 | 275.55 | 272.80 | 1.21 | 256.01 | 0.2585 |
| `amde_ensemble_lr_rf_et` | 5 / 0 / 0 | 0.76623 ± 0.04186 | [0.73247, 0.79740] | 0.73080 | 553.35 | 474.07 | 74.53 | 256.01 | 0.7049 |
| `random_forest` | 5 / 0 / 0 | 0.76537 ± 0.03853 | [0.73593, 0.79740] | 0.73212 | 374.48 | 336.65 | 36.08 | 256.01 | 0.4020 |
| `logistic_regression` | 5 / 0 / 0 | 0.75844 ± 0.03653 | [0.72641, 0.78442] | 0.72275 | 145.42 | 142.92 | 0.73 | 256.01 | 0.1367 |
| `lightgbm` | 5 / 0 / 0 | 0.75411 ± 0.03143 | [0.73160, 0.77836] | 0.72212 | 188.94 | 184.98 | 2.20 | 256.01 | 0.2057 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 0.73420 ± 0.03744 | [0.70649, 0.76190] | 0.70336 | 322.56 | 318.27 | 2.36 | 256.01 | 0.4639 |
| `xgboost` | 5 / 0 / 0 | 0.73160 ± 0.04296 | [0.69957, 0.76364] | 0.70146 | 962.54 | 959.30 | 1.42 | 292.04 | 0.3316 |

#### `openml_1464_blood-transfusion-service-center` (`748 × 4`)
| Candidate | ok / to / cr | Accuracy (mean ± std) | 95% CI | Macro-F1 | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `catboost` | 5 / 0 / 0 | 0.79022 ± 0.00964 | [0.78311, 0.79733] | 0.64828 | 264.99 | 262.35 | 0.94 | 256.01 | 0.2059 |
| `logistic_regression` | 5 / 0 / 0 | 0.76978 ± 0.00580 | [0.76533, 0.77422] | 0.53905 | 146.51 | 143.94 | 0.77 | 256.01 | 0.1369 |
| `flaml` | 5 / 0 / 0 | 0.76711 ± 0.01355 | [0.76000, 0.77867] | 0.51373 | 6396.02 | 6380.83 | 13.88 | 341.51 | 5.9386 |
| `amde_ensemble_lr_rf_et` | 5 / 0 / 0 | 0.75911 ± 0.02502 | [0.74044, 0.77956] | 0.61539 | 555.73 | 477.79 | 75.18 | 256.01 | 0.6928 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 0.75378 ± 0.01953 | [0.73867, 0.76889] | 0.61399 | 299.78 | 295.70 | 2.31 | 256.01 | 0.4238 |
| `xgboost` | 5 / 0 / 0 | 0.75378 ± 0.02168 | [0.73778, 0.77067] | 0.61305 | 915.48 | 912.52 | 1.33 | 291.32 | 0.2733 |
| `lightgbm` | 5 / 0 / 0 | 0.75200 ± 0.02561 | [0.73244, 0.77333] | 0.60941 | 189.06 | 184.68 | 2.15 | 256.01 | 0.2020 |
| `random_forest` | 5 / 0 / 0 | 0.74578 ± 0.01704 | [0.73333, 0.76000] | 0.60259 | 361.43 | 323.62 | 36.11 | 256.01 | 0.3803 |

#### `openml_1489_phoneme` (`5404 × 5`)
| Candidate | ok / to / cr | Accuracy (mean ± std) | 95% CI | Macro-F1 | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` | 5 / 0 / 0 | 0.90555 ± 0.00745 | [0.89938, 0.91011] | 0.88514 | 533.11 | 495.52 | 35.92 | 256.14 | 0.7421 |
| `flaml` | 5 / 0 / 0 | 0.89975 ± 0.01213 | [0.89137, 0.91023] | 0.87858 | 6677.25 | 6642.33 | 17.49 | 350.94 | 10.2049 |
| `amde_ensemble_lr_rf_et` | 5 / 0 / 0 | 0.89963 ± 0.00954 | [0.89223, 0.90666] | 0.87643 | 777.29 | 679.63 | 74.16 | 256.14 | 1.1640 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 0.88977 ± 0.00829 | [0.88335, 0.89630] | 0.86710 | 410.59 | 402.21 | 6.47 | 256.14 | 0.6456 |
| `xgboost` | 5 / 0 / 0 | 0.88853 ± 0.00821 | [0.88237, 0.89470] | 0.86545 | 749.49 | 744.40 | 2.38 | 293.22 | 0.3487 |
| `lightgbm` | 5 / 0 / 0 | 0.88779 ± 0.00558 | [0.88385, 0.89223] | 0.86460 | 233.50 | 225.22 | 5.39 | 256.14 | 0.2844 |
| `catboost` | 5 / 0 / 0 | 0.87744 ± 0.00529 | [0.87386, 0.88224] | 0.85088 | 333.86 | 329.47 | 2.11 | 256.14 | 0.3545 |
| `logistic_regression` | 5 / 0 / 0 | 0.74945 ± 0.00442 | [0.74636, 0.75376] | 0.67662 | 148.67 | 145.67 | 0.80 | 256.14 | 0.1382 |

### 4.2 Regression (RMSE lower = better; secondary = R²)

#### `openml_189_kin8nm` (`8192 × 8`)
| Candidate | ok / to / cr | RMSE (mean ± std) | 95% CI | R² | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flaml`\* | **1 / 4 / 0** | 0.10660 ± 0.00000 | [0.10660, 0.10660] | 0.84273 | 7459.61 | 7454.83 | 2.02 | 357.77 | 12.6592 |
| `catboost` | 5 / 0 / 0 | 0.11936 ± 0.00310 | [0.11709, 0.12201] | 0.79704 | 357.36 | 352.81 | 1.76 | 256.14 | 0.4140 |
| `xgboost` | 5 / 0 / 0 | 0.12803 ± 0.00219 | [0.12632, 0.12962] | 0.76667 | 1020.88 | 1015.37 | 2.84 | 295.15 | 0.4924 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 0.13073 ± 0.00144 | [0.12960, 0.13168] | 0.75675 | 469.19 | 454.67 | 8.62 | 256.14 | 0.7442 |
| `lightgbm` | 5 / 0 / 0 | 0.13789 ± 0.00163 | [0.13660, 0.13922] | 0.72929 | 249.81 | 239.38 | 7.54 | 256.14 | 0.3234 |
| `random_forest` | 5 / 0 / 0 | 0.14294 ± 0.00264 | [0.14076, 0.14490] | 0.70909 | 1353.30 | 1314.50 | 35.86 | 256.14 | 2.4939 |
| `ridge` | 5 / 0 / 0 | 0.20240 ± 0.00172 | [0.20105, 0.20375] | 0.41688 | 143.84 | 140.27 | 0.70 | 256.14 | 0.1345 |
| `elastic_net` | 5 / 0 / 0 | 0.22952 ± 0.00227 | [0.22783, 0.23149] | 0.25048 | 144.62 | 140.80 | 0.87 | 256.14 | 0.1353 |

*\*`flaml` hit `hard_process_timeout_exceeded_10.0s` on 4 of 5 seeds; the RMSE row reflects only `n = 1` completed run and cannot be directly compared against `5/5` completions without accounting for timeout rate.*

#### `sklearn_diabetes_efron2004` (`442 × 10`)
| Candidate | ok / to / cr | RMSE (mean ± std) | 95% CI | R² | Total med (ms) | Fit med (ms) | Predict med (ms) | Peak RSS med (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `elastic_net` | 5 / 0 / 0 | 53.95622 ± 2.19638 | [52.29353, 55.52558] | 0.51497 | 142.32 | 139.98 | 0.59 | 257.01 | 0.1328 |
| `ridge` | 5 / 0 / 0 | 54.02184 ± 2.16527 | [52.18199, 55.53580] | 0.51336 | 143.61 | 141.23 | 0.60 | 257.01 | 0.1338 |
| `flaml` | 5 / 0 / 0 | 55.03454 ± 2.11852 | [53.48804, 56.68608] | 0.49527 | 6388.91 | 6385.75 | 1.18 | 340.34 | 6.7370 |
| `lightgbm` | 5 / 0 / 0 | 57.34600 ± 2.34953 | [55.87569, 59.30607] | 0.45134 | 176.04 | 172.55 | 1.40 | 257.01 | 0.1848 |
| `random_forest` | 5 / 0 / 0 | 57.62374 ± 1.97029 | [56.27837, 59.25812] | 0.44620 | 300.81 | 263.58 | 36.61 | 257.01 | 0.3504 |
| `hist_gradient_boosting` | 5 / 0 / 0 | 58.38282 ± 1.98819 | [56.82880, 59.88878] | 0.43086 | 251.71 | 247.88 | 1.98 | 257.01 | 0.3318 |
| `catboost` | 5 / 0 / 0 | 59.61338 ± 3.68826 | [56.79054, 62.47131] | 0.40521 | 288.86 | 286.01 | 1.04 | 257.01 | 0.2674 |
| `xgboost` | 5 / 0 / 0 | 62.76037 ± 1.96247 | [61.63011, 64.45332] | 0.34320 | 950.00 | 946.19 | 1.11 | 292.13 | 0.3398 |

## 5. Key Takeaways & Limitations

1. **No universal winner:** `lightgbm` leads `credit-g`, `flaml` leads `diabetes` (within overlapping 95% CIs vs `catboost`/`amde_ensemble_lr_rf_et`/`random_forest`), `catboost` leads `blood-transfusion`, `random_forest` leads `phoneme`, `catboost` leads `kin8nm` among `5/5`-completing candidates, and linear `elastic_net`/`ridge` lead `sklearn_diabetes_efron2004`.
2. **Hard timeout enforcement matters:** On `openml_189_kin8nm` (`8192 × 8`), `flaml`'s cooperative `time_budget = 6.0s` overran `10.0s` on `4/5` seeds and was forcibly terminated via process-group `SIGTERM`/`SIGKILL`.
3. **AMDE ensemble coverage gap:** `amde_ensemble_lr_rf_et` was evaluated on classification only; regression ensembles and full AMDE Classic pipeline search were not benchmarked here.
4. **Missing heavyweight competitors:** `AutoGluon`, `auto-sklearn`, and `H2O` require isolated container/environment provisioning before any comparison can be claimed.
5. **Small corpus & seed count:** `6` datasets and `5` seeds are insufficient for formal statistical ranking across domains (see `amde-scientific-benchmark-audit` power guidance `n >= 12` independent datasets).
6. **Optional-provider hygiene:** `lightgbm==4.7.0` carries upstream advisory `CVE-2026-92786` (no fix published; triggered by crafted text model files / SHAP `pred_contrib`), which this benchmark does not invoke (fresh in-memory array fits only).
