# External AutoML Benchmark v3 — Methodology & Results Report

**Evidence artifact:** [`evidence/external_automl_benchmark_v3.json`](../../evidence/external_automl_benchmark_v3.json)
**Runner script:** [`scripts/run_external_benchmark_v3.py`](../../scripts/run_external_benchmark_v3.py)
**Schema:** `amde-v8-external-automl-benchmark/3.0.0`
**Base commit:** `70d4ef01a51c775173c9e1f3a1fab0d3048d0436`

> [!IMPORTANT]
> Fifteen tabular datasets (`5` binary classification, `5` multiclass classification, `5` regression; `n = 5` seeds, **`700` isolated subprocess runs**) do **not** establish universal superiority over any external AutoML framework. Two requested competitors (`auto-sklearn`, `H2O`) were **unavailable** and have **no results claimed**. Notice that `amde_classic_ensemble` achieved the best mean rank on classification (`2.2`) while **`autogluon_tabular` `1.6.4`** led regression (`2.4`); our unweighted `VotingRegressor(Ridge, RF, ET, HGB)` lagged on nonlinear regression (`6.0`) because `Ridge` pulled down predictions on datasets such as `kin8nm`.

## 1. Execution Protocol & Fairness Controls

- **Platform:** `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`cpu_count = 6`, `parallel_workers = 2`)
- **Python:** `3.14.4` (isolated AutoGluon env: `/tmp/amde_ag_env/bin/python`, Python 3.12 with `lightgbm 4.7.0`, `xgboost 3.5.0`, `catboost 1.2.10`)
- **Thread cap per worker:** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`
- **OpenMP runtime (`libgomp.so.1`):** bundled torch/lib/libgomp.so.1 via LD_LIBRARY_PATH (zero host OS modification)
- **Hard process-group limits:** wall-clock **`15.0s`** (`SIGTERM` → `SIGKILL`), active `/proc` `VmRSS` ceiling **`2560.0 MB`** (`0.4s` poll)
- **AutoML fit budget (`flaml`, `autogluon_tabular`):** `4.0s` (`2` CPUs)
- **Seeds & uncertainty:** `[11, 22, 33, 44, 55]`, `test_size = 0.3` (stratified for classification), bootstrap 95% CI (`B = 1000`, `seed = 42`)
- **Measurement boundaries:** `startup_ms` measures in-worker setup post-interpreter launch; `fit_ms` includes candidate module import + fit. Fixed single-model baselines and `amde_classic_ensemble` use fixed hyperparameters (much shorter latency than `4s` AutoML search).
- **Competitor versions:** `autogluon.tabular=1.6.4`, `catboost=1.2.10`, `flaml=2.8.0`, `lightgbm=4.7.0`, `xgboost=2.1.4`.
- **Unavailable competitors:** `autosklearn` (Not installed in Python 3.14/3.12 env (legacy dependency constraints)); `h2o` (Java runtime (JRE) missing on host; isolated container not provisioned).

## 2. Aggregate Summary (`700` Runs)

- **Total runs:** `700` | **Timeouts (`>15.0s`):** **`14`** | **OOM kills (`>2560.0 MB`):** `0` | **Crashes:** `0`

### Wins (`5/5` completed runs only)
| Candidate | Outright Wins (of 15) |
|---|---:|
| `amde_classic_ensemble` | 5 |
| `autogluon_tabular` | 2 |
| `catboost` | 1 |
| `elastic_net` | 1 |
| `flaml` | 1 |
| `hist_gradient_boosting` | 1 |
| `lightgbm` | 1 |
| `logistic_regression` | 1 |
| `random_forest` | 1 |
| `xgboost` | 1 |

### Mean Rank (lower = better, across datasets with `5/5` completions)
| Candidate | Classification (10 datasets) | Regression (5 datasets) |
|---|---:|---:|
| `amde_classic_ensemble` | 2.2 | 6.0 |
| `autogluon_tabular` | 4.7 | 2.4 |
| `catboost` | 4.3 | 5.6 |
| `elastic_net` | — | 8.2 |
| `flaml` | 5.333 | 3.2 |
| `hist_gradient_boosting` | 5.4 | 5.0 |
| `lightgbm` | 5.4 | 6.0 |
| `logistic_regression` | 4.7 | — |
| `random_forest` | 4.6 | 6.2 |
| `ridge` | — | 7.6 |
| `xgboost` | 6.9 | 4.8 |

## 3. Non-OK Run Breakdown

| Dataset | Candidate | ok | timeout | oom | crash |
|---|---|---:|---:|---:|---:|
| `sklearn_iris_uci` | `flaml` | 1 | 4 | 0 | 0 |
| `sklearn_wine_uci` | `flaml` | 2 | 3 | 0 | 0 |
| `sklearn_digits_uci` | `flaml` | 1 | 4 | 0 | 0 |
| `openml_40984_segment` | `flaml` | 2 | 3 | 0 | 0 |

## 4. Dataset Provenance & Per-Dataset Winners

Raw OpenML datasets are cached externally under `/tmp/amde_openml_cache` and are **not** committed to Git. OpenML `licence: "Public"` reflects platform visibility metadata, **not** an SPDX license identifier.

| Dataset | Task | Shape | License Status | SHA-256 (16 hex) | Winner (`5/5` OK) |
|---|---|---:|---|---|---|
| `sklearn_breast_cancer_wisconsin` | `binary_classification` | `569×30` | `BSD-3-Clause` | `25e2eb7b7a8745b1` | `amde_classic_ensemble` |
| `sklearn_iris_uci` | `multiclass_classification` | `150×4` | `BSD-3-Clause` | `aa06b8008ceba42e` | `amde_classic_ensemble` |
| `sklearn_wine_uci` | `multiclass_classification` | `178×13` | `BSD-3-Clause` | `3a28849ef2366c4b` | `amde_classic_ensemble` |
| `sklearn_digits_uci` | `multiclass_classification` | `1797×64` | `BSD-3-Clause` | `f6d9e39f37dc45d3` | `amde_classic_ensemble` |
| `sklearn_diabetes_efron2004` | `regression` | `442×10` | `BSD-3-Clause` | `84ec38030d0ff6df` | `elastic_net` |
| `openml_31_credit-g` | `binary_classification` | `1000×20` | `openml_public_metadata_not_spdx` | `21c3c25e765a6c86` | `lightgbm` |
| `openml_37_diabetes` | `binary_classification` | `768×8` | `openml_public_metadata_not_spdx` | `193eceed7fa7e7b5` | `flaml` |
| `openml_1464_blood-transfusion-service-center` | `binary_classification` | `748×4` | `openml_public_metadata_not_spdx` | `d3b1926aaf688d7b` | `catboost` |
| `openml_1489_phoneme` | `binary_classification` | `5404×5` | `openml_public_metadata_not_spdx` | `1c4db757a359227b` | `random_forest` |
| `openml_54_vehicle` | `multiclass_classification` | `846×18` | `openml_public_metadata_not_spdx` | `9359fe7b94ad9b1c` | `logistic_regression` |
| `openml_40984_segment` | `multiclass_classification` | `2310×16` | `openml_public_metadata_not_spdx` | `972b76e4ce266f5a` | `amde_classic_ensemble` |
| `openml_43918_energy_efficiency` | `regression` | `768×8` | `CC-BY-4.0` | `e4e5aa01d223560a` | `xgboost` |
| `openml_507_space_ga` | `regression` | `3107×6` | `openml_public_metadata_not_spdx` | `54eb588431923ecf` | `hist_gradient_boosting` |
| `openml_189_kin8nm` | `regression` | `8192×8` | `openml_public_metadata_not_spdx` | `62724b272be0bfde` | `autogluon_tabular` |
| `openml_223_stock` | `regression` | `950×9` | `openml_public_metadata_not_spdx` | `eec2cd5b1f851873` | `autogluon_tabular` |

## 5. Detailed Per-Dataset Results

### `sklearn_breast_cancer_wisconsin` (`binary_classification`, `569×30`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_classic_ensemble` | 5/0/0/0 | 0.96491 ± 0.01491 | [0.95205, 0.97544] | 0.96229 | 0.11010 | 591.09 | 442.28 | 272.88 | 0.7217 |
| `logistic_regression` | 5/0/0/0 | 0.96257 ± 0.01877 | [0.94737, 0.97778] | 0.95984 | 0.09950 | 157.54 | 153.57 | 272.88 | 0.1549 |
| `random_forest` | 5/0/0/0 | 0.96140 ± 0.01468 | [0.95088, 0.97427] | 0.95863 | 0.17935 | 406.20 | 329.44 | 272.88 | 0.4094 |
| `catboost` | 5/0/0/0 | 0.95789 ± 0.01334 | [0.94854, 0.96959] | 0.95489 | 0.11514 | 545.42 | 540.37 | 272.88 | 0.8217 |
| `xgboost` | 5/0/0/0 | 0.95789 ± 0.01913 | [0.94269, 0.97193] | 0.95489 | 0.13470 | 497.73 | 493.75 | 294.29 | 0.3756 |
| `autogluon_tabular` | 5/0/0/0 | 0.95672 ± 0.01468 | [0.94503, 0.96725] | 0.95317 | 0.19965 | 4796.84 | 4771.22 | 286.20 | 5.8511 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.95672 ± 0.01966 | [0.94035, 0.96959] | 0.95353 | 0.15324 | 396.62 | 389.61 | 272.88 | 0.5721 |
| `lightgbm` | 5/0/0/0 | 0.95556 ± 0.01783 | [0.94152, 0.96842] | 0.95221 | 0.13290 | 221.38 | 214.85 | 272.88 | 0.2733 |
| `flaml` | 5/0/0/0 | 0.95322 ± 0.01491 | [0.94035, 0.96374] | 0.94973 | 0.15867 | 6612.77 | 6587.26 | 368.22 | 9.1772 |

### `sklearn_iris_uci` (`multiclass_classification`, `150×4`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flaml` | 1/4/0/0 | 0.97778 ± 0.00000 | [0.97778, 0.97778] | 0.97775 | 0.11675 | 4808.40 | 4789.31 | 355.97 | 5.1568 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.96444 ± 0.02534 | [0.94667, 0.98667] | 0.96438 | 0.10375 | 659.37 | 508.53 | 273.17 | 0.7597 |
| `logistic_regression` | 5/0/0/0 | 0.96444 ± 0.02534 | [0.94667, 0.98667] | 0.96435 | 0.14410 | 160.36 | 156.64 | 273.17 | 0.1555 |
| `autogluon_tabular` | 5/0/0/0 | 0.96000 ± 0.02434 | [0.94222, 0.97778] | 0.95997 | 0.95383 | 4954.66 | 4939.08 | 368.18 | 5.2571 |
| `catboost` | 5/0/0/0 | 0.96000 ± 0.01859 | [0.94667, 0.97333] | 0.95994 | 0.12641 | 230.91 | 227.79 | 273.17 | 0.2189 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.96000 ± 0.01859 | [0.94667, 0.97333] | 0.95994 | 0.24380 | 340.96 | 331.35 | 273.17 | 0.4614 |
| `lightgbm` | 5/0/0/0 | 0.96000 ± 0.01859 | [0.94667, 0.97333] | 0.95994 | 0.16406 | 211.09 | 205.82 | 273.17 | 0.2292 |
| `random_forest` | 5/0/0/0 | 0.96000 ± 0.02897 | [0.93778, 0.98667] | 0.95985 | 0.09534 | 395.50 | 320.94 | 273.17 | 0.3806 |
| `xgboost` | 5/0/0/0 | 0.94667 ± 0.01217 | [0.93778, 0.95556] | 0.94641 | 0.23774 | 455.89 | 452.34 | 292.52 | 0.3244 |

### `sklearn_wine_uci` (`multiclass_classification`, `178×13`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_classic_ensemble` | 5/0/0/0 | 0.98518 ± 0.01549 | [0.97407, 0.99630] | 0.98583 | 0.12276 | 624.43 | 472.73 | 273.30 | 0.7156 |
| `catboost` | 5/0/0/0 | 0.98148 ± 0.01852 | [0.96667, 0.99630] | 0.98197 | 0.10039 | 335.47 | 331.81 | 273.30 | 0.4138 |
| `logistic_regression` | 5/0/0/0 | 0.97407 ± 0.01656 | [0.96296, 0.98889] | 0.97375 | 0.07460 | 168.26 | 164.59 | 273.30 | 0.1638 |
| `random_forest` | 5/0/0/0 | 0.97407 ± 0.02485 | [0.95556, 0.99259] | 0.97503 | 0.15549 | 425.07 | 351.37 | 273.30 | 0.4146 |
| `flaml` | 2/3/0/0 | 0.96296 ± 0.00000 | [0.96296, 0.96296] | 0.96441 | 0.12610 | 5626.70 | 5609.64 | 356.06 | 7.5328 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.96296 ± 0.03465 | [0.93333, 0.98519] | 0.96355 | 0.11770 | 335.38 | 324.94 | 273.30 | 0.4646 |
| `lightgbm` | 5/0/0/0 | 0.96296 ± 0.03704 | [0.93333, 0.98889] | 0.96355 | 0.09747 | 201.35 | 196.20 | 273.30 | 0.2154 |
| `xgboost` | 5/0/0/0 | 0.95556 ± 0.02111 | [0.94074, 0.97037] | 0.95656 | 0.10971 | 462.90 | 459.23 | 292.57 | 0.3415 |
| `autogluon_tabular` | 5/0/0/0 | 0.93704 ± 0.04460 | [0.90370, 0.97037] | 0.93794 | 0.55487 | 4760.11 | 4750.09 | 288.95 | 5.6187 |

### `sklearn_digits_uci` (`multiclass_classification`, `1797×64`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_classic_ensemble` | 5/0/0/0 | 0.97667 ± 0.00534 | [0.97259, 0.98074] | 0.97670 | 0.22344 | 862.23 | 674.12 | 274.42 | 1.2454 |
| `autogluon_tabular` | 5/0/0/0 | 0.97444 ± 0.00779 | [0.96741, 0.97926] | 0.97443 | 0.08921 | 5017.05 | 4883.85 | 274.55 | 8.6475 |
| `random_forest` | 5/0/0/0 | 0.97333 ± 0.00281 | [0.97111, 0.97556] | 0.97333 | 0.31556 | 473.19 | 379.56 | 274.42 | 0.5387 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.96926 ± 0.00814 | [0.96296, 0.97519] | 0.96921 | 0.09427 | 3377.69 | 3291.85 | 274.42 | 6.4978 |
| `logistic_regression` | 5/0/0/0 | 0.96667 ± 0.00668 | [0.96185, 0.97185] | 0.96673 | 0.11256 | 196.80 | 190.00 | 274.42 | 0.2418 |
| `lightgbm` | 5/0/0/0 | 0.96630 ± 0.00577 | [0.96185, 0.97074] | 0.96632 | 0.10444 | 861.26 | 809.92 | 274.42 | 1.4790 |
| `catboost` | 5/0/0/0 | 0.96222 ± 0.00759 | [0.95667, 0.96852] | 0.96219 | 0.13549 | 773.01 | 765.98 | 274.55 | 1.2732 |
| `xgboost` | 5/0/0/0 | 0.96111 ± 0.00393 | [0.95815, 0.96407] | 0.96108 | 0.12299 | 698.07 | 685.10 | 298.89 | 0.7849 |
| `flaml` | 1/4/0/0 | 0.94815 ± 0.00000 | [0.94815, 0.94815] | 0.94841 | 0.17484 | 4467.83 | 4443.17 | 350.88 | 6.7617 |

### `sklearn_diabetes_efron2004` (`regression`, `442×10`)
| Candidate | ok/to/oom/cr | rmse (mean ± std) | 95% CI | mae | r2 | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `elastic_net` | 5/0/0/0 | 53.95622 ± 2.19638 | [52.29353, 55.66180] | 43.65720 | 0.51497 | 150.28 | 147.58 | 274.55 | 0.1426 |
| `ridge` | 5/0/0/0 | 54.02184 ± 2.16527 | [52.18199, 55.63485] | 43.72278 | 0.51336 | 154.33 | 151.71 | 274.55 | 0.1465 |
| `amde_classic_ensemble` | 5/0/0/0 | 55.03574 ± 1.96157 | [53.65846, 56.74269] | 44.46278 | 0.49501 | 552.10 | 473.34 | 274.55 | 0.7559 |
| `flaml` | 5/0/0/0 | 55.05524 ± 2.10195 | [53.42389, 56.68658] | 44.32850 | 0.49486 | 4397.50 | 4394.57 | 353.05 | 4.7301 |
| `autogluon_tabular` | 5/0/0/0 | 55.21688 ± 3.30628 | [52.69338, 57.83180] | 45.80784 | 0.49260 | 4686.34 | 4600.74 | 369.62 | 5.7744 |
| `lightgbm` | 5/0/0/0 | 57.34600 ± 2.34953 | [55.98432, 59.35914] | 45.20674 | 0.45134 | 186.64 | 183.13 | 274.55 | 0.1984 |
| `random_forest` | 5/0/0/0 | 57.62374 ± 1.97029 | [56.34380, 59.30641] | 47.23980 | 0.44620 | 355.41 | 305.06 | 274.55 | 0.4052 |
| `hist_gradient_boosting` | 5/0/0/0 | 58.38282 ± 1.98819 | [56.87687, 60.01960] | 46.10126 | 0.43086 | 311.14 | 306.82 | 274.55 | 0.4140 |
| `catboost` | 5/0/0/0 | 59.61338 ± 3.68826 | [56.79054, 62.47131] | 47.60223 | 0.40521 | 280.24 | 277.29 | 274.55 | 0.2987 |
| `xgboost` | 5/0/0/0 | 62.76037 ± 1.96247 | [61.63011, 64.53014] | 49.77042 | 0.34320 | 479.86 | 476.47 | 293.25 | 0.3841 |

### `openml_31_credit-g` (`binary_classification`, `1000×20`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` | 5/0/0/0 | 0.76000 ± 0.02369 | [0.74267, 0.77867] | 0.69299 | 0.52874 | 215.13 | 207.77 | 274.55 | 0.2507 |
| `catboost` | 5/0/0/0 | 0.75800 ± 0.01017 | [0.75067, 0.76667] | 0.68711 | 0.50046 | 307.80 | 302.14 | 274.55 | 0.3276 |
| `random_forest` | 5/0/0/0 | 0.75467 ± 0.01464 | [0.74600, 0.76800] | 0.68044 | 0.51454 | 409.34 | 334.85 | 274.55 | 0.4458 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.75333 ± 0.01491 | [0.74067, 0.76467] | 0.67477 | 0.48887 | 651.16 | 491.05 | 274.55 | 0.8273 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.75333 ± 0.01616 | [0.74267, 0.76800] | 0.68470 | 0.55815 | 392.73 | 384.55 | 274.55 | 0.5987 |
| `autogluon_tabular` | 5/0/0/0 | 0.75267 ± 0.01278 | [0.74333, 0.76200] | 0.67189 | 0.50694 | 5389.90 | 5289.65 | 274.55 | 6.7981 |
| `xgboost` | 5/0/0/0 | 0.74600 ± 0.01535 | [0.73533, 0.75933] | 0.67948 | 0.61223 | 464.74 | 457.49 | 293.21 | 0.3664 |
| `logistic_regression` | 5/0/0/0 | 0.74400 ± 0.01479 | [0.73400, 0.75600] | 0.67774 | 0.51400 | 155.36 | 151.69 | 274.55 | 0.1481 |
| `flaml` | 5/0/0/0 | 0.72600 ± 0.03419 | [0.70267, 0.75600] | 0.54819 | 0.54200 | 4679.77 | 4659.45 | 358.51 | 4.9620 |

### `openml_37_diabetes` (`binary_classification`, `768×8`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flaml` | 5/0/0/0 | 0.76797 ± 0.03998 | [0.73247, 0.80000] | 0.72421 | 0.49960 | 4691.08 | 4671.64 | 355.99 | 4.7817 |
| `catboost` | 5/0/0/0 | 0.76710 ± 0.03455 | [0.73853, 0.79307] | 0.73310 | 0.47893 | 262.16 | 258.22 | 274.67 | 0.2614 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.76623 ± 0.04186 | [0.73333, 0.79740] | 0.73080 | 0.47430 | 644.38 | 497.20 | 274.67 | 0.8017 |
| `random_forest` | 5/0/0/0 | 0.76537 ± 0.03853 | [0.73593, 0.79740] | 0.73212 | 0.48881 | 413.02 | 336.61 | 274.67 | 0.4329 |
| `logistic_regression` | 5/0/0/0 | 0.75844 ± 0.03653 | [0.72814, 0.78615] | 0.72275 | 0.49176 | 155.78 | 152.10 | 274.67 | 0.1472 |
| `autogluon_tabular` | 5/0/0/0 | 0.75671 ± 0.02513 | [0.73420, 0.77489] | 0.72025 | 0.49733 | 6034.32 | 5943.20 | 292.80 | 7.1743 |
| `lightgbm` | 5/0/0/0 | 0.75411 ± 0.03143 | [0.73160, 0.77836] | 0.72212 | 0.57447 | 198.77 | 193.26 | 274.67 | 0.2139 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.73420 ± 0.03744 | [0.70649, 0.76364] | 0.70336 | 0.63418 | 333.04 | 326.43 | 274.67 | 0.4776 |
| `xgboost` | 5/0/0/0 | 0.73160 ± 0.04296 | [0.69957, 0.76364] | 0.70146 | 0.69671 | 458.17 | 453.75 | 292.83 | 0.3499 |

### `openml_1464_blood-transfusion-service-center` (`binary_classification`, `748×4`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `catboost` | 5/0/0/0 | 0.79022 ± 0.00964 | [0.78311, 0.79733] | 0.64828 | 0.48370 | 243.74 | 240.08 | 274.67 | 0.2166 |
| `autogluon_tabular` | 5/0/0/0 | 0.77689 ± 0.01870 | [0.76267, 0.79022] | 0.58734 | 0.48906 | 5839.80 | 5827.54 | 288.63 | 6.6997 |
| `flaml` | 5/0/0/0 | 0.77244 ± 0.01487 | [0.76178, 0.78489] | 0.53450 | 0.52063 | 4648.65 | 4631.59 | 353.50 | 4.3971 |
| `logistic_regression` | 5/0/0/0 | 0.76978 ± 0.00580 | [0.76533, 0.77422] | 0.53905 | 0.48945 | 159.97 | 156.49 | 274.67 | 0.1566 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.75911 ± 0.02502 | [0.74044, 0.77956] | 0.61539 | 0.53679 | 686.38 | 516.66 | 274.67 | 0.8240 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.75378 ± 0.01953 | [0.73867, 0.76800] | 0.61399 | 0.57437 | 299.07 | 292.72 | 274.67 | 0.4187 |
| `xgboost` | 5/0/0/0 | 0.75378 ± 0.02168 | [0.73778, 0.76978] | 0.61305 | 0.60603 | 465.54 | 460.64 | 292.44 | 0.3289 |
| `lightgbm` | 5/0/0/0 | 0.75200 ± 0.02561 | [0.73067, 0.77333] | 0.60941 | 0.55520 | 198.36 | 191.95 | 274.67 | 0.2144 |
| `random_forest` | 5/0/0/0 | 0.74578 ± 0.01704 | [0.73244, 0.75822] | 0.60259 | 0.84026 | 421.06 | 346.21 | 274.67 | 0.4368 |

### `openml_1489_phoneme` (`binary_classification`, `5404×5`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` | 5/0/0/0 | 0.90555 ± 0.00745 | [0.89889, 0.91011] | 0.88514 | 0.28644 | 566.36 | 493.69 | 274.80 | 0.7826 |
| `autogluon_tabular` | 5/0/0/0 | 0.90049 ± 0.00672 | [0.89556, 0.90617] | 0.87934 | 0.26870 | 6228.53 | 5968.59 | 305.61 | 11.5235 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.89963 ± 0.00954 | [0.89223, 0.90617] | 0.87643 | 0.28564 | 861.34 | 680.53 | 274.80 | 1.2661 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.88977 ± 0.00829 | [0.88323, 0.89630] | 0.86710 | 0.25960 | 432.40 | 416.25 | 274.80 | 0.6891 |
| `flaml` | 5/0/0/0 | 0.88903 ± 0.00837 | [0.88224, 0.89630] | 0.86572 | 0.28236 | 4972.23 | 4934.25 | 361.90 | 6.5047 |
| `xgboost` | 5/0/0/0 | 0.88853 ± 0.00821 | [0.88237, 0.89470] | 0.86545 | 0.26516 | 518.41 | 511.74 | 294.68 | 0.4100 |
| `lightgbm` | 5/0/0/0 | 0.88779 ± 0.00558 | [0.88385, 0.89223] | 0.86460 | 0.26812 | 254.09 | 239.74 | 274.80 | 0.3184 |
| `catboost` | 5/0/0/0 | 0.87744 ± 0.00529 | [0.87386, 0.88224] | 0.85088 | 0.28874 | 318.47 | 312.60 | 274.80 | 0.3726 |
| `logistic_regression` | 5/0/0/0 | 0.74945 ± 0.00442 | [0.74636, 0.75302] | 0.67662 | 0.46957 | 164.68 | 160.31 | 274.80 | 0.1555 |

### `openml_54_vehicle` (`multiclass_classification`, `846×18`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 5/0/0/0 | 0.77165 ± 0.02626 | [0.75276, 0.79528] | 0.77107 | 0.50862 | 170.76 | 167.01 | 274.80 | 0.1844 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.76299 ± 0.02676 | [0.73858, 0.77874] | 0.75929 | 0.50578 | 739.13 | 544.97 | 274.80 | 0.9223 |
| `lightgbm` | 5/0/0/0 | 0.75906 ± 0.03548 | [0.72913, 0.78189] | 0.75745 | 0.57696 | 330.78 | 317.11 | 274.80 | 0.4648 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.75748 ± 0.03731 | [0.72677, 0.78268] | 0.75585 | 0.72739 | 890.61 | 870.82 | 274.80 | 1.5746 |
| `flaml` | 5/0/0/0 | 0.75591 ± 0.03576 | [0.72441, 0.77953] | 0.75348 | 0.52008 | 5388.93 | 5370.43 | 365.57 | 7.4093 |
| `catboost` | 5/0/0/0 | 0.75354 ± 0.02606 | [0.73071, 0.76850] | 0.75019 | 0.52001 | 396.76 | 392.58 | 274.80 | 0.5280 |
| `xgboost` | 5/0/0/0 | 0.74882 ± 0.03105 | [0.72441, 0.77008] | 0.74784 | 0.63175 | 563.94 | 558.61 | 295.03 | 0.5091 |
| `random_forest` | 5/0/0/0 | 0.74252 ± 0.03157 | [0.71496, 0.76535] | 0.73595 | 0.53988 | 462.68 | 368.09 | 274.80 | 0.5136 |
| `autogluon_tabular` | 5/0/0/0 | 0.73780 ± 0.03313 | [0.71260, 0.76142] | 0.73479 | 0.69816 | 4856.53 | 4734.10 | 330.42 | 6.9953 |

### `openml_40984_segment` (`multiclass_classification`, `2310×16`)
| Candidate | ok/to/oom/cr | accuracy (mean ± std) | 95% CI | f1_macro | log_loss | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_classic_ensemble` | 5/0/0/0 | 0.93218 ± 0.00677 | [0.92814, 0.93853] | 0.93203 | 0.22257 | 849.34 | 678.47 | 274.80 | 1.1450 |
| `lightgbm` | 5/0/0/0 | 0.92900 ± 0.01012 | [0.92121, 0.93680] | 0.92877 | 0.25147 | 776.43 | 733.12 | 274.80 | 1.3413 |
| `autogluon_tabular` | 5/0/0/0 | 0.92785 ± 0.00973 | [0.92064, 0.93507] | 0.92757 | 0.24856 | 4819.01 | 4735.95 | 276.88 | 8.1317 |
| `random_forest` | 5/0/0/0 | 0.92785 ± 0.00946 | [0.92064, 0.93507] | 0.92751 | 0.23098 | 581.12 | 478.97 | 274.80 | 0.6891 |
| `xgboost` | 5/0/0/0 | 0.92641 ± 0.01122 | [0.91775, 0.93507] | 0.92614 | 0.23675 | 758.25 | 747.21 | 297.66 | 0.8589 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.92612 ± 0.00880 | [0.91861, 0.93247] | 0.92569 | 0.32300 | 2027.02 | 1974.39 | 274.80 | 3.8629 |
| `flaml` | 2/3/0/0 | 0.92424 ± 0.01122 | [0.91631, 0.93218] | 0.92375 | 0.20542 | 4464.09 | 4444.10 | 349.53 | 6.0694 |
| `catboost` | 5/0/0/0 | 0.92381 ± 0.00874 | [0.91659, 0.93016] | 0.92338 | 0.20204 | 1093.51 | 1088.32 | 274.80 | 1.9284 |
| `logistic_regression` | 5/0/0/0 | 0.87157 ± 0.00743 | [0.86609, 0.87735] | 0.87102 | 0.35681 | 280.50 | 274.77 | 274.80 | 0.3595 |

### `openml_43918_energy_efficiency` (`regression`, `768×8`)
| Candidate | ok/to/oom/cr | rmse (mean ± std) | 95% CI | mae | r2 | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xgboost` | 5/0/0/0 | 0.37187 ± 0.04306 | [0.33497, 0.39938] | 0.23796 | 0.99862 | 448.59 | 444.12 | 292.81 | 0.3210 |
| `catboost` | 5/0/0/0 | 0.38077 ± 0.05921 | [0.34081, 0.43121] | 0.26056 | 0.99855 | 240.72 | 237.21 | 274.92 | 0.2147 |
| `autogluon_tabular` | 5/0/0/0 | 0.38609 ± 0.03849 | [0.35787, 0.41528] | 0.25558 | 0.99852 | 4834.16 | 4628.50 | 333.77 | 7.5601 |
| `flaml` | 5/0/0/0 | 0.41515 ± 0.05576 | [0.38246, 0.46412] | 0.29426 | 0.99828 | 4817.89 | 4813.28 | 354.55 | 6.0035 |
| `random_forest` | 5/0/0/0 | 0.49206 ± 0.04788 | [0.45121, 0.52477] | 0.33196 | 0.99760 | 324.53 | 286.66 | 274.92 | 0.3606 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.57795 ± 0.05080 | [0.54124, 0.61969] | 0.39042 | 0.99669 | 310.24 | 305.81 | 274.92 | 0.4436 |
| `lightgbm` | 5/0/0/0 | 0.63506 ± 0.04059 | [0.60470, 0.66647] | 0.42973 | 0.99602 | 196.09 | 192.04 | 274.92 | 0.2089 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.88477 ± 0.05596 | [0.84373, 0.92752] | 0.62471 | 0.99227 | 631.97 | 552.65 | 274.92 | 0.8464 |
| `ridge` | 5/0/0/0 | 2.95285 ± 0.04014 | [2.92759, 2.98731] | 2.12095 | 0.91411 | 172.53 | 169.01 | 274.92 | 0.1611 |
| `elastic_net` | 5/0/0/0 | 3.14837 ± 0.02736 | [3.12782, 3.17037] | 2.22066 | 0.90236 | 162.35 | 158.84 | 274.92 | 0.1560 |

### `openml_507_space_ga` (`regression`, `3107×6`)
| Candidate | ok/to/oom/cr | rmse (mean ± std) | 95% CI | mae | r2 | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hist_gradient_boosting` | 5/0/0/0 | 0.11240 ± 0.00886 | [0.10599, 0.11892] | 0.07774 | 0.69090 | 426.64 | 416.88 | 274.92 | 0.6704 |
| `autogluon_tabular` | 5/0/0/0 | 0.11249 ± 0.00869 | [0.10608, 0.11889] | 0.07813 | 0.69050 | 5333.59 | 5015.83 | 321.06 | 10.4272 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.11254 ± 0.00908 | [0.10554, 0.11954] | 0.07785 | 0.69022 | 1123.36 | 1021.67 | 274.92 | 1.8593 |
| `flaml` | 5/0/0/0 | 0.11290 ± 0.00473 | [0.10962, 0.11695] | 0.08031 | 0.68738 | 4580.14 | 4559.21 | 358.95 | 6.5866 |
| `lightgbm` | 5/0/0/0 | 0.11325 ± 0.00893 | [0.10692, 0.12014] | 0.07796 | 0.68619 | 228.34 | 221.48 | 274.92 | 0.2763 |
| `xgboost` | 5/0/0/0 | 0.11383 ± 0.00716 | [0.10830, 0.11942] | 0.07953 | 0.68272 | 539.63 | 534.55 | 294.64 | 0.4479 |
| `catboost` | 5/0/0/0 | 0.11639 ± 0.00771 | [0.11084, 0.12273] | 0.08120 | 0.66841 | 298.56 | 294.56 | 274.92 | 0.3377 |
| `random_forest` | 5/0/0/0 | 0.12054 ± 0.00831 | [0.11446, 0.12662] | 0.08105 | 0.64443 | 554.99 | 506.30 | 274.92 | 0.8739 |
| `ridge` | 5/0/0/0 | 0.13140 ± 0.00571 | [0.12678, 0.13568] | 0.09788 | 0.57660 | 149.97 | 146.75 | 274.92 | 0.1397 |
| `elastic_net` | 5/0/0/0 | 0.17434 ± 0.01118 | [0.16599, 0.18269] | 0.13033 | 0.25621 | 152.28 | 149.28 | 274.92 | 0.1418 |

### `openml_189_kin8nm` (`regression`, `8192×8`)
| Candidate | ok/to/oom/cr | rmse (mean ± std) | 95% CI | mae | r2 | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `autogluon_tabular` | 5/0/0/0 | 0.09352 ± 0.00133 | [0.09253, 0.09459] | 0.07214 | 0.87554 | 6517.21 | 5599.71 | 293.65 | 11.8088 |
| `flaml` | 5/0/0/0 | 0.11385 ± 0.01308 | [0.10432, 0.12458] | 0.08810 | 0.81348 | 8004.76 | 7997.37 | 365.86 | 12.2133 |
| `catboost` | 5/0/0/0 | 0.11936 ± 0.00310 | [0.11709, 0.12190] | 0.09281 | 0.79704 | 379.07 | 374.29 | 275.05 | 0.4857 |
| `xgboost` | 5/0/0/0 | 0.12803 ± 0.00219 | [0.12637, 0.12962] | 0.09922 | 0.76667 | 1082.81 | 1077.18 | 296.23 | 0.6060 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.13073 ± 0.00144 | [0.12960, 0.13187] | 0.10317 | 0.75675 | 498.12 | 486.93 | 275.05 | 0.7990 |
| `lightgbm` | 5/0/0/0 | 0.13789 ± 0.00163 | [0.13660, 0.13920] | 0.10941 | 0.72929 | 274.11 | 263.94 | 275.05 | 0.3714 |
| `random_forest` | 5/0/0/0 | 0.14294 ± 0.00264 | [0.14078, 0.14490] | 0.11268 | 0.70909 | 1414.94 | 1365.52 | 275.05 | 2.5730 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.14606 ± 0.00205 | [0.14452, 0.14760] | 0.11732 | 0.69624 | 2411.72 | 2306.16 | 298.86 | 4.4775 |
| `ridge` | 5/0/0/0 | 0.20240 ± 0.00172 | [0.20105, 0.20375] | 0.16352 | 0.41688 | 156.40 | 151.88 | 275.05 | 0.1476 |
| `elastic_net` | 5/0/0/0 | 0.22952 ± 0.00227 | [0.22783, 0.23139] | 0.18824 | 0.25048 | 178.25 | 173.10 | 275.05 | 0.1676 |

### `openml_223_stock` (`regression`, `950×9`)
| Candidate | ok/to/oom/cr | rmse (mean ± std) | 95% CI | mae | r2 | Total med (ms) | Fit med (ms) | Peak RSS (MB) | CPU med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `autogluon_tabular` | 5/0/0/0 | 0.77717 ± 0.04421 | [0.74785, 0.81650] | 0.59160 | 0.98585 | 4998.19 | 4658.39 | 304.18 | 8.3320 |
| `flaml` | 5/0/0/0 | 0.77818 ± 0.03023 | [0.75581, 0.80213] | 0.60501 | 0.98588 | 5612.90 | 5609.68 | 357.56 | 7.0492 |
| `xgboost` | 5/0/0/0 | 0.83785 ± 0.03335 | [0.81229, 0.86342] | 0.61471 | 0.98360 | 499.35 | 495.84 | 293.60 | 0.3938 |
| `random_forest` | 5/0/0/0 | 0.85553 ± 0.08307 | [0.79082, 0.91697] | 0.59356 | 0.98287 | 371.10 | 333.54 | 275.05 | 0.4872 |
| `hist_gradient_boosting` | 5/0/0/0 | 0.90784 ± 0.04148 | [0.87592, 0.94027] | 0.65406 | 0.98073 | 365.97 | 360.84 | 275.05 | 0.5432 |
| `lightgbm` | 5/0/0/0 | 0.92450 ± 0.04132 | [0.89268, 0.95633] | 0.66903 | 0.98004 | 212.92 | 208.98 | 275.05 | 0.2455 |
| `catboost` | 5/0/0/0 | 0.93896 ± 0.05841 | [0.89260, 0.98531] | 0.72075 | 0.97933 | 282.82 | 279.64 | 275.05 | 0.3097 |
| `amde_classic_ensemble` | 5/0/0/0 | 0.93984 ± 0.03499 | [0.91302, 0.96653] | 0.73405 | 0.97935 | 732.71 | 653.05 | 275.05 | 1.1064 |
| `ridge` | 5/0/0/0 | 2.33738 ± 0.13823 | [2.25007, 2.45761] | 1.84108 | 0.87176 | 160.89 | 158.11 | 275.05 | 0.1554 |
| `elastic_net` | 5/0/0/0 | 2.40944 ± 0.11295 | [2.33446, 2.50611] | 1.91175 | 0.86397 | 151.10 | 148.09 | 275.05 | 0.1444 |

## 6. Key Engineering Findings & Next Steps

1. **No universal winner:** Ten distinct candidates won at least one dataset across the 15-dataset suite.
2. **AMDE Classic classification strength:** Unweighted soft-voting `amde_classic_ensemble` (`LR + RF + ET`) ranked `#1` on classification (`mean_rank = 2.2`, `5/10` wins) in `< 1s` fit time — competitive against `AutoGluon 1.6.4` (`4.7`) and `FLAML 2.8.0` (`5.333`) under tight `4s` AutoML budgets.
3. **Honest regression gap:** Unweighted `VotingRegressor(Ridge, RF, ET, HGB)` ranked `6.0` on regression (behind `AutoGluon 1.6.4` `2.4` and `FLAML 2.8.0` `3.2`) because linear `Ridge` hurts nonlinear datasets (`kin8nm`, `stock`). Next iteration should add validation-weighted or stacking selection (excluding poor linear members automatically).
4. **Timeout enforcement verified:** All `14` hard timeouts occurred when cooperative `4.0s` `time_budget` overran `15.0s` wall time (zero crashes, zero OOM kills across all `700` runs).
5. **Version nuance:** Main env ran `xgboost 2.1.4` while isolated `/tmp/amde_ag_env` ran `xgboost 3.5.0`; `lightgbm 4.7.0` carries upstream `CVE-2026-92786` (crafted text model files / SHAP `pred_contrib`, never invoked here).
6. **Remaining unavailable competitors:** `H2O` (requires JRE / container) and `auto-sklearn` (legacy dependency constraints).
