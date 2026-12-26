# Classic Regression Ensemble Upgrade — 10-Dataset Leak-Free Benchmark Report

**Implementation:** [`run_oof_weighted_regression_ensemble`](../../src/amde_v8/algorithm_ecosystem.py)
**Tests:** [`tests/test_v8_oof_regression_ensemble.py`](../../tests/test_v8_oof_regression_ensemble.py) (`3/3 PASS`)
**Evidence artifact:** [`evidence/classic_regression_ensemble_eval_v1.json`](../../evidence/classic_regression_ensemble_eval_v1.json)
**Runner script:** [`scripts/run_regression_ensemble_eval.py`](../../scripts/run_regression_ensemble_eval.py)

> [!NOTE]
> **Addresses Benchmark v3's negative regression finding (`mean_rank = 6.0`).** All member selection and convex weights use greedy forward Caruana ensemble selection strictly over `4`-fold out-of-fold predictions inside `X_train`/`y_train` — zero test labels are ever touched.

## 1. Aggregate Results (`10` Regression Datasets × `5` Seeds, `15.0s` Hard Kill, `2560 MB` RSS Cap)

- **Total runs:** `500` | **Timeouts (`>15.0s`):** `12` | **OOM kills:** `0` | **Crashes:** `0`

### Mean Rank (lower = better, across datasets with `5/5` completions only)
| Candidate | Mean Rank | Datasets `5/5` OK | Outright Wins (`5/5`) |
|---|---:|---:|---:|
| `amde_oof_caruana_full` | `1.556` | 9/10 | 4 |
| `amde_oof_caruana_sklearn` | `3.571` | 7/10 | 0 |
| `amde_unweighted_voting_reg` | `6.0` | 10/10 | 1 |
| `autogluon_tabular` | `2.8` | 10/10 | 4 |
| `catboost` | `6.1` | 10/10 | 0 |
| `hist_gradient_boosting` | `4.8` | 10/10 | 0 |
| `lightgbm` | `5.8` | 10/10 | 0 |
| `random_forest` | `7.2` | 10/10 | 0 |
| `ridge` | `8.4` | 10/10 | 1 |
| `xgboost` | `6.1` | 10/10 | 0 |

### Honest Non-OK Breakdown (Timeouts / OOM / Crashes)
| Dataset | Candidate | ok | timeout | oom | crash |
|---|---|---:|---:|---:|---:|
| `openml_216_elevators` | `amde_oof_caruana_sklearn` | 0 | 5 | 0 | 0 |
| `openml_227_cpu_small` | `amde_oof_caruana_sklearn` | 4 | 1 | 0 | 0 |
| `openml_44066_house_sales` | `amde_oof_caruana_full` | 4 | 1 | 0 | 0 |
| `openml_44066_house_sales` | `amde_oof_caruana_sklearn` | 0 | 5 | 0 | 0 |

## 2. Per-Dataset RMSE Summary

| Dataset (`rows×cols`) | Winner (`5/5`) | `unweighted_voting` | `oof_caruana_sklearn` | `oof_caruana_full` | `autogluon_tabular` |
|---|---|---:|---:|---:|---:|
| `sklearn_diabetes_efron2004` (`442×10`) | `ridge` | 55.04282 | 54.12002 | 54.12002 | 55.00877 |
| `openml_43918_energy_efficiency` (`768×8`) | `amde_oof_caruana_full` | 0.89741 | 0.45613 | 0.36969 | 0.38636 |
| `openml_507_space_ga` (`3107×6`) | `amde_oof_caruana_full` | 0.11300 | 0.11160 | 0.10987 | 0.11229 |
| `openml_189_kin8nm` (`8192×8`) | `autogluon_tabular` | 0.14825 | 0.13400 | 0.11508 | 0.09350 |
| `openml_223_stock` (`950×9`) | `amde_oof_caruana_full` | 0.94506 | 0.62651 | 0.62651 | 0.77680 |
| `openml_183_abalone` (`4177×8`) | `amde_oof_caruana_full` | 2.17391 | 2.17625 | 2.16960 | 2.19166 |
| `openml_216_elevators` (`12000×18`) | `autogluon_tabular` | 0.00251 | TIMEOUT (0/5) | 0.00227 | 0.00214 |
| `openml_227_cpu_small` (`8192×12`) | `autogluon_tabular` | 3.59294 | 2.69987 (4/5) | 2.64544 | 2.64519 |
| `openml_547_no2` (`500×7`) | `amde_unweighted_voting_reg` | 0.45477 | 0.46155 | 0.45721 | 0.47389 |
| `openml_44066_house_sales` (`12000×17`) | `autogluon_tabular` | 0.18585 | TIMEOUT (0/5) | 0.17345 (4/5) | 0.17506 |

## 3. Interpretation & Honest Tradeoffs

1. **Dramatic RMSE reduction over unweighted voting:** `amde_oof_caruana_sklearn` improved mean rank from **`6.0` → `3.571`** (zero GBDT deps), and `amde_oof_caruana_full` improved to **`1.556`** (winning `4` datasets outright and cutting RMSE by `58.8%` on `energy_efficiency`, `33.7%` on `stock`, and `22.4%` on `kin8nm`).
2. **Fairness & compute caveat:** `amde_oof_caruana_*` runs `4`-fold OOF fits for every member without a cooperative wall-clock deadline, causing timeouts on `12k`-row datasets (`elevators`, `house_sales` for `sklearn` RF/ET and partial `house_sales` for `full`). `AutoGluon 1.6.4` achieved `10/10` `5/5` completions under the `15.0s` cap (`mean_rank = 2.8`, `4` wins). Adding a time-budget guard / subsampling cap inside `run_oof_weighted_regression_ensemble` is the immediate next hardening step.
3. **No universal winner:** `ridge` won linear `sklearn_diabetes_efron2004`, `amde_unweighted_voting_reg` edged `no2`, `autogluon_tabular` won `kin8nm`/`elevators`/`cpu_small`/`house_sales` (`5/5`), and `amde_oof_caruana_full` won `energy_efficiency`/`space_ga`/`stock`/`abalone`.
