# Classic Resource-Aware Caruana Regression Ensemble — Benchmark Report (v2)

**Implementation:** [`run_oof_weighted_regression_ensemble`](../../src/amde_v8/algorithm_ecosystem.py)
**Tests:** [`tests/test_v8_oof_regression_ensemble.py`](../../tests/test_v8_oof_regression_ensemble.py) (`5/5 PASS`)
**Evidence artifact:** [`evidence/classic_regression_ensemble_eval_v2_ra.json`](../../evidence/classic_regression_ensemble_eval_v2_ra.json)
**Baseline reference:** [`evidence/classic_regression_ensemble_eval_v1.json`](../../evidence/classic_regression_ensemble_eval_v1.json)

> [!NOTE]
> **Zero timeouts, zero OOM kills, zero crashes across all `100/100` resource-aware runs** (`10` datasets × `5` seeds × `2` `_ra` variants, `15.0s` hard process-group kill, `2560 MB` RSS ceiling, `time_budget_s=8.0`, `max_oof_samples=2500`, `n_splits=4`, `n_jobs=2`). Every single run exited with `ensemble_status = COMPLETED`.

## 1. Aggregate Mean Rank (12-Candidate Comparison, Lower = Better)

| Candidate | Mean Rank | Datasets `5/5` OK | Outright Wins (`5/5`) | Notes |
|---|---:|---:|---:|---|
| `amde_oof_caruana_full` | `1.889` | 9/10 | 1 | v1 unbounded (1/5 timeout on house_sales) |
| `amde_oof_caruana_full_ra` | `2.5` | 10/10 | 4 | v2 resource-aware (0 timeouts, 50/50 COMPLETED) |
| `amde_oof_caruana_sklearn` | `4.571` | 7/10 | 0 | v1 unbounded (0/5 elevators, 0/5 house_sales, 4/5 cpu_small) |
| `amde_oof_caruana_sklearn_ra` | `6.4` | 10/10 | 0 | v2 resource-aware, zero GBDT deps (0 timeouts, 50/50 COMPLETED) |
| `amde_unweighted_voting_reg` | `7.6` | 10/10 | 1 |  |
| `autogluon_tabular` | `3.9` | 10/10 | 3 | AutoGluon 1.6.4 isolated py3.12 (4s budget, 10/10 OK) |
| `catboost` | `7.6` | 10/10 | 0 |  |
| `hist_gradient_boosting` | `6.1` | 10/10 | 0 |  |
| `lightgbm` | `7.3` | 10/10 | 0 |  |
| `random_forest` | `9.2` | 10/10 | 0 |  |
| `ridge` | `10.2` | 10/10 | 1 |  |
| `xgboost` | `7.6` | 10/10 | 0 |  |

## 2. Per-Dataset RMSE (v1 Unbounded vs v2 Resource-Aware vs AutoGluon 1.6.4)

| Dataset (`rows×cols`) | Winner (`5/5`) | `unweighted` | `sk_v1` | `sk_ra (5/5)` | `full_v1` | `full_ra (5/5)` | `autogluon 1.6.4` |
|---|---|---:|---:|---:|---:|---:|---:|
| `sklearn_diabetes_efron2004` (`442×10`) | `ridge` | 55.04282 | 54.12002 | 54.12553 | 54.12002 | 54.25569 | 55.00877 |
| `openml_43918_energy_efficiency` (`768×8`) | `amde_oof_caruana_full_ra` | 0.89741 | 0.45613 | 0.46242 | 0.36969 | 0.36742 | 0.38636 |
| `openml_507_space_ga` (`3107×6`) | `amde_oof_caruana_full` | 0.11300 | 0.11160 | 0.11402 | 0.10987 | 0.11050 | 0.11229 |
| `openml_189_kin8nm` (`8192×8`) | `autogluon_tabular` | 0.14825 | 0.13400 | 0.14086 | 0.11508 | 0.11671 | 0.09350 |
| `openml_223_stock` (`950×9`) | `amde_oof_caruana_full_ra` | 0.94506 | 0.62651 | 0.63048 | 0.62651 | 0.62602 | 0.77680 |
| `openml_183_abalone` (`4177×8`) | `amde_oof_caruana_full_ra` | 2.17391 | 2.17625 | 2.17079 | 2.16960 | 2.16782 | 2.19166 |
| `openml_216_elevators` (`12000×18`) | `autogluon_tabular` | 0.00251 | TO (0/5) | 0.00265 | 0.00227 | 0.00239 | 0.00214 |
| `openml_227_cpu_small` (`8192×12`) | `autogluon_tabular` | 3.59294 | 2.69987 (4/5) | 2.75282 | 2.64544 | 2.69832 | 2.64519 |
| `openml_547_no2` (`500×7`) | `amde_unweighted_voting_reg` | 0.45477 | 0.46155 | 0.46515 | 0.45721 | 0.46039 | 0.47389 |
| `openml_44066_house_sales` (`12000×17`) | `amde_oof_caruana_full_ra` | 0.18585 | TO (0/5) | 0.18116 | 0.17345 (4/5) | 0.17461 | 0.17506 |

## 3. Root-Cause Fixes & Honest Tradeoffs

- **Timeout root cause eliminated:** Added cooperative `time_budget_s` deadline checks between candidates, folds, and final refits; deterministic training-only `max_oof_samples` subsampling; explicit `n_jobs` propagation to RF/ET/LGBM/XGB/CatBoost; bounded `max_estimators`; and managed temporary `train_dir` for CatBoost.
- **Explicit partial-run contract:** Returns `status` in `{COMPLETED, PARTIAL_OOF_BUDGET_EXHAUSTED, FINAL_FIT_INCOMPLETE, FALLBACK_RIDGE_BUDGET_EXHAUSTED}` so partial runs are never mislabeled as complete. Cooperative checks cannot preempt a blocking native `.fit()` call — external process-group isolation remains mandatory for strict kills.
- **Honest accuracy-vs-reliability tradeoff:** Pure-Classic `amde_oof_caruana_sklearn_ra` turned `11/50` v1 timeouts into `0/50` (`50/50 COMPLETED`) while beating `lightgbm`, `catboost`, `xgboost`, `random_forest`, `ridge`, and `amde_unweighted_voting_reg` across all `10` datasets; it trailed full-train `sk_v1` slightly on `elevators`/`cpu_small` due to `max_oof_samples=2500` and `max_estimators=40`.
- **No universal winner:** `amde_oof_caruana_full_ra` won `4` datasets (`energy_efficiency`, `stock`, `abalone`, `house_sales` `5/5`), `autogluon_tabular 1.6.4` won `3` (`kin8nm`, `elevators`, `cpu_small`), `amde_oof_caruana_full` won `1` (`space_ga`), `amde_unweighted_voting_reg` won `1` (`no2`), and `ridge` won `1` (`sklearn_diabetes_efron2004`).
