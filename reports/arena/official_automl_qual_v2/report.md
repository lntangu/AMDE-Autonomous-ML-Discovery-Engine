# AMDE Championship Arena Report — `official_automl_qual_v2`

- **Protocol Version:** `1.0.0`
- **Championship:** `automl`
- **Suite:** `staged`
- **Officiality:** `OFFICIAL_SANDBOXED`
- **Seeds:** `[11, 23, 37, 53, 71]`
- **Official Verdict:** `INCONCLUSIVE` — autogluon_tabular has lower mean rank than flaml_automl, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.1857, p=0.1406, n_units=7).

## Category: `complete_automl_system` (Strictly Separated)

### Scope `beyond_iid` — Verdict `INCOMPLETE`

> Statistical significance requires >= 2 seeds and >= 2 independent units (got n_seeds=5, n_units=1).

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (2nd) | Fails | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `flaml_automl` | 1.0000 | 1.0000 | 1.0000 | 1515.8000 | 0 | - |
| 2 | `amde_v5_classifier` | 2.0000 | 2.0000 | 0.5000 | 1499.8000 | 0 | - |
| 3 | `autogluon_tabular` | 3.0000 | 3.0000 | 0.0000 | 1484.4000 | 0 | - |

### Scope `iid` — Verdict `INCONCLUSIVE`

> autogluon_tabular has lower mean rank than flaml_automl, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.1857, p=0.1406, n_units=7).

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (2nd) | Fails | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `autogluon_tabular` | 1.5714 | 1.0000 | 0.7143 | 1539.4000 | 0 | - |
| 2 | `flaml_automl` | 2.1429 | 2.0000 | 0.4286 | 1486.4000 | 0 | - |
| 3 | `amde_v5_classifier` | 2.2857 | 2.0000 | 0.3571 | 1474.2000 | 10 | - |

## Category: `model_only` (Strictly Separated)

### Scope `beyond_iid` — Verdict `INCOMPLETE`

> Statistical significance requires >= 2 seeds and >= 2 independent units (got n_seeds=5, n_units=1).

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (2nd) | Fails | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `catboost_model` | 1.0000 | 1.0000 | 1.0000 | 1545.3000 | 0 | - |
| 2 | `lightgbm_model` | 2.0000 | 2.0000 | 0.8333 | 1530.2000 | 0 | - |
| 3 | `hist_gbdt_model` | 3.0000 | 3.0000 | 0.6667 | 1515.8000 | 0 | - |
| 4 | `xgboost_model` | 4.0000 | 4.0000 | 0.5000 | 1500.8000 | 0 | - |
| 5 | `mlp_sklearn_model` | 5.0000 | 5.0000 | 0.3333 | 1483.9000 | 0 | - |
| 6 | `extra_trees_model` | 6.0000 | 6.0000 | 0.1667 | 1469.5000 | 0 | - |
| 7 | `random_forest_model` | 7.0000 | 7.0000 | 0.0000 | 1454.5000 | 0 | - |

### Scope `iid` — Verdict `INCONCLUSIVE`

> xgboost_model has lower mean rank than catboost_model, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.0106, p=0.9219, n_units=7).

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (2nd) | Fails | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `xgboost_model` | 2.4286 | 2.0000 | 0.7619 | 1593.5000 | 0 | - |
| 2 | `catboost_model` | 3.2857 | 2.0000 | 0.6190 | 1572.9000 | 0 | - |
| 3 | `mlp_sklearn_model` | 3.7143 | 4.0000 | 0.5476 | 1513.5000 | 0 | - |
| 4 | `extra_trees_model` | 4.1429 | 4.0000 | 0.4762 | 1526.0000 | 0 | - |
| 5 | `random_forest_model` | 4.2857 | 4.0000 | 0.4524 | 1497.5000 | 0 | - |
| 6 | `lightgbm_model` | 4.5714 | 5.0000 | 0.4048 | 1437.3000 | 0 | - |
| 7 | `hist_gbdt_model` | 5.5714 | 6.0000 | 0.2381 | 1359.3000 | 0 | - |
