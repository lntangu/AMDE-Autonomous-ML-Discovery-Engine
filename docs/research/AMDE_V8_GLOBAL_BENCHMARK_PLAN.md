# AMDE V8 Global Benchmark Plan & Environment Record

## Executed Benchmark (`evidence/amde_v8_global_benchmark_results.json`)
- **Runner:** `scripts/run_v8_global_benchmark.py` (seed `42`, `3.818s` wall-clock)
- **Tabular Classification (`breast_cancer`, `wine`, 70/30 stratified holdout):** `logistic_regression`, `random_forest`, `extra_trees`, `hist_gradient_boosting`, `mlp`, `xgboost`, `catboost` executed; `lightgbm` honestly logged `UNAVAILABLE_RUNTIME_ERROR` (`OSError: libgomp.so.1`).
- **Tabular Regression (`diabetes`, 70/30 holdout):** `ridge`, `elastic_net`, `random_forest`, `hist_gradient_boosting`, `xgboost`, `catboost` executed.
- **Unsupervised (`make_blobs`):** `kmeans`, `gmm`, `agglomerative` (`silhouette = 0.846145`), `isolation_forest` (`45` anomalies flagged).
- **Time-Series Temporal CV:** expanding-window split (`min_train=24, horizon=4, season=7`), zero future leakage (`lag_ridge` best: `rmse = 0.000155`, `mase = 0.000062`).
- **Optimization (4D sphere):** 7 gradient optimizers + 5 derivative-free optimizers executed.
- **Modalities (9/9):** `text`, `image_2d`, `audio`, `video`, `graph`, `spatial_3d`, `spatiotemporal_4d`, `cross_modal_hybrid` (missing-modality fallback), `cross_modal_retrieval` executed.
- **Out-of-Core N-D Streaming:** `131,072` `float64` values (`1 MiB`) processed in `64 KiB` SHA-256-verified chunks (`117.358 ms`).

## External Competitor Status (No Fabricated Results)
| Competitor | Environment Status |
|---|---|
| `autogluon` | `NOT_INSTALLED_IN_ENV_NO_RESULT_CLAIMED` |
| `autosklearn` | `NOT_INSTALLED_IN_ENV_NO_RESULT_CLAIMED` |
| `h2o` | `NOT_INSTALLED_IN_ENV_NO_RESULT_CLAIMED` |
| `flaml` | Installed, but runtime import blocked by missing `libgomp.so.1` via transitive `lightgbm` dependency |

## Fair Comparison Protocol for Dedicated Benchmark Runner
Same datasets (`n >= 12` independent families), identical train/val/test splits, identical CPU/RAM caps and wall-clock budgets, multiple random seeds, cluster-aware bootstrap CIs, and zero test-set threshold tuning.
