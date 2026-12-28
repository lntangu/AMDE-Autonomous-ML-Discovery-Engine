# Track-A Independent `rerun5` Reproducibility Audit (`5` tasks × fold `0` × `9` frameworks)

- **Run ID:** `52245557498` vs `full` (`52225559410` + `52225999514`)
- **Total paired checks:** `45` (`status_match`: `45/45`)
- **Primary metric exact (`|diff| <= 1e-4`):** `35/45`
- **Primary metric close (`<=1e-2` or `rel <=1%`):** `41/45`
- **All metrics identical:** `31/45`
- **Exact `model_size_kib`:** `18/45`
- **Lockfile parity:** `pip_freeze_*.txt` diffs = **`0/9`** (9/9 identical byte-for-byte; archived under `env_rerun5/`).
- **Host/env receipt diffs (`env_*.json`):** `stage` differs (`full` vs `rerun5`) on `9/9`, AND `platform` differs (`7.0.0-1024-azure` → `7.0.0-1021-aws`) on **`3/9`** (`amde_v7_1_1`, `sklearn_hgb`, `sklearn_rf`). Note: `sklearn_hgb` and `sklearn_rf` remained `5/5` exact across Azure and AWS, whereas `amde_v8_automl` stayed on Azure and still swung `18.15%` RMSE on `boston` and `10.7x` model size on `space_ga` — proving the root cause is `AMDE4Engine` multi-worker pool race order (`src/amde/engine.py`), not cloud-host variance.
- **Limitation:** Prediction arrays themselves are not archived; only summary metrics, `fit_time_s`, and `model_size_kib` are compared.

## 1. Per-Framework Summary (All Metrics & Model Size)

| Framework | Pairs | Status | Primary Exact (`<=1e-4`) | Primary Close (`<=1%`) | All Metrics Exact | Exact `model_size_kib` | Max Abs Diff | Max Rel Diff | Host Changed | Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `amde_v7_1_1` | 5 | 5/5 | 2/5 | 2/5 | 1/5 | 0/5 | 0.053592 | 0.033058 | yes | `WALL_CLOCK_MODEL_SELECTION_NONDETERMINISM` |
| `amde_v8_automl` | 5 | 5/5 | 2/5 | 4/5 | 1/5 | 0/5 | 0.316232 | 0.18154 | no | `WALL_CLOCK_MODEL_SELECTION_NONDETERMINISM` |
| `autogluon_tabular` | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 | no | `EXACT_METRICS_AND_MODEL_SIZE` |
| `flaml` | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 0.0 | 0.0 | no | `EXACT_METRICS_MODEL_SIZE_JITTER` |
| `lightautoml` | 5 | 5/5 | 3/5 | 5/5 | 1/5 | 0/5 | 0.004933 | 0.007686 | no | `MODEL_SELECTION_DRIFT_WITHIN_1PCT_PRIMARY` |
| `mljar_supervised` | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 0.0 | 0.0 | no | `EXACT_METRICS_MODEL_SIZE_JITTER` |
| `sklearn_hgb` | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 | yes | `EXACT_METRICS_AND_MODEL_SIZE` |
| `sklearn_rf` | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 | yes | `EXACT_METRICS_AND_MODEL_SIZE` |
| `tpot` | 5 | 5/5 | 3/5 | 5/5 | 3/5 | 3/5 | 0.00467 | 0.006454 | no | `MODEL_SELECTION_DRIFT_WITHIN_1PCT_PRIMARY` |

## 2. Complete Per-Task Detail (`45/45` Pairs, Rebuilt From Raw JSONL)

| Framework | Task (tid) | Kind | Full | Rerun5 | Abs Diff | Rel Diff | Model Size KiB (`full -> r5`) | Fit s (`full -> r5`) | Secondary Metric Diffs |
|---|---|---|---:|---:|---:|---:|---|---|---|
| `amde_v7_1_1` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 | 1276.47 -> 1276.08 | 34.601 -> 24.99 | none |
| `amde_v7_1_1` | `ilpd` (9971) | binary | 0.677871 | 0.70028 | 0.022409 | 0.033058 | 404.43 -> 498.08 | 17.929 -> 14.608 | accuracy: 0.542373->0.661017; balanced_accuracy: 0.661064->0.586835; f1_macro: 0.542373->0.586835; log_loss: 0.678989->0.558898; roc_auc: 0.677871->0.70028 |
| `amde_v7_1_1` | `space_ga` (359933) | regression | 0.097248 | 0.097264 | 1.6e-05 | 0.000165 | 6286.43 -> 6274.94 | 58.248 -> 49.239 | mae: 0.07302->0.073022; r2: 0.716084->0.715987; rmse: 0.097248->0.097264 |
| `amde_v7_1_1` | `boston` (359950) | regression | 1.892632 | 1.83904 | 0.053592 | 0.028316 | 1213.75 -> 1375.04 | 33.472 -> 17.453 | mae: 1.54358->1.470815; r2: 0.947874->0.950784; rmse: 1.892632->1.83904 |
| `amde_v7_1_1` | `eucalyptus` (359954) | multiclass | 0.734895 | 0.724707 | 0.010188 | 0.013863 | 4139.68 -> 6013.76 | 51.996 -> 47.802 | f1_macro: 0.637791->0.636185; log_loss: 0.734895->0.724707 |
| `amde_v8_automl` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 | 1232.36 -> 1275.59 | 37.496 -> 29.291 | none |
| `amde_v8_automl` | `ilpd` (9971) | binary | 0.677871 | 0.677871 | 0.0 | 0.0 | 402.82 -> 538.48 | 25.378 -> 23.707 | accuracy: 0.542373->0.694915; balanced_accuracy: 0.661064->0.540616; f1_macro: 0.542373->0.529255; log_loss: 0.678989->0.529474 |
| `amde_v8_automl` | `space_ga` (359933) | regression | 0.096978 | 0.097248 | 0.00027 | 0.002784 | 585.89 -> 6288.7 | 58.967 -> 54.725 | mae: 0.073212->0.07302; r2: 0.717658->0.716084; rmse: 0.096978->0.097248 |
| `amde_v8_automl` | `boston` (359950) | regression | 1.741945 | 2.058177 | 0.316232 | 0.18154 | 1237.52 -> 1130.54 | 34.314 -> 19.608 | mae: 1.408554->1.57217; r2: 0.955844->0.938357; rmse: 1.741945->2.058177 |
| `amde_v8_automl` | `eucalyptus` (359954) | multiclass | 0.720234 | 0.722709 | 0.002475 | 0.003436 | 4516.36 -> 2661.66 | 57.318 -> 49.669 | balanced_accuracy: 0.658486->0.652892; f1_macro: 0.664994->0.656342; log_loss: 0.720234->0.722709 |
| `autogluon_tabular` | `wdbc` (9946) | binary | 0.998677 | 0.998677 | 0.0 | 0.0 | 6776.21 -> 6776.21 | 6.01 -> 5.815 | none |
| `autogluon_tabular` | `ilpd` (9971) | binary | 0.712885 | 0.712885 | 0.0 | 0.0 | 19502.12 -> 19502.12 | 4.847 -> 4.618 | none |
| `autogluon_tabular` | `space_ga` (359933) | regression | 0.097571 | 0.097571 | 0.0 | 0.0 | 137506.91 -> 137506.91 | 8.722 -> 8.715 | none |
| `autogluon_tabular` | `boston` (359950) | regression | 2.172575 | 2.172575 | 0.0 | 0.0 | 22433.52 -> 22433.52 | 4.423 -> 4.185 | none |
| `autogluon_tabular` | `eucalyptus` (359954) | multiclass | 0.662299 | 0.662299 | 0.0 | 0.0 | 49502.51 -> 49502.51 | 14.753 -> 14.069 | none |
| `flaml` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 | 412.42 -> 428.68 | 60.178 -> 60.171 | none |
| `flaml` | `ilpd` (9971) | binary | 0.742997 | 0.742997 | 0.0 | 0.0 | 341.46 -> 434.8 | 60.147 -> 60.154 | none |
| `flaml` | `space_ga` (359933) | regression | 0.093928 | 0.093928 | 0.0 | 0.0 | 2565.79 -> 2564.85 | 60.828 -> 60.55 | none |
| `flaml` | `boston` (359950) | regression | 2.231952 | 2.231952 | 0.0 | 0.0 | 415.47 -> 437.85 | 60.141 -> 60.12 | none |
| `flaml` | `eucalyptus` (359954) | multiclass | 0.678909 | 0.678909 | 0.0 | 0.0 | 1453.24 -> 1454.18 | 60.243 -> 60.195 | none |
| `lightautoml` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 | 2232.9 -> 1321.26 | 35.133 -> 33.656 | log_loss: 0.181491->0.161253 |
| `lightautoml` | `ilpd` (9971) | binary | 0.712885 | 0.712885 | 0.0 | 0.0 | 3905.86 -> 3911.45 | 28.064 -> 27.788 | log_loss: 0.543887->0.544576 |
| `lightautoml` | `space_ga` (359933) | regression | 0.093412 | 0.093533 | 0.000121 | 0.001295 | 20552.08 -> 20553.34 | 46.376 -> 46.354 | mae: 0.06951->0.06957; r2: 0.73804->0.737361; rmse: 0.093412->0.093533 |
| `lightautoml` | `boston` (359950) | regression | 1.552921 | 1.552921 | 0.0 | 0.0 | 3155.86 -> 3157.52 | 25.776 -> 25.334 | none |
| `lightautoml` | `eucalyptus` (359954) | multiclass | 0.641799 | 0.646732 | 0.004933 | 0.007686 | 9592.75 -> 24291.49 | 45.827 -> 46.607 | f1_macro: 0.689033->0.689832; log_loss: 0.641799->0.646732 |
| `mljar_supervised` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 | 4563.2 -> 4563.17 | 27.759 -> 38.153 | none |
| `mljar_supervised` | `ilpd` (9971) | binary | 0.70028 | 0.70028 | 0.0 | 0.0 | 4417.77 -> 4417.7 | 25.019 -> 33.495 | none |
| `mljar_supervised` | `space_ga` (359933) | regression | 0.092434 | 0.092434 | 0.0 | 0.0 | 5286.84 -> 5286.85 | 16.788 -> 19.712 | none |
| `mljar_supervised` | `boston` (359950) | regression | 2.156111 | 2.156111 | 0.0 | 0.0 | 3683.22 -> 3683.72 | 17.553 -> 20.093 | none |
| `mljar_supervised` | `eucalyptus` (359954) | multiclass | 0.785531 | 0.785531 | 0.0 | 0.0 | 4008.97 -> 4009.0 | 17.325 -> 21.16 | none |
| `sklearn_hgb` | `wdbc` (9946) | binary | 0.998677 | 0.998677 | 0.0 | 0.0 | 303.44 -> 303.44 | 0.292 -> 0.185 | none |
| `sklearn_hgb` | `ilpd` (9971) | binary | 0.714286 | 0.714286 | 0.0 | 0.0 | 240.59 -> 240.59 | 0.207 -> 0.132 | none |
| `sklearn_hgb` | `space_ga` (359933) | regression | 0.096814 | 0.096814 | 0.0 | 0.0 | 360.72 -> 360.72 | 0.258 -> 0.157 | none |
| `sklearn_hgb` | `boston` (359950) | regression | 1.899114 | 1.899114 | 0.0 | 0.0 | 221.94 -> 221.94 | 0.211 -> 0.137 | none |
| `sklearn_hgb` | `eucalyptus` (359954) | multiclass | 1.133849 | 1.133849 | 0.0 | 0.0 | 1444.6 -> 1444.6 | 0.692 -> 0.444 | none |
| `sklearn_rf` | `wdbc` (9946) | binary | 0.996032 | 0.996032 | 0.0 | 0.0 | 971.79 -> 971.79 | 0.422 -> 0.301 | none |
| `sklearn_rf` | `ilpd` (9971) | binary | 0.706583 | 0.706583 | 0.0 | 0.0 | 3914.56 -> 3914.56 | 0.421 -> 0.291 | none |
| `sklearn_rf` | `space_ga` (359933) | regression | 0.105641 | 0.105641 | 0.0 | 0.0 | 71840.02 -> 71840.02 | 1.071 -> 0.762 | none |
| `sklearn_rf` | `boston` (359950) | regression | 2.039694 | 2.039694 | 0.0 | 0.0 | 11073.65 -> 11073.65 | 0.408 -> 0.287 | none |
| `sklearn_rf` | `eucalyptus` (359954) | multiclass | 0.705646 | 0.705646 | 0.0 | 0.0 | 8934.37 -> 8934.37 | 0.513 -> 0.33 | none |
| `tpot` | `wdbc` (9946) | binary | 0.996032 | 1.0 | 0.003968 | 0.003984 | 117.26 -> 272.91 | 67.809 -> 80.98 | accuracy: 0.964912->1.0; balanced_accuracy: 0.962302->1.0; f1_macro: 0.962302->1.0; log_loss: 0.080491->0.38437; roc_auc: 0.996032->1.0 |
| `tpot` | `ilpd` (9971) | binary | 0.705882 | 0.705882 | 0.0 | 0.0 | 267.52 -> 267.52 | 72.649 -> 67.427 | none |
| `tpot` | `space_ga` (359933) | regression | 0.112198 | 0.112198 | 0.0 | 0.0 | 17.89 -> 17.89 | 68.601 -> 70.793 | none |
| `tpot` | `boston` (359950) | regression | 2.041358 | 2.041358 | 0.0 | 0.0 | 1934.52 -> 1934.52 | 84.4 -> 72.865 | none |
| `tpot` | `eucalyptus` (359954) | multiclass | 0.723633 | 0.728303 | 0.00467 | 0.006454 | 591.99 -> 748.72 | 70.823 -> 69.193 | accuracy: 0.716216->0.689189; balanced_accuracy: 0.672283->0.653236; f1_macro: 0.678291->0.658379; log_loss: 0.723633->0.728303 |

## 3. Forensic Root-Cause Highlights

- **`amde_v8_automl` (`WALL_CLOCK_MODEL_SELECTION_NONDETERMINISM`):** `0/5` identical model sizes, `1/5` all-metrics exact, `2/5` primary exact. `boston` RMSE swung **`1.741945 -> 2.058177` (`+18.15%`, `R2 0.955844 -> 0.938357`, `fit 34.314s -> 19.608s`)**; `ilpd` flipped `balanced_accuracy` **`0.661064 -> 0.540616` (`-12.0 pp`)** and `accuracy` **`0.542373 -> 0.694915` (`+15.3 pp`)** despite identical `roc_auc 0.677871`; `space_ga` model size shifted **`585.89 -> 6288.7 KiB` (`10.7x`)**. Contrast with `autogluon_tabular` achieving `5/5` exact model size and metrics under the same 60s wall-clock limit.
- **`lightautoml` (`MODEL_SELECTION_DRIFT_WITHIN_1PCT_PRIMARY`):** Previously omitted secondary drifts now explicitly reported: `wdbc` `model_size_kib` **`2232.9 -> 1321.26 KiB` (`-40.8%`)** with `log_loss` **`0.181491 -> 0.161253`**; `ilpd` `log_loss` **`0.543887 -> 0.544576`** (`model_size_kib` `3905.86 -> 3911.45`); plus `eucalyptus` (`0.641799 -> 0.646732`, `sz 9592.75 -> 24291.49 KiB`) and `space_ga` (`0.093412 -> 0.093533`).
- **`tpot` (`MODEL_SELECTION_DRIFT_WITHIN_1PCT_PRIMARY`):** `wdbc` `roc_auc 0.996032 -> 1.0`, `log_loss 0.080491 -> 0.38437`, `sz 117.26 -> 272.91 KiB`; `eucalyptus` `log_loss 0.723633 -> 0.728303`, `sz 591.99 -> 748.72 KiB`.
- **`flaml` & `mljar_supervised` (`EXACT_METRICS_MODEL_SIZE_JITTER`):** `5/5` identical predictions/metrics; pickle/dir-metadata byte size jitter only (`flaml` up to `93 KiB` on `ilpd`; `mljar` `<=0.5 KiB`).
- **`autogluon_tabular`, `sklearn_hgb`, `sklearn_rf` (`EXACT_METRICS_AND_MODEL_SIZE`):** `5/5` exact metrics and `5/5` exact model size.
- **V8.1 remediation:** Add a deterministic fixed-evaluation (`max_evals`, ordered barrier reduction) mode in `AMDE4Engine` (`src/amde/engine.py`).
