# Track-A Independent `rerun5` Reproducibility Audit (`5` tasks x fold `0` x `9` frameworks)

- **Total paired checks:** `45` (expected `45`)
- **Status match (`full` vs `rerun5`):** `45/45`
- **Exact numeric match (`|diff| <= 1e-4`):** `35/45`
- **Close match (`|diff| <= 1e-2` or `rel <= 1%`):** `41/45`

> Time-budgeted AutoML frameworks (`flaml`, `autogluon_tabular`, `amde_*`, `lightautoml`, `mljar_supervised`, `tpot`) can vary slightly across identical-seed wall-clock runs due to CPU jitter on shared CI runners; exact deterministic reference estimators (`sklearn_rf`, `sklearn_hgb`) should match to `<= 1e-4`.

## Per-Framework Summary

| Framework | Pairs | Status Match | Exact (`<=1e-4`) | Close (`<=1%`) | Max Abs Diff | Max Rel Diff |
|---|---:|---:|---:|---:|---:|---:|
| `amde_v7_1_1` | 5 | 5/5 | 2/5 | 2/5 | 0.053592 | 0.033058 |
| `amde_v8_automl` | 5 | 5/5 | 2/5 | 4/5 | 0.316232 | 0.18154 |
| `autogluon_tabular` | 5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 |
| `flaml` | 5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 |
| `lightautoml` | 5 | 5/5 | 3/5 | 5/5 | 0.004933 | 0.007686 |
| `mljar_supervised` | 5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 |
| `sklearn_hgb` | 5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 |
| `sklearn_rf` | 5 | 5/5 | 5/5 | 5/5 | 0.0 | 0.0 |
| `tpot` | 5 | 5/5 | 3/5 | 5/5 | 0.00467 | 0.006454 |

## Per-Task Detail

| Framework | Task | Kind | Full | Rerun5 | Abs Diff | Rel Diff |
|---|---|---|---:|---:|---:|---:|
| `amde_v7_1_1` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 |
| `amde_v7_1_1` | `ilpd` (9971) | binary | 0.677871 | 0.70028 | 0.022409 | 0.033058 |
| `amde_v7_1_1` | `eucalyptus` (359954) | multiclass | 0.734895 | 0.724707 | 0.010188 | 0.013863 |
| `amde_v7_1_1` | `boston` (359950) | regression | 1.892632 | 1.83904 | 0.053592 | 0.028316 |
| `amde_v7_1_1` | `space_ga` (359933) | regression | 0.097248 | 0.097264 | 1.6e-05 | 0.000165 |
| `amde_v8_automl` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 |
| `amde_v8_automl` | `ilpd` (9971) | binary | 0.677871 | 0.677871 | 0.0 | 0.0 |
| `amde_v8_automl` | `eucalyptus` (359954) | multiclass | 0.720234 | 0.722709 | 0.002475 | 0.003436 |
| `amde_v8_automl` | `boston` (359950) | regression | 1.741945 | 2.058177 | 0.316232 | 0.18154 |
| `amde_v8_automl` | `space_ga` (359933) | regression | 0.096978 | 0.097248 | 0.00027 | 0.002784 |
| `autogluon_tabular` | `wdbc` (9946) | binary | 0.998677 | 0.998677 | 0.0 | 0.0 |
| `autogluon_tabular` | `ilpd` (9971) | binary | 0.712885 | 0.712885 | 0.0 | 0.0 |
| `autogluon_tabular` | `eucalyptus` (359954) | multiclass | 0.662299 | 0.662299 | 0.0 | 0.0 |
| `autogluon_tabular` | `boston` (359950) | regression | 2.172575 | 2.172575 | 0.0 | 0.0 |
| `autogluon_tabular` | `space_ga` (359933) | regression | 0.097571 | 0.097571 | 0.0 | 0.0 |
| `flaml` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 |
| `flaml` | `ilpd` (9971) | binary | 0.742997 | 0.742997 | 0.0 | 0.0 |
| `flaml` | `eucalyptus` (359954) | multiclass | 0.678909 | 0.678909 | 0.0 | 0.0 |
| `flaml` | `boston` (359950) | regression | 2.231952 | 2.231952 | 0.0 | 0.0 |
| `flaml` | `space_ga` (359933) | regression | 0.093928 | 0.093928 | 0.0 | 0.0 |
| `lightautoml` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 |
| `lightautoml` | `ilpd` (9971) | binary | 0.712885 | 0.712885 | 0.0 | 0.0 |
| `lightautoml` | `eucalyptus` (359954) | multiclass | 0.641799 | 0.646732 | 0.004933 | 0.007686 |
| `lightautoml` | `boston` (359950) | regression | 1.552921 | 1.552921 | 0.0 | 0.0 |
| `lightautoml` | `space_ga` (359933) | regression | 0.093412 | 0.093533 | 0.000121 | 0.001295 |
| `mljar_supervised` | `wdbc` (9946) | binary | 1.0 | 1.0 | 0.0 | 0.0 |
| `mljar_supervised` | `ilpd` (9971) | binary | 0.70028 | 0.70028 | 0.0 | 0.0 |
| `mljar_supervised` | `eucalyptus` (359954) | multiclass | 0.785531 | 0.785531 | 0.0 | 0.0 |
| `mljar_supervised` | `boston` (359950) | regression | 2.156111 | 2.156111 | 0.0 | 0.0 |
| `mljar_supervised` | `space_ga` (359933) | regression | 0.092434 | 0.092434 | 0.0 | 0.0 |
| `sklearn_hgb` | `wdbc` (9946) | binary | 0.998677 | 0.998677 | 0.0 | 0.0 |
| `sklearn_hgb` | `ilpd` (9971) | binary | 0.714286 | 0.714286 | 0.0 | 0.0 |
| `sklearn_hgb` | `eucalyptus` (359954) | multiclass | 1.133849 | 1.133849 | 0.0 | 0.0 |
| `sklearn_hgb` | `boston` (359950) | regression | 1.899114 | 1.899114 | 0.0 | 0.0 |
| `sklearn_hgb` | `space_ga` (359933) | regression | 0.096814 | 0.096814 | 0.0 | 0.0 |
| `sklearn_rf` | `wdbc` (9946) | binary | 0.996032 | 0.996032 | 0.0 | 0.0 |
| `sklearn_rf` | `ilpd` (9971) | binary | 0.706583 | 0.706583 | 0.0 | 0.0 |
| `sklearn_rf` | `eucalyptus` (359954) | multiclass | 0.705646 | 0.705646 | 0.0 | 0.0 |
| `sklearn_rf` | `boston` (359950) | regression | 2.039694 | 2.039694 | 0.0 | 0.0 |
| `sklearn_rf` | `space_ga` (359933) | regression | 0.105641 | 0.105641 | 0.0 | 0.0 |
| `tpot` | `wdbc` (9946) | binary | 0.996032 | 1.0 | 0.003968 | 0.003984 |
| `tpot` | `ilpd` (9971) | binary | 0.705882 | 0.705882 | 0.0 | 0.0 |
| `tpot` | `eucalyptus` (359954) | multiclass | 0.723633 | 0.728303 | 0.00467 | 0.006454 |

## Forensic Root-Cause Classification (`ENV_AND_PIP_FREEZE_DIFFS: []`)

All `9/9` `env_*.json` receipts and `pip_freeze_*.txt` lockfiles matched identically between `full` and `rerun5` (`python`, `cpu.max`, `memory.max`, `memory.swap.max`, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`, and every installed package version).

| Framework | Reproducibility Classification | Forensic Evidence |
|---|---|---|
| `autogluon_tabular` | `EXACT_BIT_PARITY` (`5/5`, `0.0` diff) | Identical metrics across all 5 tasks |
| `flaml` | `EXACT_BIT_PARITY` (`5/5`, `0.0` diff) | Identical metrics across all 5 tasks |
| `mljar_supervised` | `EXACT_BIT_PARITY` (`5/5`, `0.0` diff) | Identical metrics across all 5 tasks |
| `sklearn_hgb` | `EXACT_BIT_PARITY` (`5/5`, `0.0` diff) | Deterministic reference estimator |
| `sklearn_rf` | `EXACT_BIT_PARITY` (`5/5`, `0.0` diff) | Deterministic reference estimator |
| `lightautoml` | `MODEL_SELECTION_DRIFT_WITHIN_1PCT` (`3/5` exact, `5/5 <=1%`) | `eucalyptus` `sz_kib` `9592.75 -> 24291.49` (`log_loss +0.77%`); `space_ga` `20552.08 -> 20553.34` (`+0.13%`) |
| `tpot` | `MODEL_SELECTION_DRIFT_WITHIN_1PCT` (`3/5` exact, `5/5 <=1%` primary) | `wdbc` `sz_kib` `117.26 -> 272.91` (`roc_auc +0.40%`, secondary `log_loss 0.0805 -> 0.3844`); `eucalyptus` `591.99 -> 748.72` (`+0.65%`) |
| `amde_v7_1_1` | `WALL_CLOCK_MODEL_SELECTION_NONDETERMINISM` (`2/5` exact/near, `2/5 <=1%`) | `ilpd` `sz_kib` `404.43 -> 498.08` (`acc 0.542 -> 0.661`, `auc +3.31%`); `eucalyptus` `4139.68 -> 6013.76` (`+1.39%`); `boston` `1213.75 -> 1375.04` (`+2.83%`) |
| `amde_v8_automl` | `WALL_CLOCK_MODEL_SELECTION_NONDETERMINISM` (`2/5` exact primary, `4/5 <=1%`) | Even exact-metric pairs fitted different models (`wdbc` `sz_kib 1232.36 -> 1275.59`, `ilpd 402.82 -> 538.48`); `boston` `sz_kib 1237.52 -> 1130.54`, `fit 34.31s -> 19.61s` (`rmse 1.7419 -> 2.0582`, `r2 0.9558 -> 0.9384`, `18.15%`); `space_ga 585.89 -> 6288.70` (`+0.28%`); `eucalyptus 4516.36 -> 2661.66` (`+0.34%`) |

> **Important honesty note:** Every non-exact pair changed **fitted model size (`model_size_kib`), predictions, and metrics** — NOT timing alone. These differences must be classified as **wall-clock / worker-schedule-driven model-selection nondeterminism** (same class of behavior in `amde_v7_1_1`, `amde_v8_automl`, `lightautoml`, and `tpot`), never disguised as "timing jitter only." Adding an optional fixed-evaluation-budget (`max_evals`) mode is recommended for bit-exact V8.1 CI reproducibility.
| `tpot` | `boston` (359950) | regression | 2.041358 | 2.041358 | 0.0 | 0.0 |
| `tpot` | `space_ga` (359933) | regression | 0.112198 | 0.112198 | 0.0 | 0.0 |
