# AMDE V8 Track-A Independent AutoML Benchmark — Statistical Report

- **Reference system:** `amde_v8_automl` (pure-Python `amde_automl==8.0.0[v7-compat]`, `AMDEClassifier` `metric='balanced_accuracy'` / `AMDERegressor` `metric='neg_rmse'`)
- **Total fold-runs processed:** `837` (failures/non-OK: `10`)
- **Inference unit:** Clustered per-task mean across folds `0, 1, 2` (Holm-Bonferroni `alpha=0.05`, 10,000-resample paired percentile bootstrap CI95 — note small-sample `n=12` coverage caveat, W/T/L tol=`1e-4`).
- **Multiclass power floor:** At `n=7` and `m=8`, minimum exact two-sided Wilcoxon `p_raw = 0.015625` -> **`min p_holm = 0.1250 > 0.05`** (mathematically unrejectable regardless of effect size).
- **Orientation:** `mean_advantage_ref > 0` means `reference` outperformed the contender.

## 1. Predictive Quality — Primary Paired Comparisons

| Kind | Metric | Contender | n | Ref Mean | Contender Mean | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Verdict |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| binary | roc_auc | `amde_v7_1_1` | 12 | 0.9022 | 0.9069 | -0.0047 [-0.0139, +0.0004] | 2/3/7 | 0.3008 | 1.0000 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `autogluon_tabular` | 12 | 0.9022 | 0.9117 | -0.0095 [-0.0226, +0.0009] | 3/0/9 | 0.0923 | 0.6460 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `flaml` | 12 | 0.9022 | 0.9045 | -0.0023 [-0.0149, +0.0076] | 6/0/6 | 0.9097 | 1.0000 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `lightautoml` | 12 | 0.9022 | 0.9130 | -0.0108 [-0.0267, -0.0002] | 3/0/9 | 0.0425 | 0.3398 | **INCONCLUSIVE** |
| binary | roc_auc | `mljar_supervised` | 12 | 0.9022 | 0.9071 | -0.0049 [-0.0151, +0.0036] | 3/1/8 | 0.3013 | 1.0000 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `sklearn_hgb` | 12 | 0.9022 | 0.9006 | +0.0017 [-0.0155, +0.0169] | 5/0/7 | 0.8501 | 1.0000 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `sklearn_rf` | 12 | 0.9022 | 0.9005 | +0.0017 [-0.0136, +0.0162] | 7/0/5 | 0.8501 | 1.0000 | **COMPETITIVE_PARITY** |
| binary | roc_auc | `tpot` | 12 | 0.9022 | 0.8971 | +0.0051 [-0.0022, +0.0131] | 9/0/3 | 0.1763 | 1.0000 | **COMPETITIVE_PARITY** |
| multiclass | log_loss | `amde_v7_1_1` | 7 | 0.7817 | 0.7795 | -0.0022 [-0.0152, +0.0067] | 4/0/3 | 0.5781 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `autogluon_tabular` | 7 | 0.7817 | 0.7054 | -0.0763 [-0.1541, -0.0275] | 0/0/7 | 0.0156 | 0.1250 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `flaml` | 7 | 0.7817 | 0.7339 | -0.0479 [-0.1218, -0.0006] | 2/0/5 | 0.2188 | 0.8750 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `lightautoml` | 7 | 0.7817 | 0.7215 | -0.0602 [-0.1463, -0.0047] | 2/0/5 | 0.0781 | 0.4688 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `mljar_supervised` | 7 | 0.7817 | 0.7583 | -0.0234 [-0.1064, +0.0367] | 4/0/3 | 0.8125 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `sklearn_hgb` | 7 | 0.7817 | 0.9228 | +0.1411 [+0.0094, +0.2887] | 6/0/1 | 0.1094 | 0.5469 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `sklearn_rf` | 7 | 0.7817 | 1.3119 | +0.5302 [-0.0034, +1.5277] | 5/0/2 | 0.2188 | 0.8750 | **INCONCLUSIVE_UNDERPOWERED** |
| multiclass | log_loss | `tpot` | 7 | 0.7817 | 2.9450 | +2.1633 [+0.0517, +5.7362] | 6/0/1 | 0.0312 | 0.2188 | **INCONCLUSIVE_UNDERPOWERED** |
| regression | rmse | `amde_v7_1_1` | 12 | 233.7881 | 233.7958 | +0.0077 [-0.0155, +0.0427] | 5/1/6 | 0.5771 | 1.0000 | **COMPETITIVE_PARITY** |
| regression | rmse | `autogluon_tabular` | 12 | 233.7881 | 373.8305 | +140.0425 [-0.0609, +420.1247] | 6/1/5 | 0.4238 | 1.0000 | **COMPETITIVE_PARITY** |
| regression | rmse | `flaml` | 12 | 233.7881 | 293.9211 | +60.1330 [-0.0494, +180.3470] | 6/0/6 | 0.4697 | 1.0000 | **COMPETITIVE_PARITY** |
| regression | rmse | `lightautoml` | 12 | 233.7881 | 9.9682 | -223.8199 [-672.2938, +0.7163] | 6/1/5 | 0.6772 | 1.0000 | **COMPETITIVE_PARITY** |
| regression | rmse | `mljar_supervised` | 12 | 233.7881 | 8034351.2099 | +8034117.4218 [-0.1833, +24102352.2178] | 10/0/2 | 0.0522 | 0.2612 | **COMPETITIVE_PARITY** |
| regression | rmse | `sklearn_hgb` | 12 | 233.7881 | 636.6088 | +402.8207 [+0.0831, +1208.0822] | 11/0/1 | 0.0015 | 0.0117 | **SUPERIOR** |
| regression | rmse | `sklearn_rf` | 12 | 233.7881 | 357.5747 | +123.7866 [+0.0757, +370.7436] | 10/0/2 | 0.0161 | 0.1128 | **INCONCLUSIVE** |
| regression | rmse | `tpot` | 12 | 233.7881 | 25.9972 | -207.7909 [-636.2043, +9.6880] | 11/0/1 | 0.0342 | 0.2051 | **COMPETITIVE_PARITY** |

## 1b. Regression Scale-Invariant Sensitivity (`log_rmse_ratio` & `R2`)

> Raw RMSE differences weight high-magnitude targets more heavily; `ln(contender_rmse / ref_rmse)` and `R2` weight every regression task equally.

| Metric | Contender | n | Ref Adv (CI95) | p_raw | p_holm | Verdict |
|---|---|---:|---|---:|---:|---|
| `log_rmse_ratio_ref_better` | `amde_v7_1_1` | 12 | +0.0028 [-0.0087, +0.0192] | 0.5771 | 1.0000 | **COMPETITIVE_PARITY** |
| `log_rmse_ratio_ref_better` | `autogluon_tabular` | 12 | +0.0427 [-0.0279, +0.1408] | 0.7910 | 1.0000 | **COMPETITIVE_PARITY** |
| `log_rmse_ratio_ref_better` | `flaml` | 12 | -0.0141 [-0.1115, +0.0685] | 0.9697 | 1.0000 | **COMPETITIVE_PARITY** |
| `log_rmse_ratio_ref_better` | `lightautoml` | 12 | -0.4310 [-1.4705, +0.1476] | 0.7334 | 1.0000 | **COMPETITIVE_PARITY** |
| `log_rmse_ratio_ref_better` | `mljar_supervised` | 12 | +0.9244 [-0.0245, +2.7088] | 0.0342 | 0.2051 | **COMPETITIVE_PARITY** |
| `log_rmse_ratio_ref_better` | `sklearn_hgb` | 12 | +0.1940 [+0.0476, +0.3946] | 0.0015 | 0.0117 | **SUPERIOR** |
| `log_rmse_ratio_ref_better` | `sklearn_rf` | 12 | +0.0911 [+0.0196, +0.1738] | 0.0425 | 0.2124 | **INCONCLUSIVE** |
| `log_rmse_ratio_ref_better` | `tpot` | 12 | +0.4418 [-0.3514, +1.1785] | 0.0269 | 0.1880 | **COMPETITIVE_PARITY** |
| `r2` | `amde_v7_1_1` | 12 | +0.0010 [-0.0010, +0.0036] | 1.0000 | 1.0000 | **COMPETITIVE_PARITY** |
| `r2` | `autogluon_tabular` | 12 | -0.0071 [-0.0238, +0.0067] | 0.7910 | 1.0000 | **COMPETITIVE_PARITY** |
| `r2` | `flaml` | 12 | -0.0132 [-0.0498, +0.0119] | 0.9697 | 1.0000 | **COMPETITIVE_PARITY** |
| `r2` | `lightautoml` | 12 | -0.0362 [-0.1120, +0.0047] | 0.8501 | 1.0000 | **COMPETITIVE_PARITY** |
| `r2` | `mljar_supervised` | 12 | +21167342.9468 [+0.0028, +63502028.8256] | 0.0425 | 0.2549 | **INCONCLUSIVE** |
| `r2` | `sklearn_hgb` | 12 | +0.1080 [+0.0057, +0.3062] | 0.0049 | 0.0391 | **SUPERIOR** |
| `r2` | `sklearn_rf` | 12 | +0.0036 [-0.0196, +0.0244] | 0.2334 | 1.0000 | **COMPETITIVE_PARITY** |
| `r2` | `tpot` | 12 | +0.1331 [-0.0229, +0.3159] | 0.0269 | 0.1880 | **COMPETITIVE_PARITY** |

## 1c. Regression Excluding `Brazilian_houses` (`tid=359938`, `n=11`, Holm `m=8`)

| Contender | n | Ref Mean RMSE | Contender Mean RMSE | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Sensitivity Status |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `amde_v7_1_1` | 11 | 9.8979 | 9.9064 | +0.0084 [-0.0170, +0.0457] | 4/1/6 | 0.5566 | 1.0000 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `autogluon_tabular` | 11 | 9.8979 | 9.9230 | +0.0251 [-0.0914, +0.1404] | 5/1/5 | 0.7002 | 1.0000 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `flaml` | 11 | 9.8979 | 9.9538 | +0.0559 [-0.0858, +0.2002] | 5/0/6 | 0.7646 | 1.0000 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `lightautoml` | 11 | 9.8979 | 10.2043 | +0.3064 [-0.0155, +0.8408] | 6/1/4 | 0.3203 | 1.0000 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `mljar_supervised` | 11 | 9.8979 | 9.9946 | +0.0966 [-0.2983, +0.5197] | 9/0/2 | 0.1016 | 0.5078 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `sklearn_hgb` | 11 | 9.8979 | 10.1337 | +0.2358 [+0.0492, +0.4828] | 10/0/1 | 0.0029 | 0.0205 | `SIGNIFICANT_SENSITIVITY_REF_BETTER` |
| `sklearn_rf` | 11 | 9.8979 | 10.3752 | +0.4773 [+0.0367, +1.2123] | 9/0/2 | 0.0322 | 0.1934 | `NOT_SIGNIFICANT_SENSITIVITY` |
| `tpot` | 11 | 9.8979 | 14.9405 | +5.0425 [+0.3688, +12.1662] | 11/0/0 | 0.0010 | 0.0078 | `SIGNIFICANT_SENSITIVITY_REF_BETTER` |

## 1d. Binary `balanced_accuracy` (Metric Optimized by `AMDEClassifier`, `n=12`, Holm `m=8`)

| Contender | n | Ref Mean | Contender Mean | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `amde_v7_1_1` | 12 | 0.8265 | 0.8299 | -0.0034 [-0.0118, +0.0020] | 4/4/4 | 0.8438 | 1.0000 | **COMPETITIVE_PARITY** |
| `autogluon_tabular` | 12 | 0.8265 | 0.8239 | +0.0026 [-0.0060, +0.0121] | 5/0/7 | 0.8501 | 1.0000 | **COMPETITIVE_PARITY** |
| `flaml` | 12 | 0.8265 | 0.8136 | +0.0129 [-0.0006, +0.0269] | 8/1/3 | 0.1514 | 0.7568 | **COMPETITIVE_PARITY** |
| `lightautoml` | 12 | 0.8265 | 0.8062 | +0.0203 [+0.0059, +0.0368] | 9/0/3 | 0.0342 | 0.2051 | **INCONCLUSIVE** |
| `mljar_supervised` | 12 | 0.8265 | 0.8124 | +0.0141 [+0.0059, +0.0242] | 12/0/0 | 0.0005 | 0.0039 | **SUPERIOR** |
| `sklearn_hgb` | 12 | 0.8265 | 0.8221 | +0.0044 [-0.0014, +0.0102] | 7/0/5 | 0.2334 | 0.8145 | **COMPETITIVE_PARITY** |
| `sklearn_rf` | 12 | 0.8265 | 0.8179 | +0.0086 [-0.0017, +0.0190] | 8/0/4 | 0.2036 | 0.8145 | **COMPETITIVE_PARITY** |
| `tpot` | 12 | 0.8265 | 0.7890 | +0.0375 [+0.0221, +0.0536] | 11/0/1 | 0.0015 | 0.0103 | **SUPERIOR** |

## 1e. Fold-Matched Sensitivity (`amde_v8_automl` vs `tpot` on Surviving Folds Only)

| Kind | Metric | n | Ref Mean | TPOT Mean | Ref Adv (CI95) | W/T/L | p_raw |
|---|---|---:|---:|---:|---|---:|---:|
| binary | roc_auc | 12 | 0.9022 | 0.8971 | +0.0051 [-0.0022, +0.0131] | 9/0/3 | 0.1763 |
| multiclass | log_loss | 7 | 0.7824 | 2.9450 | +2.1626 [+0.0507, +5.7454] | 6/0/1 | 0.0312 |
| regression | rmse | 12 | 233.8197 | 25.9972 | -207.8225 [-636.1892, +9.6014] | 11/0/1 | 0.0342 |

## 2. Efficiency, Budget Overruns & Container Memory Watermark (Reported Separately)

> **Memory Warning (F-BENCH-01):** `cgroup memory.peak` is a **container-lifetime monotonically non-decreasing high-water mark** shared across all sequential folds in one container — it is **NOT** per-fold Peak RSS. Only its container max is reported below alongside `RUSAGE_SELF` (`ru_maxrss`, which omits un-waited child/forked process memory or shares CoW pages). `fit_time_s` includes framework imports and data sanitization.

| System | Completed / Attempted | Completion | Median Fit (s) | Max Fit (s) | Over 60s | Median Batch Pred (ms) | `RUSAGE_SELF` Median / Max (MiB) | Container High-Water `memory.peak` Max (MiB) | Unique / At-Max | Status Counts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `amde_v7_1_1` | 93/93 | 100.0% | 47.65 | 61.949 | 4/93 | 24.208 | 341.14 / 474.86 | 695.32 | 6 / 86 | `{'OK': 93}` |
| `amde_v8_automl` | 93/93 | 100.0% | 48.319 | 62.35 | 10/93 | 31.408 | 337.51 / 471.27 | 667.68 | 7 / 23 | `{'OK': 93}` |
| `autogluon_tabular` | 93/93 | 100.0% | 13.649 | 63.293 | 19/93 | 102.201 | 439.59 / 1517.52 | 2048.0 | 15 / 4 | `{'OK': 93}` |
| `flaml` | 93/93 | 100.0% | 60.612 | 70.737 | 93/93 | 18.562 | 316.43 / 1150.56 | 1062.91 | 8 / 30 | `{'OK': 93}` |
| `lightautoml` | 93/93 | 100.0% | 42.939 | 65.092 | 4/93 | 137.965 | 719.82 / 930.8 | 1231.17 | 8 / 80 | `{'OK': 93}` |
| `mljar_supervised` | 93/93 | 100.0% | 24.775 | 70.984 | 3/93 | 59.53 | 537.02 / 672.55 | 1055.9 | 11 / 9 | `{'OK': 93}` |
| `sklearn_hgb` | 93/93 | 100.0% | 0.377 | 3.54 | 0/93 | 2.796 | 248.44 / 279.19 | 223.91 | 14 / 1 | `{'OK': 93}` |
| `sklearn_rf` | 93/93 | 100.0% | 0.979 | 23.862 | 0/93 | 43.004 | 299.08 / 1666.0 | 1611.96 | 15 / 3 | `{'OK': 93}` |
| `tpot` | 83/93 | 89.2% | 73.571 | 85.725 | 83/83 | 10.883 | 383.93 / 417.73 | 1182.99 | 8 / 17 | `{'OK': 83, 'ERROR': 10}` |
