# Track-A Red-Team Per-Task Audit

- **Exact 31x3=93 coverage verified on ALL 9 frameworks:** `PASS` (0 missing, 0 duplicate keys).
- **Kernel cgroup `oom_kill` deltas > 0:** `0` ([])
- **Failures (`tpot` only):** `10` across tasks `[('GesturePhaseSegmentationProcessed', 359970), ('MiamiHousing2016', 361087), ('house_16H', 361079), ('houses', 361078), ('mfeat-fourier', 14), ('optdigits', 28), ('pol', 359946)]`

## Regression Per-Task Mean RMSE (Outlier Check)

| Task (tid) | amde_v7_1_1 | amde_v8_automl | autogluon_tabular | flaml | lightautoml | mljar_supervised | sklearn_hgb | sklearn_rf | tpot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `space_ga` (359933) | 0.102 | 0.101 | 0.105 | 0.105 | 0.104 | 0.106 | 0.106 | 0.114 | 0.139 |
| `wine_quality` (359935) | 0.640 | 0.636 | 0.598 | 0.597 | 0.627 | 0.627 | 0.646 | 0.599 | 0.664 |
| `Brazilian_houses` (359938) | 2696.580 | 2696.580 | 4376.813 | 3417.561 | 7.370 | 96412104.578 | 7527.835 | 4176.769 | 147.621 |
| `pol` (359946) | 4.478 | 4.529 | 4.099 | 4.064 | 5.089 | 3.182 | 5.066 | 4.902 | 40.168 |
| `boston` (359950) | 2.272 | 2.093 | 2.534 | 2.401 | 1.973 | 2.494 | 2.521 | 2.626 | 2.833 |
| `cpu_act` (361072) | 2.110 | 2.109 | 2.185 | 2.318 | 2.136 | 2.284 | 2.360 | 2.422 | 6.111 |
| `houses` (361078) | 0.215 | 0.215 | 0.208 | 0.214 | 0.215 | 0.218 | 0.227 | 0.228 | 0.346 |
| `house_16H` (361079) | 0.546 | 0.549 | 0.549 | 0.578 | 0.541 | 0.579 | 0.545 | 0.549 | 0.568 |
| `Bike_Sharing_Demand` (361082) | 98.348 | 98.382 | 98.612 | 98.975 | 101.259 | 100.151 | 99.687 | 102.406 | 112.363 |
| `MiamiHousing2016` (361087) | 0.142 | 0.143 | 0.140 | 0.141 | 0.157 | 0.153 | 0.157 | 0.161 | 0.255 |
| `analcatdata_supreme` (361093) | 0.080 | 0.082 | 0.088 | 0.075 | 0.079 | 0.083 | 0.082 | 0.089 | 0.083 |
| `visualizing_soil` (361094) | 0.038 | 0.038 | 0.035 | 0.024 | 0.068 | 0.063 | 0.074 | 0.033 | 0.817 |

## Mean Task Rank Across All 9 Frameworks (Lower = Better, 1 = Best)

### `binary` — `roc_auc` (`n=12` common complete tasks)
`lightautoml`: **3.04**, `autogluon_tabular`: **3.38**, `mljar_supervised`: **4.42**, `amde_v7_1_1`: **4.46**, `flaml`: **4.96**, `sklearn_hgb`: **5.50**, `amde_v8_automl`: **5.62**, `sklearn_rf`: **6.25**, `tpot`: **7.38**

### `binary` — `balanced_accuracy` (`n=12` common complete tasks)
`amde_v8_automl`: **3.50**, `autogluon_tabular`: **3.50**, `amde_v7_1_1`: **3.92**, `sklearn_hgb`: **4.17**, `flaml`: **4.92**, `sklearn_rf`: **5.00**, `lightautoml`: **5.79**, `mljar_supervised`: **6.21**, `tpot`: **8.00**

### `binary` — `log_loss` (`n=12` common complete tasks)
`autogluon_tabular`: **2.75**, `mljar_supervised`: **4.17**, `lightautoml`: **4.42**, `amde_v8_automl`: **5.00**, `flaml`: **5.00**, `amde_v7_1_1`: **5.17**, `sklearn_hgb`: **5.17**, `sklearn_rf`: **5.42**, `tpot`: **7.92**

### `multiclass` — `log_loss` (`n=7` common complete tasks)
`autogluon_tabular`: **1.43**, `lightautoml`: **2.86**, `flaml`: **3.71**, `amde_v7_1_1`: **4.86**, `amde_v8_automl`: **4.86**, `mljar_supervised`: **5.43**, `sklearn_rf`: **6.86**, `sklearn_hgb`: **7.29**, `tpot`: **7.71**

### `multiclass` — `balanced_accuracy` (`n=7` common complete tasks)
`amde_v8_automl`: **3.79**, `sklearn_hgb`: **3.86**, `lightautoml`: **3.93**, `amde_v7_1_1`: **4.36**, `autogluon_tabular`: **4.64**, `sklearn_rf`: **5.07**, `flaml`: **5.14**, `mljar_supervised`: **6.36**, `tpot`: **7.86**

### `regression` — `rmse` (`n=12` common complete tasks)
`amde_v7_1_1`: **3.29**, `flaml`: **3.33**, `amde_v8_automl`: **3.38**, `autogluon_tabular`: **4.08**, `lightautoml`: **4.17**, `mljar_supervised`: **5.83**, `sklearn_hgb`: **6.25**, `sklearn_rf`: **6.67**, `tpot`: **8.00**

### `regression` — `r2` (`n=12` common complete tasks)
`flaml`: **3.08**, `amde_v7_1_1`: **3.50**, `amde_v8_automl`: **3.67**, `autogluon_tabular`: **3.88**, `lightautoml`: **4.00**, `mljar_supervised`: **5.83**, `sklearn_hgb`: **6.42**, `sklearn_rf`: **6.46**, `tpot`: **8.17**

## Sensitivity: Regression Excluding `Brazilian_houses` (`359938`, `n=11`, Holm `m=8`)

| Contender | n | V8 Mean RMSE | Oth Mean RMSE | Mean R2 Diff (V8-Oth) | W/T/L (RMSE) | p_raw (RMSE) | p_holm (RMSE) | p_raw (log RMSE) | p_holm (log RMSE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_v7_1_1` | 11 | 9.898 | 9.906 | +0.0011 | 4/1/6 | 0.5566 | 1.0000 | 0.5566 | 1.0000 |
| `autogluon_tabular` | 11 | 9.898 | 9.923 | -0.0019 | 5/1/5 | 0.7002 | 1.0000 | 0.8984 | 1.0000 |
| `flaml` | 11 | 9.898 | 9.954 | +0.0018 | 5/0/6 | 0.7646 | 1.0000 | 0.7646 | 1.0000 |
| `lightautoml` | 11 | 9.898 | 10.204 | +0.0003 | 6/1/4 | 0.3203 | 0.9609 | 0.3652 | 0.9609 |
| `mljar_supervised` | 11 | 9.898 | 9.995 | +0.0094 | 9/0/2 | 0.1016 | 0.5078 | 0.0674 | 0.3369 |
| `sklearn_hgb` | 11 | 9.898 | 10.134 | +0.0104 | 10/0/1 | 0.0029 | **0.0205** | 0.0029 | **0.0205** |
| `sklearn_rf` | 11 | 9.898 | 10.375 | +0.0111 | 9/0/2 | 0.0322 | 0.1934 | 0.0830 | 0.3369 |
| `tpot` | 11 | 9.898 | 14.940 | +0.1849 | 11/0/0 | 0.0010 | **0.0078** | 0.0010 | **0.0078** |

## Sensitivity: Binary & Multiclass `balanced_accuracy` (Metric AMDE Optimizes)

### `binary` (`n=12`, Holm `m=8`)
| Contender | V8 Mean | Oth Mean | Diff (V8-Oth) | W/T/L | p_raw | p_holm |
|---|---:|---:|---:|---:|---:|---:|
| `amde_v7_1_1` | 0.8265 | 0.8299 | -0.0034 | 4/4/4 | 0.8438 | 1.0000 |
| `autogluon_tabular` | 0.8265 | 0.8239 | +0.0026 | 5/0/7 | 0.8501 | 1.0000 |
| `flaml` | 0.8265 | 0.8136 | +0.0129 | 8/1/3 | 0.1514 | 0.7568 |
| `lightautoml` | 0.8265 | 0.8062 | +0.0203 | 9/0/3 | 0.0342 | 0.2051 |
| `mljar_supervised` | 0.8265 | 0.8124 | +0.0141 | 12/0/0 | 0.0005 | **0.0039** |
| `sklearn_hgb` | 0.8265 | 0.8221 | +0.0044 | 7/0/5 | 0.2334 | 0.8145 |
| `sklearn_rf` | 0.8265 | 0.8179 | +0.0086 | 8/0/4 | 0.2036 | 0.8145 |
| `tpot` | 0.8265 | 0.7890 | +0.0375 | 11/0/1 | 0.0015 | **0.0103** |

### `multiclass` (`n=7`)
| Contender | V8 Mean | Oth Mean | Diff (V8-Oth) | W/T/L | p_raw |
|---|---:|---:|---:|---:|---:|
| `amde_v7_1_1` | 0.6598 | 0.6572 | +0.0025 | 3/1/3 | 0.8438 |
| `autogluon_tabular` | 0.6598 | 0.6523 | +0.0075 | 4/0/3 | 0.6875 |
| `flaml` | 0.6598 | 0.6541 | +0.0056 | 5/0/2 | 0.6875 |
| `lightautoml` | 0.6598 | 0.6523 | +0.0075 | 4/0/3 | 0.4688 |
| `mljar_supervised` | 0.6598 | 0.6365 | +0.0233 | 5/0/2 | 0.2188 |
| `sklearn_hgb` | 0.6598 | 0.6592 | +0.0006 | 4/0/3 | 0.9375 |
| `sklearn_rf` | 0.6598 | 0.6549 | +0.0049 | 5/0/2 | 0.2969 |
| `tpot` | 0.6598 | 0.5987 | +0.0611 | 6/0/1 | 0.0781 |

## Memory Audit (Container-Lifetime `cgroup memory.peak` Watermark vs `RUSAGE_SELF`)

> **Warning (F-BENCH-01):** `cgroup memory.peak` is strictly monotonically non-decreasing inside one container across all sequential folds — do **not** interpret its median as per-fold Peak RSS.

- `amde_v7_1_1`: container max=`695.32 MiB` (`86/93` folds at max); `RUSAGE_SELF` median=`341.14 MiB`, max=`474.86 MiB`
- `amde_v8_automl`: container max=`667.68 MiB` (`23/93` folds at max); `RUSAGE_SELF` median=`337.51 MiB`, max=`471.27 MiB`
- `autogluon_tabular`: container max=`2048.00 MiB` (`4/93` folds at max); `RUSAGE_SELF` median=`439.59 MiB`, max=`1517.52 MiB`
- `flaml`: container max=`1062.91 MiB` (`30/93` folds at max); `RUSAGE_SELF` median=`316.43 MiB`, max=`1150.56 MiB`
- `lightautoml`: container max=`1231.17 MiB` (`80/93` folds at max); `RUSAGE_SELF` median=`719.82 MiB`, max=`930.80 MiB`
- `mljar_supervised`: container max=`1055.90 MiB` (`9/93` folds at max); `RUSAGE_SELF` median=`537.02 MiB`, max=`672.55 MiB`
- `sklearn_hgb`: container max=`223.91 MiB` (`1/93` folds at max); `RUSAGE_SELF` median=`248.44 MiB`, max=`279.19 MiB`
- `sklearn_rf`: container max=`1611.96 MiB` (`3/93` folds at max); `RUSAGE_SELF` median=`299.08 MiB`, max=`1666.00 MiB`
- `tpot`: container max=`1182.99 MiB` (`17/83` folds at max); `RUSAGE_SELF` median=`383.93 MiB`, max=`417.73 MiB`

## Failures Detail

- `tpot` `GesturePhaseSegmentationProcessed` (`tid=359970`, fold `0`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `GesturePhaseSegmentationProcessed` (`tid=359970`, fold `2`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `mfeat-fourier` (`tid=14`, fold `2`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `optdigits` (`tid=28`, fold `2`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `pol` (`tid=359946`, fold `0`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `pol` (`tid=359946`, fold `2`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `MiamiHousing2016` (`tid=361087`, fold `0`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `houses` (`tid=361078`, fold `0`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `house_16H` (`tid=361079`, fold `0`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
- `tpot` `house_16H` (`tid=361079`, fold `2`): `ERROR` / `Exception` — No individuals could be evaluated in the initial population as the max_eval_mins time limit was reached before any indiv
