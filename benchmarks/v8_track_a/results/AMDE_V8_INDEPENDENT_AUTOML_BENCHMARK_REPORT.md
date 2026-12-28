# AMDE V8.0.0 — Independent Track-A AutoML Benchmark Report

> **Cohort:** `AMDE-V8-AMLB-NonLocked-TrackA-v2` (`19` classification: `12` binary + `7` multiclass; `12` regression; `31` total; **`0` `P-HOLDOUT-LOCKED` overlap** by `did`, alias, and substring family audit; `Satellite` `did=40900` replaced with `spambase` `did=44`).
> **Compute:** Isolated offline Docker (`--network=none --cpus=2 --memory=2g --memory-swap=2g`), `60s`/fold, OpenML outer folds `0, 1, 2`.
> **Scope Note:** Filtered resource-constrained benchmark — NOT the full official AMLB/TabArena leaderboard. `gama==23.0.0.post1` (latest on PyPI) pins `scikit-learn<1.3,>=1.1.0` (no `cp312` wheel) and is recorded as `NOT_COMPATIBLE_WITH_PY312`.

# AMDE V8 Track-A Independent AutoML Benchmark — Statistical Report

- **Reference system:** `amde_v8_automl`
- **Total fold-runs processed:** `837` (failures/non-OK: `10`)
- **Inference unit:** Clustered per-task mean across folds `0, 1, 2` (Holm-Bonferroni `alpha=0.05`, 10,000-resample paired bootstrap CI95, W/T/L tol=`1e-4`).
- **Orientation:** `mean_advantage_ref > 0` means `reference` outperformed the contender.

## 1. Predictive Quality — Paired Comparisons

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

## 1b. Regression Scale-Invariant Sensitivity Check (`log_rmse_ratio` & `R2`)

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

## 2. Efficiency & Reliability (Reported Separately)

| System | Completed / Attempted | Completion | Median Fit (s) | Median Batch Pred (ms) | Median Peak RSS (MiB) | Status Counts |
|---|---:|---:|---:|---:|---:|---|
| `amde_v7_1_1` | 93/93 | 100.0% | 47.65 | 24.208 | 695.32 | `{'OK': 93}` |
| `amde_v8_automl` | 93/93 | 100.0% | 48.319 | 31.408 | 614.84 | `{'OK': 93}` |
| `autogluon_tabular` | 93/93 | 100.0% | 13.649 | 102.201 | 1187.08 | `{'OK': 93}` |
| `flaml` | 93/93 | 100.0% | 60.612 | 18.562 | 517.93 | `{'OK': 93}` |
| `lightautoml` | 93/93 | 100.0% | 42.939 | 137.965 | 1231.17 | `{'OK': 93}` |
| `mljar_supervised` | 93/93 | 100.0% | 24.775 | 59.53 | 936.35 | `{'OK': 93}` |
| `sklearn_hgb` | 93/93 | 100.0% | 0.377 | 2.796 | 194.01 | `{'OK': 93}` |
| `sklearn_rf` | 93/93 | 100.0% | 0.979 | 43.004 | 474.96 | `{'OK': 93}` |
| `tpot` | 83/93 | 89.2% | 73.571 | 10.883 | 893.16 | `{'OK': 83, 'ERROR': 10}` |


See companion artifacts in this directory:
- `BENCHMARK_INDEPENDENT_AUDIT.md` — raw JSONL SHA-256 checksums, `env_*.json` `9/9` verification, and `827/837` `cgroup_before` note.
- `BENCHMARK_FAILURES.csv` — all `10` non-OK fold records (`tpot` only).
- `BENCHMARK_INDEPENDENT_RED_TEAM_REVIEW.md` — leakage, holdout/family overlap, objective mismatch, survivorship, power, and memory audit.
- `RED_TEAM_PER_TASK_AUDIT.md` — per-task regression RMSE table, mean task ranks, `Brazilian_houses`-excluded sensitivity (`n=11`), and `balanced_accuracy` tables.
- `ENGINEERING_SMOKE_AND_PILOT_LOG.md` — strictly separate engineering `smoke` and `pilot` logs (NOT performance evidence).
- `RERUN5_REPRODUCIBILITY_AUDIT.md` — independent `5` tasks × fold `0` × `9` frameworks reproducibility audit (`52245557498`).
- `plots/win_tie_loss.png`, `plots/completion_coverage.png`, `plots/efficiency_memory_latency.png` — visual summaries.
