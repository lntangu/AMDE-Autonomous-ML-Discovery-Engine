# AMDE V8 — Benchmark Methodology & Evidence Guide

Canonical methodology for **AMDE V8** empirical evaluations. *(Historical AMDE 4.0.2 methodology remains preserved at [`docs/BENCHMARK_METHODOLOGY.md`](../BENCHMARK_METHODOLOGY.md).)*

## 1. Two Distinct Protocols — Never Mix

| Campaign | Engine Benchmarked | Tasks / Budget | Primary Report & Raw Evidence |
|---|---|---|---|
| **Track-A Constrained AutoML** (`v8.0.0`) | Pure-Python `amde_automl-8.0.0[v7-compat]` (`AMDEClassifier` / `AMDERegressor`) | `31` OpenML tasks (`12` binary, `7` multiclass, `12` regression) × `3` folds × `9` systems = `837` fold-runs (`827 OK`, `10 ERROR` all `tpot`), `2 vCPU` / `2 GiB`, nominal `60s` | [`benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](../../benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md) · [`SHA256SUMS_TRACK_A.txt`](../../benchmarks/v8_track_a/results/SHA256SUMS_TRACK_A.txt) |
| **Head-to-Head V7.1.1 vs V8** | `AMDE4Engine` (V7.1.1) vs `AdaptiveDiscoveryEngine` (`v8_adaptive_cpu`, zero GBDT) | `6` datasets × `3` seeds, `n_jobs=1`, `8.0s` budget | [`docs/releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md`](../releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md) · [`evidence/v711_vs_v8_breakthrough_bench_v2.json`](../../evidence/v711_vs_v8_breakthrough_bench_v2.json) |

## 2. Track-A Statistical Protocol

- **Clustering:** Paired per-task clustered Wilcoxon signed-rank tests (aggregating across folds per task to prevent pseudoreplication).
- **Multiple comparisons:** Holm-Bonferroni correction at `alpha=0.05` (`m=8` competitor comparisons against AMDE V8).
- **Cohort power disclosure:** Multiclass (`n=7`, `m=8`) has minimum possible `p_holm = 0.1250 > 0.05`, so multiclass results are statistically underpowered / inconclusive.
- **Sensitivity analysis:** Regression (`n=12`) is dominated in raw RMSE scale by `Brazilian_houses` (`tid=359938`); report both full cohort (`n=12`) and sensitivity cohort excluding `Brazilian_houses` (`n=11`).
- **Dataset & split provenance:** `31` OpenML tasks with `0` overlap against `P-HOLDOUT-LOCKED`; frozen container image `python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76`.

## 3. Mandatory Track-A Fairness & Limitation Disclosures

- **Not universal superiority / not AMLB/TabArena:** Constrained `31`-task Track-A is not an official AMLB or TabArena leaderboard.
- **Objective mismatch:** `AMDEClassifier` optimizes `balanced_accuracy`, `accuracy`, or `macro_f1` only (not `roc_auc`/`log_loss`).
- **Preset & wall-clock asymmetries:** `tpot` (`search_space='linear'`, `83/83 > 60s`, `10` errors), `flaml` (`93/93 > 60s`), `autogluon_tabular` (`medium_quality`, median `13.65s`), `mljar_supervised` (`Explain`). `fit_time_s` includes imports/sanitization.
- **Memory metric correction:** Container-lifetime monotonic `cgroup memory.peak` is **not** per-fold RSS (`RUSAGE_SELF` median: `337.51` vs `341.14 MiB` for V8 vs V7.1.1).
- **Environment skew:** Heterogeneous AWS/Azure CPUs (`benchmarks/v8_track_a/provenance/host_info_summary.json`); differing `scikit-learn` versions (`1.10.0` vs `1.9.1` vs `1.7.2`).
- **Reproducibility (`rerun5`):** `5` tasks × fold `0` × `9` systems = `45` pairs (`0/9` `pip_freeze` diffs). AMDE V8 achieved **`2/5` primary exact**, **`4/5` within `1%`**, **`1/5` all-metrics exact**, **`0/5` model-size exact** due to wall-clock `time_budget` drift in `EGADAController`.

## 4. Reproducing Statistical Analysis (Without Re-Running Expensive Training)

Verify raw artifact integrity first using `SHA256SUMS_TRACK_A.txt` inside `benchmarks/v8_track_a/results/`, then inspect the raw JSONLs and archived analysis scripts in `benchmarks/v8_track_a/`. Do not overwrite historical raw JSONL files; create a new versioned directory for future campaigns.
