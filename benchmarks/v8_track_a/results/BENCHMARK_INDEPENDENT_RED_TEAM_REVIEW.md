# AMDE V8.0.0 — Track-A Independent Red-Team Review & Audit

> **Status:** `AUDITED` — Strictly separates engineering **smoke**, **pilot**, **full (`31 × 3 = 93` folds/framework)**, and independent **`rerun5`** reproducibility verification.

## 1. Stage Separation Guarantee
| Stage | Run IDs | Purpose | Used in Quality Verdicts? |
|---|---|---|---|
| **Smoke** (`3` synthetic tasks, `15s`) | `52223819049`, `52224408105`, `52224903605`, `52225467456` | Verify Docker builds, APIs, cgroup v2, timeout cleanup (`9/9` py3.12 verified; `gama==23.0.0.post1` marked `NOT_COMPATIBLE_WITH_PY312`) | **NO** |
| **Pilot** (`4` smallest tasks, fold `0`, `30s`) | `52224912821` (`7` fw, `28/28 OK`), `52225477007` (`lightautoml`, `4/4 OK`) | Verify offline `--network=none` OpenML cache & cgroup limits before `full` | **NO** |
| **Full** (`31` tasks × folds `0,1,2`, `60s`) | `52225559410` (`7` fw), `52225999514` (`tpot`, `lightautoml`) | Primary paired statistical comparison (`837` records: `827 OK`, `10 ERROR` in `tpot`) | **YES** |
| **Rerun5** (`5` tasks × fold `0`, `60s`) | `52245557498` (`9` fw) | Independent reproducibility check vs `full` fold `0` | **Reproducibility only** |

## 2. Red-Team Findings Across Mandatory Dimensions

### A. Data Leakage (`PASS`)
- `run_fold.py` uses official OpenML outer CV splits (`repeat=0, fold=0,1,2`).
- `_encode_numeric_train_only` fits `SimpleImputer` + `OrdinalEncoder` strictly on `X_train` and applies `.transform(X_test)`.
- `flaml` categorical levels are cast using `X_train` categories only.
- `y_test` is never passed into `_run_framework_inner` and is read solely after `fit()` and `predict()`/`predict_proba()` finish.
- Zero network inside timed containers (`docker run --rm --network=none`).

### B. Task-Family Overlap & Holdout Isolation (`PASS WITH DISCLOSURES`)
- `BENCHMARK_TASKS_V2.json` (`a30a90b196011b80ff2dae20924431f29332aab75c6546112ad8d58f30aa5f89`): **`0` `P-HOLDOUT-LOCKED` overlap** verified against all `101` locked records by OpenML `did`, `portal_id`, `source_url` digits, normalized `name`/`generating_family_id`/`aliases`, **and** substring family audit.
- Substring audit caught and removed `Satellite` (`did=40900`, `landsat_satimage` family matching locked `satimage` `did=182`), replacing it with `spambase` (`did=44, tid=43, P-TRAIN`).
- **Cross-task family disclosure:** `wine-quality-white` (cls `did=40498`) and `wine_quality` (reg `did=287`) derive from the same UCI/Vinho-Verde wine source across distinct task types.
- **Registry partition disclosure (`31` tasks):** `15` `NONE` (unseen in registry), `11` `P-TRAIN`, `2` `EXCLUDED_DUP` (duplicates of `P-TRAIN`, not locked), `2` `CANDIDATE_PENDING_HUMAN_REVIEW`, `1` `P-DEV-CAL`.
  - **Empirical leakage/overfitting check (`amde_v8_automl` vs `autogluon_tabular`):** `UNSEEN_NONE (n=15)`: **`W/T/L = 6/1/8`** vs `IN_REG (n=16)`: **`W/T/L = 3/0/13`** — zero evidence of in-registry overfitting.
- **Scope disclaimer:** Filtered resource-constrained public cohort (`31` datasets) — **NOT** the full official 71+33 AMLB or TabArena leaderboard.

### C. Fairness & Metric/Objective Mismatch (`KEY LIMITATION`)
- All `9` frameworks ran in identical `python:3.12-slim` Docker containers with verified kernel cgroup v2 limits (`env_*.json` `9/9`: `cpu.max="200000 100000"`, `memory.max="2147483648"`, `memory.swap.max="0"`, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`).
- **Critical objective mismatch disclosed:** `AMDEClassifier` (`[v7-compat]` backend) only exposes `balanced_accuracy`, `accuracy`, and `macro_f1` — it has **no** `roc_auc` or `log_loss` training objective, while `flaml`, `autogluon_tabular`, `lightautoml`, `mljar_supervised`, and `tpot` explicitly optimized `roc_auc` (binary) and `log_loss` (multiclass).
  - **Impact visible in data:** On `balanced_accuracy` (the metric AMDE optimizes), `amde_v8_automl` ties **`#1` rank (`3.50`) on binary** (`12W/0L` vs `mljar` `p_raw=0.0005`, `11W/1L` vs `tpot` `p_raw=0.0015`, `9W/3L` vs `lightautoml` `p_raw=0.0342`) and ranks **`#1` (`3.79`) on multiclass** (`n=7`), whereas on primary `roc_auc`/`log_loss` it trails `autogluon_tabular`/`lightautoml` at `COMPETITIVE_PARITY` / `INCONCLUSIVE`.
  - **Top V8.1 product takeaway:** Add native `roc_auc` and `log_loss` optimization objectives to `AMDEClassifier`.
- **Competitor runtime compatibility:** `flaml`, `tpot`, and `lightautoml` pinned `scikit-learn>=1.6,<1.8` (API removals in `1.10+`); `tpot` pinned `setuptools<81`; `lightautoml` pinned CPU `torch>=2.2,<2.7`; `gama==23.0.0.post1` (latest PyPI) pins `scikit-learn<1.3,>=1.1.0` (no `cp312` wheel) and is honestly recorded as `NOT_COMPATIBLE_WITH_PY312`.
- **`amde_v8_automl` vs `amde_v7_1_1`:** Both invoke the `[v7-compat]` `AMDEClassifier`/`AMDERegressor` backend (`amde_v8_automl` runs pure-Python fallback with **0** native binaries; `amde_v7_1_1` includes `amde-v7-native` Rust wheel); accuracy is at parity (`COMPETITIVE_PARITY`, `36/93` identical `primary_value`, `p_holm=1.0`). Prior container-`memory.peak` comparison (`614.84` vs `695.32 MiB`) is **withdrawn** because `cgroup memory.peak` is a monotonic container-lifetime high-water mark (`86/93` `v7.1.1` folds pinned at `695.32 MiB`); per-process `RUSAGE_SELF` medians differ by only **`3.63 MiB`** (`337.51` vs `341.14 MiB`, ~1%).

### D. Missing Results, Outliers & Survivorship Bias (`DISCLOSED`)
- **`8/9` frameworks:** **`93/93` (`100.0%`) completion**, `0` timeouts, `0` OOM kills (`oom_kill_delta=0` across all `837` runs).
- **`tpot`:** **`83/93` (`89.2%`) completion**; `10` `ERROR` records across `7` larger datasets (`GesturePhaseSegmentationProcessed`, `MiamiHousing2016`, `house_16H`, `houses`, `mfeat-fourier`, `optdigits`, `pol`) due to `max_eval_time_mins=0.25` (15s/candidate) expiring before initial-population evaluation completed. Every task retained `1–2` surviving folds, so `n=12`/`n=7` was preserved, **introducing mild survivorship bias** in `tpot`'s task means on those `7` tasks.
- **`cgroup_verified=827/837`:** All `10` non-`cgroup_before` records are the `10` `tpot` `ERROR` exceptions written inside `_child_main`'s `except Exception` branch; `env_tpot.json` confirms cgroup v2 (`2 vCPU / 2 GiB / 0 swap`) was active for the container.
- **Extreme regression outlier (`Brazilian_houses`, `359938`):** Raw RMSE means are dominated by `Brazilian_houses` (`lightautoml` `linear_l2` achieved **`7.370`** across all 3 folds with `R2≈1.000` — genuinely accurate on an additive-linear target; `mljar_supervised` blew up to **`289,232,811.99`** on fold 0). **Corrected diagnosis (F-BENCH-04):** AMDE **already** solved fold 0 linearly (`15.895525`, `R2=0.999998`), then fell back to tree-scale errors on folds 1–2 (`4388.77` / `3685.07`). The real issue is **fold-to-fold candidate-selection instability**, NOT missing linear models. Sensitivity checks report `log_rmse_ratio` / `R2` and `11`-task regression excluding `Brazilian_houses` (Holm `m=8`: `sklearn_hgb` `p_holm=0.0205`, `tpot` `p_holm=0.0078`; other 6 contenders `p_holm >= 0.1934`).

### E. Statistical Validity & Power (`PASS`)
- Inference unit is the **task-clustered mean** across folds `0, 1, 2` (never treating `3 × 31` folds as independent samples).
- Paired two-sided Wilcoxon signed-rank + 10,000-resample paired bootstrap CI95 + Holm-Bonferroni (`alpha=0.05`, `m=8` contenders per task kind).
- `binary (n=12)` and `regression (n=12)` meet the `n>=12` power floor; **`multiclass (n=7)` is explicitly labelled `INCONCLUSIVE_UNDERPOWERED`**.
- Only **`amde_v8_automl` vs `sklearn_hgb` on regression** survived `m=8` Holm-Bonferroni (`p_holm=0.0117` raw RMSE, `0.0117` `log_rmse_ratio`, `0.0391` `R2` -> **`SUPERIOR`**). `sklearn_hgb`/`sklearn_rf` are clearly separated as non-AutoML reference estimators.
- Note on `cgroup memory.peak` vs `RUSAGE` (F-BENCH-01): `cgroup memory.peak` is a container-lifetime monotonic high-water mark shared across all sequential folds in one container — **NOT** per-fold RSS (max only should be compared; `autogluon_tabular` touched `2048.00 MiB` cap with `oom_kill_delta=0`, while `amde_v8_automl` stayed at max `667.68 MiB` and `amde_v7_1_1` at max `695.32 MiB`). `RUSAGE_SELF` medians were `337.51 MiB` (`amde_v8_automl`) vs `341.14 MiB` (`amde_v7_1_1`).
- Note on competitor presets/overruns (F-BENCH-03): `tpot` used `search_space='linear'` + `max_eval_time_mins=0.25`, exceeded `60s` on `83/83` completed folds (`median 73.571s`, `max 85.725s`), and hit multiclass `log_loss` blowups (`13.3734`, `5.4917`); `flaml` exceeded `60s` on `93/93`; `autogluon_tabular` ran default `medium_quality` (`median 13.649s`); `mljar_supervised` hardcoded `mode='Explain'`. `multiclass (n=7, m=8)` has mathematical floor `min p_holm = 0.1250 > 0.05`.

### F. Reproducibility (`AUDITED — 45/45 PAIRS, WALL-CLOCK MODEL-SELECTION DRIFT DISCLOSED`)
- Exact wheel/sdist SHA-256s, OpenML task/split cache, `env_full/`, **`env_rerun5/`**, **`provenance/base_image_digest.txt`**, **`provenance/host_info_summary.json`**, and raw JSONL SHA-256 checksums are now all archived in Git. `pip_freeze_*.txt` matched `9/9` identically; `env_*.json` differed on `stage` (`9/9`) and `platform` (`azure -> aws` on `3/9`: `amde_v7_1_1`, `sklearn_hgb`, `sklearn_rf`).
- **`rerun5` (`52245557498`, `45/45` status match):** `35/45` primary exact (`<=1e-4`), `41/45` primary close (`<=1%`), **`31/45` all-metrics exact**, **`18/45` exact `model_size_kib`**. `autogluon_tabular`, `sklearn_hgb`, and `sklearn_rf` matched **`5/5` metrics AND model size**; `flaml` and `mljar_supervised` matched `5/5` metrics with size jitter; `lightautoml` (`1/5` all-metrics exact; `wdbc` `sz 2232.9->1321.26 KiB`, `log_loss 0.1815->0.1613`, `ilpd` `log_loss 0.5439->0.5446`) and `tpot` (`3/5` exact) drifted; `amde_v8_automl` reproduced **`0/5` identical model sizes**, **`1/5` all-metrics exact**, `2/5` primary exact (`boston` `+18.15%`, `ilpd` `bacc -12.0 pp` at identical `roc_auc`, `space_ga` `10.7x` size swing) driven by `AMDE4Engine` multi-worker pool scheduling (`src/amde/engine.py`). See `RERUN5_REPRODUCIBILITY_AUDIT.md`.

### G. Independent `analyze_benchmark.py` Code Audit (`REMEDIATED 2026-12-28`)
- Task-clustered fold averaging confirmed (`scores[fw][kind][task_id]` averaged before Wilcoxon / bootstrap / W-T-L — folds are never treated as independent samples).
- Exact orientation check: `diffs = (ref - oth) if hib else (oth - ref)` -> positive delta always means `reference` outperforms contender.
- Multiplicity correction: Holm-Bonferroni (`alpha=0.05`) computed independently per task kind (`m=8` contenders); `multiclass` `n=7, m=8` floor (`min p_holm = 0.1250`) documented explicitly.
- Post-audit fixes applied: switched to `statistics.median` (true even-length median), excluded `tmp_one.json` and added duplicate-key guard, replaced broad `except Exception: pass` around plot generation with explicit `ImportError` handling, separated container-lifetime `cgroup memory.peak` max from `RUSAGE_SELF`, and added `n=11` / `balanced_accuracy` Holm + `tpot` fold-matched checks.
