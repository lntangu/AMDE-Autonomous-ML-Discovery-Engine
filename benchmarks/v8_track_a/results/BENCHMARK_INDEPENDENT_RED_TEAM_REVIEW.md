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
- **`amde_v8_automl` vs `amde_v7_1_1`:** Both invoke the `[v7-compat]` `AMDEClassifier`/`AMDERegressor` backend; accuracy is at parity (`COMPETITIVE_PARITY`), while `amde_v8_automl` recorded lower container `cgroup memory.peak` (`614.84` median / `667.68` max MiB vs `695.32` / `695.32` MiB).

### D. Missing Results, Outliers & Survivorship Bias (`DISCLOSED`)
- **`8/9` frameworks:** **`93/93` (`100.0%`) completion**, `0` timeouts, `0` OOM kills (`oom_kill_delta=0` across all `837` runs).
- **`tpot`:** **`83/93` (`89.2%`) completion**; `10` `ERROR` records across `7` larger datasets (`GesturePhaseSegmentationProcessed`, `MiamiHousing2016`, `house_16H`, `houses`, `mfeat-fourier`, `optdigits`, `pol`) due to `max_eval_time_mins=0.25` (15s/candidate) expiring before initial-population evaluation completed. Every task retained `1–2` surviving folds, so `n=12`/`n=7` was preserved, **introducing mild survivorship bias** in `tpot`'s task means on those `7` tasks.
- **`cgroup_verified=827/837`:** All `10` non-`cgroup_before` records are the `10` `tpot` `ERROR` exceptions written inside `_child_main`'s `except Exception` branch; `env_tpot.json` confirms cgroup v2 (`2 vCPU / 2 GiB / 0 swap`) was active for the container.
- **Extreme regression outlier (`Brazilian_houses`, `359938`):** Raw RMSE means are dominated by `Brazilian_houses` (`lightautoml` `linear_l2` achieved **`7.370`** vs tree-dominated systems `2,696–7,528` and `mljar_supervised` **`96,412,104.578`**!). Sensitivity checks report **both** scale-invariant `log_rmse_ratio` / `R2` **and** `11`-task regression excluding `Brazilian_houses`, where **`amde_v8_automl` has the lowest mean RMSE (`9.898`) of all 9 frameworks**.
  - **Second V8.1 product takeaway:** Add regularized linear models (Ridge/Huber/ElasticNet) to regression candidate pools for collinear/linear-additive targets.

### E. Statistical Validity & Power (`PASS`)
- Inference unit is the **task-clustered mean** across folds `0, 1, 2` (never treating `3 × 31` folds as independent samples).
- Paired two-sided Wilcoxon signed-rank + 10,000-resample paired bootstrap CI95 + Holm-Bonferroni (`alpha=0.05`, `m=8` contenders per task kind).
- `binary (n=12)` and `regression (n=12)` meet the `n>=12` power floor; **`multiclass (n=7)` is explicitly labelled `INCONCLUSIVE_UNDERPOWERED`**.
- Only **`amde_v8_automl` vs `sklearn_hgb` on regression** survived `m=8` Holm-Bonferroni (`p_holm=0.0117` raw RMSE, `0.0117` `log_rmse_ratio`, `0.0391` `R2` -> **`SUPERIOR`**). `sklearn_hgb`/`sklearn_rf` are clearly separated as non-AutoML reference estimators.
- Note on `cgroup memory.peak` vs `RUSAGE`: `cgroup memory.peak` is a container-lifetime high-water mark (monotonically non-decreasing across folds inside one container); `autogluon_tabular` touched `2048.00 MiB` (`oom_kill_delta=0`), while `amde_v8_automl` stayed at max **`667.68 MiB`** (`3.1x` lower peak).

### F. Reproducibility (`AUDITED — 45/45 PAIRS, WALL-CLOCK MODEL-SELECTION DRIFT DISCLOSED`)
- Exact wheel/sdist SHA-256s, OpenML task/split cache, container `env_*.json`, `pip_freeze_*.txt` (`18` files, **`ENV_AND_PIP_FREEZE_DIFFS: []`** between `full` and `rerun5`), and raw JSONL SHA-256 checksums (`BENCHMARK_INDEPENDENT_AUDIT.md`) are archived.
- **`rerun5` (`52245557498`, `9/9 completed/success`, `45/45` status match & `cgroup_ok=45/45`):** `35/45` exact (`<=1e-4`), `41/45` close (`<=1%`). `autogluon_tabular`, `flaml`, `mljar_supervised`, `sklearn_hgb`, and `sklearn_rf` matched **`5/5` (`0.0` diff)**; `lightautoml` (`3/5` exact, `5/5 <=1%`) and `tpot` (`3/5` exact, `5/5 <=1%` primary, `wdbc` `log_loss 0.0805 -> 0.3844`) showed mild model-selection drift; `amde_v7_1_1` (`2/5` exact/near, max `3.31%`) and `amde_v8_automl` (`2/5` exact, `4/5 <=1%`, `boston` `1.7419 -> 2.0582` / `18.15%`, `sz_kib 1237.5 -> 1130.5`, `fit 34.3s -> 19.6s`) showed **real model/prediction-selection nondeterminism** driven by wall-clock/worker scheduling — NOT mere timing noise. See `RERUN5_REPRODUCIBILITY_AUDIT.md`.

### G. Independent `analyze_benchmark.py` Code Audit (`PASS`)
- Task-clustered fold averaging confirmed (`scores[fw][kind][task_id]` averaged before Wilcoxon / bootstrap / W-T-L — folds are never treated as independent samples).
- Exact orientation check: `diffs = (ref - oth) if hib else (oth - ref)` -> positive delta always means `reference` outperforms contender.
- Multiplicity correction: Holm-Bonferroni (`alpha=0.05`) computed independently per task kind (`m=8` contenders).
- No leakage, no dropped failures (`BENCHMARK_FAILURES.csv` retains all `10` `tpot` errors), no conflation of throughput/RAM with quality.
