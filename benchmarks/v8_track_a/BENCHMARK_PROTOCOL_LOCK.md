# AMDE V8.0.0 — Independent AutoML Benchmark Protocol Lock (`LOCKED`)

> **Status:** `LOCKED_PRE_EXECUTION` — Locked strictly before any benchmark evaluation run.
> - **Cohort:** `AMDE-V8-AMLB-NonLocked-TrackA-v2` (**`19` classification (`12` binary + `7` multiclass) + `12` regression = `31` unique datasets**, **`0` `P-HOLDOUT-LOCKED` overlap verified by both OpenML `did` and normalized name/alias**)
> - **`v8.0.0` release commit SHA:** `8dde48c3fdacf83e0244e15addf139a51f89decc`
> - **`amde_automl-8.0.0-py3-none-any.whl` SHA-256:** `aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e`
> - **`amde_automl-8.0.0.tar.gz` SHA-256:** `dc11c8a5a3239a0f5c05084f8b8a92006acc4080b3188eb4b9e48211eb7e317f`
> - **`amde_automl-7.1.1-cp312-manylinux...whl` SHA-256:** `3f223e6353f33138055bde13a972d48dc041e702834d4e5babbf9741db746a5c`
> - **`amde_v7_native-7.1.1-cp310-abi3-manylinux_2_28_x86_64.whl` SHA-256:** `35c4770a2f96d8aac525f0d3a51fbe6e8660888fbe38afaeec977264dfb7e6d9`
> - **`BENCHMARK_TASKS.json` SHA-256:** `a30a90b196011b80ff2dae20924431f29332aab75c6546112ad8d58f30aa5f89`

## 1. Scope Disclaimer & Sources
- **Derived from official OpenML suites** `s/271` (AMLB cls), `s/269` (AMLB reg), `s/99` (OpenML-CC18), `s/297` (CTR23), and `s/335`/`s/336` (Grinsztajn tabular benchmarks), filtered to **exclude ALL `101` `P-HOLDOUT-LOCKED` datasets** (by OpenML `did`, normalized name/alias, AND substring family audit — `Satellite` `did=40900` / `landsat_satimage` replaced with `spambase` `did=44, tid=43, P-TRAIN`) so AMDE's sealed holdout vault stays 100% untouched.
- **NOT** the full official 71+33 AMLB suite and **NOT** an official AMLB/TabArena leaderboard placement.
- Cross-task family disclosure: `wine-quality-white` (cls, `did=40498`) and `wine_quality` (reg, `did=287`) derive from the same UCI wine-quality source family across different task types.

## 2. Equal-Condition Compute & Evaluation Rules
- **Container limits:** `docker run --rm --network=none --cpus=2 --memory=2g --memory-swap=2g` on `ubuntu-latest` GitHub Actions runners (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`).
- **Folds:** Outer OpenML folds `0, 1, 2` (3 folds/task; `93` fold-runs/framework; `seed = 42 + fold_idx`).
- **Budget:** `60s` per fold (+ `30s` hard grace timeout); OpenML downloads prefetched outside the timed container.
- **Metrics:** Binary = **ROC-AUC** (higher better); Multiclass = **Log Loss** (lower better); Regression = **RMSE** (lower better). Efficiency (fit time, single/batch predict latency, kernel `cgroup` `memory.peak`, model size, completion rate) reported strictly separately.
- **Statistics:** Task-clustered mean across folds `0, 1, 2` before paired Wilcoxon signed-rank + 10,000-resample paired bootstrap CI95 + Holm-Bonferroni (`alpha=0.05`) + W/T/L (`tol=1e-4`). Note: `multiclass` has `n=7` tasks (<12 power floor for Holm-Bonferroni across multiple contenders) and is interpreted accordingly.
- **AMDE V8 API note:** `amde_v8_automl` tests the exact signed `v8.0.0` wheel via `[v7-compat]` (`AMDEClassifier` `metric='balanced_accuracy'`, `AMDERegressor` `metric='neg_rmse'`; optional `lightgbm==4.7.0` `CVE-2026-92786` disclosed). `AMDEClassifier` does not yet expose `roc_auc`/`log_loss` training objectives; final evaluation scores uniform ROC-AUC / Log-Loss from `predict_proba()` across all contenders.

## 3. Smoke-Verified Environment Notes
- `flaml==2.8.0`, `tpot==1.1.0`, and `lightautoml==0.4.2` pin `scikit-learn>=1.6,<1.8` in their Dockerfiles due to `scikit-learn` 1.10+ API removals (`LogisticRegression(n_jobs)` / `PassiveAggressiveClassifier`); `lightautoml` installs CPU-only `torch>=2.2`.
- `gama==23.0.0.post1` (latest on PyPI) requires `scikit-learn<1.3,>=1.1.0` (no `cp312` wheel) and is honestly recorded as `NOT_COMPATIBLE_WITH_PY312` rather than mixing Python runtimes.
