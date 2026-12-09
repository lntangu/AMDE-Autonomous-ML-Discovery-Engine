# AMDE Championship Arena — Competitor Readiness Matrix

- **Protocol Version:** `1.0.0`
- **Audit Date:** `2026-12-08`
- **Official Container Qualification Environment (`ubuntu-22.04` Docker `amde-arena-official:1.0.0`, Python `3.11.18`):** V2 Run [`48052375157`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48052375157) executed `10` AutoML/Model-Only entrants (`400` runs, `0` crashes, `0` overruns); `8` Discovery entrants (`40` sample-efficiency at budget `32` + `30` compute-efficiency runs at `15s`); V2.1 Run [`48059725331`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48059725331) screened `105` candidate artifacts across `8` fresh unseen referee task families x `5` seeds (`105/105` deterministic repeat + multi-seed, `3/105` subprocess repro, `0/105` external independent-runner verification).
- **Linux Dev Host (`WSL Python 3.14.4`, no Docker daemon):** `VERIFIED_LOCAL: 15`, `INCOMPATIBLE: 2` (`flaml`, `lightgbm` lack system `libgomp.so.1` in WSL), `NOT_INSTALLED: 12`, `PAPER_REFERENCE_ONLY: 2`.
- **Windows Dev Host (`Windows 11 Python 3.14.7`, Quadro P2000 4 GB CUDA):** `VERIFIED_LOCAL: 17`, `INCOMPATIBLE: 0`, `NOT_INSTALLED: 12`, `PAPER_REFERENCE_ONLY: 2`.

## 1. Priority External Competitors & Official Execution Accounting

| Priority Competitor | Category | License | Official Container Status (`amde-arena-official:1.0.0`) | Notes & Truthful Limitations |
|---|---|---|---|---|
| **AMDE V5 (`amde_v5_classifier`)** | `complete_automl_system` | `MIT` | **`VERIFIED_OFFICIAL_RUN`** (`6.0.0b1`, `30/40` ok, `10` reg `unsupported_task`) | Fixed `AMDEv5ClassifierAdapter` to fit strictly on `X_train` (no `X_val` concatenation). Classification only. |
| **AutoGluon Tabular (`autogluon_tabular`)** | `complete_automl_system` | `Apache-2.0` | **`VERIFIED_OFFICIAL_RUN`** (`1.6.3`, `40/40` ok) | Ran `medium_quality` CPU preset (`num_bag_folds=0`, `tuning_data=X_val`). |
| **FLAML (`flaml_automl`)** | `complete_automl_system` | `MIT` | **`VERIFIED_OFFICIAL_RUN`** (`2.8.0`, `40/40` ok) | In V2 (`compute_budget`, `max_iter=None`), FLAML searched `mean_wall=19.995s`, `eval_trials=85..3783`, `0` overruns, placing `#1` Beyond-IID (`2-0-0`) and `#2` IID (`6-8-0`). |
| **LightGBM / XGBoost-CPU / CatBoost / RF / ET / HistGBDT / MLP** | `model_only` | `MIT` / `Apache-2.0` / `BSD-3-Clause` | **`VERIFIED_OFFICIAL_RUN`** (`40/40` ok each) | Equal bounded validation search on CPU (`blas_threads=1`). `xgboost-cpu` ran cleanly (`0` failures). |
| **TPOT (`tpot_automl`)** | `complete_automl_system` | `LGPL-3.0` | `NOT_INSTALLED` (adapter implemented in `TPOTAutoMLAdapter`) | Real adapter implemented; excluded from official image (`LGPL-3.0` / `dask` weight) in this qualification round. |
| **H2O AutoML (`h2o_automl`)** | `complete_automl_system` | `Apache-2.0` | `NOT_INSTALLED` (adapter implemented in `H2OAutoMLAdapter`) | Real JVM adapter implemented; excluded from Python slim image without OpenJDK. |
| **auto-sklearn (`auto_sklearn`)** | `complete_automl_system` | `BSD-3-Clause` | `NOT_INSTALLED` | Legacy Python `<=3.10` / SWIG constraints prevent co-installation with modern stacks. |
| **TabPFN / TabICL / TabM / RealMLP** | `tabular_foundation_model` / `model_only` | `Apache-2.0` / `BSD-3-Clause` | `NOT_INSTALLED` (`TabPFNAdapter` implemented) | Require PyTorch + GPU track and offline cached checkpoint provenance (`--network=none` blocks HF hub downloads). |
| **AMDE V6 Full & Ablations (`amde_v6_full`, `_no_motifs`, `_no_egraph`, `_no_behavioral_dedup`)** | `discovery_system` (`model_free_non_llm`) | `MIT` | **`VERIFIED_OFFICIAL_RUN`** (`5` seeds, sample + compute) | Executed head-to-head against Random Search, Standard GP, Regularized Evolution, and Optuna TPE. |
| **Random Search / Standard GP / Regularized Evolution / Optuna TPE** | `discovery_system` (`model_free_non_llm`) | `MIT` | **`VERIFIED_OFFICIAL_RUN`** (`5` seeds, `optuna` `5.1.0`) | Independent search algorithms using unified `DiscoveryTask` contract. |
| **OpenEvolve / ShinkaEvolve / CodeEvolve / EoH** | `discovery_system` (`llm_assisted_byom`) | `Apache-2.0` / `MIT` | `NOT_INSTALLED` | Require external LLM endpoints + paid API spend (unauthorized in zero-spend qualification). |
| **AlphaEvolve (`alphaevolve_ref`) & FunSearch (`funsearch`)** | `discovery_system` (`llm_assisted_byom`) | `Proprietary` / `Apache-2.0` | **`PAPER_REFERENCE_ONLY`** | Strictly excluded from live measured leaderboards; never fabricated. |

---

## 2. Official Container Dependency Lock Summary (`hardware.json` & `Dockerfile.official`)

- Python `3.11.18`, `amde-automl==6.0.0b1`, `numpy==2.3.5`, `scipy==1.15.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `xgboost-cpu` (installed via `autogluon.tabular[lightgbm,catboost,xgboost]>=1.4`), `autogluon.tabular==1.6.3`, `flaml==2.8.0`, `optuna==5.1.0`, `openml==0.15.1`, `pyyaml==6.0.4`, `psutil==7.2.2`, `libgomp1`.
- `official_automl_qual_v1` / `_v2`: `xgboost-cpu` ran all `40/40` tasks cleanly; AlphaEvolve, FunSearch, OpenEvolve, ShinkaEvolve, CodeEvolve, EoH, TPOT, H2O, auto-sklearn, TabPFN, and TabICL were **not** executed (`NOT_INSTALLED` or `PAPER_REFERENCE_ONLY`).
