# AMDE V6 — Competitive Positioning & Product Strategy

**Date:** 2026-12-09  
**Product:** AMDE (`amde-automl`) — Autonomous ML & Method Discovery Engine  
**Tracks Covered:** Stable Tabular AutoML (`AMDEClassifier` / `AMDE4Engine`), Experimental Symbolic Method Discovery (`amde.v6` / `SE_QDM_Engine`), and Championship Arena (`amde-arena`)

---

## 1. Strategic Reality Check

AMDE cannot win by claiming generic AutoML accuracy supremacy over every framework. Instead, its genuine technical niche comes from **three verifiable capabilities combined in one lightweight, CPU-friendly Python package**:

1. **Verifiable Tabular AutoML (`AMDEClassifier` / `AMDE4Engine`):** Scikit-learn compatible `fit`/`predict`/`predict_proba` classifier that builds a Top-K diverse **Dynamic Stacking Ensemble** across 7 classical & gradient-boosted families (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`/`GradientBoosting`, `MLP`, `Linear`, `KernelSVC`), enforces strict training-only preprocessing (`TabularPreprocessor`) and duplicate-aware validation splits, gates optional single-use holdout evaluation (`SealedHoldoutTest`), tracks multi-objective trade-offs (`ParetoArchive` across validation loss, latency, and RAM), and records every evaluation in a SHA-256 hash-chained SQLite WAL `EventLedger`.
2. **Experimental Symbolic Optimizer Discovery (`amde.v6`):** A pure-NumPy research engine (`SE_QDM_Engine`) that evolves stateful optimizer update rules in typed `AlgIR` using congruence-closure `EGraph` canonicalization, 3-trajectory `BehavioralProbe` filtering, 4D `BehavioralMAPElites`, wake-sleep motif extraction, and strict rollback meta-discovery (`ControlledMetaDiscovery`).
3. **Open, Category-Separated Championship Infrastructure (`amde-arena`):** An offline-containerizable reproducible benchmarking harness (`Protocol 1.0.0`) with strict category separation (`complete_automl_system` vs `model_only` vs `tabular_foundation_model`), task-level statistical inference (Holm-adjusted paired sign-flip tests, clustered CIs), and SHA-256 verified bundles where AMDE is explicitly allowed to lose.

---

## 2. Comparative Analysis vs. Open-Source Alternatives (Verified 2026 Ecosystem Facts)

> **Evidence Separation Rule:** Every row below separates **(Fact)** from repository/official documentation, **(Interpretation)** from engineering analysis, and **(Unverified Hypothesis)** where external evidence is incomplete.

| Dimension | AMDE (`amde-automl`) | AutoGluon Tabular (`v1.6.x`) | FLAML (`v2.8.x` / `3.0`) | Optuna (`v5.x`) | H2O AutoML (`v3.48.x`) | TPOT (`v1.1.x`) |
|---|---|---|---|---|---|---|
| **Core Purpose** | **(Fact)** Reproducible tabular AutoML classifier + experimental symbolic optimizer discovery + Championship Arena. | **(Fact)** High-accuracy multi-modal & tabular AutoML with multi-layer stacking & distillation. | **(Fact)** Fast, cost-frugal hyperparameter & estimator search over tight compute budgets. | **(Fact)** General-purpose define-by-run HPO framework (TPE, CMA-ES, pruning). | **(Fact)** Distributed in-memory ML platform with automated training and stacked ensembles. | **(Fact)** Genetic programming over scikit-learn ML pipelines exporting Python code. |
| **Target Users** | Python ML engineers needing auditable tabular AutoML; researchers benchmarking AutoML/discovery methods. | ML practitioners maximizing out-of-the-box tabular accuracy. | Developers needing fast, low-resource HPO/AutoML on tight CPU budgets. | ML engineers/researchers writing custom HPO loops for PyTorch/sklearn/etc. | Enterprise/JVM data science teams working with larger distributed tables. | Data scientists & researchers wanting evolved sklearn pipeline source code. |
| **Supported Workflows** | Tabular classification (`AMDEClassifier`, `AMDE4Engine`), symbolic optimizer discovery (`SE_QDM_Engine`), Arena benchmarking (`amde-arena`). **Limitation:** V5 tabular AutoML does not currently expose a regressor API. | Tabular classification & regression, multi-modal, time series. | Tabular clf/reg, NLP, time series, Spark/Ray, custom objective tuning. | Arbitrary Python objective functions, multi-objective, distributed studies. | Tabular clf/reg, anomaly, enterprise MLOps MOJO export. | Tabular clf/reg via evolutionary DAG/tree sklearn pipelines. |
| **Install Complexity** | **(Fact)** Standard `pip install amde-automl` (Python 3.10–3.14, pure Python/scientific wheels; no JVM, no Docker required for SDK). | **(Fact)** Heavyweight dependency stack (PyTorch, tabular foundation model presets, optional GPU stacks); Python 3.10–3.13. | **(Fact)** Lightweight pip install (`flaml[automl]`), Python 3.10–3.14. | **(Fact)** Very lightweight core (`optuna`), Python 3.10–3.15. | **(Fact)** Requires Java runtime (JVM) alongside Python client. | **(Fact)** Python 3.10–3.13 (`pip install tpot`). |
| **License** | **MIT** | **Apache-2.0** core (some third-party foundation-model weights carry non-commercial restrictions). | **MIT** | **MIT** | **Apache-2.0** open-source core. | **LGPL-3.0-or-later** |
| **API & CLI Experience** | Sklearn estimator (`AMDEClassifier`), Pareto engine (`AMDE4Engine`), plus 4 CLIs (`amde`, `amde2`, `amde-v6`, `amde-arena`). | `TabularPredictor` fit/predict API. | `AutoML().fit(...)` sklearn-like API. | Imperative `study.optimize(objective, n_trials=...)` API + CLI dashboard. | `H2OAutoML` API requiring `h2o.init()` cluster startup. | `TPOTClassifier`/`TPOTRegressor` + `export()` pipeline script. |
| **Empirical Performance (Arena V2)** | **(Fact)** Arena V2 `official_automl_qual_v2` (8 OpenML tasks, 20s CPU budget): `#3` in `complete_automl_system` (`mean_rank=2.2857` IID, `25%` fail rate on 2 regression tasks where AMDE is unsupported). | **(Fact)** Arena V2 `official_automl_qual_v2`: `#1` in `complete_automl_system` (`mean_rank=1.5714` IID, `40/40` ok; **statistically `INCONCLUSIVE`** vs FLAML at `p=0.1406`). | **(Fact)** Arena V2 `official_automl_qual_v2`: `#2` IID (`mean_rank=2.1429`, `40/40` ok), `#1` on the single Beyond-IID task (`openml_task_219`). | **(Fact)** Not an all-in-one AutoML system; used as baseline HPO & Discovery (`optuna_tpe_discovery`) in Arena V2. | Not installed / not evaluated in Arena V2 (`NOT_INSTALLED`). | Not installed / not evaluated in Arena V2 (`NOT_INSTALLED`). |
| **CPU & RAM Profile** | Runs cleanly on 1–4 CPU cores; max RSS `564.1 MB` under Arena V2 container limits. No GPU required. | Runs on CPU (`561.7 MB` in Arena V2 light preset), scales up heavily for full/extreme presets & foundation models. | Very low CPU overhead (`561.7 MB` RSS in Arena V2, tight cost-frugal scheduling). | Minimal library overhead; RAM governed by user objective. | Requires JVM heap allocation. | Evolutionary population can be memory/CPU intensive on wide data. |
| **Reproducibility & Auditability** | **(Fact)** Built-in SHA-256 hash-chained SQLite WAL `EventLedger`, deterministic seeds, `CandidateDeduplicator`, single-use `SealedHoldoutTest` gate, and repo-wide `SHA256SUMS.txt` verifier. | Seeded fits + leaderboard artifacts, no native cryptographic SQLite event chain. | Seeded fits, no built-in tamper-evident ledger or sealed holdout gate. | SQLite/RDB study storage (`optuna`), deterministic samplers with seed; no native sealed holdout workflow gate. | Leaderboard & MOJO artifacts; JVM non-determinism can vary across backends. | Random state + exported Python script; no cryptographic ledger. |
| **Benchmark Methodology** | Built-in `amde-arena` protocol enforces frozen task hashes, offline sandboxed containers, category separation, and Holm-adjusted cluster tests. | Maintained `TabArena` / `AMLB` benchmarks (external strong community ecosystem). | Strong published `AMLB` benchmarks & cost-frugal empirical papers. | Extensive community HPO benchmarks (`HPOBench`, etc.). | Public AMLB participation. | Academic GP papers. |
| **Main Strengths** | Built-in provenance ledger, Pareto (accuracy/latency/RAM) frontier, duplicate-aware validation split, MIT license, integrated symbolic discovery & Arena harness. | Highest empirical predictive accuracy across many tabular benchmarks + foundation model integration. | Unmatched speed/simplicity for cost-frugal CPU hyperparameter tuning + classification & regression. | Maximum flexibility for custom Python/PyTorch tuning loops and distributed studies. | Enterprise scalability & JVM deployment. | Human-readable sklearn pipeline export. |
| **Main Limitations** | **Classification only** in `AMDEClassifier`; trails AutoGluon & FLAML on raw AutoML Arena V2 IID mean rank; V6 `SE_QDM_Engine` has not proven superiority over Adam/RMSProp on fresh unseen OOD suites. | Heavy dependencies; Python 3.14 support lagging (`3.10–3.13`); complex third-party weight licensing on some presets. | No built-in multi-objective Pareto archive or tamper-evident ledger. | Requires user to write preprocessing, validation splitting, stacking, and pipeline wiring. | Heavy JVM dependency; enterprise security split in recent H2O-3 versions. | Slower GP convergence on large datasets; LGPL license considerations. |
| **Genuine Differentiation** | Only lightweight MIT-licensed Python package combining **stacked tabular AutoML + SHA-256 WAL EventLedger + single-use holdout token + Pareto frontier + SE-QDM symbolic discovery + self-auditing Arena**. | Foundation-model + multi-layer bagging/stacking ensemble accuracy. | Cost-for-improvement frugal hyperparameter scheduling. | General-purpose define-by-run HPO primitive. | Distributed JVM tabular platform. | Evolutionary code synthesis for sklearn DAGs. |

---

## 3. Research & Discovery Ecosystem Context (`amde.v6` vs. Discovery Systems)

| System | Execution Scope | External LLM Dependency | AMDE Relationship / Evidence |
|---|---|---|---|
| **AMDE v6 (`SE_QDM_Engine`)** | Pure-NumPy typed `AlgIR` optimizer discovery (offline, `$0` API cost) | None | Evaluated locally (Campaign 2) & in Arena V2/V2.1. Beats Random/RegEvo on Campaign 2 Discovery medians (`budget=120`), ties/trails Random at Arena `budget=32` / `15s` (`INCONCLUSIVE`), trails `AdamW`/`Adam` on `fresh_referee_ood_v2` (`0.6769` top candidate vs `0.7187` `AdamW`). |
| **OpenEvolve / ShinkaEvolve / CodeEvolve / EoH** | Evolutionary code discovery backed by LLMs | Required (LLM API / local LLM) | `NOT_INSTALLED` in Arena V2 (`PAPER_REFERENCE_ONLY` context). Zero head-to-head claim made. |
| **AlphaEvolve / FunSearch** | Proprietary/frontier LLM-guided program search | Required (closed/frontier LLMs) | Explicitly marked `PAPER_REFERENCE_ONLY` / unverified locally; AMDE makes zero superiority claims against them. |

---

## 4. Target Audience Prioritization

1. **Primary Beachhead — Python ML Engineers Building Regulated, Auditable, CPU-Constrained Tabular Classifiers:**  
   Developers who want a 3-line `AMDEClassifier` (`fit`/`predict_proba`) that runs on a standard CPU laptop (`Python 3.10–3.14`), combines `LightGBM + XGBoost + CatBoost + sklearn`, exposes accuracy-vs-latency-vs-memory Pareto trade-offs, and leaves an inspectable SQLite SHA-256 `EventLedger` + `budget_ledger_` audit trail.
2. **Secondary Audience — AutoML & Method Discovery Researchers / Benchmark Auditors:**  
   Researchers who want an offline, zero-API-cost `SE_QDM_Engine` sandbox (`AlgIR` + `EGraph` + `BehavioralMAPElites`) OR want to run category-separated, Holm-corrected head-to-head comparisons using `amde-arena`.
3. **Explicit Non-Targets (Honest Boundaries):**  
   Not competing for deep learning LLM/vision/audio fine-tuning, not replacing AutoGluon when maximizing absolute tabular leaderboard accuracy with unlimited compute/regression is the sole goal, and not providing hardware VM/enclave multi-tenant security.

---

## 5. Canonical Product Positioning Copy (Evidence-Bound)

- **One-Sentence Product Description:**  
  AMDE is an MIT-licensed Python AutoML and method-discovery toolkit combining a multi-family tabular classifier (`AMDEClassifier`), tamper-evident SHA-256 experiment logging (`EventLedger`), multi-objective Pareto tracking, an experimental symbolic optimizer discovery engine (`amde.v6`), and a reproducible benchmarking harness (`amde-arena`).
- **Short Tagline:**  
  *Reproducible Tabular AutoML & Auditable Method Discovery in Python.*
- **Elevator Pitch (50 words):**  
  Most AutoML tools hide what they tried or require heavyweight stacks. AMDE gives Python developers a scikit-learn-compatible Super Learner classifier with duplicate-aware splits, single-use holdout gating, Pareto latency/accuracy tracking, and a SHA-256 SQLite audit ledger — alongside an experimental CPU-native symbolic optimizer discovery lab and open benchmarking arena.
- **Stable vs. Experimental Terminology Standard:**  
  - **AMDE Tabular AutoML (`amde.AMDEClassifier`, `amde.AMDE4Engine`, `amde` / `amde2` CLI):** Production/Stable tabular classification stack preserved and hardened across v5.x–v6.0.0.  
  - **AMDE v6 Method Discovery (`amde.v6`, `amde-v6` CLI):** Experimental research module within the v6.0.0 package for pure-NumPy symbolic optimizer discovery over `AlgIR`.  
  - **AMDE Championship Arena (`amde.arena`, `amde-arena` CLI):** Reproducible competition and statistical auditing framework (`Protocol 1.0.0`).
- **Interpretation & Hypotheses (Explicitly Unverified Until Tested):**  
  - *Hypothesis (Unverified):* Expanding `AMDEClassifier` to support regression tasks and adding validation regularizers against high-condition-number divergence in `amde.v6` could close part of the empirical gap seen in Arena V2/V2.1. Neither is claimed complete in V6.0.0.
