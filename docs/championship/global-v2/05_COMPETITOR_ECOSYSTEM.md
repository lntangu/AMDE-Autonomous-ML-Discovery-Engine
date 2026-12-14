# 05 — Global AutoML Competitor Ecosystem (2026 Primary-Source Intelligence)

**Retrieval Date:** `2026-12-14`  
**Registry Machine File:** [`competitor_registry_draft.json`](./competitor_registry_draft.json)

## 1. Benchmark & Ecosystem Literature Context
- **AMLB (Gijsbers et al., JMLR 2024, 25(101):1–65):** Standardized OpenML-based AutoML evaluation across time/memory budgets (`openml/automlbenchmark`).
- **OpenML-CC18 & OpenML-CTR23:** Curated 72 classification tasks (Bischl et al.) and 35 tabular regression tasks (Fischer et al., 2023) used to balance classification and regression coverage.
- **TabArena & BeyondArena (Erickson et al., NeurIPS 2025/2026; `autogluon/tabarena`):** Living tabular benchmark (51 IID datasets + 142 BeyondArena temporal/grouped/shift datasets) showing tabular foundation models lead small IID regimes while GBDTs/AutoML ensembles remain dominant under temporal/grouped shift and large scale.

## 2. Candidate Systems Investigated

| System | Version / Status | License | Python | Maintenance | Assessment Summary |
|---|---|---|---|---|---|
| **AutoGluon Tabular** | `1.6.3` | `Apache-2.0` | `3.10–3.13` | Active | Eligible Main Track (`ELIGIBLE`). Exclude non-commercial third-party TabPFN-3 weights for OSS parity. |
| **FLAML** | `2.8.0` / `3.0.0` | `MIT` | `3.10–3.14` | Active | Eligible Main Track (`ELIGIBLE`). Verified locally (`2.8.0`). |
| **LightAutoML** | `0.4.2` | `Apache-2.0` | `3.9–3.13` | Active | Eligible Main Track (`ELIGIBLE`). Supports pandas 2+ and LightGBM 4+. |
| **MLJAR Supervised** | `1.4.0` | `MIT` | `3.11–3.14` | Active | Eligible Main Track (`ELIGIBLE`). NumPy >= 2.0 compatible. |
| **H2O AutoML (OSS)** | `3.46.0.12` | `Apache-2.0` | `3.9–3.12` | Active (pinned) | Eligible Main Track (`ELIGIBLE`) **only at 3.46.0.12** inside OpenJDK 17 container. **H2O 3.48.0.1+** (`DISABLED_BY_LICENSE`) enforces `H2O_LICENSE_KEY` check at `h2o.init()`. |
| **FEDOT** | `0.7.5` | `BSD-3-Clause` | `3.10–3.12` | Active | Eligible Main Track (`ELIGIBLE`). Structural evolutionary pipelines. |
| **TPOT (TPOT2)** | `1.1.0` | `LGPL-3.0-or-later` | `3.10–3.12` | Active | Eligible Main Track (`ELIGIBLE`). Modernized graph-based TPOT2 merged into `tpot`. |
| **PyCaret (`pycaret-core`)** | `4.0.0` | `MIT` | `3.11–3.13` | Active | Eligible Main Track (`ELIGIBLE`). Community fork supporting modern Python. |
| **BlueCast** | `1.6.0` | `GPL-3.0` | `3.9–3.12` | Active | Eligible Main Track (`ELIGIBLE`) in isolated GPL container boundary. |
| **AMDE V7.1.0** | `7.1.0` | `MIT` | `3.10–3.14` | Active | Eligible Main Track (`ELIGIBLE`) via `AMDEClassifier` + `AMDERegressor`. |
| **AMDE V5.1.0** | `5.1.0` | `MIT` | `3.10–3.14` | Maintenance | `HISTORICAL_REFERENCE` — lacks regression estimator (`AMDEv5ClassifierAdapter` returns `unsupported_task`). |
| **TabPFN / TabICL** | `2.x` / `0.2.x` | `Apache-2.0`+weights / `BSD-3-Clause` | `3.10–3.13` | Active | `TRACK_SEPARATED` -> Track B (Tabular Foundation Models). |
| **LightGBM / XGBoost / CatBoost** | `4.7.0` / `2.1.4` / `1.2.10` | `MIT` / `Apache-2.0` | `3.9–3.14` | Active | `TRACK_SEPARATED` -> Track C (Model-Only Baselines). |
| **auto-sklearn** | `0.15.0` | `BSD-3-Clause` | `<=3.9` | Stagnant | `INELIGIBLE` — no active maintenance since early 2023; SWIG/Python<=3.9 legacy pins. |
| **GAMA** | `23.0.0` | `MIT` | `3.8–3.11` | Archived | `INELIGIBLE` — officially archived by maintainers on GitHub. |
| **EvalML** | `0.84.0` | `BSD-3-Clause` | `3.9–3.11` | Maintenance | `INELIGIBLE` — Alteryx ceased active maintenance. |
| **Auto-PyTorch** | `0.2.1` | `Apache-2.0` | `3.8–3.10` | Stagnant | `INELIGIBLE` — legacy PyTorch/SMAC dependency conflicts. |
