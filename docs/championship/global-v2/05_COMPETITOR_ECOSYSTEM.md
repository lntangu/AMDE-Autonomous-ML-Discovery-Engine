# 05 — Global AutoML Competitor Ecosystem (Verified Package Intelligence)

**Retrieval & Qualification Date:** `2026-12-14`  
**Registry Machine File:** [`competitor_registry_draft.json`](./competitor_registry_draft.json)  
**Qualification Evidence:** [`adapter_qualification_report.json`](./adapter_qualification_report.json)

## 1. Benchmark & Ecosystem Literature Context
- **AMLB (Gijsbers et al., JMLR 2024, 25(101):1–65):** Standardized OpenML-based AutoML evaluation across time/memory budgets (`openml/automlbenchmark`).
- **OpenML-CC18 & OpenML-CTR23:** Standard tabular classification and regression suites.
- **TabArena & BeyondArena (Erickson et al., NeurIPS 2025/2026; `autogluon/tabarena`):** Living tabular benchmark emphasizing strict Beyond-IID (temporal, grouped, covariate-shift) evaluation.

## 2. Candidate Systems Investigated & Verified Runtime Versions

| System | Pinned / Verified Version | License | Runtime Tested | Track / Status | Empirical Notes & Verified Pins |
|---|---|---|---|---|---|
| **AutoGluon Tabular** | `1.6.3` | `Apache-2.0` | Linux Python `3.11.17` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | CPU PyTorch wheel index, `libgomp1`; non-commercial TabPFN-3 excluded from Main Track. |
| **FLAML** | `2.8.0` | `MIT` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | `flaml[automl]==2.8.0`, `libgomp1`. |
| **LightAutoML** | `0.4.2` | `Apache-2.0` | Linux Python `3.11.17` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | CPU PyTorch index, `libgomp1`, explicit `gpu_ids=None`. |
| **MLJAR Supervised** | `1.4.1` | `MIT` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | `mljar-supervised==1.4.1`, `libgomp1`. |
| **H2O AutoML (OSS)** | `3.46.0.12` | `Apache-2.0` | Windows Python `3.11.9` + Java | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | Classic OSS line strictly pinned `< 3.48`; `openjdk-17-jre-headless`. `3.48.x+` rejected in code (`DISABLED_BY_LICENSE`). |
| **FEDOT** | `0.7.5` | `BSD-3-Clause` | Linux Python `3.11.17` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | Requires `"pandas>=2.0,<3.0"` (`DataFrame.applymap`) and `"setuptools>=68,<82"` (`pkg_resources` in hyperopt). |
| **TPOT (TPOT2)** | `1.1.0` | `LGPL-3.0-or-later` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | Requires `"scikit-learn>=1.5,<1.7"` (`PassiveAggressiveClassifier`) and `"setuptools>=68,<82"` (`stopit`), isolated in LGPL container. |
| **PyCaret (`pycaret-core`)** | `3.5.0` | `MIT` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | Requires `"six>=1.16"` alongside `pycaret-core==3.5.0`. |
| **BlueCast** | `1.6.4` | `GPL-3.0` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | Requires headless `MPLBACKEND=Agg` and `BlueCast.fit()` (`.fit_eval()` triggers GUI plot `do_epoll_wait` hang); isolated in GPL container. |
| **AMDE V7.1.0** | `7.1.0` | `MIT` | Linux Python `3.12.15` | Main (`ELIGIBLE` / `IMPLEMENTED_QUALIFIED`) | `AMDEClassifier` + `AMDERegressor` under identical quotas/mounts. |
| **AMDE V5.1.0** | `5.1.0` | `MIT` | Historical | `HISTORICAL_REFERENCE` | Lacks regression estimator (`unsupported_task`). |
| **TabICL / TabPFN** | `2.2.1` / `10.3.0` | `BSD-3-Clause` / `Apache-2.0`+weights | Linux Python `3.11.17` | `TRACK_SEPARATED` (Track B) | TabICL probed cleanly offline (`unavailable_external_access` when HF weights uncached with `allow_auto_download=False`). |
| **LightGBM / XGBoost / CatBoost** | `4.7.0` / `2.1.4` / `1.2.10` | `MIT` / `Apache-2.0` | Track C | `TRACK_SEPARATED` (Track C) | Single-model baselines; never mixed into Main Track AutoML ranking. |
| **auto-sklearn / GAMA / EvalML / Auto-PyTorch** | Legacy | Various | Unmaintained / Incompatible | `INELIGIBLE` | Archived/stagnant or Python <= 3.10 dependency breaks. |
