# 06 — Competitor Eligibility & Selection Report

**Machine-Readable Schema & Draft:** [`competitor_registry.schema.json`](./competitor_registry.schema.json), [`competitor_registry_draft.json`](./competitor_registry_draft.json)  
**Qualification Evidence:** [`adapter_qualification_report.json`](./adapter_qualification_report.json) (`10/10` Main Track qualified)  
**Automated Enforcer & Adapters:** `src/amde/arena/gc2/registry.py`, `src/amde/arena/gc2/adapters.py`, `scripts/gc2_qualify_adapters.py`

## 1. Objective Eligibility Rules (Applied Equally to AMDE and External Entrants)
1. **Track Assignment:** Must be a complete tabular AutoML system (`main_complete_automl`).
2. **Full Task Coverage:** Must support `binary`, `multiclass`, and `regression`, emitting calibrated probability outputs for probabilistic classification metrics with zero silent accuracy substitution.
3. **Open / Non-Gated License:** Must execute offline without commercial license keys (`H2O_LICENSE_KEY`) or EULA runtime gates.
4. **Active Maintenance & Reproducible Environment:** Must resolve cleanly via `resolve_adapter_class`, run inside isolated per-entrant environments with exact dependency pins, and pass 8-check integration verification (binary, multiclass, regression, probabilities, time budget, thread quota, structured failure handling, isolated env).
5. **Offline Feasibility:** Must execute with `--network=none` and zero unapproved runtime downloads.

## 2. Selected Main Track Roster (`10` Eligible & Qualified Entrants)
1. `autogluon_tabular` (`1.6.3`, Apache-2.0 — `IMPLEMENTED_QUALIFIED`, Linux Python 3.11)
2. `flaml_automl` (`2.8.0`, MIT — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12)
3. `lightautoml` (`0.4.2`, Apache-2.0 — `IMPLEMENTED_QUALIFIED`, Linux Python 3.11, CPU `gpu_ids=None`)
4. `mljar_supervised` (`1.4.1`, MIT — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12)
5. `h2o_automl_oss` (`3.46.0.12`, Apache-2.0 — `IMPLEMENTED_QUALIFIED`, locally integration-qualified on Windows `win32` Python 3.11 + Java; `Dockerfile.h2o_automl_oss` targets Linux `python:3.11-slim-bookworm` + `openjdk-17-jre-headless` and remains gated on `G6` container smoke; `3.48.x` hard-rejected in adapter)
6. `fedot_automl` (`0.7.5`, BSD-3-Clause — `IMPLEMENTED_QUALIFIED`, Linux Python 3.11 with `pandas>=2.0,<3.0` + `setuptools>=68,<82`)
7. `tpot2_automl` (`1.1.0`, LGPL-3.0-or-later — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12 with `scikit-learn>=1.5,<1.7` + `setuptools>=68,<82`)
8. `pycaret_core` (`3.5.0`, MIT — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12 with `six>=1.16`)
9. `bluecast_automl` (`1.6.4`, GPL-3.0 — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12 with `MPLBACKEND=Agg`)
10. `amde_v7_1_automl` (`7.1.0`, MIT — `IMPLEMENTED_QUALIFIED`, Linux Python 3.12 + Windows unit tests, under identical budgets and isolation)

## 3. AMDE Historical Baseline & Track-Separated / Excluded Systems
- **`amde_v5_classifier` (`HISTORICAL_REFERENCE`):** Classification-only (`regression` unsupported). Preserved strictly as historical reference.
- **`h2o_secure_3_48` (`DISABLED_BY_LICENSE`):** Enforces enterprise license key startup check; programmatically blocked in `GC2H2OAutoMLAdapter`.
- **Track B (`track_b_tabular_foundation_models`):** `tabicl_v2` (`2.2.1`, verified structured offline refusal `unavailable_external_access` without pre-cached HF weights), `tabpfn_v2` (`10.3.0`). Never mixed with Main Track standings.
- **Track C / Track D (`TRACK_SEPARATED`):** Model-only baselines (`lightgbm_model`, `xgboost_model`, `catboost_model`) and autonomous discovery (`amde_v7_discovery`).
