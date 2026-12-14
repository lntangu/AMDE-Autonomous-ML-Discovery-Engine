# 06 — Competitor Eligibility & Selection Report

**Machine-Readable Schema & Draft:** [`competitor_registry.schema.json`](./competitor_registry.schema.json), [`competitor_registry_draft.json`](./competitor_registry_draft.json)  
**Automated Enforcer:** `evaluate_entrant_eligibility()` in `src/amde/arena/gc2/registry.py`

## 1. Objective Eligibility Rules (Applied Equally to AMDE and External Entrants)
1. **Track Assignment:** Must be a complete tabular AutoML system (`main_complete_automl`).
2. **Full Task Coverage:** Must support `binary`, `multiclass`, and `regression`.
3. **Open / Non-Gated License:** Must execute offline without commercial license keys (`H2O_LICENSE_KEY`) or EULA runtime gates.
4. **Active Maintenance & Modern Compatibility:** Must be actively maintained (`maintenance_status == "active"`) with reproducible pinned versions and container specs.
5. **Offline Feasibility:** Must execute under `--network=none` with zero external API or runtime weight downloads.

## 2. Selected Main Track Roster (`10` Eligible Entrants)
1. `autogluon_tabular` (`1.6.3`, Apache-2.0 — V2.1 adapter implemented; pure OSS stack excluding non-commercial weights)
2. `flaml_automl` (`2.8.0`, MIT — V2.1 adapter implemented & verified locally)
3. `lightautoml` (`0.4.2`, Apache-2.0 — `amde.arena.gc2.adapters.LightAutoMLAdapter` planned Phase 7)
4. `mljar_supervised` (`1.4.0`, MIT — `amde.arena.gc2.adapters.MLJARSupervisedAdapter` planned Phase 7)
5. `h2o_automl_oss` (`3.46.0.12`, Apache-2.0 — OpenJDK 17 container; `3.48.x` excluded; V2.1 `H2OAutoMLAdapter` to align GC2 ID & memory cap in Phase 7)
6. `fedot_automl` (`0.7.5`, BSD-3-Clause — `amde.arena.gc2.adapters.FEDOTAutoMLAdapter` planned Phase 7)
7. `tpot2_automl` (`1.1.0`, LGPL-3.0-or-later — container-isolated; V2.1 `TPOTAutoMLAdapter` to align GC2 ID in Phase 7)
8. `pycaret_core` (`4.0.0`, MIT — `amde.arena.gc2.adapters.PyCaretCoreAdapter` planned Phase 7)
9. `bluecast_automl` (`1.6.0`, GPL-3.0 — container-isolated; `amde.arena.gc2.adapters.BlueCastAdapter` planned Phase 7)
10. `amde_v7_1_automl` (`7.1.0`, MIT — **implemented & live-tested** via `AMDEv71AutoMLAdapter` wrapping `AMDEClassifier` + `AMDERegressor`)

## 3. AMDE Historical Baseline & Disqualified / Track-Separated Systems
- **`amde_v5_classifier` (`HISTORICAL_REFERENCE`):** Excluded from GC2 Main Track because `AMDEClassifier` supports classification only (`regression` unsupported). Preserved for generational reference only.
- **`h2o_secure_3_48` (`DISABLED_BY_LICENSE`):** Enforces enterprise license key verification at startup (`h2o.init()`).
- **`auto_sklearn`, `gama_automl`, `evalml`, `auto_pytorch` (`INELIGIBLE`):** Stagnant, archived, or unmaintained with legacy Python/SMAC dependency conflicts.
- **Track B (`track_b_tabular_foundation_models`):** `tabpfn_v2`, `tabicl_v2` (strictly separated).
- **Track C (`track_c_model_only_baselines`):** `lightgbm_model`, `xgboost_model`, `catboost_model` (strictly separated).
- **Track D (`track_d_discovery_systems`):** `amde_v7_discovery` (strictly separated).
