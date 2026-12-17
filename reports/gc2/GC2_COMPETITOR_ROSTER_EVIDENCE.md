# GC2 Competitor Roster Evidence

**Source tree:** candidate `8b096c1d7f0c9d0ed54816b4baf1462f7d3a8306`  
**Protocol:** 2.0.0  
**Evidence status:** derived from registry, adapter implementation, image manifest, and qualification report. This does not assert any official task has run.

## Main-track roster

The candidate contains ten `main_complete_automl` entries. Each is marked `ELIGIBLE` / `IMPLEMENTED_QUALIFIED` in `docs/championship/global-v2/competitor_registry_draft.json`; each named adapter class is implemented in `src/amde/arena/gc2/adapters.py` or `src/amde/arena/gc2/registry.py`; each has a `qualified: true` entry in `docs/championship/global-v2/adapter_qualification_report.json`; and each has a manifest entry with `predictive_qualified: true`, `container_smoke_passed: true`, and `runtime_used: "runsc"` in `docker/gc2/image_manifest.json`.

| Entrant ID | Adapter implementation | Registry / qualification evidence |
|---|---|---|
| `amde_v7_1_automl` | `AMDEv71AutoMLAdapter` (`registry.py:122`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `autogluon_tabular` | `GC2AutoGluonAdapter` (`adapters.py:207`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `flaml_automl` | `GC2FLAMLAdapter` (`adapters.py:317`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `lightautoml` | `LightAutoMLAdapter` (`adapters.py:589`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `mljar_supervised` | `MLJARSupervisedAdapter` (`adapters.py:703`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `h2o_automl_oss` | `GC2H2OAutoMLAdapter` (`adapters.py:426`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `fedot_automl` | `FEDOTAutoMLAdapter` (`adapters.py:813`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `tpot2_automl` | `GC2TPOT2Adapter` (`adapters.py:902`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `pycaret_core` | `PyCaretCoreAdapter` (`adapters.py:1007`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |
| `bluecast_automl` | `BlueCastAdapter` (`adapters.py:1149`) | ELIGIBLE; qualification `true`; runsc image smoke/prediction flags true |

The same counts are recorded in the image manifest summary (`main_track_qualified_count: 10`) and qualification report summary (`main_track_total: 10`, `main_track_qualified: 10`).

## Other registry entries

- `tabicl_v2` is in `track_b_tabular_foundation_models`, is marked `INELIGIBLE` / `IMPLEMENTED_UNQUALIFIED`, and is `qualified: false`; its image manifest sets both predictive and container-smoke qualification false. It is excluded from the main roster.
- `tabpfn_v2` is `TRACK_SEPARATED` in the foundation-model track; it has no qualified image or qualification-report entry in this candidate evidence.
- `lightgbm_model`, `xgboost_model`, and `catboost_model` are model-only baselines in Track C, not complete AutoML entrants. `amde_v7_discovery` is Track D. These are separate comparisons, not additions to the main roster.
- Historical/reference entries (`amde_v5_classifier`, `h2o_secure_3_48`, `auto_sklearn`, `gama_automl`, `evalml`, `auto_pytorch`) are not eligible main-track entrants in the candidate registry.

## Qualification limits and launch interpretation

The adapter report identifies its source as GitHub Actions run `49994828951` (`github_actions_49994828951_gvisor_runsc`). The manifest reports `github_actions_gvisor_verified: true` and per-image runsc/prediction flags, but the report does not bind that qualification run to candidate SHA `8b096c1d7f0c9d0ed54816b4baf1462f7d3a8306`. Therefore this is evidence for the roster and recorded qualification state, not exact-SHA remote qualification of the current candidate. Re-run the protected qualification workflow against the frozen final candidate SHA and verify its generated digests before official admission.

These files establish candidate eligibility and prior technical qualification only. They do not establish official admission, completed competition, a winning system, or a global ranking. Those states require a campaign record and referee-verified task results.
