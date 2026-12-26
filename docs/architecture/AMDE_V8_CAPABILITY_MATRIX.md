# AMDE V8 Capability Matrix

Machine-readable sources: [`evidence/AMDE_V8_CAPABILITY_INVENTORY.json`](../../evidence/AMDE_V8_CAPABILITY_INVENTORY.json) and [`evidence/AMDE_V8_QUALIFICATION_MATRIX.json`](../../evidence/AMDE_V8_QUALIFICATION_MATRIX.json) (`25` registered capabilities).

| Capability ID | Profile | Status | Evidence / Known Limitation |
|---|---|---|---|
| `amde.v75.classic_automl` | `classic` | `QUALIFIED` | `tests/test_v75_foundation.py` |
| `amde.core.tabular_automl` | `classic` | `QUALIFIED` | `tests/unit/test_amde_classifier_wrapper.py`; Windows `time_budget=3` stacking deadline sensitive (`160085623350`) |
| `amde.v8.optimizer_router` | `classic` | `QUALIFIED` | `evidence/phase_ae_results.json`; `SHADOW_MODE_ONLY`, VOI uncalibrated |
| `amde.v8.algo_discovery` | `aim` | `QUALIFIED` | `tests/test_v8_slice2.py` |
| `amde.v8.scientific_discovery` | `aim` | `QUALIFIED` | `tests/test_v8_slice3.py` |
| `amde.v8.world_model` | `aim` | `QUALIFIED` | `evidence/phase_aa_validation_results.json`; multi-domain calibration pending |
| `amde.v8.unified_bridge` | `full` | `INTEGRATION_TESTED` | `tests/test_unified_bridge.py`; zero eager heavy-ML/psutil verified |
| `amde.v8.algorithm_ecosystem` | `classic` | `INTEGRATION_TESTED` | `tests/test_v8_phase_aj_ak_al_am.py`; `lightgbm` fails runtime load without `libgomp.so.1` in minimal WSL2 |
| `amde.v8.task_intelligence` | `classic` | `UNIT_TESTED` | `tests/test_v8_phase_ag_ah.py` |
| `amde.v8.nd_streaming` / `amde.v8.nd_engine` | `full` | `UNIT_TESTED` | `tests/test_v8_phase_ag_ah.py`; 1 MiB chunked stream + SHA-256 tamper check |
| `amde.v8.modality.{text,image_2d,audio,video,timeseries,graph,spatial_3d,spatiotemporal_4d,cross_modal}` | `full` | `UNIT_TESTED` | `tests/test_v8_phase_ai_modalities.py`; CPU-first baselines implemented; optional neural backbones deferred |
| `amde.v8.primitive_library` | `aim` | `UNIT_TESTED` | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.adaptive_compute` | `full` | `UNIT_TESTED` | `memory_limit_enforced: false` on unprivileged hosts (fail-closed on `require_hard_limit=True`) |
| `amde.v8.failure_diagnosis` | `aim` | `UNIT_TESTED` | Refuses causal claims without explicit backdoor identification |
| `amde.v8.failure_frontier` | `aim` | `UNIT_TESTED` | `tests/test_v8_three_profile_release.py` |
| `amde.v8.sdk` | `full` | `UNIT_TESTED` | `tests/test_v8_phase_aj_ak_al_am.py` |
