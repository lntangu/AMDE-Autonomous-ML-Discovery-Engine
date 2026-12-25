# Experimental Algorithm Inventory & Production Boundary

| Algorithm / Component | Location | Status | Production Default? |
|---|---|---|---|
| `sgd_base`, `momentum_0.7`, `sgd_tuned`, `adam_tuned` | Benchmark baselines (`scripts/run_phase_ad.py`, `run_phase_ae.py`) | `COMPLETED` | Baseline only |
| `norm_mom_rms`, `rms_comm_a`, `hybrid_blend_a` | `src/amde_v8/algo_discovery.py` | `COMPLETED` (`hybrid_blend_a` universal claim `REJECTED`) | **NO** |
| `AsymmetricMADSelector` / `AsymmetricRiskSelector` / `AsymmetricCVaRSelector` | `src/amde_v8/optimizer_selector.py` | `VALIDATED` | Opt-in only |
| `RegimeAwareOptimizerRouter` + optional lazy `L-BFGS-B` | `src/amde_v8/optimizer_router.py` | `VALIDATED` | **NO** (`SHADOW_MODE_ONLY` in `pipeline.py`) |
