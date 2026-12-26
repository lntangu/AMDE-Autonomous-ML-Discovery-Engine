# AMDE V8.0.0rc1 — Final Architecture Implementation & Gap Matrix

> **Historical Pre-PR#45/46 Snapshot:** Superseded for post-unification V8 FULL capabilities by [AMDE_V8_FULL_TARGET_ARCHITECTURE.md](AMDE_V8_FULL_TARGET_ARCHITECTURE.md), [AMDE_V8_CAPABILITY_MATRIX.md](AMDE_V8_CAPABILITY_MATRIX.md), and `evidence/AMDE_V8_QUALIFICATION_MATRIX.json`.

Base audited commit: `d9b65b79edd77a2dde434d3ef84dc89de89237b3` (branch `main`, post PR #1 Phase AE merge).

| Capability | Required | Existing State | Evidence | Gap / Limitation | Final Decision |
|---|---|---|---|---|---|
| Canonical V7.5 foundation (`WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`) | Yes | `QUALIFIED` (reused, zero duplication) | `src/amde_v75/`, `tests/test_v75_foundation.py` | Physical RAM hard limit unavailable on standard POSIX/Windows (`memory_limit_enforced: false`) | **RETAIN_VERIFIED** |
| IEEE-754 Rust native core (`v75-fp64-exact-v1`) | Yes | `QUALIFIED` (`v7.5.1` source `37b0eb8`, dist `7.5.0a1`) | `rust/amde_v75_core/`, `18/18` 0-ULP parity, `4/4` Cargo tests | Dist version kept `7.5.0a1` for ABI stability | **RETAIN_VERIFIED** |
| Three-profile product definitions (`classic`, `aim`, `full`) | Yes | `IMPLEMENTED` in `8.0.0rc1` | `src/amde_v8/profiles.py`, `packaging/profiles/{classic,aim,full}/`, `pyproject.toml` | Thin meta-wheels share one repo/core wheel (no code dup) | **CLOSE_IN_RC1** |
| Classic AutoML + Discovery Pipeline + Shadow Router | Yes | `QUALIFIED` (`shadow_route_summary` added in `8.0.0rc1`) | `src/amde_v75/classic.py`, `src/amde_v8/pipeline.py` | Shadow mode observational only until prospective tuning justifies opt-in | **CLOSE_IN_RC1** |
| Algorithm Discovery (AlgIR, E-Graph, primitives) | Yes | `QUALIFIED` (Slice 2) | `src/amde_v8/algo_discovery.py`, `tests/test_v8_slice2.py` | `norm_mom_rms` trails `L-BFGS-B` on smooth full-batch convex Regime A | **RETAIN_QUALIFIED** |
| Optimization Regime Classifier & `RegimeAwareOptimizerRouter` | Yes | `QUALIFIED` (Phase AE) | `src/amde_v8/optimizer_router.py`, `evidence/phase_ae_results.json` | Optional SciPy `L-BFGS-B`; slower wall-clock than SGD/Adam at 40 evals | **RETAIN_QUALIFIED** |
| Asymmetric risk selectors (`MAD`, `LPM-2`, `CVaR`, `sym`, `1D`) | Yes | `TESTED` / `PASS_WITH_LIMITATIONS` | `src/amde_v8/optimizer_selector.py`, `evidence/phase_ad_results.json` | Linear Ridge underpredicts `elevators`; mild NT on `credit-g`/`diabetes_efron2004` | **RETAIN_ALL_LEGACY** |
| World Model & Scientific Discovery & Research Intel | Yes | `QUALIFIED` (Slices 3–4) | `src/amde_v8/{world_model,scientific,research_intelligence}.py` | Empirical outcome prediction uncalibrated across `<5` prod domains | **RETAIN_QUALIFIED** |
| Controlled Self-Evolution | Yes | `QUALIFIED` (proposal-only, fail-closed) | `src/amde_v8/evolution.py` | Requires explicit human approval flag | **RETAIN_QUALIFIED** |
| AIM ULTRA GA Integration | Yes | `QUALIFIED` (read-only subprocess adapter) | `src/amde_v75/adapters/aim_ultra_ga.py` | Immutable anchor `8122a33` | **RETAIN_VERIFIED** |
| VOI & Adaptive Budget | Yes | `IMPLEMENTED` / `UNCALIBRATED` | `src/amde_v8/voi.py`, `evidence/phase_ae_results.json` | **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`** (`n~104` needed for `ΔBrier=0.05`) | **KEEP_UNCALIBRATED** |
| Failure Frontier & Anti-Cycling Memory | Yes | `IMPLEMENTED` in `8.0.0rc1` | `src/amde_v8/failure_frontier.py` | Seeded with 5 real V8 frontier items; reconsideration preserved on changed conditions | **CLOSE_IN_RC1** |
| Universal N-D Data Contract & Streaming Engine | Yes | `IMPLEMENTED` in `8.0.0rc1` | `src/amde_v8/nd_data.py` | Rank vs semantics enforced; checkpointable Welford streaming; neural models deferred | **CLOSE_IN_RC1** |
| Text / Image / Audio / Video / 3D / 4D neural understanding | Optional | `DEFERRED` | `nd_data.MODALITY_SPECS` | Contracts implemented; neural backbones NOT built in CPU-first core | **DEFERRED_HONESTLY** |
| Kaggle / Competition Readiness Layer | Yes | `IMPLEMENTED` in `8.0.0rc1` | `src/amde_v8/kaggle_readiness.py` | Tabular clf/reg ready; non-tabular neural pipelines deferred | **CLOSE_IN_RC1** |
| Unified CLI (`amde`, `amde-v8`, `amde-v75`) | Yes | `IMPLEMENTED` (`doctor`, `profile`, `modality`, `route`, `plan`, `explain`, `failure-frontier`, `kaggle`, `replay`, `evidence`, `benchmark-audit`, `task-inspect`) | `src/amde_v8/cli.py` | Zero eager heavy-ML imports verified | **CLOSE_IN_RC1** |
| Domain Packs (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`) | Yes | `VALIDATED` (3/3) | `src/amde_v8/domain_packs.py` | Kept `VALIDATED` pending field logs & calibrated VOI | **RETAIN_VALIDATED** |
| Causal / Counterfactual Discovery | Optional | `DEFERRED` | N/A | Do not claim causality from observational correlation | **DEFERRED_HONESTLY** |
| Multi-GPU / Distributed Execution | Optional | `DEFERRED` | N/A | CPU-first single-node only; no fake GPU telemetry | **DEFERRED_HONESTLY** |
