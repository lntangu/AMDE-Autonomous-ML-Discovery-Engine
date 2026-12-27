# AMDE V8 Capability Optimization Audit

Scope: systematic, profiling-first audit of all 37 registered AMDE V8 capabilities plus `src/amde_v8/distributed.py` on branch `feat/v8-systematic-opt-and-nd-completion` (based on `eb01ab09a7aefd5664f9b9332e576d0fa0df4d5d`).

Machine-readable inventory: [`evidence/capability_optimization_matrix.json`](../../evidence/capability_optimization_matrix.json).

## Summary by Disposition

- **Optimized / Hardened in this campaign:**
  - `amde.v8.modality.audio` (`src/amde_v8/modalities/audio.py`): optional lazy `numpy.fft.rfft` path for `n > 128` allocating only `<= 128` windowed frames (no full-waveform NumPy copy), preserving zero eager NumPy import and `< 1e-12` parity with the exact pure-Python cached-twiddle DFT fallback.
  - `src/amde_v8/distributed.py` (WAL addon): precomputed stringified DB/lock/sidecar paths, `O_NOFOLLOW` lock open, explicit `PRAGMA synchronous=FULL`, and `commit_worker_results_batch(...)` with upfront partition/symlink validation, chunked (`<= 500`) parameterized dedup lookup, bounded LRU (`max_open_parts=16`) partition handle cache, and per-handle safe close before flushing `pending_dedup`. **Rust migration verdict:** `RUST_MIGRATION_NOT_BENEFICIAL` (prior `cProfile` showed SQLite C calls, `lstat`, and `pathlib` dominated; Python SHA-256 was not in Top 8).
  - `amde.v8.modality.spatiotemporal_4d` (`src/amde_v8/modalities/spatiotemporal_4d.py`): streaming axis-semantic 24-dim feature extractor with anisotropic `spacing=(dz, dy, dx)` (no unbounded flattening; zero spurious radial contrast on constant `1..3` volumes), supervised `classify_spatiotemporal_4d` (centroid / lazy logreg + honest `verified_independently=False` / `in_process_replay_verified=True` atomic `st4d_spec_<tag>.json` + `st4d_receipt_<tag>.json`), `regress_spatiotemporal_4d` (augmented SVD Ridge vs truncated-SVD `rcond=1e-4` for `l2=0`, mean fallback when NumPy absent), and `forecast_4d_energy_causal` (overflow-safe scale-normalized RMS + strict causal damped trend). Fixed MAE precedence typo, `TolerancePolicy`, `TaskReplaySpec`/`VerificationReceipt` schema, FIFO `os.path.lexists` bypass, and Reviewer T's HIGH/MED findings.
  - `amde.v8.modality.spatial_3d` (`src/amde_v8/modalities/spatial_3d.py`): anisotropic `spacing` support, `regress_point_clouds` (shared `require_finite_real`, augmented SVD `lstsq` / truncated-SVD `rcond=1e-4`, mean fallback when NumPy absent), and strict voxel validation in `extract_voxel_features`.
  - `amde.v8.modality.cross_modal` (`src/amde_v8/modalities/cross_modal.py`): finite feature vector guards and `evaluate_modality_dropout(...)` forwarding optional `weights`, exposing `missing_modality_samples_handled` / `all_missing_fallback_count` / `NO_TEST_SAMPLES`, and explicit `scores_calibrated: False`.
  - `amde.v8.algorithm_ecosystem` (`src/amde_v8/algorithm_ecosystem.py`): exact-type fast-path validation rejecting `bool`/`np.bool_`/`str`/`nan`/`inf`/`10**400` identically across NumPy & fallback paths, lazy NumPy vectorization of `_caruana_regression_weights` (`0.0` parity vs pure-Python fallback), plus opt-in `mode="simplex"` (scaled residual FISTA with adaptive gradient restart & best-single dominance fallback) and `early_stop=False`. Default stays `mode="greedy", early_stop=True` pending `n >= 12` real regression datasets.
  - `amde.v8.adaptive_discovery_engine` (`src/amde_v8/discovery_engine.py`): explicit `timeout_enforcement: "COOPERATIVE_BOUNDARY_CHECKS"` in both tabular and multimodal `resource_report` payloads.
  - `amde.v8.nd_engine` (`src/amde_v8/nd_data.py`): `spatial_3d` synced to `CPU_SUPERVISED_AND_BASELINE_NEURAL_OPTIONAL` and `spatiotemporal_4d` synced to `CPU_SUPERVISED_AND_STREAMING_NEURAL_OPTIONAL`.
- **Protected / Read-Only:** `amde.v75.classic_automl` (V7.5 frozen contract preserved untouched).
- **Deferred / Gated:** `amde.core.tabular_automl` (external AMLB/TabArena execution), `amde.v8.artifact_signing` (`UNSIGNED_SHA256_VERIFIED_ONLY` until owner approves `release-signing`), and optional GPU/real-data neural/domain evaluations.

## Unchanged Hard Boundaries

- No silent tensor flattening on `>= 3D` data.
- `medical_validity_status: NOT_ESTABLISHED`.
- Cooperative wall-clock budgets are never represented as forcible native-fit termination.
- Optional heavy dependencies remain lazily imported (`LAZY_HEAVY: []`).
