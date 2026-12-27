# AMDE V8 Capability Optimization Audit

Scope: systematic, profiling-first audit and extreme-value hardening of all 37 registered AMDE V8 capabilities plus `src/amde_v8/distributed.py` on branch `feat/v8-systematic-opt-and-nd-completion` (post-`401b9c2`, based on `eb01ab09a7aefd5664f9b9332e576d0fa0df4d5d`).

Machine-readable inventory: [`evidence/capability_optimization_matrix.json`](../../evidence/capability_optimization_matrix.json).

## Summary by Disposition

- **Optimized / Hardened in this campaign:**
  - `amde.v8.modality.audio` (`src/amde_v8/modalities/audio.py`): optional lazy `numpy.fft.rfft` path for `n > 128` allocating only `<= 128` windowed frames (no full-waveform copy), C-speed float guard (`all(type(x) is float ...)` + `map(math.isfinite, ...)`), full-range scaling (`max_abs <= 1e-100 or >= 1e100`), overflow-safe `log` bands for `>= 3e306`, dual-tone parity `<= 3.081e-15` (sine `1e-320`: `4.324e-14`; DC `1e-320..1e-100`: `1.827e-12`).
  - `src/amde_v8/distributed.py` (WAL addon): precomputed DB/lock/sidecar strings, `O_NOFOLLOW` lock open with safe `os.close(lock_fd)` cleanup, explicit `PRAGMA synchronous=FULL`, live-instance `_ensure_dedup_schema()` self-healing if `dedup_db` disappears, and `commit_worker_results_batch(...)` with upfront partition/symlink validation, chunked (`<= 500`) parameterized dedup lookup, bounded LRU (`max_open_parts=16`), and per-handle safe close before flushing `pending_dedup`. **Rust migration verdict:** `RUST_MIGRATION_NOT_BENEFICIAL`.
  - `amde.v8.modality.spatiotemporal_4d` (`src/amde_v8/modalities/spatiotemporal_4d.py`): `_ScaledAcc` streaming axis-semantic 24-dim descriptor with dimensionless spacing-scaled `r_norm` (immune to `1e-300` clamp & `1e308` overflow), `_abs_diff_finite` signed-difference overflow trap, backward neighbor gradient validation (zero extra copy), strict `non_negative=True` checkpoint flux/energy + upfront `volumes_tdhw` validation even at `next_t==T`, relative anomaly floor (`sd > 1e-12 * abs(mu)`), supervised `classify_spatiotemporal_4d` (`verified_independently=False` / `in_process_replay_verified=True`), augmented-SVD / truncated-SVD `rcond=1e-4` regression, and `_ScaledAcc` `forecast_4d_energy_causal` (handles `1e308` constant & ramp).
  - `amde.v8.modality.spatial_3d` (`src/amde_v8/modalities/spatial_3d.py`): shared `_scaled_mean` reuse, `c_scale`-normalized `radii_s` and uncollapsed aspect ratios at `1e-200..1e-320`, explicit `math.isfinite(dist)` overflow trap in `detect_point_cloud_outliers`, strict `threshold` validation in `extract_voxel_features`, and augmented-SVD `regress_point_clouds`.
  - `amde.v8.modality.cross_modal` (`src/amde_v8/modalities/cross_modal.py`): strict `require_finite_real` on train/test/weights (rejecting `bool`/`np.bool_`/`str`/`bytes`/`complex`/`ndarray`), unknown weight-key rejection, max-scaled positive weights (immune to `1e308` overflow), and `evaluate_modality_dropout(...)` with `scores_calibrated: False`.
  - `amde.v8.modalities` shared primitives (`src/amde_v8/modalities/__init__.py`) & `nd_data.py`: `require_finite_real` rejects NumPy `ndarray` (including 0-d) cleanly as `ValidationError`; `l2_normalize`, `cosine_sim`, and `nearest_centroid_fit` are scale-normalized across `1e-320..1e308`; `StreamingMeanVariance.update_chunk` validates strictly with accurate `stream[offset + i]` errors and overflow checks.
  - `amde.v8.algorithm_ecosystem` (`src/amde_v8/algorithm_ecosystem.py`): exact-type fast-path validation rejecting `bool`/`np.bool_`/`str`/`nan`/`inf`/`10**400` identically across NumPy & fallback paths, lazy NumPy vectorization of `_caruana_regression_weights` (`0.0` parity vs pure-Python fallback), plus opt-in `mode="simplex"` (scaled residual FISTA with adaptive gradient restart & best-single dominance fallback) and `early_stop=False`. Default stays `mode="greedy", early_stop=True` pending `n >= 12` real regression datasets.
  - `amde.v8.adaptive_discovery_engine` (`src/amde_v8/discovery_engine.py`): explicit `timeout_enforcement: "COOPERATIVE_BOUNDARY_CHECKS"` in both tabular and multimodal `resource_report` payloads.
  - `amde.v8.nd_engine` (`src/amde_v8/nd_data.py`): `spatial_3d` synced to `CPU_SUPERVISED_AND_BASELINE_NEURAL_OPTIONAL` and `spatiotemporal_4d` synced to `CPU_SUPERVISED_AND_STREAMING_NEURAL_OPTIONAL`.
- **Protected / Read-Only:** `amde.v75.classic_automl` (V7.5 frozen contract preserved untouched).
- **Deferred / Gated:** `amde.core.tabular_automl` (external AMLB/TabArena execution), `amde.v8.artifact_signing` (`UNSIGNED_SHA256_VERIFIED_ONLY` until owner approves `release-signing`), package identity bump (`AMDE_V8_0_PACKAGE_IDENTITY_PLAN.md`), and optional GPU/real-data neural/domain evaluations.

## Unchanged Hard Boundaries

- No silent tensor flattening on `>= 3D` data.
- `medical_validity_status: NOT_ESTABLISHED`.
- Cooperative wall-clock budgets are never represented as forcible native-fit termination.
- Optional heavy dependencies remain lazily imported (`LAZY_HEAVY: []`).
