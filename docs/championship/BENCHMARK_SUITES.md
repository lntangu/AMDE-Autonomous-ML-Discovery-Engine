# AMDE Championship Arena — Benchmark Suites (`1.0.0`)

## 1. Championship 01 — Tabular Suites

### A. Offline Deterministic Smoke Suite (`suite: smoke`)
Five deterministic offline datasets generated via `build_smoke_automl_suite()` spanning both tracks:
- **IID Track:** `smoke_iid_binary`, `smoke_iid_multiclass`, `smoke_iid_regression`
- **Beyond-IID Track:** `smoke_beyond_grouped_binary` (entity-grouped split), `smoke_beyond_temporal_binary` (forward-time ordered split)
- Strictly labeled `SMOKE_NON_OFFICIAL` — intended for fast regression verification and CI sanity checks.

### B. Pinned OpenML / TabArena / AMLB Curated External Catalog (`suite: openml_curated`)
Metadata and CC-BY / BSD / Public Domain license provenance pinned via `build_pinned_external_suite_specs()`:
- **IID Binary/Multiclass/Regression:** `credit-g` (OpenML task 31), `blood-transfusion-service-center` (10101), `kc1` (3917), `phoneme` (9952), `california_housing` (361089)
- **Beyond-IID Temporal / Shift Proxy:** `electricity` (219) and `airlines` / covariate-shift subsets (requiring network access to OpenML at fetch time unless cached locally).

## 2. Championship 02 & 03 — Discovery, Validation, and Sealed OOD Suites
- **Discovery Tier (`build_discovery_tasks`):** 6 deterministic optimization tasks (`D1_ill_cond_quad` .. `D6_rastrigin_basin`).
- **Validation Tier (`build_validation_tasks`):** 4 held-out validation tasks (`V1_aniso_quartic` .. `V4_heavy_tail_noise`) used only for LR grid selection.
- **Sealed OOD Tier (`SealedOODSuite`):** 8 out-of-distribution tasks (`OOD1_highdim_quad` 50-dim, `OOD2_breast_cancer_mlp`, `OOD3_wine_mlp`, `OOD4_digits_mlp`, `OOD5_diabetes_mlp`, `OOD6_drifting_optimum`, `OOD7_matrix_factorization`, `OOD8_shifted_griewank`) opened once by the referee post-discovery. Smoke runs evaluate the first 4 tasks (`--suite smoke`); full runs evaluate all 8 (`--suite full_v6`).
