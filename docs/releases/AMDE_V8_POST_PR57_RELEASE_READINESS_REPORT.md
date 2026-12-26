# AMDE V8 — Post-PR #57 Release-Readiness Engineering Report

**Starting baseline:** `c79afb30c049de85ce6cd64ea0576d9778b7f097` (`main` = `develop`).
**Feature branch:** `feat/v8-post-pr57-reliability-and-discovery` (NOT merged into `main`; zero tags, zero PyPI uploads, zero ruleset edits).
**Release verdict:** **`DEVELOPMENT_READY`** (strong verified engineering & evidence; NOT `RELEASE_CANDIDATE_READY` due to open upstream CVEs in optional extras, `UNSIGNED_SHA256_VERIFIED_ONLY` signing status, unapplied `main` ruleset proposal, `56`-family AIM V3 shortfall, Windows Job Objects backend unimplemented, and V8-vs-V7.1.1 regressions on `digits`/regression).

---

## 0. Post-PR #57 Verification
- `main` `51958548423` (`AMDE CI`): **12/12 success**; `51958548339` (`V7.5/V8`): **5/5 success** (incl. `macos-latest / py3.12`).
- `develop` `51958580816` (`AMDE CI`): **12/12 success**; `51958580822` (`V7.5/V8`): `4/5 success`, `macos-latest / py3.12` queued (`runner=None, steps=0` — NOT counted as passed).
- `SHA256SUMS.txt` byte-identical: `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986` (`1259` unchanged, `15` verified deltas).

## 1. Priority 1 — Cross-Platform `ResourceControllerV2` Containment (`src/amde_v75/resources.py`)
- Added `ScopedRunResult` + `ResourceControllerV2.run_scoped_subprocess(...)` (single canonical implementation; zero duplicates).
- Fixed subtle systemd default-policy bug: passing **`-p OOMPolicy=kill`** ensures grandchild OOM inside a cgroup v2 scope returns deterministic `SIGKILL` (`-9`/`137`) instead of default `OOMPolicy=stop` `SIGTERM` (`-15`).
- Session-isolated process group cleanup (`start_new_session=True`, `os.killpg(SIGKILL)`) prevents orphan workers on timeout.
- **Verified locally (`3/3` passed):** normal `ENFORCED` (`os_enforced_limit_mb=64.0`), grandchild OOM kill (`oom_killed=True`), timeout cleanup (`timed_out=True`), and fail-closed `HardMemoryEnforcementUnavailableError` when `systemd-run` is unavailable.
- Unprivileged host stays **`MONITORED`** (`memory_limit_enforced: false`); **Windows stays `UNSUPPORTED`** (no untested `ctypes` Win32 Job Objects shipped).

## 2. Priority 2 — Live OSV Advisory Recheck & Signing Prototype
- **Live OSV recheck (`evidence/security_advisory_recheck_20261226.json`):**
  - `PyPI lightgbm==4.7.0`: `GHSA-fhjh-xqqj-cjf5` / `CVE-2026-92786`, `fixed: []` (absent from V8 minimal/AIM).
  - `PyPI pillow==13.0.0`: `GHSA-rr9w-vmjp-9cg9` / `CVE-2026-137940`, `fixed: []` (absent from V8 minimal/AIM/`[signing]`/`[full-audio]`).
  - `crates.io paste==1.0.15`: `RUSTSEC-2024-0436`, `fixed: []` (only in `rust/Cargo.lock:680`; absent from `rust/amde_v75_core/Cargo.lock`).
- **Workflow permissions audit:** `12/13` workflows declare top-level `permissions:` (`0` `write-all`, `0` `pull_request_target`). `.github/workflows/v7-rust-acr.yml` lacks top-level `permissions:` and was intentionally **NOT** modified because it is pinned inside immutable `v7.1.1` `SHA256SUMS.txt`.
- **OIDC/Sigstore prototype:** Added `.github/workflows/v8-supply-chain-sign-prototype.yml` (`workflow_dispatch` only, default `enable_sigstore_sign: false`, top-level `contents: read`, `id-token: write` scoped strictly to opt-in signing job). Production signing status remains **`UNSIGNED_SHA256_VERIFIED_ONLY`**.

## 3. Priority 3 — Fresh Wheel Build & Minimal V8 Install Verification
- Rebuilt `amde_automl-7.1.1-py3-none-any.whl` (`1275.6 KB`, `AMDE_DISABLE_NATIVE_BUILD=1`) and installed into clean Python `3.12.15` venv with only `psutil`, `numpy`, `scipy`, `scikit-learn`:
  - **`6/6` Domain Pack manifests bundled**, `LAZY_OK: True`, `heavy_ml_loaded: false`, `observed_rss_mb: 23.33 MB`, `profiles_importable: {classic: true, aim: true, full: true}`.
  - Live verification of `SUPPORTED_CALIBRATION_POLICIES`, `parse_kamishima_sushi_label_ranking`, and `ResourceControllerV2.run_scoped_subprocess` straight from the wheel.
  - **Honest gap noted:** `amde-v8 doctor` reports `agkti_package_verified: false` inside wheel-only installs because `vendor/agkti_eng_pkg_v1.1.0` lives in the git checkout, not wheel `package-data`.

## 4. Priority 4 — AIM V3 Primary-Source Zenodo Batch (`evidence/aim_v3_zenodo_verified_batch_v1.json`)
Scanned `38` recent Zenodo records (`35` rigorously rejected; **`3` raw-verified `CC-BY-4.0` candidates** downloaded under 4.5 MB, SHA-256 verified, schema audited, zero OpenML match):
- `10.5281/zenodo.25657676` (`cc-by-4.0`, `497×7`, sha `23a17ee53fe9791e...`): Nursing home short stay in Switzerland.
- `10.5281/zenodo.25657997` (`cc-by-4.0`, `39,568×18`, sha `26f337e2c131f1a8...`): Intensivkapazitäten und Intensivbettenbelegung in Deutschland.
- `10.5281/zenodo.25656899` (`cc-by-4.0`, `1,260×60`, sha `652ca0b38a514df2...`): Human and AI Avatar Presenters in Product Presentations.
- Zero rows auto-promoted into frozen AIM V3 holdout (`promoted_to_frozen_aim_v3_holdout_now: 0`, shortfall remains **`56`** pending human target/leakage/family review).

## 5. Priority 5 — Ranking Sign-Loss Fix & Residual Ranker Breakthrough (`src/amde_v8/ranking.py`, `evidence/external_ranking_ablation_v3.json`)
Diagnosed why v2 `PointwiseRidgeRanker`/`PairwiseLogisticRanker` lagged popularity: `_query_standardize` discards the sign of sparse `item_eye × user_PCA` interactions! Added `normalize="global"|"none"|"query"` (preserving default `"query"`) + `RegularizedItemResidualRanker`.

**Full `sushi_full_5000` (`5,000` respondents × `10` canonical `L1..L10` items, train-only PCA `k=16`):**
- `item_popularity`: `ndcg@5 = 0.60996`, `cov@5 = 0.500`, `113 ms`
- `pointwise_ridge_query` *(v2 norm)*: `0.62613` (`+0.01617`, CI `[0.0133, 0.0190]`, `2149 ms`)
- **`pointwise_ridge_global`**: **`0.62734`** (**`+0.01738`**, CI `[0.0145, 0.0202]`, `cov@5 = 0.900`, **`569 ms` — 3.8× faster**)
- **`item_residual_ridge`**: **`0.62733`** (**`+0.01738`**, CI `[0.0143, 0.0202]`, `2698W / 2161L / 141T`, `cov@5 = 0.900`, `628 ms`)

**`movies_movielens1m_lr` (`260` users, GroupLens research-only caveat):** `pointwise_ridge_query` dropped **`-0.01708`** vs popularity (`[-0.0303, -0.0033]`), while **`item_residual_ridge`** recovered to **`+0.00107`** (`[-0.0042, +0.0063]`).

## 6. Priorities 6–10 Status
- **Priority 6 (Time-Series ACI):** Preserved PR #57 `v2` evidence (`aci_scaled` lifts `SKdailyCOVID19` `66.46% → 85.71%`; `aci` wins Winkler `108.05` vs `180.62`). No universal winner; held at `INTEGRATION_TESTED`.
- **Priority 7 (AutoML V7.1.1 vs V8, `evidence/v711_vs_v8_breakthrough_bench_v2.json`):** `v8_adaptive_cpu` improved `breast_cancer` (`0.9441 → 0.9627` acc, `0.1581 → 0.1023` ll), `wine` (`0.9704 → 0.9778`, `0.1028 → 0.0700`), and `breast_cancer_nan5pct` (`0.9510 → 0.9650`, `0.1480 → 0.1016`), and used less time/RAM on both regression datasets — **but trailed `v711_classic` (with GBDTs)** on `digits` (`ll 0.1250` vs `0.0839`), `diabetes` (`RMSE 55.96` vs `55.17`), and `openml_space_ga_507` (`RMSE 0.1164` vs `0.1086`).
- **Priority 8 (Multimodal/N-D):** `src/amde_v8/modalities/` exposes 10 modality modules (`audio`, `cross_modal`, `graph`, `image_2d`, `neural_providers`, `optional_providers`, `spatial_3d`, `spatiotemporal_4d`, `text`, `timeseries`, `video`); real task-level neural FP32-vs-INT8 evidence exists for vision/text/audio (`v2`), keeping INT8 disabled by default on `resnet18`, `vit_b_16`, `wav2vec2-base-960h`.
- **Priority 9 (AIM ULTRA SLM):** No `Qwen3-0.6B` model/checkpoint exists in this unified repository; prior `Qwen3-1.7B` / `Qwen2.5-Coder` line remains `DEPRECATED_BY_PRODUCT_DECISION` under `research/slm_deprecated/`.
- **Priority 10 (Landmark Survival Validation Track, `src/amde_v8/survival.py`):** Added `validate_longitudinal_feature_times(...)` and `build_landmark_cohort(...)` enforcing strict `time <= landmark_time` cutoffs (fail-closed rejection mode + causal drop mode, residual time `t - landmark_time`, unique `patient_id` grouping, `medical_validity_claim: false`; tested with `t=120 > 99` poison test). No private PHI and no competition submission performed.

## 7. Capability Maturity Snapshot (Unchanged — Zero Premature Promotions)
- **Total:** `37` registered capabilities — **`6 QUALIFIED` / `11 INTEGRATION_TESTED` / `20 UNIT_TESTED` / `0 BLOCKED`**
  - `classic`: `3 QUALIFIED / 6 INTEGRATION_TESTED / 2 UNIT_TESTED`
  - `aim`: `3 QUALIFIED / 4 UNIT_TESTED`
  - `full`: `0 QUALIFIED / 5 INTEGRATION_TESTED / 14 UNIT_TESTED`
