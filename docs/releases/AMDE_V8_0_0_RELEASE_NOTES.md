# AMDE V8.0.0 Release Notes

> **Status:** Prepared under `DEC-003` (`WP-016`) on `chore/v8.0.0-manifest-and-layout-bump`. Check exact GitHub Release / signature status before treating an artifact as `PRODUCTION_SIGNED` vs `UNSIGNED_SHA256_VERIFIED_ONLY`.

## 1. Edition Installation Matrix

Core `amde-automl==8.0.0` is **stdlib-first (`dependencies = []`)** so minimal installs never pull GBDT, PyTorch, or unfixed optional packages.

| Edition / Extra | Install Command | Notes |
|---|---|---|
| **CLASSIC** | `pip install "amde-automl[v8-classic]==8.0.0"` | Lightweight CPU-first AutoML (`numpy`, `scikit-learn`, `psutil`); zero `amde.aim_ultra` or neural deps |
| **AIM Standalone** | `pip install "amde-automl[v8-aim]==8.0.0"` | Scientific/algorithm discovery + lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM required |
| **FULL Integrated** | `pip install "amde-automl[v8-full]==8.0.0"` | Unified V7.5/V8 discovery + `scipy` + optional specialist extras below |
| **Legacy V7.1.1 Compat** | `pip install "amde-automl[v7-compat]==8.0.0"` | Restores V7.1.1 base dep set (`lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib`) |
| **Optional Extras** | `[gbdt]`, `[viz]`, `[all]`, `[anmc-onnx]`, `[anmc-tabicl]`, `[anmc-tabm]`, `[anmc-temporal]`, `[anmc-vision]`, `[anmc-text]`, `[anmc-audio]`, `[anmc-train]`, `[signing]` | Explicit opt-in (`[all]` retains full V7.1.1 + benchmark deps including optional `lightgbm`); runtime enforces `allow_auto_download=False` |

## 2. Highlights in V8.0.0
- **ANMC Core & Lazy AMF `4.0.0` Bridge:** Fail-closed SHA-256/`O_NOFOLLOW` registry, zero-pickle default, `onnxruntime>=1.22.0` (`CVE-2026-14647`), LRU bounded `ANMCSessionPool` (thread-safe), `AMDE_ANMC_DISABLE=1` kill switch, and **`anmc_mode="off"` default**.
- **Safe Native Rust Kernels (`#![forbid(unsafe_code)]`):** 4 additive PyO3 kernels (`eval_tree_ensemble_f64` **22.13x**, `dataset_fingerprint_f64` **26.94x**, `nd_chunk_stats_f64` **28.42x**, `sparse_csr_spmm_f64` **14.63x**) with `0.0` parity diff and automatic pure-Python fallback.
- **Security Hardening:** Hardened image loader (`load_image_rgb_safe`: `O_NOFOLLOW`, `formats=` allowlist, bomb cap, zero `ImageMath`/`ImageCms`), opt-in `hard_timeout_subprocess=True` (`SIGTERM -> SIGKILL` process group), `verify_4d_replay_isolated`, `cryptography>=50.0.0` in `[signing]`, and `filelock>=4.3.0` in optional HF extras.
- **Verified Specialist Portfolio (Offline-Only):**
  - `SPEC-D4` (`all-MiniLM-L6-v2` official ONNX FP32, zero `transformers`): `MRR=0.8611` vs TF-IDF `0.2531` / hashed-BoW `0.2086`.
  - `SPEC-D2` (`amazon/chronos-bolt-tiny`, `chronos-forecasting 3.x` `inputs=` fix live verified): `MAE=0.5704` vs naive `1.6743` (`4/4`) / lag-7 `0.5891` (`3/4`), `14.96 ms` warm, `493.74 MiB`.
  - `SPEC-D5` (`ntu-spml/distilhubert`): `1.000` vs spectral DSP `0.650` on `synthetic_acoustic_3class` (`n_test=20`).
  - `SPEC-D3`: `mobilenet_v3_small` (`0.775`) / `resnet18` (`0.825`) CPU defaults; `facebook/convnext-tiny-224` (`0.7625`, `1081.8 MiB`) optional only.
  - `SPEC-D1`: `openfe_lite` train-fitted pair alignment (`train_test_feature_aligned=true`) & quarantined `TabICLv2` subprocess (`allow_pickle=False`).
  - `SPEC-G-SIGN`: Rust CSR SpMM 2-hop graph diffusion (`1.194 ms`, `0.6875` vs `0.2917`).
  - `SPEC-FUSION`: `CalibratedPredictor` with `0%`/`50%` dropout validation (`embedding_space_id` enforced).
  - `SPEC-M5` (`MODEL-008`): `SubtreePCFG.sample(use_var_weights=False)` transfer-safe operator priors (`sr_2`: `4W/1L`; `sr_3`: `-0.1158`; `sr_4`: `-0.1743`).
- **Historical Preservation:** `v7.1.1` Git tag and root `SHA256SUMS.txt` (`1,274` entries) remain permanently byte-identical; V8.0.0 manifests live under `manifests/v8.0.0/`.

## 3. Mandatory Transparency Disclosures & Known Limitations
- **`anmc_mode="off"` remains the default.** Active un-gated `SPEC-M2`/`M3` routing regressed vs constant `hist_gbdt` (`+0.0164` on `P-DEV-CAL`); `SPEC-M3` uncalibrated guard prevented negative transfer.
- `SPEC-M1`: `PARTIAL` (heuristic proxy leakage target). `SPEC-M2`: `INCONCLUSIVE` (`params_calibrated=false`). `SPEC-M3`: `INSUFFICIENT_EVIDENCE_UNCALIBRATED`. `SPEC-M4`: single-host `DATA-004` (`multi_host_qualified=false`).
- `SPEC-M5`: `sr_2` median RMSE `0.4765` vs unguided `0.4634` (`+0.0132`, though `4W/1L` across seeds); `ir_1` cap=6 unguided beat guided (`3.1962` vs `3.6835`).
- `SPEC-D2`/`D5` evaluated on small synthetic scopes (`n=4` series, `n_test=20` clips); real-world speech/long-horizon corpora pending.
- **`microsoft/wavlm-base-plus` excluded** from default permissive portfolio (`CC-BY-SA-3.0` ShareAlike verified via upstream `UniSpeech/LICENSE`).
- Nominal data-registry shortfalls remain (`P-TRAIN` `69/100`, `P-DEV-CAL` `34/56`, `P-HOLDOUT-LOCKED` `101/104-112`).
- CLI cold start on Ubuntu Python 3.14 (`146.4`–`211.3 ms`) exceeds historical `120 ms` target (`bare python3 w/ site = 46.55 ms`, `-S = 14.17 ms`).
- **Security disclosures (`pip-audit 2.10.1`, `2026-12-27`):** `lightgbm==4.7.0` (`CVE-2026-92786`, optional `[gbdt]` extra only) and `pillow==13.0.0` (`CVE-2026-137940`, mitigated via `load_image_rgb_safe` at `optional_providers.py:47`) have no upstream fix yet; legacy `rust/Cargo.lock` `paste==1.0.15` (`RUSTSEC-2024-0436`) is verified in CI.
- `VCFE-003`: `EXPERIMENTAL`. `QUAL-003`: human-attestation caveat preserved. **`medical_validity_status: NOT_ESTABLISHED`** (AMDE is NOT medically validated).
- Single-process Python 3.14 pytest combining `catboost`/`pyarrow` + `amde.aim_ultra.isolation` fork + `torch` can segfault/`torch._C` error; run heavy suites in separate processes.

## 4. Upgrade & Rollback Procedure
- **Upgrade from V7.1.1:** `pip install --upgrade "amde-automl[v7-compat]==8.0.0"` (preserves V7.1.1 dependencies & `amde`/`amde-v7` CLIs), or adopt lean `pip install "amde-automl[v8-classic]==8.0.0"`.
- **Rollback to V7.1.1:** `pip install "amde-automl==7.1.1"` (or pin to immutable Git tag `v7.1.1`). All `v7.1.1` checksums and tags remain untouched.
