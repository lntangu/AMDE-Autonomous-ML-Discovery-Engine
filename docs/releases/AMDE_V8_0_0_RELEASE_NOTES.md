# AMDE V8.0.0 Release Notes

> **Status:** **Published on GitHub Releases** (`v8.0.0`, commit `8dde48c3fdacf83e0244e15addf139a51f89decc`, signing run `52221706947`, `KEYLESS_SIGSTORE_OIDC_VERIFIED`, `production_signed: true`).
> - Wheel (`amde_automl-8.0.0-py3-none-any.whl`): `aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e`
> - Sdist (`amde_automl-8.0.0.tar.gz`): `dc11c8a5a3239a0f5c05084f8b8a92006acc4080b3188eb4b9e48211eb7e317f`
> - CycloneDX 1.5 SBOM (`amde_v8_sbom.cdx.json`): `4b3ee844c4a26c271ba3739c5ba17e276170c2e2bf2f6bb88275a1ed54db9367`
> - Note: On Windows without Developer Mode, `sigstore 3.6.7` / `tuf` hits `WinError 1314` (`os.symlink`) during online TUF update; pass `--offline` to verify against the bundled trust root.

## 1. Edition Installation & Qualification Matrix

Core `amde-automl==8.0.0` is **stdlib-first (`dependencies = []`)** so minimal installs never pull GBDT, Pillow, PyTorch, or unfixed optional packages. **Always run `python -m pip install --upgrade pip` first** (required on Windows Python 3.12.10 where bundled `pip 25.0.1` emits `Invalid version: ''` against PEP 639 `Metadata-Version: 2.4`).

| Edition / Extra | Install Command | Qualification Status | Security / Scope Notes |
|---|---|---|---|
| **CLASSIC** | `pip install "amde-automl[v8-classic]==8.0.0"` | **GA (Security-Clean)** | `numpy`, `scikit-learn`, `psutil`; zero `amde.aim_ultra`, GBDT, Pillow, or GPU deps |
| **AIM Standalone** | `pip install "amde-automl[v8-aim]==8.0.0"` | **GA (Security-Clean)** | `psutil`; scientific/algorithm discovery + lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM deps |
| **FULL Integrated** | `pip install "amde-automl[v8-full]==8.0.0"` | **GA Core / Optional Extras Restricted** | `numpy`, `scikit-learn`, `scipy`, `psutil`; optional `[gbdt]`/`[anmc-vision]` restricted/preview (see Section 3) |
| **Legacy V7.1.1 Compat** | `pip install "amde-automl[v7-compat]==8.0.0"` | **Compatibility (Optional GBDT Advisory)** | Restores V7.1.1 base dep set (`lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib`) |
| **Optional Extras** | `[gbdt]`, `[viz]`, `[all]`, `[anmc-onnx]`, `[anmc-tabicl]`, `[anmc-tabm]`, `[anmc-temporal]`, `[anmc-vision]`, `[anmc-text]`, `[anmc-audio]`, `[anmc-train]`, `[signing]` | Explicit opt-in only | Runtime enforces `allow_auto_download=False`; `anmc_mode="off"` default |

**Version Identifiers:** Package metadata `amde-automl` and `amde_v8.__version__` are `"8.0.0"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 backward compatibility.

## 2. Highlights in V8.0.0
- **ANMC Core & Lazy AMF `4.0.0` Bridge:** Fail-closed SHA-256/`O_NOFOLLOW` registry, zero-pickle default, `onnxruntime>=1.22.0` (`CVE-2026-14647`), LRU bounded `ANMCSessionPool` (thread-safe), `AMDE_ANMC_DISABLE=1` kill switch, and **`anmc_mode="off"` default**.
- **Safe Native Rust Kernels (`#![forbid(unsafe_code)]`):** 4 additive PyO3 kernels (`eval_tree_ensemble_f64` **22.13x**, `dataset_fingerprint_f64` **26.94x**, `nd_chunk_stats_f64` **28.42x**, `sparse_csr_spmm_f64` **14.63x**) with `0.0` parity diff and automatic pure-Python fallback. `cargo-audit 0.23.0` reports **0 advisories / 0 warnings** on `amde_v75_core`.
- **Supply-Chain & Signing Hardening:**
  - Standards-compliant **CycloneDX 1.5 JSON SBOM** (`$schema`, `serialNumber`, `metadata.component`, `components[]` with `purl` & `bom-ref`), validated strictly via `JsonStrictValidator(SchemaVersion.V1_5)`.
  - Hash-pinned keyless GitHub OIDC **Sigstore `3.6.7`** per-artifact `.sigstore.json` signing (`pip==26.3.1`, `--no-deps --require-hashes --only-binary=:all:`), verifying Rekor `tlogEntries >= 1` and exact certificate identity (`--cert-identity`) for wheel, sdist, SBOM, and `SHA256SUMS.txt`.
  - Bit-for-bit reproducible wheel builds verified across Python 3.14 & CI Python 3.12 (`SOURCE_DATE_EPOCH=1766793600`).
- **Windows Clean-Install Verification:** `7/7` cells PASS inside paths with spaces on Windows 11 (`py312` bare/`v8-aim`/`v8-classic`/`v8-full`/sdist + `py314` bare/`v8-classic`), clean `pip check` after `pip` upgrade, zero eager heavy/AIM imports, CLI exit `0`, E2E wine & diabetes `VERIFIED`, clean uninstall & reinstall.
- **Security Hardening:** Hardened image loader (`load_image_rgb_safe`: `O_NOFOLLOW`, `formats=` allowlist, bomb cap, zero `ImageMath`/`ImageCms`), Win32 `msvcrt.locking` ledger hardening, opt-in `hard_timeout_subprocess=True` (`SIGTERM -> SIGKILL` process group), `verify_4d_replay_isolated`, `cryptography>=50.0.0` in `[signing]`, and `filelock>=4.3.0` in optional HF extras.
- **Verified Specialist Portfolio (Offline-Only):**
  - `SPEC-D4` (`all-MiniLM-L6-v2` official ONNX FP32, zero `transformers`): `MRR=0.8611` vs TF-IDF `0.2531` / hashed-BoW `0.2086`.
  - `SPEC-D2` (`amazon/chronos-bolt-tiny`, `chronos-forecasting 3.x` `inputs=` fix live verified): `MAE=0.5704` vs naive `1.6743` (`4/4`) / lag-7 `0.5891` (`3/4`), `14.96 ms` warm, `493.74 MiB`.
  - `SPEC-D5` (`ntu-spml/distilhubert`): `1.000` vs spectral DSP `0.650` on `synthetic_acoustic_3class` (`n_test=20`).
  - `SPEC-D3`: `mobilenet_v3_small` (`0.775`) / `resnet18` (`0.825`) CPU defaults; `facebook/convnext-tiny-224` (`0.7625`, `1081.8 MiB`) optional only.
  - `SPEC-D1`: `openfe_lite` train-fitted pair alignment (`train_test_feature_aligned=true`) & quarantined `TabICLv2` subprocess (`allow_pickle=False`).
  - `SPEC-G-SIGN`: Rust CSR SpMM 2-hop graph diffusion (`1.194 ms`, `0.6875` vs `0.2917`).
  - `SPEC-FUSION`: `CalibratedPredictor` with `0%`/`50%` dropout validation (`embedding_space_id` enforced).
  - `SPEC-M5` (`MODEL-008`): `SubtreePCFG.sample(use_var_weights=False)` transfer-safe operator priors (`sr_2`: `4W/1L`; `sr_3`: `-0.1158`; `sr_4`: `-0.1743`).
- **Historical Preservation:** `v7.1.1` Git tag and root `SHA256SUMS.txt` (`1,274` entries) remain permanently byte-identical; V8.0.0 manifests live under `manifests/v8.0.0/`. `86/93` root files locked in V7.1.1 remain preserved in place (`docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`).

## 3. Mandatory Transparency Disclosures & Known Limitations
- **`anmc_mode="off"` remains the default.** Active un-gated `SPEC-M2`/`M3` routing regressed vs constant `hist_gbdt` (`+0.0164` on `P-DEV-CAL`); `SPEC-M3` uncalibrated guard prevented negative transfer.
- `SPEC-M1`: `PARTIAL` (heuristic proxy leakage target). `SPEC-M2`: `INCONCLUSIVE` (`params_calibrated=false`). `SPEC-M3`: `INSUFFICIENT_EVIDENCE_UNCALIBRATED`. `SPEC-M4`: single-host `DATA-004` (`multi_host_qualified=false`).
- `SPEC-M5`: `sr_2` median RMSE `0.4765` vs unguided `0.4634` (`+0.0132`, though `4W/1L` across seeds); `ir_1` cap=6 unguided beat guided (`3.1962` vs `3.6835`).
- `SPEC-D2`/`D5` evaluated on small synthetic scopes (`n=4` series, `n_test=20` clips); real-world speech/long-horizon corpora pending.
- **`microsoft/wavlm-base-plus` excluded** from default permissive portfolio (`CC-BY-SA-3.0` ShareAlike verified via upstream `UniSpeech/LICENSE`).
- Nominal data-registry shortfalls remain (`P-TRAIN` `69/100`, `P-DEV-CAL` `34/56`, `P-HOLDOUT-LOCKED` `101/104-112`).
- CLI cold start on Ubuntu Python 3.14 (`146.4`–`211.3 ms`) exceeds historical `120 ms` target (`bare python3 w/ site = 46.55 ms`, `-S = 14.17 ms`).
- **Security disclosures (`pip-audit` & `cargo-audit 0.23.0`):**
  - `lightgbm==4.7.0` (`CVE-2026-92786`, optional `[gbdt]`/`[v7-compat]` extra only; upstream `fixed=[]`).
  - `pillow==13.0.0` (`CVE-2026-137940`, optional `[anmc-vision]` extra only; upstream `fixed=[]`; mitigated via `load_image_rgb_safe`).
  - Legacy `rust/Cargo.lock` `paste==1.0.15` (`RUSTSEC-2024-0436`, `unmaintained` warning only; `amde_v75_core` has `0` advisories).
- **PyPI Upload Status:** `PENDING` (`BLOCKED_OPTIONAL`) — `.github/workflows/publish-pypi.yml` gates PyPI publishing to `refs/tags/v6.*` or `release-amde-automl`. Official `v8.0.0` distribution is via GitHub Releases.
- `VCFE-003`: `EXPERIMENTAL`. `QUAL-003`: human-attestation caveat preserved. **`medical_validity_status: NOT_ESTABLISHED`** (AMDE is NOT medically validated).
- Single-process Python 3.14 pytest combining `catboost`/`pyarrow` + `amde.aim_ultra.isolation` fork + `torch` can segfault/`torch._C` error; run heavy suites in separate processes.

## 4. Upgrade & Rollback Procedure
- **Quick Start (CLASSIC):** See [`docs/GETTING_STARTED_V8.md`](../GETTING_STARTED_V8.md).
- **Upgrade from V7.1.1:** `pip install --upgrade pip && pip install --upgrade "amde-automl[v7-compat]==8.0.0"` (preserves V7.1.1 dependencies & `amde`/`amde-v7` CLIs), or adopt lean `pip install "amde-automl[v8-classic]==8.0.0"`.
- **Rollback to V7.1.1:** `pip install "amde-automl==7.1.1"` (or pin to immutable Git tag `v7.1.1`). All `v7.1.1` checksums and tags remain untouched.
