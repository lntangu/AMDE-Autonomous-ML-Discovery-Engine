# AMDE V8.0.0 Release Notes

> **Status:** **Published on GitHub Releases ONLY** (`v8.0.0`, commit `8dde48c3fdacf83e0244e15addf139a51f89decc`, signing run `52221706947`, `.github/workflows/v8-supply-chain-sign-prototype.yml`). **`amde-automl==8.0.0` is NOT published on PyPI** (latest on PyPI is `7.1.1`).
> - Wheel (`amde_automl-8.0.0-py3-none-any.whl`): `aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e` (**pure-Python fallback**; `0` native binaries shipped in wheel)
> - Sdist (`amde_automl-8.0.0.tar.gz`): `dc11c8a5a3239a0f5c05084f8b8a92006acc4080b3188eb4b9e48211eb7e317f`
> - CycloneDX 1.5 SBOM (`amde_v8_sbom.cdx.json`): `4b3ee844c4a26c271ba3739c5ba17e276170c2e2bf2f6bb88275a1ed54db9367` (see Section 4 errata for completeness/pollution limitations)
> - **Signing distinction:** The 4 core release files (`wheel`, `sdist`, `SBOM`, `SHA256SUMS.txt`) have keyless Sigstore `.sigstore.json` bundles verified in CI run `52221706947`; the **Git tag `v8.0.0` (`a6a8b958d6842cccff3cb663c1f4425b89154231`) is unsigned**.
> - On Windows without Developer Mode, `sigstore 3.6.7` / `tuf` hits `WinError 1314` (`os.symlink`) during online TUF update; pass `--offline` to verify against the bundled trust root.
> - Immutable `v8.0.0` release tag and all 15 published assets are untouched. Repository manifest reconciliation lives in [`manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`](../../manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json).

## 1. Edition Installation & Qualification Matrix

Core `amde-automl==8.0.0` is **stdlib-first (`dependencies = []`)** so minimal installs never pull GBDT, Pillow, PyTorch, or unfixed optional packages. **Always upgrade `pip` first** (required on Windows Python 3.12.10 where bundled `pip 25.0.1` emits `Invalid version: ''` against PEP 639 `Metadata-Version: 2.4`).

**Verified GitHub Release Wheel URL (`WHEEL_URL`):**

```text
https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.0/amde_automl-8.0.0-py3-none-any.whl#sha256=aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e
```

| Edition / Extra | Verified Install Command (Bash) | Qualification Status | Security / Scope Notes |
|---|---|---|---|
| **CLASSIC** | `pip install "amde-automl[v8-classic] @ $WHEEL_URL"` | **GA (Pure-Python, Core Security-Clean)** | `numpy`, `scikit-learn` (**installs `scipy` transitively**), `psutil`; zero direct `amde.aim_ultra`/GBDT/Pillow/GPU imports; `amde/aim_ultra` `.py` files still reside inside unified wheel |
| **AIM Standalone** | `pip install "amde-automl[v8-aim] @ $WHEEL_URL"` | **GA (Pure-Python, Core Security-Clean)** | `psutil`; scientific/algorithm discovery + lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM/SciPy deps |
| **FULL Integrated** | `pip install "amde-automl[v8-full] @ $WHEEL_URL"` | **GA Core / Optional Extras Restricted** | `numpy`, `scikit-learn`, `scipy`, `psutil`; optional `[gbdt]`/`[viz]`/`[anmc-vision]` carry unfixed upstream advisories (see Section 3) |
| **Legacy V7.1.1 Compat** | `pip install "amde-automl[v7-compat] @ $WHEEL_URL"` | **Compatibility (Optional Advisories)** | Restores V7.1.1 dep set (`lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` -> pulls `pillow`) |
| **Optional Extras** | `[gbdt]`, `[viz]`, `[all]`, `[anmc-onnx]`, `[anmc-tabicl]`, `[anmc-tabm]`, `[anmc-temporal]`, `[anmc-vision]`, `[anmc-text]`, `[anmc-audio]`, `[anmc-train]`, `[signing]` | Explicit opt-in only | Runtime enforces `allow_auto_download=False`; `anmc_mode="off"` default |

In PowerShell, define `$WHEEL_URL = "https://..."` and run `python -m pip install "amde-automl[v8-classic] @ $WHEEL_URL"`.

**Version Identifiers:** Package metadata `amde-automl` and `amde_v8.__version__` are `"8.0.0"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 backward compatibility.

## 2. Highlights in V8.0.0
- **ANMC Core & Lazy AMF `4.0.0` Bridge:** Fail-closed SHA-256/`O_NOFOLLOW` registry, zero-pickle default, `onnxruntime>=1.22.0` (`CVE-2026-14647`), LRU bounded `ANMCSessionPool` (thread-safe), `AMDE_ANMC_DISABLE=1` kill switch, and **`anmc_mode="off"` default**.
- **Safe Native Rust Kernels (`#![forbid(unsafe_code)]`, Source/CI Only — NOT Bundled in `v8.0.0` Wheel):** 4 additive PyO3 kernels exist under `rust/amde_v75_core` (`eval_tree_ensemble_f64` **22.13x**, `dataset_fingerprint_f64` **26.94x**, `nd_chunk_stats_f64` **28.42x**, `sparse_csr_spmm_f64` **14.63x** measured when compiled via `maturin` in CI/source builds) with automatic pure-Python fallback. **The published `amde_automl-8.0.0-py3-none-any.whl` does NOT include compiled `_amde_v75_core` or C99 binaries**; it runs in `python_fallback` mode unless built from source. `cargo-audit 0.23.0` reports **0 advisories / 0 warnings** on `rust/amde_v75_core/Cargo.lock`.
- **Supply-Chain & Signing (with Post-Release Errata in Section 4):**
  - CycloneDX 1.5 JSON SBOM generated and validated via `JsonStrictValidator(SchemaVersion.V1_5)` (note F-SEC-03 pollution/completeness gaps below).
  - Keyless GitHub OIDC **Sigstore `3.6.7`** `.sigstore.json` bundles produced by `.github/workflows/v8-supply-chain-sign-prototype.yml` (run `52221706947`) for wheel, sdist, SBOM, and `SHA256SUMS.txt` (`tlogEntries >= 1`). Note: `SHA256SUMS.txt` covers `7/15` release assets; Git tag `v8.0.0` is unsigned.
  - Published wheel `aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e` matches tagged `v8.0.0` `src/` `.py` files `361/361` byte-for-byte (with `SOURCE_DATE_EPOCH=1766793600`). Note that the earlier in-repo `manifests/v8.0.0/SHA256SUMS_V8.txt` held stale pre-release hashes (`986d5f50...`), now reconciled to run `52221706947`.
- **Windows Clean-Install Verification:** Verified in clean virtual environments inside paths with spaces on Windows 11 with upgraded `pip` (`26.3.1`), zero eager heavy/AIM imports, CLI exit `0`, E2E wine & diabetes `VERIFIED`, and clean uninstall.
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
- **Historical Preservation:** `v7.1.1` Git tag and root `SHA256SUMS.txt` (`1,274` entries, `aedc09d1...`) remain permanently byte-identical; V8.0.0 manifests live under `manifests/v8.0.0/`.

## 3. Mandatory Transparency Disclosures & Known Limitations
- **`anmc_mode="off"` remains the default.** Active un-gated `SPEC-M2`/`M3` routing regressed vs constant `hist_gbdt` (`+0.0164` on `P-DEV-CAL`); `SPEC-M3` uncalibrated guard prevented negative transfer.
- `SPEC-M1`: `PARTIAL` (heuristic proxy leakage target). `SPEC-M2`: `INCONCLUSIVE` (`params_calibrated=false`). `SPEC-M3`: `INSUFFICIENT_EVIDENCE_UNCALIBRATED`. `SPEC-M4`: single-host `DATA-004` (`multi_host_qualified=false`).
- `SPEC-M5`: `sr_2` median RMSE `0.4765` vs unguided `0.4634` (`+0.0132`, though `4W/1L` across seeds); `ir_1` cap=6 unguided beat guided (`3.1962` vs `3.6835`).
- `SPEC-D2`/`D5` evaluated on small synthetic scopes (`n=4` series, `n_test=20` clips); real-world speech/long-horizon corpora pending.
- **`microsoft/wavlm-base-plus` excluded** from default permissive portfolio (`CC-BY-SA-3.0` ShareAlike verified via upstream `UniSpeech/LICENSE`).
- Nominal data-registry shortfalls remain (`P-TRAIN` `69/100`, `P-DEV-CAL` `34/56`, `P-HOLDOUT-LOCKED` `101/104-112`).
- CLI cold start on Ubuntu Python 3.14 (`146.4`–`211.3 ms`) exceeds historical `120 ms` target (`bare python3 w/ site = 46.55 ms`, `-S = 14.17 ms`).
- **Optional dependency CVEs (`pip_audit_status.json` exited `1`; `cargo-audit 0.23.0`):**
  - `lightgbm==4.7.0` (`CVE-2026-92786`, optional `[gbdt]` / `[v7-compat]` / `[all]` extras; upstream `fixed=[]`).
  - `pillow==13.0.0` (`CVE-2026-137940`, optional `[anmc-vision]` **AND transitively via `[viz]` / `[v7-compat]` / `[all]` via `matplotlib`**; upstream `fixed=[]`; mitigated only inside `load_image_rgb_safe`).
  - Legacy `rust/Cargo.lock` `paste==1.0.15` (`RUSTSEC-2024-0436`, `unmaintained` warning only; `rust/amde_v75_core` has `0` advisories).
- **PyPI Upload Status:** **NOT PUBLISHED** (`latest` on PyPI is `7.1.1`) — `.github/workflows/publish-pypi.yml` gates PyPI publishing to `refs/tags/v6.*` or `release-amde-automl`. Official `v8.0.0` distribution is via GitHub Releases.
- `VCFE-003`: `EXPERIMENTAL`. `QUAL-003`: human-attestation caveat preserved. **`medical_validity_status: NOT_ESTABLISHED`** (AMDE is NOT medically validated).
- Single-process Python 3.14 pytest combining `catboost`/`pyarrow` + `amde.aim_ultra.isolation` fork + `torch` can segfault/`torch._C` error; run heavy suites in separate processes.

## 4. Post-Release Independent Audit Errata (2026-12-28)
The following defects were identified after publishing the immutable `v8.0.0` tag and are transparently disclosed here (repo-side fixes applied without modifying the immutable `v8.0.0` release assets; runtime/workflow fixes queued for **V8.1**):

- **F-SEC-01 (Reconciled in repo):** Previous in-repo `manifests/v8.0.0/` contained stale pre-release hashes (`986d5f50...`), an unpublished `amde_v75_core` wheel entry, a malformed `6.0.0b1` pseudo-SBOM, and `TOOL_NOT_INSTALLED` scanner flags. Reconciled against run `52221706947` in `manifests/v8.0.0/` + `RELEASE_RECONCILIATION_V8_0_0.json`.
- **F-SEC-02 (Fixed in docs):** Install guides previously told users to run `pip install "amde-automl[v8-classic]==8.0.0"`, which fails against PyPI. Updated to exact GitHub Release wheel URL + SHA-256.
- **F-PROD-01 (Disclosed; V8.1 packaging):** Published `v8.0.0` wheel ships zero compiled Rust/C99 binaries (`AMDE_DISABLE_NATIVE_BUILD=1`), diverging from CI (`v8-unified-platform.yml` compiles `_amde_v75_core`).
- **F-PROD-02 (Disclosed; V8.1 cleanup):** `src/amde_v8/profiles.py` metadata still uses legacy names (`amde-v8-classic`, `extra_name="classic"`) and `"zero ... SciPy"`; `[v8-classic]` actually installs `scipy` transitively via `scikit-learn>=1.3`.
- **F-SEC-03 (Disclosed; V8.1 SBOM):** Published `amde_v8_sbom.cdx.json` (`226` components, synced verbatim into repo) includes audit/build tools (`pip-audit`, `cyclonedx-python-lib`, etc.), omits `hashes` (`226/226`), `dependencies` (`0`), `metadata.tools`, `licenses` (`162/226`), and optional runtime extras, and bundles unshipped legacy `rust/Cargo.lock`.
- **F-SEC-04 (Disclosed; V8.1 release engineering):** Production `v8.0.0` was signed via `v8-supply-chain-sign-prototype.yml` (mutable `@v4`/`@v5` tags, unpinned build tools); Git tag `v8.0.0` is unsigned.
- **F-SEC-05 (Disclosed; V8.1 security script):** Published `amde_v8_security_report.json` (synced verbatim into repo) hardcoded `"signing_status": "UNSIGNED_SHA256_VERIFIED_ONLY"` and computed `"status": "PASS"` from static JSON rather than live `pip_audit_status.json` (`exit_code=1`, 2 optional advisories). Do **not** cite `amde_v8_security_report.json` as live CVE-gate evidence.
- **F-SEC-06 (Disclosed):** Published release `SHA256SUMS.txt` covers `7/15` assets; in-repo `manifests/v8.0.0/SHA256SUMS_V8.txt` covers all `15/15`.
- **F-PROD-03 / F-PROD-04 (V8.1 runtime):** `AMDEClassifier` has no `roc_auc`/`log_loss` training objectives yet, and `AMDE4Engine` multi-worker pool execution exhibits wall-clock model-selection nondeterminism (`rerun5`: `0/5` identical model size, `boston` RMSE `+18.15%`).

## 5. Upgrade & Rollback Procedure
- **Quick Start (CLASSIC):** See [`docs/GETTING_STARTED_V8.md`](../GETTING_STARTED_V8.md).
- **Upgrade from V7.1.1:** `python -m pip install --upgrade pip && python -m pip install "amde-automl[v7-compat] @ $WHEEL_URL"` (preserves V7.1.1 deps & `amde`/`amde-v7` CLIs), or adopt lean `[v8-classic]`.
- **Rollback to V7.1.1 (latest on PyPI):** `pip install "amde-automl==7.1.1"` (or pin to immutable Git tag `v7.1.1`). All `v7.1.1` checksums and tags remain untouched.
