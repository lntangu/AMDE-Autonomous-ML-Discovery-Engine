# AMDE V8 — Round 6 Final Release Closure Package & Three-Edition Readiness

- **Baseline Commit:** `04d272f0f1bab1845e40075894096e4aa309198c` (Round 5, `37/37` CI `success`)
- **PR Stack (unchanged, owner-controlled):** PR #58 (`d9948ef` → `main`) ← PR #59 (`feat/v8-aim-unified-integration-and-ceiling`)
- **Protected Refs Untouched:** `origin/main` = `origin/develop` = `c79afb30c049de85ce6cd64ea0576d9778b7f097`
- **Evidence Bundle:** `evidence/v8_round6_release_evidence.json`
- **Signing Status:** `UNSIGNED_SHA256_VERIFIED_ONLY` (prototype workflow adds `SIGNING_DRY_RUN_VERIFIED` ephemeral Ed25519 check; **not** `PRODUCTION_SIGNED` or `PROVENANCE_ATTESTED`)

---

## 1. Release Traceability & Gap Matrix (`P0`–`P3`)

Clinical validity (`medical_validity_status: NOT_ESTABLISHED`), optional cluster execution, and optional uncalibrated `VOI` do **not** block a general-purpose local-first software release provided claims remain restricted to actual evidence.

| Priority | Class | Item | Edition Impact | Status & Disposition |
|---|---|---|---|---|
| `P0` | Owner Auth | Merge PR #58 → PR #59, cut release tag, execute production OIDC/Sigstore signing | CLASSIC, AIM, FULL | `BLOCKED` (owner authority required) |
| `P0` | Supply Chain | Separate `SECURITY_SCAN_PASS` from `DEPENDENCY_ADVISORIES_RESOLVED`; wire `pip-audit` + `cargo-audit` in CI | CLASSIC, AIM, FULL | Live `pip-audit` (195 pkgs) & `osv.dev` (30 + 151 crates) run in Round 6; added to `v8-supply-chain-sign-prototype.yml` |
| `P1` | Packaging / Security | Frozen `pyproject.toml` keeps `lightgbm>=4.0` (`CVE-2026-92786`, no PyPI fix yet) in base deps & `[signing]` (`pyproject.toml:80`) uses `cryptography>=42.0` (host `46.0.5` has 6 distinct advisories: 5 `PYSEC-*`, 1 `GHSA-*`; 11 raw `pip-audit` records, fixed in `<=50.0.0`) | CLASSIC (base dep), FULL (`pillow==13.0.0` `CVE-2026-137940`) | `PROPOSED` V8.0.0 protected manifest bump (`lightgbm`→`[gbdt]`/`[v7-compat]`, `cryptography>=50.0.0`, `Pillow>=13.1.0` when released) |
| `P1` | AIM Governance | Owner decisions on `VCFE-003` (`EXPERIMENTAL`) & `QUAL-003` human-attestation caveat | AIM Standalone | `BLOCKED` (owner decision; protected receipts preserved byte-identical) |
| `P1` | Packaging | Reconcile `amde-automl==7.1.1` vs `amde_v8==8.0.0rc1` vs `amde_v75==7.5.0a1` & add `prune rust/amde_v75_core/target` in `MANIFEST.in` | CLASSIC, AIM, FULL | `PROPOSED` V8.0.0 protected manifest bump (clean Round 6 wheel `1.37 MiB`, sdist `1.21 MiB` stage / `1.40 MiB` Round 5 checkout) |
| `P2` | Platform Cap | Windows physical RSS cap (`ENFORCED_COMMIT_ONLY` opt-in verified on Windows CI) & macOS hard RAM cap (`UNSUPPORTED`) | CLASSIC, AIM, FULL | Truthfully reported via `EnforcementLevel`; fails closed when `require_hard_limit=True` |
| `P2` | Modality Depth | Standalone `src/amde_v8/modalities/*.py` return `verified_independently=False`; `spatiotemporal_4d` analytics-only; neural backbones optional | FULL | Round 6 fixed `audio.py` 8 ms truncation, symlink guard, empty-input check, `spatiotemporal_4d` `allow_nan=False`, `domain_packs` 1 MiB cap |
| `P2` | External Cluster | Ray / Slurm / Redis / S3 distributed execution | FULL (optional) | `INTERFACE_READY_UNQUALIFIED_NO_CLUSTER`; `Ray`/`Slurm`/`Redis` fail closed on `execute()`, `S3ObjectStoreAdapter` satisfies `ObjectStoreProtocol` and fails closed on all 5 methods via `BackendUnavailableError` |
| `P2` | Scientific / VOI | `VOI` calibration (`INSUFFICIENT_EVIDENCE_UNCALIBRATED`) & clinical survival validation (`NOT_ESTABLISHED`) | AIM / FULL (optional) | Claims restricted; 7-scenario simulation + Clopper-Pearson 95% CIs recorded |
| `P2` | Legacy Rust | `paste==1.0.15` (`RUSTSEC-2024-0436` unmaintained notice, not a CVE) in legacy `rust/Cargo.lock` (`amde_acr` → `wgpu@24.0.5` → `metal@0.31.0`) | Legacy `amde_acr` only | Absent from `amde_v75_core` (`0/30` OSV findings) |
| `P3` | DX / CLI | Expose `--categorical-indices` / `--categorical-kinds` on `amde-v8 discover --csv` (currently Python API only) | CLASSIC / FULL | Post-release enhancement |
| `P3` | Research | Multi-seed `n>=12` confirmatory AutoML benchmark & larger external clinical survival cohorts | Research | Deferred beyond V8 release closure |

---

## 2. Live Security & Dependency Classification (`2026-12-27`)

- **`SECURITY_SCAN_PASS`:** `security_supply_chain_audit.py` reports `secret_findings: []`, `ast_unsafe_findings: []`, `44` SBOM components; `rust/amde_v75_core/Cargo.lock` (`30` registry crates) has **`0` OSV findings**.
- **`DEPENDENCY_REMEDIATION_BLOCKED` (upstream unfixed):**
  - `lightgbm==4.7.0` (`CVE-2026-92786` / `GHSA-fhjh-xqqj-cjf5`, CWE-787 in text-model SHAP parsing; `fix_versions: []`). Disabled by default in V8 (`include_optional_gbdt=False`); zero untrusted text-model/SHAP load paths in `src/`.
  - `pillow==13.0.0` (`CVE-2026-137940`, `ImageMath` `INT32_MIN / -1` DoS; `fix_versions: []`). Zero `PIL.ImageMath` calls in `src/`; 16 MP cap + RGB normalization.
  - `paste==1.0.15` (`RUSTSEC-2024-0436`, unmaintained notice, not a CVE) in legacy `rust/Cargo.lock` (`151` registry crates).
- **`DEPENDENCY_RISK_ACCEPTED` / Actionable Host & Extra Upgrades:**
  - `[signing]` extra (`pyproject.toml:80`: `cryptography>=42.0`): host `46.0.5` carries 6 distinct advisories (`5 PYSEC-*`, `1 GHSA-*`; 11 raw `pip-audit` records, fixed across `46.0.6..50.0.0`). Bump to `cryptography>=50.0.0` in the future protected manifest bump (and upgrade host/CI build tooling to `setuptools>=84.1.0`).
  - Remaining 9 `pip-audit` hits (`docutils`, `httplib2`, `jaraco-context`, `oauthlib`, `pyasn1`, `pyjwt`, `pyopenssl`, `setuptools`, `twisted`) are host OS/build-env packages, not AMDE runtime dependencies.
  - Clean AMDE runtime/optional deps verified (`0` CVEs in `pip-audit`): `catboost==1.2.10`, `flaml==2.8.0`, `matplotlib==3.11.2`, `networkx==3.6.1`, `numpy==2.5.4`, `openml==0.15.1`, `optuna==5.0.0`, `pandas==3.1.0`, `psutil==7.2.2`, `pyarrow==26.0.1`, `pyyaml==6.0.3`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `torchvision==0.29.2`, `xgboost==2.1.4` (`torch` skipped local wheel; `transformers` not installed).
- **`DEPENDENCY_ADVISORIES_RESOLVED`:** **NOT CLAIMED** (awaiting upstream `lightgbm`/`pillow` fixes and protected manifest bump).

---

## 3. Packaging, Versioning & Protected-Manifest Migration Proposal (`PROPOSED`, Not Applied)

- **Current Skew (frozen V7.1.1 assets unchanged):** `amde-automl==7.1.1` (`pyproject.toml:6-7`), `amde_v8==8.0.0rc1`, `amde_v75==7.5.0a1`. Wheel metadata currently lists `Requires-Dist: lightgbm>=4.0` as a base dependency despite `v8-classic`/`v8-aim`/`v8-full` extras excluding it.
- **Proposed V8.0.0 Manifest Bump (requires owner authorization + fresh `SHA256SUMS.txt` / `V7_5_PROVENANCE_DELTA.json`):**
  1. Promote root package version to `8.0.0rc2` / `8.0.0` (keep `v7.1.1` tag immutable).
  2. Move `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` from base `dependencies` to `[gbdt]` / `[viz]` / `[v7-compat]`.
  3. Raise `[signing]` extra to `cryptography>=50.0.0` and CI build floor to `setuptools>=84.1.0`; bump `pillow>=13.1.0` once published.
  4. Add `prune rust/amde_v75_core/target` to `MANIFEST.in` so dirty-tree `sdist` matches clean `~1.4 MiB`.
  5. Harden `src/amde/runtime/amde2.py` (`BACKUP_MANIFEST.json` size cap) and add top-level `permissions: contents: read` to `.github/workflows/v7-rust-acr.yml`.
- **Clean Install / Upgrade / Reinstall Verification (Round 6):** Isolated `--target` install, `--upgrade`, outside-repo CLI (`cwd=/tmp`), uninstall/force-reinstall, `HEAVY=[]`, `DOMAIN_PACKS=6`, `BACKENDS=5`, `pip check` clean.

---

## 4. Signing & Provenance Status

- Current release status: **`UNSIGNED_SHA256_VERIFIED_ONLY`**.
- Updated `.github/workflows/v8-supply-chain-sign-prototype.yml`:
  - Top-level `permissions: {contents: read}`, `SOURCE_DATE_EPOCH=1766793600` reproducible build, non-masking `pip-audit` + `cargo-audit` JSON capture, clean-wheel install/lazy-import/6-pack/CLI verification, `sha256sum -c SHA256SUMS.txt`, and ephemeral non-production Ed25519 verification (**`SIGNING_DRY_RUN_VERIFIED`**).
  - Keyless OIDC Sigstore signing job (`id-token: write`) stays gated behind `workflow_dispatch` + `enable_sigstore_sign == true` + `refs/heads/main` or `refs/tags/v8.*`.
- Neither **`PRODUCTION_SIGNED`** nor **`PROVENANCE_ATTESTED`** is claimed.

---

## 5. Multimodal & N-D Capability Matrix (15-Dimension Summary)

| Modality | Contract / Ingestion / Validation | Representation & Discovery | Receipt / Replay | Limitations & Status |
|---|---|---|---|---|
| `tabular_ml` | Strict CSV/ndarray, duplicate-group CV, explicit `categorical_indices`/`kinds` | Linear/Tree/GBDT + Caruana + opt-in evo/stack | Canonical `amde.verification_receipt/1.0` + CLI `replay --bundle` | `VERIFIED` CPU end-to-end; CLI lacks `--categorical-kinds` flag |
| `time_series_forecasting` | Chronological expanding window, embargo `gap=1`, causal imputation | Naive/Drift/Seasonal/MA/Holt/LagRidge/Exog/HGBR + split/ACI conformal | Canonical `amde.verification_receipt/1.0` (`isolated_replay=False`) | `END_TO_END_CPU_WORKFLOW`; multi-origin `block_len` tuning backlog |
| `survival_analysis` | Landmark risk-set, wide/long parity, binary event & non-bool checks | KM, CoxPH-L2, Weibull AFT, blend; Bonferroni `0.05/3` + EPV `<5.0` guard | Canonical `amde.verification_receipt/1.0` (`isolated_replay=False`) | `medical_validity_status: NOT_ESTABLISHED`; synthetic calibration only in R6 |
| `ranking_recommendation` | Query-group K-fold, cold-start slice reporting | Pointwise ridge, pairwise logistic, SVD+content hybrid | Canonical `amde.verification_receipt/1.0` (`isolated_replay=False`) | `VALIDATED` CPU pack |
| `numerical_optimization` | Typed IR, 0-ULP Python/Rust parity, `forbid_l2_norm` | Optimizer update search + E-Graph dedup | Canonical `amde.verification_receipt/1.0` (`isolated_replay=False`) | `VALIDATED` CPU pack |
| `scientific_experimentation` | Hypothesis spec, paired seeds, fail-closed identity | Paired bootstrap verifier + VOI utility/cost planner | Canonical `amde.verification_receipt/1.0` (`REJECTED` on refuted) | `VOI` remains `INSUFFICIENT_EVIDENCE_UNCALIBRATED` |
| `audio` | 16-bit PCM WAV (`32 MiB` cap), symlink rejected (R6) | Multi-frame (≤128 frames, zero dead gaps for `n<=16384`) Hamming DFT + spectral centroid (R6) + centroid clf | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; HF encoder optional |
| `video` | `(T,H,W,C)` shape & finite checks, `fps > 0` | Temporal mean/std/directional delta + motion burst + centroid clf | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; deep video deferred |
| `image_2d` | Shape/finite checks; optional `PIL` 16 MP cap, no `ImageMath` | Histogram/gradient + centroid clf + anomalies | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; ResNet/ViT optional |
| `text` | Corpus-only IDF, finite checks | TF-IDF lite + centroid/retrieval/anomaly | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; HF encoder optional |
| `graph` | Node/edge bounds, zero NaN weights | PageRank, clustering, components, label-prop, Adamic-Adar | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; GNN optional |
| `spatial_3d` | Finite 3D point/voxel bounds | Point-cloud + voxel features, centroid clf, kNN outliers | Standalone `ModalityResult(verified_independently=False)` | CPU baseline only; 3D neural deferred |
| `spatiotemporal_4d` | `(T,D,H,W)` explicit units/frame, `16 MiB` atomic checkpoint, `allow_nan=False` (R6) | Streaming flux/RMS energy anomaly detection | Standalone `ModalityResult(verified_independently=False)` | Streaming analytics only; **no supervised classifier** |
| `cross_modal` | `NDTensorContract` + missing-modality tracking | Early/late/hybrid fusion via `discover_multimodal` | Canonical `amde.verification_receipt/1.0` when routed through engine | Neural encoders optional |

---

## 6. Three Edition-Specific Release Readiness Packages (Internal Review Only)

### Edition A — CLASSIC (`amde_v8` classic/tabular + `amde_v75`) — **`PRE_RELEASE_QUALIFIED`**
- **Scope:** Core V7.5 foundation (`amde_v75_core` Rust `0/30` OSV CVEs), `DiscoveryPipeline`, `AdaptiveDiscoveryEngine` (`governed_deterministic` default + opt-in `extreme_performance`), explicit `categorical_indices`/`categorical_kinds`, CLI `info`/`doctor`/`capabilities`/`discover --csv`/`replay --bundle`.
- **Quickstart (verified verbatim in `tests/test_v8_round6_release_closure.py`):**
  - `amde-v8 info` · `amde-v8 doctor` · `amde-v8 capabilities`
  - `amde-v8 discover --csv data.csv --target target --task classification --out ./ws --run-id r1`
  - `amde-v8 replay --ws ./ws --bundle <report_artifact_sha256>`
- **Remaining gates to `RELEASE_CANDIDATE` / `RELEASED`:** Owner PR #58→#59 merge, signing ceremony, optional V8.0.0 manifest bump moving `lightgbm` out of base deps.

### Edition B — AIM Standalone (`amde.aim_ultra`) — **`PRE_RELEASE_QUALIFIED`**
- **Scope:** Autonomous discovery loop, `IndependentVerificationAuthority`, `A#3` isolated `eval_landscape` replay across 7 kinds, `WalEventLedger`, `FailureAtlas`, immutable `QUAL003` & `aim_six_workload_benchmark_v1..v3_reval` evidence, Win32 Job Objects commit-charge opt-in backend (`ENFORCED_COMMIT_ONLY`).
- **Remaining gates to `RELEASE_CANDIDATE` / `RELEASED`:** Owner decision on `VCFE-003` experimental status, `QUAL-003` human-attestation caveat, PR #58→#59 merge, production signing.

### Edition C — FULL Integrated (CLASSIC + AIM + Multimodal/N-D + 6 Domain Packs) — **`DEVELOPMENT_READY`**
- **Reproducible Survival Evidence (`scripts/run_round6_validation.py`, `evidence/v8_round6_release_evidence.json`):**
  - `null_n24_high_censor60`: `0/39` completed (`0/40` requested, 1 `SKIPPED_TOO_FEW_EVENTS`), Clopper-Pearson 95% CI **`[0.0, 0.0903]`** conditional (`n=39`) / **`[0.0, 0.0881]`** ITT (`n=40`).
  - `null_n120_hetero_cohorts`: `2/40` (`[0.0061, 0.1692]`) — **confounding disclosure:** cohort B shifts both baseline hazard (`+0.5`) and `X[:, 0]` (`+0.8`), inducing marginal covariate correlation across pooled cohorts rather than a pure null.
- **Scope:** Unified bridges, 6/6 Domain Packs (`amde.verification_receipt/1.0`, `isolated_replay=False` for in-process packs), 9 CPU modality pipelines, `N=10,000` local multiprocess WAL scaling (`5.129 ms/commit`, noop `2.05 ms`, `prev_sha256` tail link verified on rebuild `162.60 ms`, `verify_all` `353.39 ms`), 7-scenario survival Clopper-Pearson simulation (`medical_validity_status: NOT_ESTABLISHED`).
- **Remaining gates to `PRE_RELEASE_QUALIFIED`:** Upstream `lightgbm`/`pillow` CVE fixes, `VOI` probability calibration (`INSUFFICIENT_EVIDENCE_UNCALIBRATED`), optional neural encoders & multi-node cluster qualification (if advertised beyond optional contracts), owner merge & signing.

---

## 7. Owner-Action Checklist
- [ ] Review & merge **PR #58** (`d9948ef` → `main`), confirm post-merge CI.
- [ ] Retarget/review & merge **PR #59** (final Round 6 SHA → `main`), confirm post-merge CI.
- [ ] Record decisions on `VCFE-003` (`EXPERIMENTAL` vs GA) and `QUAL-003` attestation caveat.
- [ ] Authorize a separate protected-manifest bump PR (Section 3: split extras, `cryptography>=50.0.0`, `setuptools>=84.1.0`, `MANIFEST.in` prune, `amde2.py`, `v7-rust-acr.yml`).
- [ ] Run `v8-supply-chain-sign-prototype.yml` with `enable_sigstore_sign=true` on owner-cut release tag after upstream `lightgbm`/`pillow` fixes (or record explicit risk acceptance).
