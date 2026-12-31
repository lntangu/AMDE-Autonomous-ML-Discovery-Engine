# AMDE V8 Release & Versioning Policy

Public repository: **`lntangu/AMDE-Autonomous-ML-Discovery-Engine`**

## 1. Current Published Release Truth (`2026-12-31`)

| Channel | Package / Tag | Version | Status |
|---|---|---|---|
| **GitHub Releases (current V8)** | `v8.0.1` (`20` assets, `5/5` Sigstore) | `8.0.1` | Published `2026-12-29T05:43:24Z`; annotated Git tag **unsigned** |
| **GitHub Releases (prior V8)** | `v8.0.0` (`15` assets) | `8.0.0` | Immutable historical release; annotated Git tag **unsigned** |
| **PyPI (`amde-automl`)** | `amde-automl` | **`8.0.1`** | **LIVE** (`52724228774`, OIDC Trusted Publishing, PEP 740 attested; see [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md)) |
| **TestPyPI (`amde-automl`)** | `amde-automl` | **`8.0.1`** | **LIVE** (`52722783458`, staging verified) |
| **Upcoming Patch Candidate** | `amde-automl` (untagged `main`) | `8.0.2` | Not yet tagged or published; includes optional local-first ACTN (`amde_actn` `0.1.0`, `actn = []`) |
| **PyPI (`amde-v7-native`)** | `amde-v7-native` | **`7.1.1`** | V7.1.1-only CUDA-free Rust package *(not a V8 package)* |
| **Historical Anchor** | `v7.1.1` (`7b033ec7...`) | `7.1.1` | Immutable root `SHA256SUMS.txt` (`aedc09d1...`) |

## 2. Release Types (SemVer 2.0.0)

- **Major (`X.0.0`):** Breaking public API, dependency-model, or architecture boundary changes (e.g., `8.0.0` stdlib-first `dependencies = []` transition).
- **Minor (`8.Y.0`):** Backward-compatible new capabilities (e.g., planned `8.1.0`: `roc_auc`/`neg_log_loss` objectives, deterministic search, native `amde-v75-core` wheels, signed tags).
- **Patch (`8.0.Z`):** Backward-compatible bug, packaging, reliability, security, or documentation fixes without new public API contracts (e.g., `8.0.1`).
- **Pre-release (`rcN`, `aN`, `bN`):** Candidate validation builds; TestPyPI gate recommended before production PyPI.
- **Security release:** Expedited patch release addressing exploitable default-runtime advisories; optional-extra advisories without upstream fixes are disclosed explicitly in release notes and `docs/security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md`.

## 3. Version Synchronization Surfaces

Every release must align: `pyproject.toml`, `src/amde_v8/__init__.py` (`__version__`), wheel/sdist metadata, `amde-v8 info`, `README.md`, `docs/README_VI.md`, `CHANGELOG.md`, `web/index.html`, GitHub Release assets, CycloneDX SBOM, `SHA256SUMS.txt`, Sigstore bundles, and (once approved) PyPI. Note that `amde.__version__` intentionally stays `"7.1.1"` to preserve V7.1.1 compatibility. From `8.0.2` onward, optional local-first `amde_actn` (`0.1.0`, schema `1.0.0`, `actn = []`) ships inside the unified wheel as a decoupled component with zero mandatory AMDE Core dependencies, no automatic upload, no deployed coordinator, no arbitrary remote code execution, and no distributed training.

Any source or README/packaging documentation change invalidates previously built release-candidate wheel/sdist/SBOM/checksum artifacts; release candidates must be rebuilt and requalified from the final approved `main` commit before tagging or publishing.

## 4. Immutable Tags & Signing Rules

1. Existing tags (`v7.1.1`, `v8.0.0`, `v8.0.0-track-a-benchmark`, `v8.0.1`, `aim-ultra-ga-20261224`, `v7.5.0-foundation-freeze`) are **immutable** — never delete, move, force-push, or recreate.
2. `v8.0.0` and `v8.0.1` release artifacts carry verified keyless Sigstore `.sigstore.json` bundles (run `52457935997` for `v8.0.1`), while their annotated Git tags are **unsigned**. Do not conflate artifact signing with Git tag signing.
3. For `v8.1.0+`, pass `require_signed_tag=true` to `.github/workflows/release-v8.yml` (`scripts/release/verify_release_tag_signature.py --require-signed-tag`).

## 5. Authorization Gates & PyPI Publication

- Production PyPI uploads, new public tags, and irreversible releases require **explicit owner approval** after inspecting artifact hashes, SBOM, live security audits, and TestPyPI results.
- V8.0.1 PyPI publication uses `.github/workflows/publish-v8-pypi.yml` (manual-only OIDC Trusted Publishing downloading the **exact** immutable `v8.0.1` GitHub Release assets — zero rebuild drift).

## 6. Deprecation, Rollback & Recovery

- **Deprecation:** Document deprecated APIs/aliases (e.g., `kernel_ridge` → `kernel_svc`, `research/slm_deprecated/`) for at least one minor cycle before removal.
- **Rollback:** Users can roll back to PyPI `amde-automl==7.1.1` via `pip uninstall -y amde-automl && pip install "amde-automl==7.1.1"`, or pin the immutable `v8.0.0` GitHub Release wheel URL.
- **Yanking policy:** Prefer publishing a patched `8.0.Z+1` over deleting historical releases; yank only broken/compromised artifacts with explicit advisory notice.
