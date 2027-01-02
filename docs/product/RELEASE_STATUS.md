# AMDE V8 Canonical Release & Distribution Status (Single Source of Truth)

**Last verified live:** `2026-12-31` · **Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`

This file is the authoritative current-state summary for release, PyPI, provenance, and qualification status across READMEs, guides, and portal metadata. Historical release notes keep their original publication chronology and link here for current state.

## 1. Live Distribution Matrix

| Channel | Package / Tag | Version | Live State | Verification / Run ID |
|---|---|---|---|---|
| **Production PyPI (current)** | [`amde-automl`](https://pypi.org/project/amde-automl/8.0.1/) | **`8.0.1`** | **LIVE** (latest on PyPI; releases `5.0.0..7.1.1, 8.0.1`) | Run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774) (OIDC, deployment `8955320101` approved by `lntangu`); PEP 740 attestations live on wheel & sdist |
| **Upcoming Patch Candidate (main)** | `amde-automl` (no tag) | `8.0.2` | **CANDIDATE — NOT tagged or published** | Includes `TD-001..TD-005` + optional local-first ACTN (`[actn]` / `amde-actn`, `0.1.0`) + rerun-budget alignment; wheel/sdist/SBOM must be rebuilt and requalified after docs/budget PR merges |
| **TestPyPI (staging)** | [`amde-automl`](https://test.pypi.org/project/amde-automl/8.0.1/) | **`8.0.1`** | **LIVE** (staging verified prior to prod) | Run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458) (OIDC) |
| **GitHub Releases (current V8)** | [`v8.0.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) | **`8.0.1`** | **LIVE** (`20` immutable assets, published `2026-12-29T05:43:24Z`, non-draft) | Run [`52457935997`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52457935997) (`5/5` keyless Sigstore bundles verified) |
| **GitHub Releases (previous V8)** | [`v8.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0) | `8.0.0` | Immutable historical release (`15` assets; GitHub Releases only) | Run `52221706947` |
| **PyPI (V7.1.1 native only)** | [`amde-v7-native`](https://pypi.org/project/amde-v7-native/7.1.1/) | `7.1.1` | **V7.1.1-only** CUDA-free Rust package — NOT a V8 package | Historical `v7.1.1` line |
| **Historical Compatibility Anchor** | [`v7.1.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.1.1) | `7.1.1` | Immutable anchor (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, root `SHA256SUMS.txt` `aedc09d1...`) | Preserved byte-for-byte |

## 2. Immutable `v8.0.1` Artifact Identity

| Artifact | Size (B) | SHA-256 | Provenance |
|---|---:|---|---|
| `amde_automl-8.0.1-py3-none-any.whl` | `1,518,618` | `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501` | Build: `release-v8.yml@refs/tags/v8.0.1` (Sigstore); Publish: `publish-v8-pypi.yml` (PEP 740, commit `17fbb92b6d71e8e704964d4d6afe6efbeb84331a`) |
| `amde_automl-8.0.1.tar.gz` | `1,574,685` | `c9906edfd4dfa689bcbab5a4bc864d82d86dc16c821586c29507278f9a2dcf70` | Build: `release-v8.yml@refs/tags/v8.0.1` (Sigstore); Publish: `publish-v8-pypi.yml` (PEP 740, commit `17fbb92b6d71e8e704964d4d6afe6efbeb84331a`) |

- Annotated Git tag `v8.0.1`: object `9367cfd26410fdaa7f1051913028d916d6c68b5c` → target commit `54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed` (**unsigned**; artifact-level Sigstore bundles and PyPI PEP 740 attestations are distinct from Git tag signatures).
- **PyPI long description note (`8.0.1` immutable):** Because `amde-automl==8.0.1` was built from commit `54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed` before documentation unification PR #77 merged, PyPI's rendered long description for `8.0.1` still displays pre-publication `README.md` text mentioning `v8.0.0` / PyPI `7.1.1`. PyPI forbids replacing uploaded artifacts under an existing version, so `8.0.1` will **not** be re-uploaded. Refreshing the PyPI long description requires a future patch release (`8.0.2` or `8.1.0`) — see [`PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md`](PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md#6-patch-release-candidate-note-v802--not-published).

## 3. Canonical Installation

```bash
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.1"
python -m pip check
amde-v8 info --human
amde-v8 doctor
```

Extras: `[v8-classic]`, `[v8-aim]`, `[v8-full]`, `[v7-compat]`. Verified offline/alternative install via GitHub Release wheel URL remains in [`docs/GETTING_STARTED_V8.md`](../GETTING_STARTED_V8.md).

## 4. Maturity Distinction & Mandatory Disclosures

Do not conflate distribution milestones with scientific qualification:

| Label | Meaning for AMDE V8.0.1 |
|---|---|
| **Release published** | `v8.0.1` live on GitHub Releases, TestPyPI, and production PyPI (`8.0.1`). |
| **Installation verified** | Clean venv installs passed on Linux Python 3.12 (`52724228774`, `52722783458`) and Windows Python 3.14.7 (`pip check`, lazy imports, CLI `info`/`doctor`); CI matrix tests Python `3.10–3.14` across Linux/Windows (macOS ARM64 Python `3.12`). |
| **Implemented (`39` capabilities)** | `6` `QUALIFIED`, `13` `INTEGRATION_TESTED`, `20` `UNIT_TESTED` in `src/amde_v8/capability_registry.py`. |
| **Not established / disclosed** | Pure-Python wheel (`python_fallback`, zero Rust/C99 binaries); `v8.0.1` full SBOM omitted transitive `packaging` (fixed in generator `1.3.0`); optional `[gbdt]`/`[viz]`/`[anmc-vision]`/`[v7-compat]`/`[all]` carry upstream-unfixed `lightgbm==4.7.0` (`CVE-2026-92786`) & `pillow==13.0.0` (`CVE-2026-137940`); `VOI` is `INSUFFICIENT_EVIDENCE_UNCALIBRATED`; `medical_validity_status: NOT_ESTABLISHED`; zero bundled deep pretrained model weights (see [`AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md`](AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md)); Track-A evaluated `v8.0.0[v7-compat]` (`AMDEClassifier`/`AMDERegressor`), not `AdaptiveDiscoveryEngine`. |

## 5. Related Canonical Documents

- [PyPI Provenance & "Change of Provenance" FAQ](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md)
- [Model & Provider Architecture Audit](AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md)
- [AMDE V8.0.2 Release Notes (Candidate)](../releases/AMDE_V8_0_2_RELEASE_NOTES.md)
- [ACTN Guides (EN / VI)](../actn/ACTN_GUIDE_EN.md) · [`ACTN_GUIDE_VI.md`](../actn/ACTN_GUIDE_VI.md)
- [AMDE-Native Tabular Foundation Model Feasibility](../research/AMDE_NATIVE_TABULAR_FM_FEASIBILITY.md)
- [Master Product Specification](AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md)
- [Security & Supply-Chain Report](../security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md)
