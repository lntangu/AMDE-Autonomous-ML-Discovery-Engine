# AMDE V8.0.1 — PyPI Distribution Audit & Publication Readiness

> **Publication Status (`2026-12-30`):** **COMPLETED & VERIFIED.** Immutable `amde-automl==8.0.1` artifacts are live on **TestPyPI** (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)) and **production PyPI** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), deployment `8955320101` approved by `lntangu`, PEP 740 attested). See [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md).

## 1. Live PyPI & GitHub Release Baseline (`2026-12-30`)

| Package / Surface | Live Version | Status | Decision / Evidence |
|---|---|---|---|
| PyPI `amde-automl` | **`8.0.1`** (`5.0.0..7.1.1, 8.0.1`) | **LIVE** (PEP 740 attested) | Published immutable `v8.0.1` wheel & sdist via OIDC (`52724228774`); verified Linux Py 3.12 + Windows Py 3.14.7 |
| TestPyPI `amde-automl` | **`8.0.1`** | **LIVE** (staging verified) | Published via OIDC (`52722783458`); verified Linux Py 3.12 + Windows Py 3.14.7 |
| PyPI `amde-v7-native` | `7.1.1` (`7.0.0a1..7.1.1`) | V7.1.1-only CUDA-free Rust package | **Do NOT reuse or bump for V8**; V8.0.1 is pure-Python (`python_fallback`). Native V8 wheels (`amde-v75-core` abi3) deferred to **V8.1.0** |
| GitHub Release `v8.0.1` | `8.0.1` (`20` assets, `2026-12-29`) | Public, `isDraft=false`, `5/5` Sigstore verified | **Authoritative source bytes** — untouched and identical to PyPI/TestPyPI hashes |

## 2. Exact Immutable `v8.0.1` Artifacts to Distribute (Verified Live)

| Artifact | Size (B) | SHA-256 | Sigstore Bundle |
|---|---:|---|---|
| `amde_automl-8.0.1-py3-none-any.whl` | `1,518,618` | `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501` | `amde_automl-8.0.1-py3-none-any.whl.sigstore.json` (`d49ce9569ac6...`) |
| `amde_automl-8.0.1.tar.gz` | `1,574,685` | `c9906edfd4dfa689bcbab5a4bc864d82d86dc16c821586c29507278f9a2dcf70` | `amde_automl-8.0.1.tar.gz.sigstore.json` (`eb8a3273c317...`) |
| `amde_v8_sbom_classic.cdx.json` | `5,600` | `546fadf04359725989a821c325acf0b7528336b1bb18c4ab4b5075f902de8007` | `amde_v8_sbom_classic.cdx.json.sigstore.json` (`7b7f6c720f84...`) |
| `amde_v8_sbom.cdx.json` | `17,641` | `d155ce47f54e6b4561a679fea2746316770929601c070df7004d36d72568eb16` | `amde_v8_sbom.cdx.json.sigstore.json` (`1cb1066a3f0d...`) |
| `SHA256SUMS.txt` | `1,115` | `77cbba1e824ee424a03027f7bb76a1c6d1706ffb9498504f84465668be2b609d` | `SHA256SUMS.txt.sigstore.json` (`6ec3d2de07a9...`) |
| `SHA256SUMS_ALL_ASSETS.txt` | `1,823` | `254a6544449e113c2475d87409cffd1f6b512978e62d6f4d743237161018b72e` | Companion manifest covering all `20` release assets |

## 3. Packaging Audit Summary (`pyproject.toml` / Wheel / Sdist)

- **Distribution name & version:** `amde-automl==8.0.1`, `Requires-Python: >=3.10,<3.15`, `License: MIT` (PEP 639 `Metadata-Version: 2.4`), `dependencies = []`.
- **Console scripts:** `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `amde-ultra`, `aim-ultra`, `amde-v75`, `amde-v8`.
- **Package data:** `amde.v6` (`_native/*.c`), `amde.data` (`*.json`), `amde_v8` (`domain_packs/*/domain_manifest.json`).
- **Exclusions verified:** Zero SLM weights/checkpoints, zero tests/datasets, zero `vendor/agkti_eng_pkg_v1.1.0`, zero `rust/amde_v75_core/target` bloat in `sdist`.
- **Known non-blocking packaging disclosures:**
  1. Pure-Python wheel (`native_backend: python_fallback`, zero compiled Rust/C99 binaries).
  2. `pip 25.0.1` on Windows Python 3.12 warns on PEP 639 metadata — users should upgrade `pip` first.
  3. `src/amde_v8/profiles.py` lists `PROFILE_AIM.optional_deps` as `("numpy>=1.24", "scikit-learn>=1.3")`, while `pyproject.toml` `[v8-aim]` specifies `["psutil>=5.9"]` (`pyproject.toml` governs pip resolution; alignment queued for V8.1.0).
  4. Published `v8.0.1` full SBOM (`d155ce47...`) omitted transitive `packaging` (fixed in generator `1.3.0` for future releases).
  5. Optional extras `[gbdt]`, `[viz]`, `[anmc-vision]`, `[v7-compat]`, `[all]` carry upstream-unfixed `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`).

## 4. Distribution Workflow Prepared (`.github/workflows/publish-v8-pypi.yml`)

- **Why a new workflow instead of modifying `publish-pypi.yml`:** Existing `publish-pypi.yml` is intentionally preserved for `v6.*` / `release-amde-automl` (verified by `scripts/release/verify_v7_1_public_surface.py` and `.github/scripts/release-candidate-gate.test.cjs`).
- **Safety guarantees in `publish-v8-pypi.yml`:**
  1. Manual `workflow_dispatch` only — **zero** automatic tag triggers.
  2. Default `target_index: verify-only` (`confirm_publish: false`).
  3. Downloads the **exact immutable `v8.0.1` GitHub Release assets** (zero rebuild drift from later `main` commits).
  4. Verifies `SHA256SUMS.txt`, `SHA256SUMS_ALL_ASSETS.txt`, pinned wheel/sdist SHA-256 digests, **all `5/5` keyless Sigstore bundles** against `release-v8.yml@refs/tags/v8.0.1`, `twine check --strict`, and clean-venv install/lazy-import/CLI smoke.
  5. Uses **OIDC Trusted Publishing** (`pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086`, zero long-lived tokens!) targeting existing GitHub environments `testpypi` and `pypi`.

## 5. Publication Execution Record (Completed `2026-12-30`)

1. **`verify-only`:** Run `52716002277` — `success` (`PINNED_DIGESTS_MATCH=PASS`, `SIGSTORE_5_OF_5=VERIFIED`, `twine check --strict PASSED`).
2. **TestPyPI staging:** Run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458) (`target_index=testpypi`, `confirm_publish=true`, `lntanguvkl` pending publisher for `lntangu/AMDE-Autonomous-ML-Discovery-Engine`) — `success`.
3. **Production PyPI:** Run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774) (`target_index=pypi`, `confirm_publish=true`, deployment `8955320101` approved by `lntangu`) — `success` (`200 OK` on wheel & sdist; `PYPI_LIVE_OK 8.0.1` on Python 3.12; Windows Python 3.14.7 clean install `PRODUCTION_PYPI_INSTALL_OK 8.0.1`).
4. **Provenance change notice:** PyPI reports a workflow change from legacy `publish-v7-alpha.yml` (`7.1.1` sdist) to `publish-v8-pypi.yml` (`8.0.1` wheel & sdist); see [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md).

## 6. Patch Release Candidate Note (`V8.0.2` — NOT Published)

Because `amde-automl==8.0.1` was built at tag commit `54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed` before PR #77 merged, PyPI's rendered long description for `8.0.1` still shows pre-publication `README.md` text mentioning `v8.0.0` / PyPI `7.1.1`. PyPI prohibits replacing files under an existing version (`8.0.1`). **Do NOT re-upload `8.0.1`.** A future `8.0.2` patch release (or `8.1.0`) built from post-merge `main` will automatically refresh PyPI's long description and also pick up SBOM generator `1.3.0` (`packaging` transitive fix) — **requires separate explicit owner approval before tagging or publishing.**
