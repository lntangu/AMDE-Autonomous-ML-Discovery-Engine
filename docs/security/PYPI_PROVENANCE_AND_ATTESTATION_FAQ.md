# PyPI Provenance & "Change of Provenance" Security FAQ

**Applies to:** `amde-automl==8.0.1` (published `2026-12-30T09:47:44Z` via GitHub Actions run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774))

PyPI displays an informational **"Change of provenance"** warning when a new release is attested by a different workflow file than the previous attested release. This document records the exact live evidence explaining that notice for `amde-automl==8.0.1` — **without suppressing or concealing the warning**.

---

## 1. Why Does PyPI Show "Change of Provenance"?

Live PEP 740 provenance records returned by `https://pypi.org/integrity/amde-automl/<version>/<file>/provenance` (`2026-12-30`):

| Artifact | Publisher Kind | Repository | Environment | Workflow File | PEP 740 Attestation |
|---|---|---|---|---|---|
| `amde_automl-7.1.1.tar.gz` (`027f343ed3ce...`) | `GitHub` | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` | `pypi` | **`publish-v7-alpha.yml`** | HTTP `200`, `1` bundle, `transparency_entries: 1` |
| `amde_automl-7.1.1-*.whl` (cp310–cp314) | — | — | — | — | HTTP `404` (no PEP 740 attestation uploaded on `7.1.1` wheels) |
| `amde_automl-8.0.1-py3-none-any.whl` (`53c28668088d...`) | `GitHub` | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` | `pypi` | **`publish-v8-pypi.yml`** | HTTP `200`, `1` bundle, `transparency_entries: 1`, `predicateType: https://docs.pypi.org/attestations/publish/v1` |
| `amde_automl-8.0.1.tar.gz` (`c9906edfd4df...`) | `GitHub` | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` | `pypi` | **`publish-v8-pypi.yml`** | HTTP `200`, `1` bundle, `transparency_entries: 1`, `predicateType: https://docs.pypi.org/attestations/publish/v1` |
| TestPyPI `amde_automl-8.0.1-py3-none-any.whl` | `GitHub` | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` | `testpypi` | **`publish-v8-pypi.yml`** | HTTP `200`, `1` bundle, `transparency_entries: 1` |

- **What did NOT change:** Same GitHub owner/repository (`lntangu/AMDE-Autonomous-ML-Discovery-Engine`), same GitHub deployment environment (`pypi`, protected by `required_reviewers: lntangu`), same MIT project lineage, and keyless OIDC Trusted Publishing (zero long-lived API tokens).
- **What DID change intentionally:** The publishing workflow filename changed from legacy `publish-v7-alpha.yml` (V7 build-and-upload pipeline) to `.github/workflows/publish-v8-pypi.yml` (SHA-pinned, manual `workflow_dispatch`-only **immutable promotion** workflow). Legacy `publish-pypi.yml` and `publish-v7-alpha.yml` remain preserved for V6/V7 release contract compatibility.

## 2. Two Distinct Layers of Verification (Build vs. Publish)

External auditors should understand the exact binding of each cryptographic layer:

1. **Build-time Sigstore bundles (GitHub Release `v8.0.1`):**
   - Produced by `.github/workflows/release-v8.yml@refs/tags/v8.0.1` (run [`52457935997`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52457935997), tag target commit `54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed`).
   - Covers `5/5` core artifacts: wheel, sdist, `amde_v8_sbom_classic.cdx.json`, `amde_v8_sbom.cdx.json`, and `SHA256SUMS.txt`.
2. **Publish-time PEP 740 attestations (PyPI):**
   - Produced by `.github/workflows/publish-v8-pypi.yml` (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), `main` commit `17fbb92b6d71e8e704964d4d6afe6efbeb84331a`, deployment `8955320101`).
   - `publish-v8-pypi.yml` does **not** rebuild the package. It downloads the exact immutable `v8.0.1` GitHub Release assets, verifies `SHA256SUMS.txt`, `SHA256SUMS_ALL_ASSETS.txt`, pinned wheel/sdist SHA-256 digests, all `5/5` build-time Sigstore bundles, `twine check --strict`, and clean-venv install before performing OIDC upload.
3. **Git tag status (disclosed transparently):**
   - Annotated Git tag `v8.0.1` (`9367cfd26410fdaa7f1051913028d916d6c68b5c`) is **unsigned** (`verification.verified: false`, `reason: "unsigned"`). Artifact-level Sigstore and PyPI PEP 740 attestations verify the distributed archives, not a PGP/SSH signature on the Git tag object.

## 3. How to Independently Verify `amde-automl==8.0.1`

```bash
# 1. Inspect PyPI PEP 740 attestation metadata
curl -sS https://pypi.org/integrity/amde-automl/8.0.1/amde_automl-8.0.1-py3-none-any.whl/provenance | python -m json.tool
curl -sS https://pypi.org/integrity/amde-automl/8.0.1/amde_automl-8.0.1.tar.gz/provenance | python -m json.tool

# 2. Verify downloaded wheel SHA-256 matches GitHub Release v8.0.1
python -m pip download --no-deps --only-binary=:all: "amde-automl==8.0.1" -d /tmp/amde_chk
sha256sum /tmp/amde_chk/amde_automl-8.0.1-py3-none-any.whl
# Expected: 53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501

# 3. Verify build-time Sigstore bundle from GitHub Release v8.0.1 (requires `sigstore`)
gh release download v8.0.1 -R lntangu/AMDE-Autonomous-ML-Discovery-Engine -D /tmp/amde_rel \
  -p "amde_automl-8.0.1-py3-none-any.whl" -p "amde_automl-8.0.1-py3-none-any.whl.sigstore.json"
python -m sigstore verify identity \
  --bundle /tmp/amde_rel/amde_automl-8.0.1-py3-none-any.whl.sigstore.json \
  --cert-identity "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/.github/workflows/release-v8.yml@refs/tags/v8.0.1" \
  --cert-oidc-issuer "https://token.actions.githubusercontent.com" \
  /tmp/amde_rel/amde_automl-8.0.1-py3-none-any.whl
```

## 4. Security FAQ

- **Should users ignore PyPI provenance warnings globally?** No. Treat a provenance change as a signal to verify repository identity, workflow purpose, attestation digests, and CI run logs — exactly as documented above.
- **Why not keep using `publish-v7-alpha.yml`?** That workflow was designed for V7 alpha/stable builds and does not enforce V8's immutable GitHub Release promotion, pinned digest assertions, or 5/5 Sigstore pre-upload verification.
- **Will future V8.0.x / V8.1.x releases trigger this warning again?** Not when published through `publish-v8-pypi.yml` under environment `pypi`, because the publisher identity remains unchanged.
- **Are the legacy `publish-v7-alpha.yml` or `publish-pypi.yml` publishers still registered on PyPI?** Yes, preserved alongside `publish-v8-pypi.yml` for historical compatibility; maintainers should periodically review unused Trusted Publishers if the V7 release line enters full archival.
