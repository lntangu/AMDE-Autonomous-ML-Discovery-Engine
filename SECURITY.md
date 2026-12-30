# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities, exposed credentials, or exploit proofs-of-concept. Report privately through GitHub Security Advisories (`Security -> Report a vulnerability`) or contact the repository maintainer listed in `pyproject.toml`.

## Supported Versions

| Release Line | Security Status |
|---|---|
| `8.0.1` (Git tag `v8.0.1`, **PyPI + TestPyPI + GitHub Releases**) | Current release (`amde-automl==8.0.1`, PyPI run `52724228774`, PEP 740 attested; `20` GitHub Release assets, run `52457935997`, `5/5` Sigstore bundles verified; `[v8-classic]`/`[v8-aim]`/`[v8-full]` `0` advisories; optional extras disclosed below; Git tag unsigned; see [`docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md)) |
| `8.0.0` (Git tag `v8.0.0`, **GitHub Releases only** — not on PyPI) | Previous immutable release (`15` assets, `[v8-classic]`/`[v8-aim]` security-clean core; optional advisories disclosed below) |
| `7.1.1` (Git tag `v7.1.1`, `release-amde-automl`, **previous PyPI baseline**) | Protected stable baseline |
| `aim-ultra-ga-20261224` (`amde/v7.5-foundation`) | Independent AIM ULTRA GA release (`make_latest=false`) |
| `<= 7.0.x` | Historical / archive only |

## V8.0.x Supply-Chain & Advisory Disclosures

- **Artifact signing vs Git tag:** The `v8.0.0` wheel, sdist, CycloneDX SBOM, and `SHA256SUMS.txt` carry keyless OIDC Sigstore `.sigstore.json` bundles produced by `.github/workflows/v8-supply-chain-sign-prototype.yml` (run `52221706947`). The `v8.0.1` release (`52457935997`, SHA-pinned `.github/workflows/release-v8.yml`) signs `5/5` artifacts (wheel, sdist, classic SBOM, full SBOM, `SHA256SUMS.txt`, all verified `KEYLESS_SIGSTORE_OIDC_VERIFIED`). Git tags `v8.0.0` (`a6a8b958...`) and `v8.0.1` (`9367cfd2...`) are **unsigned**. Signed Git tags for `v8.1.0+` are enforced via `scripts/release/verify_release_tag_signature.py --require-signed-tag` (wired into `release-v8.yml` as opt-in `require_signed_tag` input; maintainers must set up a GPG or SSH signing key, verify `git tag -s v8.1.0`, confirm GitHub shows `verified: true`, and dispatch `release-v8.yml` with `require_signed_tag=true`).
- **Live CVE scan disclosures (re-verified `2026-12-29` via `pip-audit 2.10.1`; `v8.0.1` run `52457935997`):**
  - `lightgbm==4.7.0` — `CVE-2026-92786` (`GHSA-fhjh-xqqj-cjf5`, no upstream fix on PyPI). Pulled only by optional `[gbdt]`, `[v7-compat]`, `[tabular]`, `[arena-automl]`, `[arena-all]`, and `[all]` extras.
  - `pillow==13.0.0` — `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`, no upstream fix on PyPI). Pulled by optional `[anmc-vision]` **and transitively by `[gbdt]` (`catboost` -> `matplotlib`), `[viz]`, `[v7-compat]`, and `[all]`** (mitigated only inside `load_image_rgb_safe`).
  - Core `amde-automl`, `[v8-classic]`, `[v8-aim]`, and `[v8-full]` do **not** install `lightgbm` or `pillow` (`0` advisories verified `2026-12-29`).
  - Legacy `rust/Cargo.lock` `paste==1.0.15` — `RUSTSEC-2024-0436` (`unmaintained` warning only; not shipped in the pure-Python `v8.0.x` wheels; `rust/amde_v75_core` reports `0` vulnerabilities and `0` warnings).
- **Published SBOM/report caveats:**
  - `v8.0.0` published `amde_v8_security_report.json` (synced verbatim under `manifests/v8.0.0/`) hardcoded `"signing_status": "UNSIGNED_SHA256_VERIFIED_ONLY"` and computed `"status": "PASS"` from static files rather than live `pip_audit_report.json`; `v8.0.0` `amde_v8_sbom.cdx.json` includes build/audit tooling and omits hashes/dependency graph. See [`manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`](manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json).
  - `v8.0.1` published `amde_v8_sbom_classic.cdx.json` (`8` comps) has `0` runtime exclusions. Published `v8.0.1` `amde_v8_sbom.cdx.json` (`28` comps vs `31` `pip-audit` packages) omitted `packaging` (runtime dep of `matplotlib`/`plotly`) due to `DEFAULT_EXCLUDED_BUILD_TOOLS`. Post-release `scripts/security_supply_chain_audit.py` `1.3.0` resolves transitive runtime reachability so `packaging` (and `requests`/`urllib3`/`certifi`/`charset-normalizer`/`idna`/`setuptools` where required at runtime by optional extras) are retained automatically without mutating immutable `v8.0.1` release assets.

## Security Boundaries & Guarantees

- **Zero Pickle Checkpoints:** AIM ULTRA AMF contracts reject `.pt`, `.pth`, `.pkl`, `.pickle`, `.joblib`, `.bin`, and `.ckpt` deserialization; checkpoints require `.safetensors` with SHA-256 and structural validation.
- **No Mandatory External Providers or Secrets:** Core AMDE/AIM ULTRA runs offline with zero tokens, zero outbound network calls, and zero default model downloads.
- **Subprocess & Path Safety:** Isolated execution enforces `shell=False`, scrubbed environments, bounded streams, traversal rejection, Windows reserved-name checks, and symlink rejection.
- **Honest Boundary Disclosure:** In-process holdout guards are **not** OS-level security sandboxes against hostile code executing in the same Python process. `SEPARATE_OS_PROCESS` isolation is not a full VM or syscall jail.
- **CI Least Privilege:** AIM ULTRA and QUAL-003 GitHub Actions workflows run with `permissions: contents: read`.
- **Protected Manifest Integrity:** Root `SHA256SUMS.txt` (`v7.1.1`) remains byte-identical; V7.5 changes are tracked via `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` and `manifests/research/SHA256SUMS_AIM_ULTRA.txt`, and V8.0.0 release assets are reconciled in `manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`.
