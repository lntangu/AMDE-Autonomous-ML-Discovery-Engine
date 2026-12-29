# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities, exposed credentials, or exploit proofs-of-concept. Report privately through GitHub Security Advisories (`Security -> Report a vulnerability`) or contact the repository maintainer listed in `pyproject.toml`.

## Supported Versions

| Release Line | Security Status |
|---|---|
| `8.0.1` (Git tag `v8.0.1`, **GitHub Releases only** — not on PyPI) | Current release (`20` assets, run `52457935997`, `5/5` Sigstore bundles verified, `[v8-classic]`/`[v8-aim]`/`[v8-full]` `0` advisories; optional extras disclosed below; Git tag unsigned) |
| `8.0.0` (Git tag `v8.0.0`, **GitHub Releases only** — not on PyPI) | Previous immutable release (`15` assets, `[v8-classic]`/`[v8-aim]` security-clean core; optional advisories disclosed below) |
| `7.1.1` (Git tag `v7.1.1`, `release-amde-automl`, **latest on PyPI**) | Protected stable baseline |
| `aim-ultra-ga-20261224` (`amde/v7.5-foundation`) | Independent AIM ULTRA GA release (`make_latest=false`) |
| `<= 7.0.x` | Historical / archive only |

## V8.0.0 Supply-Chain & Advisory Disclosures

- **Artifact signing vs Git tag:** The `v8.0.0` wheel, sdist, CycloneDX SBOM, and `SHA256SUMS.txt` carry keyless OIDC Sigstore `.sigstore.json` bundles produced by `.github/workflows/v8-supply-chain-sign-prototype.yml` (run `52221706947`). Git tag `v8.0.0` (`a6a8b958...`) itself is **unsigned**. Dedicated SHA-pinned release workflows and signed Git tags are queued for V8.1.
- **Live CVE scan disclosures (`pip_audit_status.json` exited `1`):**
  - `lightgbm==4.7.0` — `CVE-2026-92786` (no upstream fix reported). Pulled only by optional `[gbdt]`, `[v7-compat]`, `[tabular]`, `[arena-automl]`, `[arena-all]`, and `[all]` extras.
  - `pillow==13.0.0` — `CVE-2026-137940` (no upstream fix reported as of `2026-12-29`). Pulled by optional `[anmc-vision]` **and transitively by `[gbdt]` (`catboost` -> `matplotlib`), `[viz]`, `[v7-compat]`, and `[all]`** (mitigated only inside `load_image_rgb_safe`).
  - Core `amde-automl`, `[v8-classic]`, `[v8-aim]`, and `[v8-full]` do **not** install `lightgbm` or `pillow` (`0` advisories verified `2026-12-29` under `pip-audit 2.10.1`).
  - Legacy `rust/Cargo.lock` `paste==1.0.15` — `RUSTSEC-2024-0436` (`unmaintained` warning only; not shipped in the pure-Python `v8.0.0` wheel; `rust/amde_v75_core` reports `0` advisories).
  - Core `amde-automl==8.0.0`, `[v8-classic]`, and `[v8-aim]` do **not** install `lightgbm` or `pillow`.
- **Published report/SBOM caveats:** Published `amde_v8_security_report.json` (synced verbatim under `manifests/v8.0.0/`) hardcoded `"signing_status": "UNSIGNED_SHA256_VERIFIED_ONLY"` and computed `"status": "PASS"` from static files rather than live `pip_audit_report.json`; do not cite it as live CVE-gate evidence. Published `amde_v8_sbom.cdx.json` includes build/audit tooling and omits hashes/dependency graph/optional extras. See [`manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`](manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json).

## Security Boundaries & Guarantees

- **Zero Pickle Checkpoints:** AIM ULTRA AMF contracts reject `.pt`, `.pth`, `.pkl`, `.pickle`, `.joblib`, `.bin`, and `.ckpt` deserialization; checkpoints require `.safetensors` with SHA-256 and structural validation.
- **No Mandatory External Providers or Secrets:** Core AMDE/AIM ULTRA runs offline with zero tokens, zero outbound network calls, and zero default model downloads.
- **Subprocess & Path Safety:** Isolated execution enforces `shell=False`, scrubbed environments, bounded streams, traversal rejection, Windows reserved-name checks, and symlink rejection.
- **Honest Boundary Disclosure:** In-process holdout guards are **not** OS-level security sandboxes against hostile code executing in the same Python process. `SEPARATE_OS_PROCESS` isolation is not a full VM or syscall jail.
- **CI Least Privilege:** AIM ULTRA and QUAL-003 GitHub Actions workflows run with `permissions: contents: read`.
- **Protected Manifest Integrity:** Root `SHA256SUMS.txt` (`v7.1.1`) remains byte-identical; V7.5 changes are tracked via `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` and `manifests/research/SHA256SUMS_AIM_ULTRA.txt`, and V8.0.0 release assets are reconciled in `manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`.
