# AMDE V8 — Production Artifact Signing Design & Operator Checklist

- **Current Status:** `UNSIGNED_SHA256_VERIFIED_ONLY`
- **Authorization Boundary:** No production signing ceremony, key generation, OIDC token exchange, or PyPI publication may be performed without explicit owner authorization. `src/amde_v8/artifact_signing.py` provides offline Ed25519 verification/envelope primitives only — **a local test keypair is never a production signature**.

## Recommended Signing Architecture (Keyless Sigstore / Cosign + Ed25519 Manifest)
1. **Build in isolated GitHub Actions release job** triggered solely by an owner-signed release tag (never PR branches).
2. **Generate immutable checksums & SBOM** (`SHA256SUMS`, `evidence/phase_ae_sbom.json`) using `SOURCE_DATE_EPOCH` for reproducible wheels.
3. **Keyless OIDC Sigstore bundle (`.sigstore.json`)** for each `.whl` and `.tar.gz`, binding certificate identity to exact GitHub workflow ref and tag SHA (zero long-lived private keys stored in repo secrets).
4. **Optional offline hardware-backed Ed25519 release root** (YubiKey / HSM) co-signing the canonical JSON release manifest via `amde_v8.artifact_signing` (`verify_manifest_ed25519`, strict `Ed25519PublicKey` type check + `sha256` + `size_bytes`).
5. **PyPI Trusted Publishing (OIDC)** — no static `PYPI_API_TOKEN`.

## Owner-Executed Pre-Signing Checklist
- [ ] PR #58 merged into `main` and ancestry re-verified.
- [ ] PR #59 retargeted/reconciled, merged into `main`, and post-merge CI 100% green (`AMDE CI`, `AIM ULTRA Foundation`, `AMDE V7.5/V8 Unified Platform CI`).
- [ ] Decision recorded on open upstream advisories (`lightgbm==4.7.0` `CVE-2026-92786`, `pillow==13.0.0` `CVE-2026-137940`, `paste==1.0.15` `RUSTSEC-2024-0436` via legacy `metal 0.31.0`).
- [ ] Dedicated release tag created and pushed by owner.
- [ ] GitHub Environments protection enabled requiring owner approval before publishing job runs.
- [ ] Independent `pip-audit` and `cargo-audit` scans executed in release CI (replacing local `TOOL_NOT_INSTALLED_CVE_SCAN_PENDING`).
- [ ] Downloaded wheels verified against published SHA-256 + Sigstore bundle in a clean air-gapped environment before public announcement.
