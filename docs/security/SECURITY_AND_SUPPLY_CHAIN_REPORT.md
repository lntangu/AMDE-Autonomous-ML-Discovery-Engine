# AMDE V8 — Security & Supply-Chain Report

## Current Published Release Status — `v8.0.1` (Verified `2026-12-29` / `2026-12-30`)

- **Published Release:** [`v8.0.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`20` assets, workflow run `52457935997`).
- **Artifact Signing:** **`KEYLESS_SIGSTORE_OIDC_VERIFIED` (`5/5` bundles)** covering `amde_automl-8.0.1-py3-none-any.whl`, `amde_automl-8.0.1.tar.gz`, `amde_v8_sbom_classic.cdx.json`, `amde_v8_sbom.cdx.json`, and `SHA256SUMS.txt` (`sigstore_verification_report.json`).
- **Git Tag Status:** Annotated Git tags `v8.0.0` and `v8.0.1` are **`unsigned`** (`verified: false`). Future `v8.1.0+` releases enforce signed tags via `scripts/release/verify_release_tag_signature.py --require-signed-tag`.
- **SBOM Status:** Classic (`8`-comp) and full (`28`-comp) CycloneDX 1.5 SBOMs are published with `v8.0.1`. Post-release generator `1.3.0` (`scripts/security_supply_chain_audit.py`) fixed transitive BFS retention — **note that the published `v8.0.1` full SBOM omitted `packaging`**, which stays immutable as published and will be corrected automatically on future releases.
- **Core / Optional Dependency Advisory Matrix (`2026-12-29`):**

| Profile / Extra | Advisory Status | Details |
|---|---|---|
| Base `amde-automl` (`dependencies = []`) | **0 advisories** | Stdlib-first wheel |
| `[v8-classic]` | **0 advisories** | `numpy`, `scikit-learn` (transitive `scipy`), `psutil` |
| `[v8-aim]` | **0 advisories** | `psutil` |
| `[v8-full]` | **0 advisories** *(core group)* | `numpy`, `scikit-learn`, `scipy`, `psutil` |
| `[signing]` | **Remediated in `8.0.1`** | `pyproject.toml` bumped to `cryptography>=50.0.0` |
| Rust `amde_v75_core` | **0 vulns, 0 warnings** | `cargo-audit` `0.23.0` (source/CI only; not shipped in pure-Python wheel) |
| Legacy Rust `rust/Cargo.lock` | **1 unmaintained notice** | `paste==1.0.15` (`RUSTSEC-2024-0436`, legacy ACR only) |
| `[gbdt]`, `[viz]`, `[anmc-vision]`, `[v7-compat]`, `[all]` | **2 unfixed optional advisories** | `lightgbm==4.7.0` (`CVE-2026-92786`, no PyPI fix yet) and `pillow==13.0.0` (`CVE-2026-137940`, also pulled transitively via `matplotlib`; mitigated in `load_image_rgb_safe`) |

- **Status Separation:** **`SECURITY_SCAN_PASS`** is **distinct from** **`DEPENDENCY_ADVISORIES_RESOLVED`** — AMDE does **not** claim zero vulnerabilities across optional extras while `lightgbm==4.7.0` and `pillow==13.0.0` remain unfixed upstream.

## Verified Runtime Controls

- **Zero unsafe deserialization / shell execution:** Zero `pickle` / `shell=True` in `src/amde_v75/`; strict RFC-8259 JSON-only persistence.
- **Path traversal & symlink boundaries:** CAS `ArtifactRegistry`, `WalEventLedger`, `ContentAddressedCache`, `ChunkedNDArrayStore`, and `DomainPackRegistry` reject symlinks (`O_NOFOLLOW` / `is_symlink()` before `.resolve()`) and enforce `is_relative_to()`.
- **Single-fd ONNX check & safe defaults:** `O_NOFOLLOW` validation prevents TOCTOU; `allow_auto_download=False`; `anmc_mode="off"` default (`AMDE_ANMC_DISABLE=1` kill switch).
- **Capped I/O & Linux cgroup v2 containment:** `ResourceControllerV2` uses `4 MiB` capped readers, `memory.swap.max`, `cpu_quota_pct`, and `_stop_systemd_unit`; Windows opt-in Job Objects enforce commit-charge only (`ENFORCED_COMMIT_ONLY`); macOS hard RAM cap is `UNSUPPORTED`.
- **Workflow supply-chain hardening:** `.github/workflows/release-v8.yml`, `publish-pypi.yml`, `publish-testpypi.yml`, `publish-v8-pypi.yml`, `v7-rust-acr.yml`, and `v8-unified-platform.yml` pin third-party actions to immutable 40-char commit SHAs.
- **Independent Replay & Truthful Verification:** Canonical `TaskReplaySpec` + `VerificationReceipt` (`src/amde_v8/replay_contract.py`); `VERIFIED` requires matching spec, digest, tolerance, and `source_role="VERIFIER"`.
- **Zero secrets & AST safety:** `scripts/security_supply_chain_audit.py` reports `secret_findings: []` and `ast_unsafe_findings: []`.

## Historical Round 6 Audit Snapshot (`2026-12-27`, Pre-`v8.0.1` Baseline)

Retained verbatim below for traceability (issues flagged in `pyproject.toml`, `MANIFEST.in`, `v7-rust-acr.yml`, and production Sigstore signing were subsequently addressed in `v8.0.1` / PR #71–#74):

- `pip-audit` (`195` host packages): flagged `lightgbm==4.7.0` (`CVE-2026-92786`), `pillow==13.0.0` (`CVE-2026-137940`), `[signing]` `cryptography==46.0.5` *(subsequently bumped to `>=50.0.0` in `v8.0.1`)*, and `setuptools==78.1.1` *(subsequently bumped to `>=84.1.0`)*.
- `api.osv.dev/v1/querybatch`: `rust/amde_v75_core/Cargo.lock` `0/30` findings; legacy `rust/Cargo.lock` `paste==1.0.15` (`RUSTSEC-2024-0436`).
- `MANIFEST.in` pruning of `rust/amde_v75_core/target` fixed in `v8.0.1` (`sdist` ~`1.57 MB`).
- `.github/workflows/v7-rust-acr.yml` top-level `permissions: contents: read` + SHA pinning applied in PR #74.
- Residual non-blocking items queued for `V8.1.0`: signed Git tags (`--require-signed-tag`), regenerating published SBOM with `1.3.0` BFS rule, tracking upstream fixes for `lightgbm` / `pillow`, and bounding `BACKUP_MANIFEST.json` reads in frozen `src/amde/runtime/amde2.py`.
- See also: [PRODUCTION_SIGNING_CHECKLIST.md](PRODUCTION_SIGNING_CHECKLIST.md) and [SECURITY.md](../../SECURITY.md).
