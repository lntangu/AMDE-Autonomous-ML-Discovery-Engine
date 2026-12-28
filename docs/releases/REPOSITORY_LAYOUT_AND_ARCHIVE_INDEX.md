# AMDE Repository Layout & Archive Index

This index documents the unified layout of `lntangu/AMDE-Autonomous-ML-Discovery-Engine` at **V8.0.0**.

> **Why are historical root files kept in place?** `86/93` root-level files are cryptographically anchored in the immutable **V7.1.1** manifest (`SHA256SUMS.txt`, SHA-256 `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`). Keeping them in place guarantees zero broken historical links, zero tag drift, and minimal delta auditing under `manifests/v7.5/V7_5_PROVENANCE_DELTA.json`.

## Active Product Code
- `src/amde/` — Core tabular AutoML estimators (`AMDEClassifier`, `AMDERegressor`), `TabularPreprocessor`, `EventLedger`, V6/V7 compatibility CLIs, and isolated `src/amde/aim_ultra/` assets.
- `src/amde_v75/` — Frozen V7.5 foundation (`WalEventLedger`, `ResourceControllerV2`, CAS `ArtifactRegistry`, `ExperimentStore`, classic utilities, read-only AIM ULTRA GA adapter).
- `src/amde_v8/` — AMDE V8 unified discovery engine, `profiles.py` (`classic`/`aim`/`full`), `domain_packs/`, `anmc/`, `survival.py`, `ranking.py`, `distributed.py`, `artifact_signing.py`, and `amde-v8` CLI.
- `rust/` — CUDA-free Rust/PyO3 native workspace (`amde_v75_core` with `#![forbid(unsafe_code)]`, plus preserved legacy ACR crates).

## Packaging, Manifests & Governance
- `pyproject.toml` — Root V8.0.0 stdlib-first distribution (`dependencies = []`, edition extras `[v8-classic]`, `[v8-aim]`, `[v8-full]`, `[v7-compat]`, `[gbdt]`, `[anmc-*]`, `[signing]`).
- `manifests/v8.0.0/` — V8.0.0 SBOM, security report, ANMC model provenance, and checksums.
- `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` — Exact auditable delta against immutable `v7.1.1`.
- `manifests/research/SHA256SUMS_AIM_ULTRA.txt` — Research & repository integrity manifest.
- `SHA256SUMS.txt` — Immutable V7.1.1 release manifest (`1,274` entries; **do not edit**).
- `.github/workflows/` — Cross-platform CI (`ci.yml`, `aim-ultra-foundation.yml`, `v7-rust-acr.yml`), supply-chain signing (`v8-supply-chain-sign-prototype.yml`), and PyPI gate (`publish-pypi.yml`).
- `.github/requirements-sigstore-*.lock` — Hash-pinned Sigstore 3.6.7 & pip 26.3.1 signing lockfiles.

## Documentation & Release Guides
- `docs/GETTING_STARTED_V8.md` — V8.0.0 easy install & Quick Start (Windows PowerShell, Linux, macOS).
- `docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md` — V8.0.0 edition matrix, verified highlights, security disclosures, and known limitations.
- `docs/GETTING_STARTED.md` / `docs/GETTING_STARTED_VI.md` / `docs/INSTALLATION.md` — Preserved V7.1.1 walkthroughs (`amde-automl==7.1.1`).
- `docs/user-guides/INSTALL_AND_CLI_GUIDE.md` — Complete `amde-v8` CLI reference.
- `docs/aim-ultra/` — Independent AIM ULTRA GA evidence & audit index.
- `archive/ARCHIVE_INDEX.md` — Verified source archives for every historical Git tag (`v6.0.0`, `v7.0.0a1`, `v7.1.0`, `v7.1.1`, `aim-ultra-ga-20261224`).

## Historical Evidence & Benchmarks (Preserved Read-Only)
- `benchmarks/` — Historical OMEGA v3.0/v3.1 & V6 hardware matrices.
- `results/arena/official/` — Historical Arena Protocol 1.0.0 bundles.
- `research/v6/artifacts/` & `reports/v7/` — Immutable V6/V7 empirical artifacts.
- `evidence/` — V8 development & qualification JSON receipts.
