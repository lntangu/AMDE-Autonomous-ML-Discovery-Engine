# AMDE V8 Developer Guide

Contributor guide for `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (curated `18`-file root, PR #76 merged at `5bf9efe0e7987055cc875b7fc748ebb0796a71ae`).

## 1. Repository Layout (Where New Files Belong)

| Directory | Purpose | Protection / Policy |
|---|---|---|
| `src/amde_v8/` | Unified V8 discovery engine, CLI, profiles, domain packs, modalities, ANMC | Personal paths blocked by `scripts/validate_repo_layout.py` |
| `src/amde_v75/` | Canonical frozen foundation (`WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`) | Reuse directly — never duplicate |
| `src/amde/` | V7.1.1 compat (`AMDEClassifier`/`AMDERegressor`), active `v6/` (`16` files), isolated `aim_ultra/` | Do not mix AIM ULTRA edits into unrelated PRs |
| `rust/` | `amde_v75_core` (`#![forbid(unsafe_code)]`) + legacy V7.1.1 ACR crates | Source/CI tested (`cargo test --locked`) |
| `tests/` | Unit, integration, V8, and `tests/aim_ultra/` suites | Must remain green across CI |
| `docs/` | Maintained docs (`product/`, `api/`, `user-guides/`, `developer-guides/`, `benchmarks/`, `security/`, `governance/`, `architecture/`, `releases/`) | Strict exact-case & GFM-anchor link validation |
| `benchmarks/` | Immutable raw benchmark evidence (`v8_track_a/`, `historical/amde_3_0/`) | Never overwrite existing raw evidence |
| `manifests/` | `v7.5/V7_5_PROVENANCE_DELTA.json`, `v7.5/V7_1_1_ROOT_RELOCATIONS.json`, `research/SHA256SUMS_AIM_ULTRA.txt`, `v8.0.0/` | Root `SHA256SUMS.txt` is **immutable** (`aedc09d1...`) |
| `reports/` | Consolidated engineering & curation reports (`reports/historical/root_archive/`) | Keep generated scratch out of Git |
| `archive/` | Historical archives & verified tag index (`ARCHIVE_INDEX.md`) | Validate ZIP CRC & path safety |

## 2. Local Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,v8-full]"
```

## 3. Verification & Quality Commands (Run Before Any PR)

```bash
python scripts/validate_repo_layout.py --repo-root . --json
python scripts/validate_governance.py --repo-root . --require-failure-records --json
python scripts/aim_ultra/verify_v7_5_provenance.py --mode branch --historical-tag v7.1.1 --json
python scripts/release/verify_v7_1_public_surface.py
python scripts/v6/verify_web_pwa.py
node --test .github/scripts/release-candidate-gate.test.cjs
PYTHONPATH=src:. pytest tests/unit/test_repo_layout_policy.py tests/unit/test_root_relocations.py tests/aim_ultra/test_research_manifest.py -q
```

When modifying any tracked file outside immutable root `SHA256SUMS.txt`:
- If it is **in `SHA256SUMS.txt`**, record its updated SHA-256 and rationale in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (never run `scripts/generate_manifest.py`!).
- Regenerate `manifests/research/SHA256SUMS_AIM_ULTRA.txt` via `python scripts/aim_ultra/verify_research_manifest.py --generate`.

## 4. Building Distributions Locally

```bash
AMDE_DISABLE_NATIVE_BUILD=1 python -m build --outdir /tmp/amde_dist
python -m twine check --strict /tmp/amde_dist/*
```

## 5. Architecture Decisions & Extension Points

- **ADRs:** [`ADR-0001`](../design-decisions/ADR-0001-language-selection.md) · [`ADR-0002`](../design-decisions/ADR-0002-ieee754-and-serde-contract.md) · [`ADR-0003`](../design-decisions/ADR-0003-canonical-ledger-and-resources.md) · [`ADR-0004`](../design-decisions/ADR-0004-aim-ultra-ga-adapter.md)
- **SDK Protocols (`src/amde_v8/sdk.py`):** `AlgorithmProvider`, `ModalityProvider`, `DomainPackProvider`, `ModelProvider`, `ExecutionBackend` — validate manifests with `validate_sdk_manifest(...)`.
- **Failure Knowledge:** Record verified defects and prevention rules using `failure-knowledge/templates/`.
- **Branching & PRs:** See [`BRANCHING_STRATEGY.md`](../governance/BRANCHING_STRATEGY.md) and [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
