# AMDE V8 — Master Product Completion & PyPI Readiness Report

Consolidated engineering handoff for `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (`amde-automl==8.0.1` — **LIVE on PyPI, TestPyPI, and GitHub Releases** as of `2026-12-30`). See [`docs/product/RELEASE_STATUS.md`](../docs/product/RELEASE_STATUS.md) and [`docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md).

- **Base `main` SHA (PR #76 merged):** `5bf9efe0e7987055cc875b7fc748ebb0796a71ae` (`18` tracked root files preserved)
- **Implementation branch:** `maintenance/v8.1.0-product-completion`
- **Immutable historical baseline:** `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`, `1,274` entries), tags `v7.1.1`, `v8.0.0`, `v8.0.0-track-a-benchmark`, `v8.0.1` untouched.
- **Live PyPI baseline (`2026-12-30`):** `amde-automl==7.1.1`, `amde-v7-native==7.1.1` (V7.1.1-only).

## A. Completed and Verified

- **Single source of truth:** [`docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md`](../docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) generated directly from live `build_default_capability_registry()` (`39` capabilities: `6` `QUALIFIED`, `13` `INTEGRATION_TESTED`, `20` `UNIT_TESTED`).
- **Documentation unification (zero competing trees, `18`-file root preserved):**
  - Vietnamese landing page: [`docs/README_VI.md`](../docs/README_VI.md)
  - API, CLI & env var reference (verified from source): [`docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md`](../docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md)
  - Updated `8.0.1` install guide: [`docs/user-guides/INSTALL_AND_CLI_GUIDE.md`](../docs/user-guides/INSTALL_AND_CLI_GUIDE.md)
  - V7→V8 migration guide: [`docs/user-guides/V7_TO_V8_MIGRATION_GUIDE.md`](../docs/user-guides/V7_TO_V8_MIGRATION_GUIDE.md)
  - Developer guide: [`docs/developer-guides/DEVELOPER_GUIDE.md`](../docs/developer-guides/DEVELOPER_GUIDE.md)
  - Canonical V8 benchmark methodology: [`docs/benchmarks/BENCHMARK_METHODOLOGY_V8.md`](../docs/benchmarks/BENCHMARK_METHODOLOGY_V8.md)
  - Reconciled release policy: [`docs/governance/RELEASE_POLICY.md`](../docs/governance/RELEASE_POLICY.md)
  - Reconciled security & supply-chain report: [`docs/security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md`](../docs/security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md)
  - Updated `README.md` and topical `docs/*/README.md` indexes.
- **Website / PWA alignment:** Updated `web/index.html` and `web/README.md` to lead with **AMDE V8.0.1** (editions, verified wheel URL/SHA-256, honest PyPI `7.1.1` status, Track-A disclosures, V8.1 planned boundary) while preserving the **V7.1.1** compatibility surface (`verify_v7_1_public_surface.py` PASS `34` surfaces; `verify_web_pwa.py` PASS `19` routes HTTP `200`, `293.4 KiB` display bundle).
- **Real immutable `v8.0.1` acceptance matrix:** [`docs/product/INTERNAL_ACCEPTANCE_REPORT.md`](../docs/product/INTERNAL_ACCEPTANCE_REPORT.md) — **`23/23` PASS** across `[v8-classic]`, `[v8-aim]`, `[v8-full]`, `WalEventLedger`, `ArtifactRegistry`, Wine `VERIFIED` (`oof_log_loss=0.054549`) + CLI `replay`, Diabetes `VERIFIED` (`oof_rmse=54.627548`), offline reinstall, path-with-spaces, and clean uninstall; `twine check --strict` PASS; `377` wheel entries, `0` forbidden entries.
- **PyPI readiness audit & OIDC workflow:** [`docs/product/PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md`](../docs/product/PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md) and manual-only SHA-pinned `.github/workflows/publish-v8-pypi.yml` (downloads exact immutable `v8.0.1` GitHub Release assets, verifies checksums + `5/5` Sigstore bundles + `twine check --strict` + clean-venv smoke before OIDC upload; leaves legacy `publish-pypi.yml` untouched).
- **External beta readiness (NOT launched):** [`docs/product/EXTERNAL_BETA_READINESS_PACKAGE.md`](../docs/product/EXTERNAL_BETA_READINESS_PACKAGE.md).

## B. Implemented but Not Fully Qualified

- Optional neural modality providers (`torch`, `transformers`, `torchvision`, `onnxruntime`) — `INTEGRATION_TESTED` without labeled real-world task/WER benchmarks.
- `VOI` meta-learning (`src/amde_v8/voi.py`) — `UNCALIBRATED`.
- `9` modality CPU contracts, N-D out-of-core streaming, symbolic regression, SDK plugins — `UNIT_TESTED` (synthetic/contract scope).
- `AMDE4Engine` wall-clock `time_budget` — `rerun5` nondeterminism (`2/5` exact, `4/5` within 1%).
- `medical_validity_status: NOT_ESTABLISHED`.

## C. Completed Post-PR #77 (`2026-12-30`)

1. **PR #77 merged** into `main` (`17fbb92b6d71e8e704964d4d6afe6efbeb84331a`).
2. **TestPyPI staging upload & verification** via `publish-v8-pypi.yml` (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)) — `success` (`test.pypi.org/project/amde-automl/8.0.1/`).
3. **Production PyPI publication & verification** via `publish-v8-pypi.yml` (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), deployment `8955320101` approved by `lntangu`) — `success` (`pypi.org/project/amde-automl/8.0.1/`, PEP 740 attested, matching exact immutable SHA-256 digests).
4. **Still awaiting separate owner approval:** Launch of external beta programme and any future `8.0.2`/`8.1.0` patch release (e.g., to refresh PyPI's immutable `8.0.1` long description).

## D. Remaining External / Upstream Dependencies

- **Upstream-unfixed optional advisories (`2026-12-29`):** `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`) affect optional `[gbdt]`, `[viz]`, `[anmc-vision]`, `[v7-compat]`, `[all]` (do **not** affect base, `[v8-classic]`, `[v8-aim]`, or core `[v8-full]`).
- **Legacy `amde-v7-native`:** Remains V7.1.1-only; no V8 native wheel exists yet.
- **Unsigned annotated Git tags `v8.0.0`/`v8.0.1`:** Preserved immutably (`5/5` `v8.0.1` release artifacts carry verified keyless Sigstore bundles; `2/2` PyPI artifacts carry PEP 740 attestations).
- **No AMDE-native pretrained tabular foundation model:** Zero bundled deep neural weights (`docs/product/AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md`).

## E. Deferred to V8.1.0 or V9+

- **V8.1.0:** `AMDEClassifier` `roc_auc`/`neg_log_loss` training objectives; opt-in deterministic `max_evals`/time-invariant search; prebuilt `amde-v75-core` abi3 native wheels; aligning `src/amde_v8/profiles.py` metadata with `pyproject.toml`; enforcing signed Git tags (`--require-signed-tag`); regenerating SBOM with `1.3.0` BFS rule (published `v8.0.1` full SBOM omitted `packaging`); bounding `BACKUP_MANIFEST.json` reads in frozen `src/amde/runtime/amde2.py`.
- **V9+:** `SECS` architecture, calibrated VOI meta-learning, distributed multi-node execution backends, labeled multimodal benchmarks, external competition evaluations (kept outside AMDE core).
