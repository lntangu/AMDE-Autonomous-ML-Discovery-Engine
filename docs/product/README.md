# `docs/product/` — AMDE V8 Product Specification & Release Readiness

Canonical product-level documentation aligned with `amde-automl==8.0.1` (GitHub Release `v8.0.1`) and current repository state.

## Documents in This Directory

- [`RELEASE_STATUS.md`](RELEASE_STATUS.md) — **Single source of truth** for live PyPI (`8.0.1`), TestPyPI (`8.0.1`), GitHub Release (`v8.0.1`), provenance, and maturity status.
- [`AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md`](AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md) — Source-verified audit of built-in algorithms, optional externals, ANMC JSON meta-trees, Arena-only `TabPFN`, quarantined `TabICL`, and neural providers.
- [`AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md`](AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) — Product identity, three editions (`CLASSIC`, `AIM Standalone`, `FULL`), architecture, live `39`-capability maturity registry, doc dependency map, platform limits, and V8.1/V9 boundaries.
- [`PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md`](PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md) — Live PyPI/TestPyPI `8.0.1` publication record, PEP 740 attestations, `amde-v7-native` separation, and `V8.0.2` long-description patch candidate note (not published).
- [`INTERNAL_ACCEPTANCE_REPORT.md`](INTERNAL_ACCEPTANCE_REPORT.md) — Live isolated-environment acceptance matrix executed against the `v8.0.1` wheel across editions, CLI, persistence, replay, offline/path-with-spaces, and uninstall/reinstall.
- [`EXTERNAL_BETA_READINESS_PACKAGE.md`](EXTERNAL_BETA_READINESS_PACKAGE.md) — Prepared (not launched) external beta onboarding, system requirements, lightweight examples, bug-triage matrix, known issues, and privacy/data-handling notice.
