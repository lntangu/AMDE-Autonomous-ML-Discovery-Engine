# `docs/product/` — AMDE V8 Product Specification & Release Readiness

Canonical product-level documentation aligned with `amde-automl==8.0.1` (GitHub Release `v8.0.1`) and current repository state.

## Documents in This Directory

- [`AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md`](AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) — Single source of truth: identity, three editions (`CLASSIC`, `AIM Standalone`, `FULL`), architecture, live `39`-capability maturity registry, doc dependency map, platform limits, and V8.1/V9 boundaries.
- [`PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md`](PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md) — Complete PyPI packaging audit (`amde-automl` vs V7.1.1-only `amde-v7-native`), immutable `v8.0.1` artifact verification, TestPyPI/PyPI OIDC Trusted Publishing workflow, and owner approval gate.
- [`INTERNAL_ACCEPTANCE_REPORT.md`](INTERNAL_ACCEPTANCE_REPORT.md) — Live isolated-environment acceptance matrix executed against the `v8.0.1` wheel across editions, CLI, persistence, replay, offline/path-with-spaces, and uninstall/reinstall.
- [`EXTERNAL_BETA_READINESS_PACKAGE.md`](EXTERNAL_BETA_READINESS_PACKAGE.md) — Prepared (not launched) external beta onboarding, system requirements, lightweight examples, bug-triage matrix, known issues, and privacy/data-handling notice.
