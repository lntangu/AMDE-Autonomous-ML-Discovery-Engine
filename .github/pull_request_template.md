## Summary
<!-- Briefly describe what changed and why. -->

## Scope & Subsystem
- [ ] Core Tabular AutoML (`src/amde/`)
- [ ] AIM ULTRA (`src/amde/aim_ultra/`)
- [ ] Native Rust / C99 (`rust/`, `src/amde/v6/_native/`)
- [ ] CI / Workflows / Release tooling (`.github/`, `scripts/`)
- [ ] Documentation / Governance

## Mandatory Safety & Integrity Checklist
- [ ] Protected root `SHA256SUMS.txt` (`v7.1.1`) was **not** weakened or overwritten.
- [ ] Provenance check passes (`python scripts/aim_ultra/verify_v7_5_provenance.py --json` or `scripts/verify_manifest.py`).
- [ ] No dedicated SLM code, weights, auto-downloads, or `torch`/`peft`/`bitsandbytes` core deps reintroduced (`DEPRECATED_BY_PRODUCT_DECISION`).
- [ ] Core imports and CLI work offline without GPU, LLM, or network.
- [ ] No secrets, credentials, personal data, caches, or build artifacts committed.
- [ ] Status/qualification claims are honest (never substitute local or GitHub-hosted runs for independent third-party `Q-10` operator replay).

## Test Evidence
<!-- Paste exact commands, environments, pass/fail/skip counts, and exit codes. -->
