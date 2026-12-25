# AMDE V7.5 Foundation (`7.5.0a1`)

Lean, AGKTI-hardened, CPU-first foundation built for V8 extensibility with read-only AIM ULTRA GA integration.

- **Architecture:** [docs/architecture/V75_ARCHITECTURE.md](../../docs/architecture/V75_ARCHITECTURE.md)
- **ADRs:** `docs/design-decisions/ADR-0001..0004`
- **AGKTI Baseline:** `agkti-eng-pkg/1.0.0` (`5e140af4...`)
- **AIM ULTRA GA Adapter:** pinned read-only to `aim-ultra-ga-20261224` (`8122a33`).
- **Status:** Pre-release foundation (`7.5.0a1`); NOT published to PyPI or replacing `v7.1.1`.

## Quickstart

```bash
pip install --no-build-isolation --no-deps -e .
amde-v75 doctor
amde-v75 info
amde-v75 agkti verify
amde-v75 aim-ultra status
amde-v75 sbom
```

Optional extras: `.[monitoring]` (`psutil`), `.[classic]` (`numpy`, `scikit-learn`), `.[dev]` (`pytest`, `ruff`).
Optional Rust native core (`rust/amde_v75_core`): built via `maturin build --release -m rust/amde_v75_core/Cargo.toml`.
- **Documentation Hub:** [docs/README.md](../../docs/README.md) (17 topical categories; legacy paths mapped in [docs/PATH_MIGRATION_MAP.md](../../docs/PATH_MIGRATION_MAP.md))
