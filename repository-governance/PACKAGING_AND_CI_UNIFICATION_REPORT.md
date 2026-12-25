# Packaging and CI Unification Report

- Single root package authority: `pyproject.toml` (`amde-automl` `7.1.1`).
- Added CLIs `amde-v75`, `amde-v8` and optional extras `v75`, `v8`, `v8-classic`, `v8-aim`, `v8-full`.
- Added `.github/workflows/v8-unified-platform.yml` running Rust `amde_v75_core` fmt + `--locked` tests, `maturin` wheel build, zero-heavy-ML import guard, `validate_governance.py --require-failure-records`, and V7.5/V8 pytest across Linux/Windows/macOS alongside existing `ci.yml` & `aim-ultra-foundation.yml`.
- `publish-pypi.yml` retains explicit opt-in guard; no PyPI upload or GA tag created.
