# Packaging and CI Unification Report

- Single root package authority: `pyproject.toml` (`amde-automl` `7.1.1`).
- Unified CLIs: `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `amde-ultra`, `aim-ultra`, `amde-v75`, and `amde-v8` (now including `amde-v8 unified-status [--human] [--agkti PATH] [--git-dir PATH]`).
- Optional extras: `v75`, `v8`, `v8-classic`, `v8-aim`, `v8-full`.
- `src/amde_v8/unified_bridge.py` is registered in `PROFILE_FULL` only, keeping `classic` strictly free of AIM/unified-adapter references.
- `src/amde_v75/adapters/aim_ultra_ga.py` resolves Git metadata via `AMDE_AIM_ULTRA_GIT_DIR` or enclosing `.git` (supporting directories and worktree `.git` files) instead of a hardcoded local machine path.
- `.github/workflows/v8-unified-platform.yml` runs Rust `amde_v75_core` fmt + `--locked` tests, `maturin` wheel build, zero-heavy-ML import guard, `ruff check ... --select F,B,E9`, `validate_governance.py --require-failure-records`, and V7.5/V8 pytest across Linux/Windows/macOS alongside `ci.yml` (`12/12`) & `aim-ultra-foundation.yml`.
- `publish-pypi.yml` retains explicit opt-in guard; no PyPI upload or GA tag created.
