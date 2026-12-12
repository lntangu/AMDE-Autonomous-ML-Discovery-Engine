# AMDE 7.0 Alpha Packaging and Native Distribution Strategy

**Applies to:** `7.0.0a1` on `fix/amde-v7-alpha-redteam`.

## Python distribution (`amde-automl`)

- Build backend: setuptools (`pyproject.toml` + `setup.py`).
- Version: `7.0.0a1` in `pyproject.toml`, `amde.__version__`, and `amde.v7.__version__`.
- Classifier: `Development Status :: 3 - Alpha`.
- Console scripts: `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`.
- Default configuration is shipped inside the wheel/sdist as
  `amde/data/default.json` and `amde/data/resource_policy.json`. `load_config()`
  and `ResourcePolicy.load()` fall back to those packaged resources when a
  project checkout does not provide `config/*.json`.
- `config/default.json` and `config/resource_policy.json` remain the canonical
  editable-checkout copies. `tests/unit/test_v7_discovery_and_packaging.py`
  asserts the packaged copies stay byte-identical to the checkout copies.

### Wheel contents and native acceleration

The default `amde-automl` wheel is Python-first:

- It contains all pure-Python `amde`, `amde.v6`, and `amde.v7` modules.
- It optionally contains the portable C99 V6 kernel
  (`amde.v6._algir_native` / `_algir_core`) when a local compiler is available.
- It deliberately does **not** bundle `_amde_v7_native`. The Rust extension is
  distributed as a separate platform wheel (below) so that a missing compiler
  never silently masquerades as a tested native build.
- All V7 code paths retain a documented Python fallback when
  `NATIVE_AVAILABLE` is false.

### Sdist contents

`MANIFEST.in` grafts `rust/`, `config/`, and `setup.py` into the sdist. A source
archive therefore contains everything needed to:

1. build the Python wheel (`python -m build`), and
2. build the native extension from `rust/` without cloning the repository.

## Native extension (`amde-v7-native`)

- Build backend: maturin (`rust/crates/amde_py/pyproject.toml`), PyO3 bindings,
  module name `_amde_v7_native`.
- Published native wheel version: `7.0.0a1` (aligned with the Python alpha).
- Internal Cargo workspace version (`rust/Cargo.toml`) remains `0.7.0-dev`.
  This is the internal crate/build ABI version and is intentionally not mass
  rewritten; the wheel version is controlled by the native `pyproject.toml`.
- Reproducible build command from a clean checkout:

  ```bash
  cd rust
  cargo build --release -p amde_py
  # or, when maturin is available:
  maturin build --release -m crates/amde_py/Cargo.toml
  ```

- CI (`.github/workflows/v7-rust-acr.yml`) builds the native wheel on Linux,
  Windows, and macOS, installs it, and asserts `NATIVE_AVAILABLE is True`
  before running every `tests.unit.test_v7_*` module. The Python-fallback CI
  job is explicitly identified and is never treated as native validation.
- `rust/` is included in the sdist, so downstream users can rebuild the native
  wheel from the source archive.

## Release-branch policy

- V7 alpha work belongs on a dedicated V7 branch (for example
  `release/amde-v7-alpha`), never on the V6 stable branch
  `release-amde-automl`.
- The V6 tag `v6.0.0` and branch `release-amde-automl` are immutable for this
  remediation.
- No tag, push, PyPI upload, PR merge, or deployment is performed by this
  remediation worktree without separate explicit approval.
