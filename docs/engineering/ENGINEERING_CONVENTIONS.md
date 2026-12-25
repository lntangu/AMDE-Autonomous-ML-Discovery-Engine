# AMDE V8 Engineering Conventions

These conventions reflect enforced CI gates and verified engineering lessons in this repository:

- **Python lint:** `ruff check src tests --select F,B,E9` (zero findings required in CI).
- **Rust quality:** `cargo fmt --manifest-path rust/amde_v75_core/Cargo.toml -- --check` and `cargo test --locked`.
- **Zero eager heavy ML imports:** Importing `amde_v75` or `amde_v8` must not import `numpy`, `sklearn`, `torch`, `lightgbm`, or `scipy` (verified on every CI cell).
- **Numerical parity (`PR-029` / `DEF-V75-005`):** Use explicit left-to-right `_seq_sum()` for parity-critical fp64 reductions across Python 3.10/3.12/3.14 and Rust; never rely on builtin `sum()` where bitwise parity is required.
- **Cross-platform resources:** Never import POSIX-only `resource` unconditionally; use `ResourceControllerV2` (`src/amde_v75/resources.py`) and report `memory_limit_enforced` truthfully.
- **Symlink safety:** Check `Path.is_symlink()` **before** `Path.resolve()`.
- **Clean-venv independence:** Never assume repository `evidence/` or `vendor/` sits inside `site-packages`.
- **Governance validation:** Run `python scripts/validate_governance.py --repo-root .` on every PR.
