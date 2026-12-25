# AMDE V8 Content Duplication & Clutter Report

- **Generated (UTC):** `2026-12-25T10:03:42Z`
- **Total tracked files hashed (SHA-256):** `252`
- **Exact-content duplicate groups:** `0`
- **Nested repositories / extra worktrees:** `0` nested, `1` worktree (`<UNIFIED_REPO_ROOT>`)
- **Tracked archive/binary files (`.zip`/`.bundle`/`.whl`):** `0`
- **Source code deleted:** `0` (no unreferenced source files deleted blindly)

Zero byte-identical duplicate files exist across the integrated repository tree.

## Clutter Resolved in Phase B/D/G
- Removed legacy unstructured `docs/adr/`, `docs/audit/`, and `docs/v8/` directories after `git mv` of all 25 files.
- Replaced `25` non-portable `file://<UNIFIED_REPO_ROOT>/...` links with portable relative links (`0` remaining in `docs/` & `README.md`).
- Fixed `1` sibling link (`V8_SLICE1_SLICE2_AUDIT.md`) and `8` `failure-knowledge/` document links after moving docs.
- Left ignored local caches (`.pytest_cache/`, `.ruff_cache/`, `build/`, `rust/.../target/`, `*.egg-info/`) out of Git cleanly.
