# AMDE V7.5 / AIM ULTRA — Draft Public Release Notes (NOT PUBLISHED — `NO_GO`)

> **Status Notice:** These notes are an **internal draft** for the `amde/v7.5-foundation` internal research candidate. **No public release, tag, PyPI publish, or merge has been executed.** Public release remains gated on external `QUAL-003 (Q-10)` replication, CI release-gate updates, and explicit owner approval.

## Highlights (Verified Scope Only)
- **Dedicated SLM Removed From Active Product (`ADR-2026-12-24`):**
  - Dedicated internally trained SLM (`Qwen3-1.7B` / `Qwen2.5-Coder` Kaggle R8/R9) is permanently `DEPRECATED_BY_PRODUCT_DECISION` and isolated under `research/slm_deprecated/` with SHA-256 verification.
  - Core AIM ULTRA runs completely offline without `torch`, `transformers`, `peft`, `bitsandbytes`, `safetensors`, GPUs, model weights, agents, or network access.
- **Measured Startup & Retrieval Optimization:**
  - Lazy heavy imports in `src/amde/aim_ultra/cli.py` cut `cli_import` from `3,662.79 ms` (`122.96 MiB` RSS) to **`388.15 ms` (`27.31 MiB` RSS)** (**9.44x faster, -77.8% RSS**).
  - Vectorized BLAS cosine matvec + top-k serialization in `src/amde/aim_ultra/memory_index.py` cut `500`-doc hybrid queries from `41.24 ms` median (`p95 50.60 ms`) to **`8.05 ms` median (`p95 11.87 ms`)** (**5.12x faster**, bit-identical top-5 scores).
- **Provider-Neutral AMF Runtime Integration (`src/amde/aim_ultra/amf/runtime_adapter.py`):**
  - Generic advisory-only wrapper for optional external predictors with immutable hash binding, non-verifier authority (`LLM_ADAPTER` / `PROPOSER`), duplicate-key rejection, `FailureAtlas` attribution, and slot rollback (`BASE_MODEL_CANDIDATES = ()`).
- **Hardened Transfer & Cross-OS Manifest Tooling:**
  - `scripts/aim_ultra/rclone_safe_transfer.py` hardened against timeout/OSError crashes, flag injection, path traversal, non-hex hashes, and silent overwrites (`--immutable`).
  - `scripts/aim_ultra/verify_research_manifest.py` supports read-only cross-OS Windows `.git` worktree pointer translation on WSL2/POSIX while keeping `verify_v7_5_provenance.py` and strict V7.1.1 detection unweakened.
- **Provenance-Safe Branding & Native Rust Foundation:**
  - Protected V7.1.1 `SHA256SUMS.txt` byte-identical (`aedc09d1...`, `1,269/1,274` untouched, `5` explicit deltas).
  - `manylinux2014_x86_64` AVX2+FMA wheel (`43b173fd...`) and WSL2 `2 GiB cgroup v2` zero-swap pass (`1,001.711 MiB`, `oom_kill=0`).

## Known Limitations
- External `QUAL-003 (Q-10)` independent host/operator replay is pending.
- `amde.v6` remains retained (`24` active external callers); `VCFE-003` remains `EXPERIMENTAL`.
- `pyproject.toml` version remains `7.1.1` until `RELEASE_GO`.
