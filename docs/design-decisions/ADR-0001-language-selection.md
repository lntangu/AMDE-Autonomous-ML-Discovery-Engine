# ADR-0001 — Language Selection (Rust + Python + SQL)

- **Status:** `ACCEPTED`
- **Date:** `2026-12-25`
- **Workload:** Lean core runtime, exact IEEE-754 numeric/E-Graph kernel, ML/AutoML adapters, metadata/lineage/audit storage.
- **Decision:** Use exactly **3 languages**:
  1. **Rust (`rust/amde_v75_core`, PyO3 `abi3-py310`):** Memory-safe, zero-`unsafe` numeric VM, E-Graph canonicalizer, strict IEEE-754 `serde_json/float_roundtrip` parser, and SHA-256 helpers.
  2. **Python (`src/amde_v75`, stdlib-first):** Universal runtime orchestration, subprocess/AIM-ULTRA adapter, AGKTI integration, CLI, and lazy Classic AutoML (`numpy`/`scikit-learn` ecosystem advantage).
  3. **SQL (SQLite WAL, `synchronous=FULL`):** Linearizable event ledger, artifact registry, dataset lineage, experiment store.
- **Alternatives rejected:**
  - *Python-only:* ~3–4x slower E-Graph canonicalization; lacks compile-time memory/type enforcement for numeric VM.
  - *Go control plane:* `go` not installed in local host toolchain; adds second native runtime/IPC layer without workload benefit over Python+Rust.
  - *C/C++ kernels:* Higher UB/buffer-overflow risk (`amde-c99-buffer-safety` history) with no benchmark justification over safe Rust.
  - *WASM/WASI:* `wasmtime` not installed locally; deferred until hostile third-party plugin execution is required.
- **Maintenance & cross-platform cost:** One maturin `abi3` wheel covers Python `3.10–3.14`; pure-Python reference fallback keeps core usable when Rust wheel is absent.
