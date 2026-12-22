# AMDE AIM ULTRA — Architecture Consolidation Plan & Permanent Policy

## Permanent 10-Step Consolidation Protocol (V7.5, V8 & Future Releases)
1. Identify all implementations via AST and call-graph inspection.
2. Compare runtime behavior, durability, security, and error contracts.
3. Designate one canonical implementation.
4. Inventory all edge-case behaviors that must be preserved.
5. Author an incremental migration plan with compatibility adapters.
6. Update all active callers atomically.
7. Add AST dependency-graph + behavioral regression tests.
8. Measure matched-hardware performance, startup latency, and peak memory.
9. Mark superseded paths `DEPRECATED` (zero own state).
10. Remove deprecated paths only after proving zero active callers and manifest/provenance migration.

## Executed Consolidations (Verified in Isolated Worktree)
- **C1 (Canonical Integrity Primitives) — COMPLETE:** Promoted `GENESIS_HASH`, `WINDOWS_RESERVED_NAMES`, and `validate_safe_relpath` from legacy `evidence.py` into stdlib-only `contracts.py`; removed duplicate `_WINDOWS_RESERVED` in `cli.py`; redirected `ledger_wal.py`, `cas_cache.py`, `providers/kaggle.py`, `cli.py`; preserved aliases in `evidence.py`. Verified by `test_architectural_consolidation.py`.
- **C2 (Resource Governance Circular Dependency) — COMPLETE:** Moved `THREAD_LIMIT_ENV_VARS`, `scrub_environment`, `HostResourceState`, `probe_host_resources`, `sample_process_memory_mib`, `ResourceUsageTotals` from `resources.py` into canonical `resource_v2.py`; reduced `resources.py` (`236` LOC removed) to pure re-exports + delegating `CentralResourceController` facade; redirected `cli.py`, `isolation.py`, `amf/benchmark.py`, `vcfe_v3/ipc_v4.py`. Zero circular edges verified by AST (`test_architectural_consolidation.py` & `test_resource_consolidation.py`).

## Planned Incremental Consolidations (V7.5 → V8)

| ID | Target | Migration Scope | Risk | Target |
| :--- | :--- | :--- | :--- | :---: |
| **C3** | Legacy `ValidatedChallengerEnv` & `TypedDseEngine` in `discovery_loop.py` | Migrate remaining unit-test references to canonical `DiverseChallengerEnv` & `CompositionalDseEngine`; deprecate/remove legacy classes. | Low | V7.5 |
| **C4** | Decouple `ArtifactStore` & `ReplayManifest` from `evidence.py` | Extract into `src/amde/aim_ultra/artifacts.py` backed by `contracts.py` & `WalEventLedger`; keep `evidence.py` strictly for frozen VCFE v1/v2 replay. | Low–Med | V7.5 |
| **C5** | Unify Rust Native Bridge (`amde_algir` + `amde_egraph` via `amde_py`) | Build & install `_amde_v7_native` into `.venv-aim-ultra`; wire `amde_egraph` behind `ir.py:egraph_canonicalize_program` with differential parity (`max_abs_err <= 1e-12`). | Medium | V7.5 |
| **C6** | Register `amde-ultra` CLI & Deprecate V6/V7 CLIs | Add `amde-ultra = "amde.aim_ultra.cli:main"` to `pyproject.toml` on separate V7.5 branch (preserving V7.1.1 `SHA256SUMS.txt`). | Low | V7.5 |
| **C7** | Unified `ArchiveContract` over `ContinualKnowledgeStore` | Consolidate QD/Pareto archive interface for V8 operators; do not inherit the 6 fragmented V7.1.1 archives. | Medium | V8 |
| **C8** | Archive VCFE v1/v2 & `vcfe_v3` Iter #1–#3 | Move superseded VCFE iterations to `research/archive/` only after V8 manifest migration. | Low | V8 |
