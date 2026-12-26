# AMDE V8 — Architecture Specification, Dependency & Risk Review

> **Historical Baseline Spec (v8/main):** Preserved for provenance. Current unified post-PR#46 architecture lives in [AMDE_V8_FULL_TARGET_ARCHITECTURE.md](AMDE_V8_FULL_TARGET_ARCHITECTURE.md) and [UNIFIED_PLATFORM_ARCHITECTURE.md](UNIFIED_PLATFORM_ARCHITECTURE.md).

**Date:** `2026-12-25`
**Workspace:** `<UNIFIED_REPO_ROOT>` (branch `v8/main`)
**Frozen Base:** `v7.5.0-foundation-freeze` (`980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`, code `3c34c55`, CI `51732228488` `5/5` PASS)
**AGKTI Engineering Memory:** `agkti-eng-pkg/1.1.0` (`fed02a4`, exported cleanly from `ee6462b`, `package_sha256: 05c6ba992f09c2d6989cefe3f68eb946af195ac1ad5c8969b2f1c1db55ba2a88`)
**AIM ULTRA GA (Read-Only):** `aim-ultra-ga-20261224` (`8122a33`)

> **Core rule:** V8 extends the frozen V7.5 foundation via `src/amde_v8/` without modifying `src/amde_v75/` core contracts, without replacing Classic AutoML with an LLM wrapper, and without turning AIM ULTRA into all of AMDE.

---

## 1. Unresolved Acronym Registry (Zero Invention Policy — Section F3)

| Acronym | Status | Evidence in AGKTI / V7.5 / Upstream `docs/` |
|---|---|---|
| `VCFE` | `UNRESOLVED_SPECIFICATION` | Referenced solely as branch name `research/vcfe-v3-dev-iteration-4` in `AGKTI_MISSION.md:4` & `HISTORICAL_RECOVERY_REPORT.md:33`; no expanded acronym definition verified locally. |
| `DSE` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |
| `SGFTA` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |
| `AACE` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |
| `SG-NNE` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |
| `CE-OCE` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |
| `WS-CPS` | `UNRESOLVED_SPECIFICATION` | Not defined in inspected AGKTI/V7.5/upstream `docs/`. |

None of these names are assumed or implemented until authoritative original specs are retrieved.

---

## 2. Eleven-Subsystem Architecture & Lifecycle Status

| # | Subsystem | Responsibility & Key Contracts | V7.5 Reuse | Current Status |
|---|---|---|---|---|
| 1 | Intelligence Orchestration | Unified discovery workflow routing, budget/resource-aware planning, failure isolation (no unnecessary multi-agent bloat) | `TaskOrchestrator`, `ResourceControllerV2`, `WalEventLedger` | `IMPLEMENTING (Slice 1)` |
| 2 | World Model & System Modeling | Typed schema for dataset/algorithm/runtime/resource/evidence state transitions with validation | `DatasetSpec`, `MemoryReport` | `DESIGNED (Slice 4)` |
| 3 | Value of Information | Measurable expected-gain-per-cost experiment selection policy | `ExperimentStore` | `DESIGNED (Slice 4)` |
| 4 | Algorithm Discovery & Invention | Typed IR search, mutation, composition, E-Graph dedup, held-out generalization, primitive extraction | `IRProgram`, `canonicalize_program`, `step_program`, `_amde_v75_core` | `IMPLEMENTING (Slice 2)` |
| 5 | Program Synthesis | Constraint-aware typed program generation preserving exact `v75-fp64-exact-v1` semantics | `IRNode`, E-Graph | `DESIGNED (Slice 2/4)` |
| 6 | Scientific Discovery Engine | Hypothesis tracking, negative-result retention, reproducible experiment planning, reports | `ExperimentStore`, `ArtifactRegistry` | `DESIGNED (Slice 3)` |
| 7 | Advanced AutoML & Meta-Opt | Multi-objective, resource-aware HPO & pipeline discovery alongside Classic AutoML | `ClassicAutoMLPipeline` | `DESIGNED (Slice 3/4)` |
| 8 | Knowledge Atlas | Product SQLite graph linking algorithms, operators, failure modes, experiments, evidence, primitives | Read-only `AgktiKnowledgeClient` | `IMPLEMENTING (Slice 1)` |
| 9 | Challenger & Independent Verification | Independent replay verification, baseline/margin challenges, bitwise Python/Rust parity, anti-leakage checks | `IndependentVerifier`, `Challenger`, `assert_bitwise_f64_equal` | `IMPLEMENTING (Slice 1)` |
| 10 | Controlled Self-Evolution | Proposal-only bottleneck analysis & candidate diffs gated by independent verification (no unbounded self-mod) | `WalEventLedger`, `AgktiKnowledgeClient` | `DESIGNED (Slice 4)` |
| 11 | Domain Packs & Ecosystem | Versioned `DomainPack` plugins, stable Python API & CLI, reproducible artifacts | `DomainPack`, `BackendCompiler` | `DESIGNED (Slice 3/4)` |

Status vocabulary strictly separates `DESIGNED`, `IMPLEMENTED`, `TESTED`, `VERIFIED`, `QUALIFIED`.

---

## 3. Polyglot & Dependency Review

- **Python (`src/amde_v8/`):** Orchestration, discovery strategies, Atlas queries, Classic AutoML & scientific verification. Zero mandatory LLM or GPU dependencies.
- **Rust (`_amde_v75_core`):** Reused directly from frozen V7.5 (`#![forbid(unsafe_code)]`, `float_roundtrip`, exact binary64, E-Graph canonicalization).
- **SQL (SQLite WAL):** `KnowledgeAtlas`, `ExperimentStore`, `WalEventLedger` (synchronous `FULL`, hash-chained).
- **Go / TypeScript / C++ / WASM:** Deferred until concrete service, UI, or profiler-proven kernel bottlenecks justify added build/maintenance cost.

---

## 4. Risk Review & AGKTI Rules Enforced

- `PR-001`: Explicit context-manager closure for all SQLite connections (`KnowledgeAtlas`, `WalEventLedger`, `ExperimentStore`).
- `PR-003`: Duplicate-group-aware CV splits verified independently inside `ReplayVerifier`.
- `PR-004`: Cache keys bind `(dataset_sha256, metric_id, candidate_id, seed)`.
- `PR-010`: Zero eager `numpy`/`sklearn`/`torch` imports at `amde_v8` startup.
- `PR-012`: Dead `l2_norm` operator prohibited in Slice 2 mutation space.
- `PR-013`: Strict schema-column enforcement at predict time.
- `PR-016`: Bounded timeouts & non-blocking drain for any subprocess execution.
- `PR-019`: `max`/`min` strictly excluded from commutative E-Graph canonicalization.
- `PR-021`: Native core loaded solely via contract-checked `load_verified_native_core()`.
- `PR-022`: Truthful `memory_limit_enforced` reporting propagated into all discovery reports.
- `PR-024`: Exact `float_roundtrip` serialization across Python/Rust boundaries.
- `PR-025` / `PR-027`: Uniform unfused binary64 update semantics & old `(m, v)` observation order.
- `PR-026`: Zero `pickle.load` or `shell=True`; strict JSON/SQLite/CAS persistence only.

---

## 5. Vertical Slice Acceptance Gates

### Slice 1 — Discovery Pipeline
- End-to-end CLI & API: `Knowledge Retrieval → Candidate Generation → Experiment Planning → Execution → Independent Verification → Evidence Recording`.
- Real artifacts stored in `ArtifactRegistry` (CAS) + `ExperimentStore` + `WalEventLedger` + `KnowledgeAtlas`.
- Independent `ReplayVerifier` + `StatisticalChallenger` separate from `DiscoveryStrategy` (no self-approval).
- Failure isolation: a failing candidate does not crash surviving candidates.
- Zero eager heavy-ML imports, deterministic replay, passing unit/integration/security tests + benchmark + AGKTI `9/9` probes.

### Slice 2 — Algorithm Discovery
- Searches typed V7.5 `IRProgram` optimizer updates with E-Graph canonical deduplication (`canonicalize_program`).
- Measures exact dedup count/savings vs raw generated candidates.
- Evaluates on separate **search landscapes** AND **held-out generalization landscapes** (rejects overfitting & non-finite divergence).
- Independently verifies top candidates with **zero-ULP bitwise Python-vs-Rust parity** (`assert_bitwise_f64_equal`).
- Extracts recurring verified IR subtree primitives into `KnowledgeAtlas` with SHA-256 provenance.
