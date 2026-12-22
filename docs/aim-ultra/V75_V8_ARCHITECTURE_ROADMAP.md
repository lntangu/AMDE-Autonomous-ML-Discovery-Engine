# AMDE AIM ULTRA — V7.5 & V8 Architecture Roadmap and Inheritance Analysis

**Status:** Authoritative Engineering & Research Roadmap  
**Baseline:** `aim-ultra/gemini-m6-recovery` (`HEAD` `edcc83896cc93dcf67ee423bc4500cbbe020c9d0`)  
**Current AIM ULTRA Maturity:** Implementation `90.92%` (`[89.30%, 92.49%]`), Verification & Qualification `58.82%` (`[54.45%, 64.98%]`) across `N=44` active capabilities (`4` deprecated excluded; `5` V8-only proposals tracked separately).

## 1. V7.5 Readiness & Remaining Consolidation Gates (Pre-V8 Stabilization)

Before opening V8 development, V7.5 must close the remaining software consolidations (C3–C6) and external qualification blockers:

1. **Software Consolidations (C3–C6):**
   - **C3 (`discovery_loop.py`):** Retire legacy pre-unified discovery wrappers so `UnifiedDiscoveryEngine` is the sole loop orchestrator.
   - **C4 (`evidence.py`):** Extract `ArtifactStore` and `ReplayManifest` out of deprecated `evidence.py` into dedicated persistence modules and deprecate `AppendOnlyEventLedger` writes cleanly.
   - **C5 (`SUB-003` Native Substrate):** Build and ship prebuilt `_amde_v7_native` (`amde_algir`, `amde_acr`, `amde_egraph`) wheels for Windows/Linux Python 3.12 so `SUB-003` upgrades from `INTEGRATED` (fallback) to `VERIFIED` (`rust_native`).
   - **C6 (`UX-001` CLI Packaging):** Register `aim-ultra` console entrypoint in `pyproject.toml` during M7 release convergence.
2. **External Qualification Gates (`QUAL-001`..`QUAL-003`):**
   - **Track B (`QUAL-002`):** Execute `run_full_qualification.py --track-b-worker` inside an unrestricted Linux/WSL2 `2 GiB cgroup v2` (`memory.swap.max=0`) shell to unlock `SOFTWARE_GO`.
   - **Track A (`QUAL-001`):** Execute `kaggle_train_pipeline.py` on live `2x NVIDIA T4 (sm_75)` with `REAL_OPEN_WEIGHT` models (strictly never substituting local Quadro P2000 `sm_61`) to upgrade `STR-001`, `AMF-003`, `MM-001..003` from `TESTED (FIXTURE_SIMULATED)` to `VERIFIED`/`QUALIFIED`.
   - **Independent Replication (`QUAL-003` / `Q-10`):** Run external host/operator replay against `ReplayManifest` to unlock `QUALIFICATION_GO`.

## 2. Mandatory V8 Inheritance & Performance Analysis (Scenarios A vs. B vs. C)

### Comparative Scenario Evaluation

| Dimension | Scenario A: Clean-Slate V8 Rebuild | Scenario B: Monolithic V7.1.1 + AIM ULTRA Carry-Over | Scenario C: Selective Canonical Inheritance (Recommended) |
| :--- | :--- | :--- | :--- |
| **Engineering Cost & Risk** | Very High — re-implements 32 locally verified safety/WAL/verification subsystems; high regression risk on crash-safety & holdout isolation. | Low upfront, High long-term drag — carries `amde.runtime.amde2` (`taskkill` hang), legacy facades (`resources.py`, `evidence.py`), and archived `vcfe`/`vcfe_v2` dead weight. | **Optimal** — inherits the 10 hardened canonical AIM ULTRA services directly while pruning legacy V7.1.1 runtime/facades. |
| **Runtime & Memory Overhead (Measured vs. Hypothesis)** | *Hypothesis:* Slightly lower import footprint initially, but loses proven `WalEventLedger` & `CompiledNumpyAlgIR` optimizations until rebuilt. | *Measured:* Zero-eager-`torch` spine holds, but legacy `amde2` subprocess teardown hangs on Windows sandbox (`>90s`) and duplicate legacy modules bloat maintenance. | **Measured baseline:** Zero-eager-`torch` import, sub-ms AlgIR compiled execution, durable WAL ledger; *Hypothesis:* `15–25%` lower maintenance surface & zero legacy hang paths after pruning deprecated layers. |
| **Scientific & Trust Continuity** | Breaks hash-chain & `ReplayManifest` continuity with M1–M6 evidence. | Preserves continuity but mixes deprecated and canonical authorities. | **Preserves full cryptographic provenance** (`CORE-001`, `EVD-002`, `VER-001`, `SECS-001`) with a clean zero-cycle DAG. |

**Decision:** **Adopt Scenario C (Selective Canonical Inheritance).**

### Per-Subsystem V8 Inheritance Matrix

| Subsystem / Module | Cap ID(s) | V8 Classification | Rationale & Required Action |
| :--- | :--- | :--- | :--- |
| `contracts.py`, `verify_research_manifest.py` | `CORE-001`, `GOV-001` | `INHERIT_AS_IS` | Zero-cycle leaf integrity primitives & dual-domain manifest discipline. |
| `resource_v2.py` | `RES-002` | `INHERIT_AS_IS` | Canonical resource controller; extend with multi-node GPU telemetry in V8. |
| `ledger_wal.py`, `cas_cache.py`, `failure_atlas.py` | `EVD-002`, `CAS-001`, `FA-001` | `INHERIT_AS_IS` | Crash-safe WAL persistence, holdout-safe CAS, negative-evidence atlas. |
| `verification.py`, `experiments.py` | `VER-001`, `EXP-001` | `INHERIT_AS_IS` | Independent verifier trust boundary & preregistered statistical rigor. |
| `interfaces.py` (SECS), `scheduler.py` | `SECS-001`, `SCH-001` | `INHERIT_AS_IS` | Pre-mutation WAL commit + atomic rollback & DAG job scheduling. |
| `ir.py`, `v6/egraph.py`, `rust/crates/*` | `SUB-001..004` | `INHERIT_AFTER_REFACTOR` | Ship prebuilt Rust PyO3 wheels (C5) and generalize grammar toward `V8-CPS-GENERAL`. |
| `discovery_loop.py`, `alg_portfolio.py`, `portfolio_tracks.py`, `challenger.py`, `dse_engine.py`, `world_model.py` | `DISC-001`, `ALG-002`, `PORT-001..005`, `CHAL-001`, `DSE-001`, `WM-001` | `INHERIT_AFTER_REFACTOR` | Complete C3 cleanup; extend challengers to real software/ML tasks (`V8-CHAL-REALWORLD`). |
| `memory.py` (`ContinualKnowledgeStore`) | `MEM-001` | `INHERIT_AFTER_REFACTOR` | Add semantic vector & procedural program retrieval (`V8-MEM-SEMANTIC`). |
| `isolation.py`, `vcfe_v3/ipc_v4.py` | `ISO-001` | `MERGE` | Unify subprocess isolation & HMAC IPC into one shared sandbox service; add container/microVM backend for untrusted V8 code execution. |
| `amf/*`, `data.py`, `corpus.py`, `strategic.py` | `AMF-001..003`, `MM-001..003`, `DATA-001..002`, `STR-001` | `BLOCKED` (for V8 promotion until `QUAL-001`) | Codebase ready; requires live `2x T4 sm_75` + `REAL_OPEN_WEIGHT` qualification before serving as V8 autonomous executor (`V8-AGENT-EXEC`). |
| `providers/kaggle.py`, `providers/base.py` | `KAG-001`, `EXT-001` | `INHERIT_AFTER_REFACTOR` | Add concrete HF, OpenML, GitHub, and MCP connectors behind `ExternalProviderAdapter`. |
| `cli.py` | `UX-001` | `INHERIT_AFTER_REFACTOR` | Package console entrypoint (C6) and back `V8-OBS-WEB` read-only observability UI. |
| `vcfe_v3/*_v4.py` | `VCFE-003` | `RESEARCH_FIRST` | Experimental Iter #4 (`fc_ni=0/36`, `ECA 0.6111–0.6736`); requires VM-level isolation & `Q-10` before platform promotion. |
| `src/amde/{engine,wrapper,strategy,search}` | `ALG-001` | `INHERIT_AS_IS` (Optional Tabular Plugin) | Keep V7.1.1 Tabular AutoML as a clean, isolated domain plugin rather than core runtime. |
| `src/amde/runtime/amde2`, `resources.py`, `evidence.py` (legacy ledger), `vcfe/`, `vcfe_v2/` | `RES-001`, `EVD-001`, `VCFE-001`, `VCFE-002` | `DEPRECATE` | Retire in V8 (fixes Windows `taskkill` no-timeout hang by removing `amde.runtime.job` from active V8 runtime). |

## 3. V8 Target Platform Architecture (5 Proposed V8-Only Capabilities)

1. **`V8-MEM-SEMANTIC`:** Hybrid SQLite WAL + vector/procedural program index over `MEM-001` with strict holdout exclusion.
2. **`V8-CHAL-REALWORLD`:** Real repository, benchmark, and ML-engineering challenger environments with deterministic container snapshots.
3. **`V8-AGENT-EXEC`:** Parallel read-only research subagents feeding a single authoritative repository-writing executor strictly gated by `SECS-001` and `VER-001`.
4. **`V8-CPS-GENERAL`:** Generalized compositional program synthesis extending beyond AlgIR v2's 23 numerical ops to typed Python/Rust algorithmic kernels.
5. **`V8-OBS-WEB`:** Read-only live observability dashboard projecting `WalEventLedger`, `FailureAtlas`, `ModelRegistry`, and `ResourceControllerV2` telemetry.
