# AMDE AIM ULTRA — Capability & Service Dependency Graph

**Status:** Post-Consolidation (C1 + C2 + C3 + C4) Zero-Cycle Authoritative Graph  
**Baseline:** `aim-ultra/gemini-m6-recovery` (`HEAD` `edcc83896cc93dcf67ee423bc4500cbbe020c9d0`)  
**Scope:** 10 Canonical Services covering all 44 active AIM ULTRA capabilities (4 deprecated facades/archives excluded from active execution graph; 5 V8-only proposals separated into Layer 6).

## 1. Layered Architectural DAG (Post-C1, C2, C3 & C4 — Zero Circular Dependencies)

```mermaid
graph TD
    subgraph L0["Layer 0 — Leaf Integrity & Contracts (Zero Internal Deps)"]
        S1["S1: Core Contracts & Integrity<br/>contracts.py (CORE-001, GOV-001)"]
    end

    subgraph L1["Layer 1 — Canonical Resource & Durable Persistence"]
        S2["S2: Resource Governance<br/>resource_v2.py (RES-002)"]
        S3["S3: Durable Persistence, Artifacts & Ledger<br/>ledger_wal.py, artifacts.py, cas_cache.py, failure_atlas.py<br/>(EVD-002, CAS-001, FA-001)"]
        S4["S4: OS Isolation & Subprocess IPC<br/>isolation.py, vcfe_v3/ipc_v4.py (ISO-001)"]
    end

    subgraph L2["Layer 2 — Discovery Substrate & Data Governance"]
        S5["S5: Discovery Substrate & Native Bridge<br/>ir.py, v6/egraph.py, v7/native.py, rust/crates/*<br/>(SUB-001..004)"]
        S6["S6: Data & Corpus Governance<br/>data.py, corpus.py (DATA-001, DATA-002)"]
    end

    subgraph L3["Layer 3 — Verification Authority, Memory & Model Foundry"]
        S7["S7: Independent Verification & Statistics<br/>verification.py, experiments.py (VER-001, EXP-001)"]
        S8["S8: Continual Memory & World Model<br/>memory.py, world_model.py (MEM-001, WM-001)"]
        S9["S9: AMDE Model Foundry (AMF)<br/>amf/{registry,lifecycle,portfolio,benchmark,training,optimization,ingestion}.py<br/>(AMF-001..003, MM-001..003)"]
    end

    subgraph L4["Layer 4 — Discovery Orchestration, Self-Evolution & Strategic Agents"]
        S10["S10: Unified Discovery, SECS & Control Plane<br/>discovery_loop.py, alg_portfolio.py, portfolio_tracks.py,<br/>challenger.py, dse_engine.py, interfaces.py (SECS-001),<br/>strategic.py (STR-001), scheduler.py (SCH-001), cli.py (UX-001)"]
    end

    subgraph L5["Layer 5 — External Providers, Experimental & Qualification Harnesses"]
        EXT["External Providers<br/>providers/kaggle.py (KAG-001), providers/connectors.py (EXT-001)"]
        VCFE["VCFE v3 Experimental<br/>vcfe_v3/*_v4.py (VCFE-003)"]
        QUAL["M6 Qualification & Ops<br/>run_full_qualification.py, amf/ingestion.py, quota_ops/<br/>(QUAL-001..003, OPS-001)"]
    end

    subgraph LEG["Protected V7.1.1 Baseline (Read-Only Sibling)"]
        V7["V7.1.1 Tabular AutoML Core<br/>src/amde/{engine,wrapper,strategy,search} (ALG-001)"]
    end

    S2 --> S1
    S3 --> S1
    S4 --> S1
    S4 --> S2
    S5 --> S1
    S6 --> S1
    S6 --> S3
    S7 --> S1
    S7 --> S5
    S8 --> S1
    S8 --> S3
    S9 --> S1
    S9 --> S2
    S9 --> S3
    S9 --> S6
    S10 --> S1
    S10 --> S2
    S10 --> S3
    S10 --> S4
    S10 --> S5
    S10 --> S6
    S10 --> S7
    S10 --> S8
    S10 --> S9
    EXT --> S1
    EXT --> S2
    VCFE --> S4
    QUAL --> S10
    QUAL --> EXT
    QUAL --> V7
```

## 2. Cycles Eliminated by Consolidations C1 & C2

| Prior Coupling / Cycle | Resolution Applied | Verification Evidence |
| :--- | :--- | :--- |
| `resource_v2.py` <-> `resources.py` bidirectional import | **C2:** Moved `THREAD_LIMIT_ENV_VARS`, `scrub_environment`, `HostResourceState`, `probe_host_resources`, `sample_process_memory_mib`, `ResourceUsageTotals` into `resource_v2.py`; `resources.py` reduced to pure one-way delegating facade (`resources -> resource_v2`). | `test_architectural_consolidation.py` verifies `resource_v2` has zero imports from `resources` (`36 passed`). |
| Duplicated `WINDOWS_RESERVED_NAMES` & `validate_safe_relpath` across `evidence.py`, `cli.py`, `ledger_wal.py`, `cas_cache.py`, `providers/kaggle.py` | **C1:** Promoted canonical definitions to leaf `contracts.py`; all consumers import from `contracts.py`; `evidence.py` retains backward-compatible re-exports only. | `test_architectural_consolidation.py` verifies identity equivalence & zero duplicate literals. |
| `isolation.py` eager import of `resources.CentralResourceController` | **C2:** Replaced runtime import with `TYPE_CHECKING` guard; runtime uses `resource_v2.scrub_environment`. | Fresh-subprocess zero-eager-`torch` & import-graph tests pass. |

## 3. Enforced Trust & Authority Boundaries

1. **Verifier Isolation (`VER-001` vs. `DISC-001`/`WM-001`/`STR-001`):** Only `IndependentVerificationAuthority` (`AuthorityRole.VERIFIER`) may issue `VERIFIED` verdicts. `CalibratedDiscoveryWorldModel` (`WM-001`) and `MultiRoleStrategicReasoner` (`STR-001`) are strictly advisory and hold zero promotion authority.
2. **Pre-Mutation WAL Atomicity (`SECS-001` & `AMF-002` -> `EVD-002`):** Both `ControlledSelfEvolutionController` and `ModelLifecycleController` synchronously commit decision + rollback snapshot records to `WalEventLedger` (`synchronous=FULL`, `BEGIN IMMEDIATE`) before mutating active configuration or model pointers.
3. **Holdout & Memoization Isolation (`CAS-001` & `MEM-001` -> `DATA-001`):** `BLIND_HOLDOUT` evaluations unconditionally bypass `CAS-001` cache lookups and are excluded from `ContinualKnowledgeStore` ingestion.
4. **Release Baseline Immutability (`GOV-001` vs. `ALG-001`):** Protected V7.1.1 `SHA256SUMS.txt` (`1,274` entries) and `src/amde/{engine,wrapper,runtime,...}` remain strictly untouched; AIM ULTRA evolves exclusively under `src/amde/aim_ultra/`, `scripts/aim_ultra/`, `tests/aim_ultra/`, `docs/aim-ultra/`, and `manifests/research/SHA256SUMS_AIM_ULTRA.txt`.
