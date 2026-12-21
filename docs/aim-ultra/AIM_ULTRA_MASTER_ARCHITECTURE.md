# AIM ULTRA — Unified Master Architecture & Engineering Blueprint

**Version:** `3.0.0` (Master Universal Platform Blueprint)  
**Date:** 2026-12-21  
**Branch:** `research/aim-ultra-completion`  
**Schema Version:** `4.0.0`  
**Companion Inventory:** [`MASTER_FEATURE_INVENTORY.json`](MASTER_FEATURE_INVENTORY.json) · [`MASTER_FEATURE_INVENTORY.md`](MASTER_FEATURE_INVENTORY.md)  
**Runbooks & Audits:** [`KAGGLE_INTEGRATION_RUNBOOK.md`](KAGGLE_INTEGRATION_RUNBOOK.md) · [`M1_1_FORENSIC_CLOSURE.md`](M1_1_FORENSIC_CLOSURE.md) · [`CGROUP_V2_CAPABILITY_CHECK.md`](CGROUP_V2_CAPABILITY_CHECK.md)

> **Primary Principle:** AIM ULTRA is one coherent, verification-first, evidence-gated Universal AI Discovery & Engineering Platform — not an AutoML wrapper, generic LLM chatbot, agent swarm, model-merge experiment, or unrestricted self-modifier. Architectural completeness does **not** equal implementation completion, and implementation does **not** equal scientific qualification or release readiness.

---

## 1. The 13 Required Architecture & Lifecycle Diagrams

### 1.1 Full System Architecture
```mermaid
flowchart TD
    UI["Control Surface (CLI / API / Optional UI - Read Projection)"]
    STR["Strategic Research Reasoning (Replaceable Roles + NoOp Default)"]
    SECS["Controlled Self-Evolution System (SECS)"]
    VCFE["VCFE (Capability Maps, VoD/EC2, CGCs)"]
    CHAL["Challenger (Valid Unseen Task Environments)"]
    DSE["DSE (Type 1-5 Strict Classifier)"]
    DISC["Universal Discovery Engine & Portfolio (SG-NNE, CE-OCE, WS-CPS, Meta, TTA)"]
    WM["Discovery World Model & Policy/Value (Advisory Only)"]
    SUB["Native Discovery Substrate (AlgIR v2, E-Graph, Rust/C99 Backends)"]
    AMF["AMF Model Foundry & Multi-Model Ecosystem"]
    DATA["Data Engineering & SealedHoldoutVault"]
    EXP["Experimentation & Cluster Statistics"]
    VER["Independent Verification Authority (Protected)"]
    EVD["Evidence Layer (WalEventLedger, ArtifactStore, CAS, FailureAtlas, Memory)"]
    RES["Resource Orchestration (ResourceControllerV2, cgroup v2, Dual-T4)"]
    PROV["Provider Layer (Kaggle CLI/kagglehub + Future Optional Connectors)"]

    UI --> EVD
    UI --> STR
    STR --> SECS
    STR --> VCFE
    STR --> AMF
    SECS --> DSE
    SECS --> DISC
    SECS --> VER
    VCFE --> CHAL
    VCFE --> DSE
    CHAL --> DATA
    DSE --> SUB
    DISC --> SUB
    DISC --> WM
    DISC --> EXP
    WM --> EVD
    AMF --> PROV
    AMF --> RES
    SUB --> VER
    VER --> DATA
    VER --> EVD
    VER --> RES
    EXP --> DATA
    EXP --> EVD
    DISC --> PROV
    PROV --> EVD
    PROV --> RES
```

### 1.2 Subsystem Dependency Graph (Acyclic Core)
```mermaid
flowchart TD
    contracts["contracts.py"]
    resources["resources.py"]
    resource_v2["resource_v2.py"]
    data["data.py"]
    ir["ir.py"]
    isolation["isolation.py"]
    evidence["evidence.py"]
    ledger_wal["ledger_wal.py"]
    cas_cache["cas_cache.py"]
    failure_atlas["failure_atlas.py"]
    verification["verification.py"]
    experiments["experiments.py"]
    memory["memory.py"]
    amf["amf/ (registry, benchmark, optimization, portfolio, lifecycle)"]
    interfaces["interfaces.py"]
    providers["providers/ (base, kaggle)"]
    vcfe_v2["vcfe_v2/ (frozen)"]
    vcfe_v3["vcfe_v3/ (dev-only slice)"]
    workflows["workflows.py"]

    resources --> contracts
    resource_v2 --> contracts
    resource_v2 --> resources
    data --> contracts
    ir --> contracts
    isolation --> contracts
    isolation --> resources
    evidence --> contracts
    ledger_wal --> contracts
    ledger_wal --> evidence
    cas_cache --> contracts
    cas_cache --> evidence
    failure_atlas --> contracts
    failure_atlas --> ledger_wal
    verification --> contracts
    verification --> ir
    verification --> data
    verification --> isolation
    verification --> evidence
    verification --> resources
    experiments --> contracts
    experiments --> data
    experiments --> evidence
    memory --> contracts
    memory --> evidence
    memory --> data
    amf --> contracts
    amf --> ir
    amf --> resources
    amf --> evidence
    interfaces --> contracts
    providers --> contracts
    providers --> ledger_wal
    providers --> resource_v2
    vcfe_v2 --> contracts
    vcfe_v2 --> ir
    vcfe_v2 --> verification
    vcfe_v2 --> evidence
    vcfe_v3 --> contracts
    vcfe_v3 --> ir
    vcfe_v3 --> verification
    vcfe_v3 --> ledger_wal
    vcfe_v3 --> data
    workflows --> ir
    workflows --> data
    workflows --> verification
    workflows --> experiments
    workflows --> memory
    workflows --> amf
```

*Zero circular dependencies.* No module under `src/amde/aim_ultra/` eagerly imports `torch`, `cuda`, `sklearn`, `lightgbm`, `xgboost`, `kaggle`, or `kagglehub`.

### 1.3 Runtime Execution Flow
```mermaid
sequenceDiagram
    participant Caller as "Orchestrator / CLI"
    participant Res as "ResourceControllerV2"
    participant CAS as "ContentAddressedCache"
    participant Iso as "Isolated Worker"
    participant Ver as "Independent Verifier"
    participant WAL as "WalEventLedger + FailureAtlas"

    Caller->>Res: "verify_enforcement() + reserve_threads/VRAM"
    Caller->>CAS: "get_json(CacheKey, mode=explicit ExecutionMode)"
    alt "BLIND_HOLDOUT mode"
        CAS-->>Caller: "CACHE_BYPASSED_BLIND_HOLDOUT (zero reads)"
    else "CACHE_HIT"
        CAS-->>Caller: "value (requires_independent_verification=True)"
    else "CACHE_MISS"
        Caller->>Iso: "Execute candidate (scrubbed env, bounded IPC)"
        Iso-->>Caller: "Result or typed FailureRecord"
    end
    Caller->>Ver: "Independent scalar check (separate from proposer)"
    Ver-->>WAL: "Append verified outcome OR FailureAtlas PENDING_LEDGER -> LINKED"
    WAL-->>Caller: "Committed seq + event_sha256 + EvidencePointer"
```

### 1.4 Strategic Research Reasoning & Multi-Model Flow
```mermaid
flowchart LR
    State["Verified Capability Map + Evidence Summary"]
    Plan["Strategic Planner"]
    Lit["Literature Analyst"]
    Prop["Hypothesis Proposer"]
    ExpD["Experiment Designer"]
    Impl["Implementer (AlgIR / Config)"]
    Critic["Adversarial Critic (Different Family)"]
    Router["AMF Portfolio Router (Local + Optional Bounded API)"]
    Gate["Independent Verification & Stats Gate (Non-LLM)"]

    State --> Plan
    Plan --> Lit
    Plan --> Prop
    Lit --> Prop
    Prop --> ExpD
    ExpD --> Critic
    Critic -->|"Revise"| Prop
    Critic -->|"Ready"| Impl
    Router -.->|"Model Backends"| Plan
    Router -.->|"Model Backends"| Prop
    Router -.->|"Model Backends"| Critic
    Impl --> Gate
    Gate -->|"Consensus != Proof; Ledger Writes"| State
```

### 1.5 Controlled Self-Evolution Lifecycle (SECS — 11 Steps)
```mermaid
stateDiagram-v2
    [*] --> Observe: "1. Verified capability telemetry"
    Observe --> Gap: "2. Identify limitation / CGC"
    Gap --> Propose: "3. Draft SelfEvolutionProposal + hypothesis_id"
    Propose --> Generate: "4. Generate candidate config/code/operator"
    Generate --> StaticCheck: "5. Contract, trust-boundary & static checks"
    StaticCheck --> Rejected: "Violates trust boundary"
    StaticCheck --> Execute: "6. Isolated bounded execution"
    Execute --> IndepVerify: "7. Independent Verification Authority"
    IndepVerify --> Compare: "8. Matched-budget baseline & cluster stats"
    Compare --> Rejected: "No gain / regression"
    Compare --> Experimental: "9a. Retain experimentally"
    Compare --> Promoted: "9b. Promote (PROMOTER role)"
    Rejected --> Persist: "10. Immutable WAL + FailureAtlas"
    Experimental --> Persist
    Promoted --> Persist: "10. Immutable WAL + rollback snapshot"
    Promoted --> Rollback: "11. Regression detected"
    Rollback --> Observe
    Persist --> [*]
```

### 1.6 Model Acquisition & Specialization Lifecycle
```mermaid
flowchart LR
    Disc["Model Discovery"] --> Lic["License & Provenance Gate"]
    Lic -->|"Blocked"| Rej["Archive / Reject"]
    Lic -->|"Eligible"| Acq["Pinned Weight Acquisition + SHA-256"]
    Acq --> Bench["AMDE 7-Task Teacher Benchmark"]
    Bench --> Ready["Phase F Specialization Readiness Gate"]
    Ready -->|"Not Ready"| Hold["Block Training (Infra/Data/License)"]
    Ready -->|"PASS"| Spec["Distill / LoRA / QLoRA / Compatible Merge / MoE"]
    Spec --> Opt["Capability-Preserving Quant/Prune"]
    Opt --> Qual["Sealed AMDE Eval + Calibration + Speed/VRAM"]
    Qual --> Reg["AMF Lifecycle Promotion / Rollback"]
```

### 1.7 AMF Optimization Lifecycle
```mermaid
flowchart TD
    Base["Parent Model + SHA-256"] --> Audit["Measure Required AMDE Capabilities First"]
    Audit --> Order["Interaction-Risk Check (e.g., Prune -> Quantize, QAT/QLoRA)"]
    Order --> Transform["Transform: Quant / Prune / FT / Distill / Runtime"]
    Transform --> Compare["Pre/Post Diff: Success, Calibration, Robustness, Latency, VRAM, Host RAM, Cost"]
    Compare -->|"Drop > max_allowed or Latency Regression"| Roll["Reject & Keep Parent"]
    Compare -->|"Pass Gates"| Child["Register Child ModelCard + Full Lineage"]
```

### 1.8 VCFE & Challenger Interaction Loop
```mermaid
flowchart LR
    Map["Capability Map"] --> VCFE["VCFE v3 (VoD / EC2 / Multi-Cause)"]
    VCFE --> CGC["Capability Gap Certificate"]
    CGC --> DSE["DSE Type 1-5 Decision"]
    CGC --> Chal["Challenger Generator"]
    Chal --> Solv["Reference Solvability & Diversity Audit"]
    Solv -->|"Invalid / Duplicate Formula"| Chal
    Solv -->|"Valid New Mechanism"| Vault["SealedHoldoutVault (Disjoint Split)"]
    Vault --> Eval["Blinded Single-Shot Holdout Eval"]
    Eval --> Map
```

### 1.9 Verification & Authority Separation
```mermaid
flowchart TD
    subgraph Untrusted["Proposal & Generation (Zero Promotion Authority)"]
        LLM["LLM / Strategic Reasoner"]
        Cand["Candidate AlgIR / Search Policy"]
        ChalG["Challenger Generator"]
    end
    subgraph Isolated["Bounded Execution (Scrubbed Env, IPC Cap)"]
        Worker["Subprocess Worker / Kaggle Runner"]
    end
    subgraph Protected["Protected Authority (Immutable Policies)"]
        Cust["SealedHoldoutVault (HOLDOUT_CUSTODIAN)"]
        Indep["Independent Scalar Evaluator & Stats (VERIFIER)"]
        Prom["Promotion Gate & Rollback (PROMOTER)"]
        Ledger["WalEventLedger + Dual-Domain Manifests"]
    end
    LLM --> Cand
    Cand --> Worker
    ChalG --> Cust
    Worker --> Indep
    Cust -->|"Single-Use Quota"| Indep
    Indep --> Ledger
    Indep --> Prom
    Prom --> Ledger
```

### 1.10 Data & Evidence Provenance Chain
```mermaid
flowchart LR
    Src["Raw Source / Generator AST"] --> Gov["License & Governance Record"]
    Gov --> Mat["Materialized Array Fingerprint (dtype/shape/order/bytes)"]
    Mat --> Split["SplitSpec + Leakage Audit (exact/near-dup/group/time/family)"]
    Split --> Seal["SealedHoldoutVault (self-consistent DatasetFingerprint)"]
    Seal --> Run["Execution Backend Record (CPU / gpu_0 / gpu_1 / Kaggle)"]
    Run --> Art["ArtifactStore SHA-256 Blob"]
    Art --> WAL["WalEventLedger (seq, prev_sha256, event_sha256)"]
    WAL --> Rep["Offline Replay + Dual-Domain Manifest (1,274 + N + 2)"]
```

### 1.11 Local & Cloud Resource Orchestration
```mermaid
flowchart TD
    Req["Experiment Execution Request"] --> Router["Execution Backend Negotiator"]
    Router --> LocalCPU["Local CPU (HOST_2GIB_CGROUP / DEV_WORKSTATION)"]
    Router --> LocalGPU["Local GPU (explicit device; P2000 != T4)"]
    Router --> Kaggle["Kaggle Cloud Backend (Opt-In, separate gpu_0 / gpu_1)"]
    LocalCPU --> RC["ResourceControllerV2 (6-Metric Report)"]
    LocalGPU --> RC
    Kaggle --> Probe["Runtime GPU/CUDA/RAM Probe (no VRAM pooling)"]
    Probe --> RC
    RC --> Tel["Telemetry + Cost + Honest enforcement_level"]
```

### 1.12 Kaggle Job & Artifact Lifecycle
```mermaid
stateDiagram-v2
    [*] --> Bundled: "build_kernel_bundle() + SHA-256"
    Bundled --> AuthChecked: "inspect_auth_status() (booleans only)"
    AuthChecked --> Blocked: "Missing auth or allow_mutation=False"
    AuthChecked --> Submitted: "push_kernel(allow_mutation=True, idempotency key)"
    Submitted --> Running: "Provider confirms queued/running"
    Running --> QuotaStopped: "429 / quota / auth failure (no infinite retry)"
    Running --> Failed: "Kernel error / timeout"
    Running --> Complete: "Provider confirms complete"
    Complete --> Downloaded: "download_kernel_outputs()"
    Downloaded --> HashCheck: "Verify SHA-256 manifest"
    HashCheck --> TamperAlert: "Digest mismatch -> reject & FailureAtlas"
    HashCheck --> Logged: "Register verified artifacts in WalEventLedger"
    TamperAlert --> [*]
    Logged --> [*]
```

### 1.13 Model Deployment & Rollback Lifecycle
```mermaid
stateDiagram-v2
    [*] --> Discovered
    Discovered --> Eligible: "License & SHA-256 PASS"
    Eligible --> Evaluated: "AMDE 7-Task Benchmark"
    Evaluated --> Candidate: "Meets Quality Floor"
    Candidate --> Qualified: "Sealed Eval + Replay PASS"
    Qualified --> Active: "PROMOTER Role + Drift Monitor On"
    Active --> Deprecated: "Superseded or Drift Triggered"
    Deprecated --> Qualified: "Instant Rollback to Prior SHA"
    Active --> Qualified: "Emergency Rollback"
    Deprecated --> Archived
    Archived --> [*]
```

---

## 2. Core Subsystem Design Specifications

### 2.1 Multi-Model Specialized Intelligence Ecosystem & Readiness Gate (Phase F -> G)
- **Objective:** Replace single-model reliance with a diverse, AMDE-workload-measured portfolio of teacher models, distilled/LoRA/QLoRA specialists, compatible merges, and hierarchical routers.
- **Architectural rules:**
  - Never merge weights across incompatible architectures.
  - Do not force all skills into one monolith when specialist routing outperforms on quality/VRAM/latency.
  - External APIs remain optional bounded research adapters (disclosed token/USD caps, prompt hashes, zero verifier/holdout/promotion authority, zero hidden benchmark budget advantage).
  - Local open-weight models form the reproducible baseline (sm_75 T4: FP16/INT8/INT4 only — **no native BF16 Tensor Cores**).
- **Mandatory Phase F Readiness Gate (before ANY large-scale training):**
  1. Source-model license approval (`LicensePolicy`).
  2. Weight + tokenizer SHA-256 provenance.
  3. Clean versioned training corpus (`DATA-002`) with zero overlap against sealed/OOD benchmarks.
  4. Verified hardware/cost feasibility (e.g., Kaggle T4 quota confirmed live).
  5. Separate evaluation harness + rollback slot + independent qualification criteria.

### 2.2 Controlled Self-Evolution System (SECS)
- Evolution scope: algorithms, search policies, representations, operators, optimization strategies, task generators, model specializations, resource policies within approved bounds.
- Forbidden scope: modifying verification authority, sealed evaluation sets, qualification thresholds, or trust boundaries.
- Required Phase H upgrade: persist every `SelfEvolutionDecision` synchronously to `WalEventLedger` before mutating active config state (closing the gap vs `G0_FORENSIC_AUDIT.md`).

### 2.3 VCFE v3, Challenger & DSE Unification
- **DSE strict 5-class rule:** Type 1 (macro/cache) and Type 2 (compression) are legitimate engineering gains but MUST NEVER claim new expressive power. Type 3 (new operator), Type 4 (representation), and Type 5 (grammar/meta-space) require a VCFE CGC + independent verification witness against the previous discovery space.
- **Challenger integrity:** Every generated family must pass reference solvability AND distinct-mechanism diversity checks (not renamed quadratic formulas), feeding sealed disjoint splits with zero leakage.
- **VCFE v3:** Parallel research track targeting G25 bottlenecks (non-myopic cost-aware VoD / EC2, immediate stopping at verified `y2=True`, posterior-free rule baselines, distinct fault mechanisms). Frozen v1 & v2 evidence remain immutable.

### 2.4 World Model Guardrails
- Predictive outputs (`score`, `cost`, `uncertainty`, `info_gain`, `OOD risk`) remain **strictly advisory** until calibrated empirical proof justifies pruning.
- Never claim zero frontier loss from a finite audit sample (e.g., 5%). Track explicitly: false-prune rate, missed-frontier regret, calibration CI bounds, OOD shift detectors, and forced-evaluation triggers (all promotion candidates + high-uncertainty candidates receive real execution).

### 2.5 Resource & Hardware Architecture
- **Track A (`Q-07`):** Live Kaggle `2× NVIDIA T4 (sm_75)` session — separate `gpu_0` and `gpu_1` (16 GiB each, never pooled into 32 GiB), `allow_bf16=False`, per-device VRAM/utilization/transfer overhead, quantization accuracy, CPU fallback. Local Quadro P2000 (`sm_61`) is NOT a T4 substitute.
- **Track B (Hard Host RAM):** Linux cgroup v2 (`memory.max = 2147483648`, `memory.swap.max = 0`), reporting RSS, VMS/commit, `memory.current`/`memory.peak`, file-backed page cache, swap, and `memory.events oom_kill`. **Must be repeated post-M6** with real AMF + Strategic Reasoner integrated (M5 core alone is insufficient).
- **Software vs OS caps:** Thread leases are explicitly labeled `SOFTWARE_RESERVATION_ONLY`; Windows reports `SOFTWARE_SELF_CAP_ONLY`.

### 2.6 Ownership Boundaries & Specialist Team Model (9 Lanes + 1 Read-Only Auditor)
Activated **on demand by dependency** (not all concurrently):
1. Chief Architect (integration & ADRs)
2. Substrate & Native Perf (`ir.py`, Rust/C99 bridge)
3. Trust, Evidence & Custody (`ledger_wal.py`, `cas_cache.py`, `failure_atlas.py`, `data.py`)
4. Verification & Stats (`verification.py`, `experiments.py`)
5. VCFE / DSE / Challenger (`vcfe_v3/`, DSE, Challenger)
6. Discovery Portfolio & World Model (`SG-NNE`, `CE-OCE`, `WS-CPS`, Meta, TTA, `WM-001`)
7. AMF & Multi-Model Ecosystem (`amf/`, distillation/quant/routing)
8. Cloud Providers & Resources (`providers/kaggle.py`, `resource_v2.py`)
9. Control Plane, Security & Release (`CLI/API/UI`, governance, supply chain)
10. Read-Only Independent Adversarial Auditor (no write access; **internal** only — external **`Q-10`** operator required for stable release).

---

## 3. Unified Dependency & Phased Roadmap Plan

| Phase | Milestone Map | Status | Critical Path / Parallel | Primary Exit Gates |
|---|---|---|---|---|
| **A** | M0, M0.1, M1, M1.1 + Forensic Closure | **COMPLETE** (branch CI pending final push) | Critical path | 5 M1.1 defects fixed, `32/1` skip, dual-domain manifest verified, protected refs untouched |
| **B** | Master Inventory, Architecture (13 diagrams), Runbooks | **COMPLETE** (this release) | Critical path | Canonical JSON+MD inventory, unified architecture, contradictions reconciled |
| **C** | Kaggle Integration Foundation (`providers/`) | **COMPLETE** (offline/mocked foundation) | Parallel with D | Zero-secret auth, bundle SHA, opt-in mutation/submission guards, mocked tests 6/6 CI |
| **D** | VCFE v3 Design & Dev-Only Slice | **DEV SLICE COMPLETE** *(holdout gated)* | Parallel with E | Disjoint fault mechanisms, posterior-free baselines, VoD/EC2 dev eval, holdout hard-blocked pre-freeze |
| **E** | M2–M4: Native Bridge, World Model Advisory, DSE T1–T3, Challenger, Discovery Portfolio | **NEXT (Unauthorized to start until reviewed)** | Critical path: `SUB-003/WM-001 -> DSE/CHAL -> PORT ablations` | Matched-budget ablations, mechanism diversity audit, WAL wired to `memory.py` |
| **F** | M5: Specialized Model Readiness Gate & `DATA-002` | Planned | Parallel with late E | License/provenance/decontam/eval-separation/Track A live quota **PASS** |
| **G** | Model Specialization, Quantization & Strategic Reasoner Integration | Gated on F | Critical path after F | Real open-weight >=2 teacher eval, pre/post retention, routing vs NoOp |
| **H** | M6 + Release: SECS WAL persistence, Full-System Track B (2 GiB cgroup v2), Track A (`Q-07`), External **`Q-10`** | Release Gate | Critical path end | Post-M6 2 GiB cgroup v2 zero-OOM, +30% target adjudicated honestly, **`Q-10` external PASS** |

*(16–18 engineering weeks remains a provisional planning estimate, not a release promise.)*

---

## 4. Scientific Target & Honest System-Wide Decision Matrix

**Flagship Research Target:** `>= +30%` relative improvement in verified target-reaching rate on **unseen generator families** vs the strongest preregistered baseline under matched compute budgets, zero evaluator leakage, zero false-promotion increase, and zero hidden API/compute advantage. If unmet, report honestly — never lower thresholds post-hoc.

| Dimension | Current Verified State | Progress Basis (Weighted Engineering Estimates — NOT Probabilities) |
|---|---|---|
| **Architecture Completeness** | Unified blueprint v3.0 + 13 diagrams + JSON/MD inventory + Kaggle & VCFE v3 designs | Complete blueprint (all 8 taxonomy classes explicit; contradictions reconciled) |
| **Foundation Completion (strict rubric)** | `G0–G11` + `M0/M0.1/M1/M1.1/Phase A` | **`89.54%`** `[81.31%, 94.86%]` *(frozen narrow G0–G9 WBS = `100%`)* |
| **Functional Product Completion** | Core trust/evidence/CAS/Atlas/custody/AMF-infra/Kaggle-offline/VCFE-v3-dev | **`33.82%`** `[26.07%, 41.38%]` *(baseline prior to re-scoring Phase C/D in next formal WBS audit; conservative binary floor ~18–22%)* |
| **Experimentally Verified Capability** | VCFE v2 G24/G25 (`CONDITIONAL PASS`, 6/8 confirmed, loses to hybrid rules); WAL benchmarks Win/Linux | Single-workstream conditional empirical result; full-system discovery target **NOT YET TESTED** |
| **Platform Integration Readiness** | Dual-domain manifest (`EXPECTED_CONTRACT_CONFLICT` on legacy `AMDE CI`); Kaggle offline adapter ready | `SUB-003`/`MEM-001`/`AMF-002`/`SECS-001` WAL wiring & `UX-001` pending |
| **Qualification Status** | `Q-01/Q-02` partial; Track A `Q-07` **NOT VERIFIED**; Track B post-M6 **NOT VERIFIED** | **`21.60%`** `[18.04%, 24.46%]` |
| **Release Readiness** | Blocked by `Q-10` external replication (`PENDING_EXTERNAL`), Track A, Track B post-M6, Phases E–H | **NOT RELEASE-READY** |

---

## 5. Consolidation Reconciliation Matrix & Universal Optimization Rules (2026-12-21)

Applied on branch `research/aim-ultra-consolidation-slice` (base `41086eef2c56cf29e1eeba93a86e289de5bd3780`). Every decision preserves distinct responsibilities and security/verification boundaries while eliminating avoidable fragmentation.

### 5.1 Architectural Decisions (`KEEP / MERGE / DEPRECATE / REMOVE / REDESIGN`)

| Component / Subsystem | Decision | Evidence & Rationale | Dependencies / Callers | Compatibility / Risks / Verification |
|---|---|---|---|---|
| `src/amde/aim_ultra/ledger_wal.py` (`WalEventLedger`) | **KEEP + MERGE (canonical)** | SQLite `WAL + synchronous=FULL + BEGIN IMMEDIATE`, persistent head, streaming O(N) audit, JSONL export parity. Added `get_verified_event()` + `verify_chain()` + `contains_event()` so `ContinualKnowledgeStore` shares ONE canonical ledger with `FailureAtlas` and `IndependentVerificationAuthority`. | `failure_atlas.py`, `memory.py`, `verification.py`, `discovery_loop.py` | Zero breaking changes to `AppendOnlyEventLedger`; verified by tamper/gap/replay parity tests (`tests/aim_ultra/test_unified_discovery_loop.py`). |
| `src/amde/aim_ultra/evidence.py` (`AppendOnlyEventLedger`) | **DEPRECATE (export/replay compat)** | Still used by `workflows.py`, `amf/lifecycle.py`, and legacy tests; JSONL export parity target for `WalEventLedger.export_jsonl()`. | `workflows.py`, `amf/lifecycle.py`, legacy replay tests | Retain for backward-compatible offline JSONL replay verification; do NOT add new subsystems on top of JSONL writes. |
| `src/amde/ledger/event_ledger.py` (V7.1.1) | **DEPRECATE (V7.1.1 compat)** | Uses async writer / `PRAGMA synchronous=NORMAL` incompatible with AIM ULTRA synchronous durability contract. | V7.1.1 runtime paths | Immutable under V7.1.1 release contract (`SHA256SUMS.txt`). Re-evaluate removal only in V7.5/V8. |
| `src/amde/aim_ultra/cas_cache.py` (`ContentAddressedCache`) | **KEEP** | Fail-closed `bind_execution_mode()`, `BLIND_HOLDOUT` zero-read/write refusal, SHA-256 verification, `requires_independent_verification=True`. | `discovery_loop.py` | Verified in Cycle 2 warm hit (2.0× faster cold→warm while still invoking `IndependentVerificationAuthority`). |
| `src/amde/aim_ultra/resource_v2.py` (`ResourceControllerV2`) | **KEEP + MERGE (canonical)** | Single resource-control authority unifying 6-metric memory accounting, `cgroup v2` memory+swap enforcement verification, non-pooled per-GPU VRAM leases, shared thread/process/disk/API-token/USD leases, snapshot totals, and post-run compliance checks (`check_compliance()` enforces `require_cgroup_v2`). | `isolation.py`, `verification.py`, `discovery_loop.py`, `workflows.py`, `resources.py` facade | Verified via `test_resource_consolidation.py` (`6` tests), full `tests/aim_ultra`, and live WSL2 `KERNEL_PROC_SELF_CGROUP` fail-closed probe (`CGROUP_V2_INCOMPLETE_MEM_UNLIMITED`). |
| `src/amde/aim_ultra/resources.py` (`CentralResourceController`) | **DEPRECATE (thin compatibility facade)** | Converted into a zero-own-state delegating facade over `ResourceControllerV2.from_budget()` (no independent `_lock` or `_totals`; 146 lines of duplicate controller logic removed). Pure helpers (`scrub_environment`, `probe_host_resources`, `sample_process_memory_mib`, `ResourceUsageTotals`) remain here. | Legacy callers & `test_isolation_resources_evidence.py` | Preserves 100% API compatibility with zero competing authority; `+5.28 µs`/lease wrapper overhead vs direct `ResourceControllerV2.reserve()`. |
| `src/amde/aim_ultra/discovery_loop.py` (`UnifiedDiscoveryEngine`, `EmpiricalDiscoveryWorldModel`, `ValidatedChallengerEnv`, `TypedDseEngine`) | **KEEP (new canonical slice)** | Replaces interface-only gaps (`WM-001`, `CHAL-001`, `DSE-001`) with real closed-loop execution, Bayesian ridge advisory ranking (never silent prune), split-isolated Challenger, strict DSE expressivity gate, `FailureAtlas`, verified `ContinualKnowledgeStore`, and `ControlledSelfEvolutionController` rollback. | `tests/aim_ultra/test_unified_discovery_loop.py`, `docs/aim-ultra/UNIFIED_SLICE_BENCHMARK.json` | Advisory-only World Model; no mock success flags; `BLIND_HOLDOUT` isolation verified. |
| `src/amde/aim_ultra/failure_atlas.py` + `memory.py` | **KEEP (now wired)** | Preserves all negative/failed/skipped/deferred outcomes linked to `WalEventLedger`; `ContinualKnowledgeStore` now directly accepts `WalEventLedger` and rejects unverified/untrusted/holdout records. | `discovery_loop.py` | Tamper/outbox/quarantine/anti-circular-learning invariants verified. |
| `src/amde/v6/` (16 files, 7,092 LOC) | **DEPRECATE (shared substrate — DO NOT REMOVE)** | Has **24 non-`v6` callers** (`amde.arena`, `amde.v7`, `amde.hardware`, `amde.preprocessing`, `amde.aim_ultra.ir`, `amde.aim_ultra.verification`). | 24 callers across repository | Removing now would break V7.1.1 & arena; migrate callers deliberately before V8 removal. |
| `src/amde/aim_ultra/vcfe/` (v1) & `vcfe_v2/` (v2) | **DEPRECATE (frozen historical evidence)** | Immutable scientific baselines (`4/4` and `4,487/4,487` SHA-256 verified). | Historical evidence & replay tests | Never delete or alter; preserve read-only provenance. |
| `src/amde/aim_ultra/vcfe_v3/` Iter #2/#3 vs Iter #4 | **REDESIGN / DEPRECATE old paths** | Iter #4 (`ipc_v4.py`, `_worker_v4.py`, `benchmark_v4.py`, `calibration_v4.py`, `decision_v4.py`, `eval_v4.py`) supersedes Iter #2/#3 (`isolation_ipc.py`, `_candidate_worker.py`, `engine.py`, `engine_v2.py`). | Iter #2/#3 regression tests & Draft PR `#40`/`#41` | Keep old files read-only while PR `#40`/`#41` remain open drafts; consolidate after merge/archive decision. |
| `src/amde/aim_ultra/interfaces.py` (`NoOpStrategicAdapter`) | **KEEP (pluggable boundary)** | Offline deterministic default; consensus is NOT proof; zero authority over ground truth, verification, or promotion. | `discovery_loop.py` | Optional local/API adapters must remain budget-bounded and zero-authority. |
| Unused / dead modules | **REMOVE (0 removed in this slice)** | Static import audit confirmed zero safe destructive removals without breaking protected V7.1.1 manifest (`SHA256SUMS.txt`), active callers, or draft PR history. | N/A | Zero destructive deletions performed; avoids speculative breakage. |

### 5.2 Permanent Universal AMDE Architecture Optimization Rules (V7.5, V8 & Future Versions)

1. **One canonical authority per concern:** One synchronous durable event ledger (`WalEventLedger`), one content-addressed cache (`ContentAddressedCache` with fail-closed `ExecutionMode`), one negative-evidence store (`FailureAtlas`), one verified knowledge store (`ContinualKnowledgeStore`), one independent verifier (`IndependentVerificationAuthority`).
2. **Never merge independent trust boundaries for convenience:** Candidate generation, strategic LLMs, surrogates/world models, and caches MUST NEVER certify, verify, or promote their own outputs.
3. **Fail-closed defaults over convenience defaults:** Unknown execution modes, missing provenance, stale config hashes, invalid DSE expressivity claims, and tampered rows fail closed immediately.
4. **Honest resource & scientific claims:** Distinguish `SOFTWARE_SELF_CAP_ONLY` vs `CGROUP_V2_ENFORCED`; distinguish advisory ranking vs pruning (never claim zero frontier loss from finite audit samples); distinguish internal subagent review vs external **`Q-10`** replication.
5. **Re-audit inherited legacy substrates every version transition:** Before removing any `v5`/`v6`/`v7` module, trace runtime callers and dynamic registrations; prefer surgical deprecation and caller migration over blind deletion.
6. **Preserve immutable release & research evidence domains:** Never weaken historical SHA-256 manifests or test contracts to turn legacy CI green; classify conflicts explicitly (`EXPECTED_CONTRACT_CONFLICT`).
7. **Consolidate instead of proliferating:** Prefer extending existing canonical modules with narrow protocol adapters (`get_verified_event`, `verify_chain`) over creating duplicate ledgers, runners, or documentation trees.
