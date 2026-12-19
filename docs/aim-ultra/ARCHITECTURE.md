# AIM ULTRA — Foundation Architecture & Contracts (G1)

**Schema Version:** `4.0.0`  
**Package Root:** `src/amde/aim_ultra/` (zero modifications to protected `V7.1.1` modules)  
**Status:** Active foundation design aligned with `docs/aim-ultra/README.md`

## 1. Module Dependency Graph

```mermaid
flowchart TD
    contracts["contracts.py (RFC 8259, schemas, errors, enums)"]
    resources["resources.py (CentralResourceController, scrub_env)"]
    data["data.py (materialized fingerprints, splits, leakage, SealedHoldoutVault)"]
    ir["ir.py (typed AlgIR v2, static checks, canonicalizer, backends)"]
    isolation["isolation.py (subprocess + JobObject/rlimit, bounded IPC)"]
    evidence["evidence.py (ArtifactStore, AppendOnlyEventLedger, ReplayManifest)"]
    verification["verification.py (independent scalar semantics, prop/diff/meta/formal)"]
    experiments["experiments.py (preregistration, all-outcome, cluster stats)"]
    memory["memory.py (verified-only continual store, quarantine, PSI, rollback)"]
    amf_reg["amf/registry.py (catalog, license/provenance filter)"]
    amf_bench["amf/benchmark.py (7 AMDE tasks, auto vs subjective metrics)"]
    amf_opt["amf/optimization.py (quant/prune/FT/distill/runtime lineage)"]
    amf_port["amf/portfolio.py (routing, fallback, cost/latency, rollback)"]
    amf_life["amf/lifecycle.py (DISCOVERED..ARCHIVED FSM & promotion guards)"]
    interfaces["interfaces.py (VCFE, DSE 1-5, Challenger, SG-NNE, CE-OCE, WS-CPS, ...)"]
    workflows["workflows.py (Discovery & AMF vertical slices)"]

    resources --> contracts
    data --> contracts
    ir --> contracts
    isolation --> contracts
    isolation --> resources
    evidence --> contracts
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
    amf_reg --> contracts
    amf_bench --> contracts
    amf_bench --> ir
    amf_bench --> resources
    amf_bench --> amf_reg
    amf_opt --> contracts
    amf_opt --> amf_reg
    amf_opt --> amf_bench
    amf_opt --> resources
    amf_port --> contracts
    amf_port --> amf_reg
    amf_life --> contracts
    amf_life --> amf_reg
    amf_life --> amf_bench
    amf_life --> amf_opt
    amf_life --> evidence
    interfaces --> contracts
    workflows --> ir
    workflows --> data
    workflows --> resources
    workflows --> isolation
    workflows --> verification
    workflows --> evidence
    workflows --> experiments
    workflows --> memory
    workflows --> amf_life
    workflows --> amf_port
```

Acyclic by construction. No module under `src/amde/aim_ultra/` imports `torch`, `sklearn`, `lightgbm`, `xgboost`, `catboost`, `amde.v6.hardware`, `amde.v6.verifier`, or `amde.arena.statistics` at module import time.

## 2. Threat Model & Trust Boundaries

| Threat | Mitigation in Foundation | Residual Limit (Stated Honestly) |
|---|---|---|
| Arbitrary code execution via candidate DSL (`eval`/`exec`/imports/pickle) | Strict data-only typed AST (`ir.py`), allowlisted ops/vars, max depth/node/const bounds, RFC 8259 JSON IPC only. | Prevents DSL-level code exec; does not execute user Python. |
| Authority confusion (proposer modifies verifier/holdout/threshold) | Immutable `VerifierPolicy` hashed at init; `SealedHoldoutVault` requires trusted role token with persistent locked access log; proposers receive read-only outcomes. | In-process Python callers sharing the same OS user UID could tamper with disk files; tamper detection catches unauthorized mutations. |
| False verification via determinism self-check | `verification.py` embeds an independent pure-Python scalar evaluator separate from `ir.py`, plus differential, metamorphic, property-based, and formal bound tests. | Independent reference is written in the same language (Python); optional cross-check against `amde.v6.verifier` / future Rust backend adds implementation diversity. |
| Data / generator-family leakage | `data.py` checks index overlap, exact row hash duplicates, near-duplicate clusters, group crossover, temporal order, and `generator_family` separation; hashes materialized bytes, never metadata IDs alone. | External datasets outside the materialized interface require caller ingestion through `fingerprint_array` / `fingerprint_dataset`. |
| Unbounded CPU/RAM/process/IPC exhaustion | `CentralResourceController` enforces global logical thread cap (`<= 4`), RAM headroom guard (`>= 6 GiB` for heavy), wall time, IPC byte cap, process count, Windows `JobMemoryLimit` (commit) + `ActiveProcessLimit` + `KILL_ON_JOB_CLOSE`. | Windows Job Object caps virtual commit, NOT working-set RSS directly; polled RSS can miss sub-polling spikes. Bare Windows lacks kernel seccomp/netns. |
| Network / credential exfiltration from worker | `scrub_environment()` removes credential-like keys (`KEY`, `TOKEN`, `SECRET`, `PASS`, `AUTH`, `CREDENTIAL`, `AWS_`, `AZURE_`, `GCP_`, `HF_`, `OPENAI_`, `ANTHROPIC_`, `GITHUB_`) and sets offline env hints (`NO_PROXY`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). | Env hints do NOT block raw socket syscalls from hostile native binaries; hostile code requires container/gVisor/VM isolation (see `isolation.py` capability matrix). |
| Artifact / ledger tampering & partial crash writes | Content-addressed `ArtifactStore` uses temp file + `fsync` + `os.replace`, path traversal/NUL/ADS/symlink guards; `AppendOnlyEventLedger` chains `seq`, `prev_sha256`, `event_sha256` with exclusive lockfile and external head anchor verification. | Windows symlink test may report `BLOCKED_PLATFORM` without Developer Mode / `SeCreateSymbolicLinkPrivilege`. |
| Survival bias & p-hacking | `PreregisteredExperimentPlan` freezes hash before execution; `AllOutcomeLedger` retains `FAILED`/`TIMEOUT`/`BLOCKED`/`SKIPPED`/`INCOMPLETE`; Holm-Bonferroni & cluster-aware CIs enforced. | Statistical qualification requires sufficient independent source groups (`G`), never achieved by repeating seeds on micro-tasks. |
| Circular self-training / unverified memory poisoning | `ContinualKnowledgeStore` rejects unverified/quarantined/sealed/val records, verifies ledger membership and chain hash before ingest, tracks contradictions and PSI shift, supports atomic rollback. | Semantic contradictions beyond structured key/value/direction checks require downstream verifier review. |
| Model supply-chain, license & regression risks (AMF) | `ModelRegistry` separates discovery/eligibility/acquisition; `LicensePolicy` blocks restricted/unknown licenses; `ModelLifecycleController` enforces `DISCOVERED -> ELIGIBLE -> EVALUATED -> CANDIDATE -> QUALIFIED -> ACTIVE -> DEPRECATED -> ARCHIVED` with replayable evidence and rollback. | Tiny offline fixture models validate infrastructure only and are strictly labeled `FIXTURE_SIMULATED`, never `REAL_MODEL`. |

## 3. Compatibility & Versioning Strategy

- All serialized contracts carry `schema_version: "4.0.0"` and canonical RFC 8259 SHA-256 digests (`content_hash`).
- Minor additive fields keep `4.x.0`; breaking schema changes bump major version (`5.0.0`).
- Zero changes to `amde` V7.1.1 public APIs (`AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`, `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `pyproject.toml`).
- AIM ULTRA exposes `amde.aim_ultra` strictly as an opt-in namespace.
