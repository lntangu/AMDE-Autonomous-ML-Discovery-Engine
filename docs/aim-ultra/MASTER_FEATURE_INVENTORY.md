# AIM ULTRA — Master Feature Inventory & Design History Reconciliation

**Date:** 2026-12-21  
**Branch:** `research/aim-ultra-completion`  
**Machine-Readable Companion:** [`MASTER_FEATURE_INVENTORY.json`](MASTER_FEATURE_INVENTORY.json)  
**Protected Baseline:** `v7.1.1` @ `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`

This inventory reconciles the full AMDE + AIM design lineage across:
- **AMDE V6** (`src/amde/v6/`, C99 `algir_core.c`/`algir_kernel.c`, `egraph.py`, `qd_archive.py`, `verifier.py`)
- **AMDE V7 / V7.1.1** (`src/amde/v7/`, Rust workspace `amde_algir`, `amde_egraph`, `amde_acr`, `amde_py`, `src/amde/ledger/event_ledger.py`, `src/amde/research/`)
- **AIM-ZERO V3** (read-only branch `feat/aim-zero-v3` @ `94ea47f358a4e8f5418e688e8411693da19919e4`)
- **AIM ULTRA Foundation** (`research/aim-ultra-foundation` @ `879f984`, G0–G11 + VCFE v1 G12–G19)
- **VCFE v2** (`research/vcfe-blind-v2` @ `b9c30ff`, G20–G25 `CONDITIONAL PASS`)
- **M0 / M0.1 / M1 / M1.1 / Phase A** (`research/aim-ultra-completion`)
- **Phase C (Kaggle Foundation)** and **Phase D (VCFE v3 dev-only slice)**

## 1. Classification Summary (45 Canonical Capabilities)

| Status Classification | IDs | Count |
|---|---|---:|
| **Implemented and verified** | `CORE-001`, `SUB-001`, `ALG-001`, `AMF-001`, `AMF-002`, `DATA-001`, `EXP-001`, `VER-001`, `ISO-001`, `EVD-001`, `EVD-002`, `CAS-001`, `FA-001`, `MEM-001`, `RES-001`, `GOV-001` | 16 |
| **Implemented but insufficiently qualified** | `SUB-002`, `SUB-003`, `VCFE-002`, `AMF-003`, `RES-002` | 5 |
| **Partially implemented** | `SUB-004`, `MM-001`, `MM-003`, `SECS-001`, `VCFE-003`, `PORT-004` | 6 |
| **Contract or interface only** | `STR-001`, `CHAL-001`, `DSE-001`, `WM-001` | 4 |
| **Designed but not implemented** | `ALG-002`, `MM-002`, `DATA-002`, `UX-001`, `QUAL-001`, `QUAL-002`, `QUAL-003` | 7 |
| **Research hypothesis** | `PORT-001`, `PORT-002`, `PORT-003`, `PORT-005` | 4 |
| **Optional integration** | `KAG-001`, `EXT-001` | 2 |
| **Rejected, superseded or deferred** | `VCFE-001` *(plus historical AIM V3 `U-05`, Track 1 pilot, `system1` RSS fallback, and eager `v6.hardware` torch import)* | 1 |

*(Total verified from `MASTER_FEATURE_INVENTORY.json`: `16 + 5 + 6 + 4 + 7 + 4 + 2 + 1 = 45` unique canonical entries.)*

## 2. Reconciled Contradictions, Duplicates & Naming Mismatches

1. **`WS-CPS` naming discrepancy:** `src/amde/aim_ultra/interfaces.py:166` labels `WsCpsContract` with `warm_start()` (warm-start memory framing), whereas the master vision defines **WS-CPS** as **Wake-Sleep Compositional Program Synthesis**. *Resolution:* Preserve backward compatibility now and unify under Wake-Sleep (sleep library compression = Type 2, wake synthesis = warm-started compositional search) in Phase E.
2. **`ControlledSelfEvolutionController` durability claim:** `docs/aim-ultra/G0_FORENSIC_AUDIT.md:67` described `ControlledSelfEvolutionController` as having a "persisted append-only log", whereas `src/amde/aim_ultra/interfaces.py:289-290` stores `_config_history` and `_decisions` in memory only. *Resolution:* Classified honestly as `PARTIALLY_IMPLEMENTED`; Phase H wires decisions synchronously into `WalEventLedger`.
3. **VCFE v2 audited commit statement:** `docs/research/VCFE_V2_INDEPENDENT_REVIEW.md:5` stated code was "byte-identical" from `b8bc3a3` to G24 execution, contradicting commit `01c71f7` (odd-dim block slicing guard, 9 lines) as already documented in `docs/research/VCFE_V2_ERRATUM_20261220.md`. Frozen files remain untouched.
4. **Dual ledger engines (`src/amde/ledger/event_ledger.py` vs `src/amde/aim_ultra/evidence.py` vs `src/amde/aim_ultra/ledger_wal.py`):** V7.1.1 `event_ledger.py` uses async queue + `synchronous=NORMAL` + in-memory cache (unsuitable for synchronous linearizable multi-process durability). `evidence.py` JSONL ledger is retained strictly for immutable historical replay parity (VCFE v1/v2). `ledger_wal.py` is the canonical ledger for all new AIM ULTRA subsystems.
5. **Dual resource controllers (`resources.py` vs `resource_v2.py`):** `resources.py` provides `scrub_environment()` + `THREAD_LIMIT_ENV_VARS` + `sample_process_memory_mib()` (reused by `resource_v2.py`). `resource_v2.py` adds 6-metric memory accounting, memory+swap cgroup v2 verification, non-pooled dual-GPU budgets, and `cgroup_source` honesty.
6. **`AMDE CI` red vs `AIM ULTRA Foundation` green:** Root `SHA256SUMS.txt` (`aedc09d1...`, 1,274 entries) SHA-256-locks `.github/workflows/ci.yml` and `tests/unit/test_manifest_completeness.py`. Unmodified `AMDE CI` therefore fails solely on `test_manifest_covers_all_git_tracked_files`, transparently classified `EXPECTED_CONTRACT_CONFLICT` (never suppressed or called green). Dual-domain integrity is enforced by `manifests/research/SHA256SUMS_AIM_ULTRA.txt`.
7. **Historical AIM V3 (`94ea47f`) rejections preserved as cautionary history:** `system3.py` double-pass determinism self-check (`AUD-S3-001`), `lineage.py` metadata-only hash (`AUD-LIN-002`), `system1.py` `128.0 MiB` placeholder RSS (`AUD-S1-002`), `U-05` / Track 1 `PILOT_INCONCLUSIVE` Python-vs-Rust confound (`2052.74 MiB` commit overshoot), and V7.1.1 `amde.v6.hardware:389` eager `torch` import (`+957.5 MiB` commit).
8. **Duplicate search/ir trees (`src/amde/discovery/`, `src/amde/search/`, `src/amde/v6/`, `src/amde/v7/`, `src/amde/aim_ultra/`):** Do NOT delete V7.1.1 modules (protected release). New discovery orchestration converges under `src/amde/aim_ultra/`, adapting legacy modules strictly via lightweight explicit interfaces with backend provenance.

## 3. Identified Missing Capabilities (Roadmap Placeholders)

- Real open-weight multi-teacher evaluation suite (requires Phase F readiness + Track A/real hardware).
- Decontaminated AMDE-specific model-training corpus pipeline (`DATA-002`).
- Model-backed multi-role `StrategicReasoner` runtime and bounded optional API adapter (`STR-001`).
- Persisted `WalEventLedger`-backed `ControlledSelfEvolutionController` (`SECS-001`).
- Automated `Challenger` generator diversity & solvability auditor (`CHAL-001`).
- Automated `DSE` Type 1–5 loop with old-space witness proof (`DSE-001`).
- `DiscoveryWorldModel` advisory calibrator & missed-frontier-regret tracker (`WM-001`).
- Rust/C99 backend conformance bridge into `aim_ultra/ir.py` (`SUB-003`).
- `WalEventLedger` adapter for `memory.py` (`MEM-001`) and `amf/lifecycle.py` (`AMF-002`).
- Read-only unified control-plane CLI/API/UI projection (`UX-001`).
- Physical `2× T4 sm_75` (`QUAL-001`), post-M6 `2 GiB` cgroup v2 (`QUAL-002`), and external replication `Q-10` (`QUAL-003`).
