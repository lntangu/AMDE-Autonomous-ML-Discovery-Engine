# 00 — Executive Architecture: AMDE Global Championship II

**Mission ID:** `AMDE-GC2-ULTIMATE-001`  
**Protocol Version:** `2.0.0` (machine-readable: `protocol_version_draft.json`)  
**Baseline Release:** `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139` on `release-amde-automl`)  
**Research Branch:** `research/amde-global-championship-ii`

## 1. Optimization Objective

Maximize scientific information per unit of compute under a strict **1,367-execution** campaign cap (`640` Stage A screening + `600` Stage B confirmatory + `80` Stage C robustness + `30` Stage D independent worker replay + `17` contingency reserve) across ~10 eligible complete tabular AutoML systems.

## 2. Architectural Layers

| Layer | Implementation / Design Status | Key Artifacts |
|---|---|---|
| **Protocol & Contracts** | Implemented & Tested | `protocol_version_draft.json`, `src/amde/arena/gc2/protocol.py`, `budget.py` |
| **Competitor Registry & Equal-Rules Adapters** | Registry & AMDE V7.1 Implemented; External Containers Designed | `competitor_registry_draft.json`, `competitor_registry.schema.json`, `src/amde/arena/gc2/registry.py` |
| **Dataset Suite & Disjoint Splits** | 62-Dataset Spec Validated; V2.1 `splits.py`/`leakage_audit.py` Preserved | `benchmark_campaign_1367.yaml`, `src/amde/arena/datasets/*` |
| **Adaptive Benchmark Controller** | Implemented & Tested | `src/amde/arena/gc2/adaptive.py` |
| **Statistics & 8-Board Ranking Engine** | Implemented & Tested | `src/amde/arena/gc2/statistics.py` |
| **Immutable Evidence & Event Chain** | Implemented & Tested (Reuses V2.1 `manifest.py` / `verifier.py`) | `src/amde/arena/gc2/store.py`, `src/amde/arena/artifacts/*` |
| **Observatory API & Web UI** | Read-Only FastAPI + SSE + 2D/3D Canvas UI Implemented (Demo Vertical Slice) | `src/amde/arena/gc2/api.py`, `web/observatory/*` |
| **Multi-Container / MicroVM Cluster Fleet** | Architecture & Docker/MicroVM Design Specified (Pending Infra Provisioning) | `10_DISTRIBUTED_EXECUTION_ARCHITECTURE.md`, `11_SECURITY_AND_THREAT_MODEL.md` |

## 3. Non-Negotiable Scientific & Preservation Invariants

1. **Historical Immutability:** V1, V2, V2.1 official bundles (`results/arena/official/*`), V7.1 production PWA (`web/index.html`, `web/app.js`), and `release-amde-automl` remain untouched.
2. **Strict Track Separation:** Complete AutoML (`Main Track`) never mixes with Tabular Foundation Models (`Track B`), Model-Only Baselines (`Track C`), or Discovery Systems (`Track D`).
3. **Equal Rules for AMDE:** AMDE V5 (`amde_v5_classifier`) is excluded from GC2 Main Track (`HISTORICAL_REFERENCE`, classification-only). AMDE V7.1 (`amde_v7_1_automl` wrapping `AMDEClassifier` + `AMDERegressor`) passes identical eligibility checks.
4. **Demo Honesty:** All development slice telemetry is prominently badged `DEMO — NON-OFFICIAL` and isolated from official standings (`include_demo=False`).
