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
| **Competitor Registry & Equal-Rules Adapters** | `10/10` Main Track + Track B Qualified & Integrated (`TabICL` offline guard) | `competitor_registry_draft.json`, `competitor_registry.schema.json`, `src/amde/arena/gc2/registry.py`, `adapters.py`, `adapter_qualification_report.json` |
| **Dataset Suite & Disjoint Splits** | `62` Real OpenML Datasets Staged & Verified (Zero BeyondArena Placeholders) | `benchmark_campaign_1367.yaml`, `dataset_staging_manifest.json`, `src/amde/arena/gc2/datasets.py` |
| **Adaptive Benchmark Controller** | Implemented & Tested | `src/amde/arena/gc2/adaptive.py` |
| **Statistics & 8-Board Ranking Engine** | Implemented & Tested (Fixed Baselines, Two-Part Accounting, Non-Substituted Composite) | `src/amde/arena/gc2/statistics.py` |
| **Immutable Evidence & Event Chain** | Implemented & Tested (Reuses V2.1 `manifest.py` / `verifier.py`) | `src/amde/arena/gc2/store.py`, `src/amde/arena/artifacts/*` |
| **Observatory API & Web UI** | Operational Read-Only FastAPI (`include_demo=False` Default) + SSE + 2D/3D Canvas + CSV Export | `src/amde/arena/gc2/api.py`, `web/observatory/*` |
| **Hardened Container Fleet & Runner** | `11` Non-Root Dockerfiles + `gc2_container_worker.py` + Preflight Fail-Closed Runner Implemented; Host Builds Blocked on Linux Docker Daemon (`G6`) | `docker/gc2/*`, `docker/gc2/image_manifest.json`, `src/amde/arena/gc2/runner.py`, `scripts/gc2_container_worker.py` |

## 3. Non-Negotiable Scientific & Preservation Invariants

1. **Historical Immutability:** V1, V2, V2.1 official bundles (`results/arena/official/*`), V7.1 production PWA (`web/index.html`, `web/app.js`), and `release-amde-automl` remain untouched.
2. **Strict Track Separation:** Complete AutoML (`Main Track`) never mixes with Tabular Foundation Models (`Track B`), Model-Only Baselines (`Track C`), or Discovery Systems (`Track D`).
3. **Equal Rules for AMDE:** AMDE V5 (`amde_v5_classifier`) is excluded from GC2 Main Track (`HISTORICAL_REFERENCE`, classification-only). AMDE V7.1 (`amde_v7_1_automl` wrapping `AMDEClassifier` + `AMDERegressor`) passes identical eligibility checks.
4. **Demo Honesty:** All development slice telemetry is prominently badged `DEMO — NON-OFFICIAL` and isolated from official standings (`include_demo=False`).
