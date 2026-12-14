# 17 — Implementation Roadmap (Foundation to Live 1,367 Campaign)

| Phase | Scope | Current Status |
|---|---|---|
| **Phase 0–1: Forensic Audit & Reuse Matrix** | V2.1 audit (`38` tests, `9/9` official bundles), 11-module reuse matrix (`33.64%` net saved) | **Completed & Verified** |
| **Phase 2–4: Schemas, Budget, Registry & SAP** | Protocol `2.0.0`, Draft 2020-12 schemas, 1,367 validator & enforcer, 8-board SAP, `AMDEv71AutoMLAdapter` | **Completed & Tested** |
| **Phase 5–6: Adaptive Controller, Store, Read-Only API & Observatory** | `AdaptiveBenchmarkController`, SQLite WAL + SHA-256 event chain, FastAPI + SSE, 9-view Observatory (2D/3D/a11y) | **Completed & Tested (Demo Slice)** |
| **Phase 7: External Adapters, Per-Entrant Container Fleet & 62-Dataset Staging** | Implement the 6 planned `amde.arena.gc2.adapters.*` wrappers (`LightAutoML`, `MLJAR`, `FEDOT`, `PyCaret`, `BlueCast`, `TabICL`), align `H2OAutoMLAdapter`/`TPOTAutoMLAdapter` IDs & tier RAM caps, build 10 `amde-gc2-*` Docker images, preserve native categorical dtypes in `staging.py`, stage 62 OpenML/BeyondArena tasks | **Planned Next** |
| **Phase 8: Live Stage A (640) -> Freeze -> Stage B (600) -> Stage C (80) -> Stage D (30)** | Execute full 1,350+17 official campaign on 4-worker Linux fleet (`~18.8h`) and publish `OFFICIAL_SANDBOXED` bundles | **Pending Infra Provisioning** |
