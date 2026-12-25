# AMDE V8 FULL — Target Architecture

Official single repository: `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (`main` baseline `fbab409763fcabcf84e5a241b2a3331ebde43296`, active integration branch `develop`).

## Architectural Layers (Zero Duplication of Canonical Foundations)

| Layer | Canonical Modules | Authority / Guarantee |
|---|---|---|
| **V7.5 Foundation** | `src/amde_v75/{ledger,resources,core,data,compute,knowledge,sandbox}.py`, `rust/amde_v75_core/` | `WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`, exact IEEE-754 fp64 core (`v75-fp64-exact-v1`) |
| **Core AutoML (`7.1.1`)** | `src/amde/`, `src/amde/aim_ultra/` | Backward-compatible tabular AutoML, AIM ULTRA GA anchor (`aim-ultra-ga-20261224` @ `8122a335`), System 3 gates |
| **Shared V8 Contracts (Phase AF)** | `src/amde_v8/task_contract.py`, `src/amde_v8/capability_registry.py` | `UniversalTaskSpec`, 8-stage `ExecutionLifecycleRecord`, lazy `CapabilityRegistry` (`25` capabilities, zero eager heavy ML) |
| **Task Intelligence (Phase AG)** | `src/amde_v8/task_intelligence.py` | Schema/leakage/ambiguity diagnostics, safe abstention (`AMBIGUOUS_TASK_REQUIRES_CLARIFICATION`), router/frontier/resource integration |
| **N-D Out-of-Core Engine (Phase AH)** | `src/amde_v8/nd_data.py`, `src/amde_v8/nd_engine.py` | `NDTensorContract`, `ChunkedNDArrayStore` (SHA-256 chunks, checkpoint/resume), `SparseCOO`, lazy NumPy/PyArrow/Parquet adapters |
| **Modality Pipelines (Phase AI)** | `src/amde_v8/modalities/{text,image_2d,audio,video,timeseries,graph,spatial_3d,spatiotemporal_4d,cross_modal}.py` | CPU-first end-to-end runnable pathways across 9 modalities + missing-modality cross-modal fusion |
| **Verified Primitives (Phase AJ)** | `src/amde_v8/primitive_library.py` | Typed AST-free primitives, idempotent rewrite simplification, held-out promotion gate (zero `eval`/`exec`) |
| **Adaptive Compute & Algorithms (Phase AK)** | `src/amde_v8/adaptive_compute.py`, `src/amde_v8/algorithm_ecosystem.py` | Thread/GPU probe, truthful OS enforcement (`ResourceControllerV2`), lazy sklearn/GBDT/unsupervised adapters + 16 stdlib optimizers |
| **Failure Diagnosis & Causal Contracts (Phase AL)** | `src/amde_v8/failure_diagnosis.py`, `src/amde_v8/failure_frontier.py` | AGKTI-linked root-cause ranking, recurrence tracking, backdoor-identified `LinearSCM` refusing unconfounded claims |
| **Extension SDK & Profiles (Phase AM)** | `src/amde_v8/sdk.py`, `src/amde_v8/profiles.py`, `src/amde_v8/unified_bridge.py`, `src/amde_v8/cli.py` | `AlgorithmProvider`, `ModalityProvider`, `DomainPackProvider`; isolated `classic` / `aim` / `full` profiles |

## Three-Profile Isolation Invariant
- `classic`: CPU-first tabular AutoML + `task_contract` + `capability_registry` + `task_intelligence` + `algorithm_ecosystem`. Zero AIM/LLM/GPU requirement.
- `aim`: World Model, Scientific Discovery, Algorithm Discovery, `primitive_library`, `failure_diagnosis`, read-only AIM ULTRA GA adapter.
- `full`: Unified Classic + AIM + `unified_bridge` + `nd_engine` + `adaptive_compute` + `sdk` + 9 `modalities`.
