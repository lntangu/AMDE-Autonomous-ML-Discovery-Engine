# AMDE V8 — Breakthrough Architecture Opportunity Assessment

**Baseline audited (historical snapshot):** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` @ `main` (`5d904ab68bdf3688a8eb70db70b92ea23b032315`, post-PR #53). *Current reconciled state lives in [`AMDE_V8_MASTER_CAPABILITY_PORTFOLIO_AND_SCOPE_FREEZE.md`](AMDE_V8_MASTER_CAPABILITY_PORTFOLIO_AND_SCOPE_FREEZE.md).*
**Scope:** Fundamental architectural comparison of **V7.1.1**, **V7.5 Foundation**, and **V8** across all 19 strategic dimensions, unified N-D modality design, and scored selection of the defining V8 breakthrough (`AdaptiveDiscoveryEngine`).

> [!IMPORTANT]
> This assessment distinguishes **existing verified components**, **newly integrated capabilities**, **honest gaps / negative results**, and **deferred frontier items**. No parallel stores, ledgers, or registries are proposed.

---

## 1. Fundamental Architecture Opportunity Audit (19 Dimensions)

| # | Dimension | V7.1.1 (`src/amde/*`) | V7.5 (`src/amde_v75/*`) | V8 Pre-Breakthrough (`src/amde_v8/*`) | Genuine Gap | Reused Component | High-Value Change & Proof Gate |
|---|---|---|---|---|---|---|---|
| 1 | Data representation & modality abstraction | Tabular `(X, y)` matrices only | `DatasetSpec`, `TensorView` | `NDTensorContract` (`10` modalities), `ChunkedNDArrayStore`, `SparseCOO`, `9` CPU modality modules | Disconnected from main discovery loop | `NDTensorContract`, `modalities.*` | Route multimodal descriptors through `AdaptiveDiscoveryEngine.discover_multimodal(...)` + reject invalid `AxisRole` |
| 2 | Dataset profiling & characterization | `TabularPreprocessor` basic stats | `validate_schema_columns`, duplicate check | `analyze_tabular_rows`, `inspect_and_plan_task` (stdlib, quality/ID/temporal/imbalance) | Not invoked by `DiscoveryPipeline.run()` | `task_intelligence.analyze_tabular_rows` | Run leak-free train-only profiling before split/search in `AdaptiveDiscoveryEngine` |
| 3 | Feature discovery & representation learning | Standard tabular transforms | None | `primitive_library.py`, `5` real pretrained neural backbones (vision/text/audio) | No neural video/graph/3D/4D; no labeled task accuracy/WER | `neural_providers.py`, `cross_modal.py` | Keep heavy providers optional; labeled accuracy/WER benchmark in Level 2 |
| 4 | Automated model & algorithm selection | `AMDE4Engine` + `SearchSpace` | `ClassicAutoMLPipeline` | `DiscoveryPipeline` (`4` hardcoded models), `algorithm_ecosystem.py` (`16` stdlib optimizers + sklearn + optional GBDTs) | `DiscoveryPipeline` ignores diverse families & optional GBDTs | `algorithm_ecosystem.py`, `compat.py` | Diverse CPU-first pool + fault-tolerant lazy GBDT hook in `AdaptiveDiscoveryEngine` |
| 5 | Hyperparameter & architecture optimization | `EGADA`, TPE, evo, random, local | None | Standalone optimizers, `successive_halving` | Not wired into `DiscoveryPipeline` | `algorithm_ecosystem.successive_halving` | Single fast low-fidelity screening rung + cost-ordered OOF evaluation |
| 6 | Multi-objective optimization | `ParetoArchive` | None | Standalone `pareto_frontier` | Not exposed in discovery reports | `algorithm_ecosystem.pareto_frontier` | Emit `(loss, elapsed_ms)` Pareto frontier per discovery run |
| 7 | Resource-aware experiment scheduling | `time_budget_s`, `n_jobs` | `ResourceControllerV2`, `sandbox.py` | `adaptive_compute.CancellationToken`, `select_adaptive_caruana_budget` | Unconnected; OS hard RAM cap unavailable unprivileged | `ResourceControllerV2`, `CancellationToken`, `select_adaptive_caruana_budget` | Split screening (`25%`) vs OOF (`72%`) budget + reserve headroom; report `MONITORED` truthfully |
| 8 | Meta-learning & evidence-based transfer | None | `AgktiKnowledgeClient` | `WorldModel`, `VOI`, `ObjectiveAwareSelector`, `AsymmetricRiskSelector` | VOI `UNCALIBRATED` (failed V2 holdout); `56` independent families short for V3 | `voi.py`, `world_model.py`, `aim_voi_cal_diagnosis_v1.json` | Do NOT force V3; source `>= 56` non-OpenML independent families first |
| 9 | Neural / classical hybrid optimization | None | None | `neural_providers.py` embeddings + `nearest_centroid` / `cross_modal_retrieve_and_fuse` | Lacks unified trainable hybrid pipeline & labeled image/WER scores | `modalities.neural_providers`, `modalities.cross_modal` | `discover_multimodal` validates N-D contracts & benchmarks `early`/`late`/`hybrid` |
| 10 | Multimodal learning & fusion | None | None | `early`/`late`/`hybrid` fusion (`cross_modal.py`), `cross_modal_retrieve_and_fuse` | No automated missing-modality stress check in discovery loop | `cross_modal.fuse_multimodal_classify` | Auto drop-one-modality stress retention matrix inside `discover_multimodal` |
| 11 | Experiment reproducibility | `EventLedger`, seeds | `WalEventLedger`, `ArtifactRegistry`, `ExperimentStore` | `DiscoveryPipeline` replay | `v8` new modules lacked unified CAS+WAL bundle | `ArtifactRegistry`, `WalEventLedger`, `ExperimentStore` | `verify_and_replay_bundle` verifies report SHA, plan SHA, dataset SHA & WAL chain |
| 12 | Evaluation integrity & leakage prevention | Duplicate-aware splitting | `assert_zero_duplicate_leakage` | `GroupKFold` in `pipeline.py`; `CAL`/`HOLDOUT` isolation | `pipeline.py` rejects `NaN` (fails real messy data) | `assert_zero_duplicate_leakage`, `_row_group_ids` | Bit-canonical `NaN`/`-0.0` group IDs + per-fold `SimpleImputer(strategy="median")` |
| 13 | Failure detection, diagnosis & recovery | AMDE2 Guardian | `sandbox.py` | `FailureFrontierStore`, `FailureDiagnosisEngine` | Not queried during planning in `pipeline.py` | `FailureFrontierStore`, `seed_default_v8_frontier` | Record frontier count & graceful fallback on missing optional deps (`ImportError`/`OSError`) |
| 14 | Model selection, calibration & uncertainty | Basic stacking | None | Standalone `PlattCalibrator`, `CalibratedPredictor`, `brier_score`, `expected_calibration_error` | Disconnected from `DiscoveryPipeline` | `calibration.py` | Cross-fitted OOF Platt gate (binary clf): **accept only if Brier strictly improves** |
| 15 | Explainability & scientific evidence | Basic diagnostics | Provenance SHA | `scientific.py`, `failure_diagnosis.py` (`LinearSCM` backdoor) | `DiscoveryPipeline` outputs no drift or Pareto rationale | `calibration.detect_distribution_shift`, `pareto_frontier` | Record PSI/KS train-vs-test drift summary, selection decision, & negative results |
| 16 | Artifact provenance & lifecycle | Local checkpoints | `ArtifactRegistry` CAS + `WalEventLedger` | `KnowledgeAtlas`, `CapabilityRegistry` | `amde.v8.adaptive_discovery_engine` unregistered; `cross_modal_fusion` stale status | `KnowledgeAtlas`, `CapabilityRegistry` | Register `adaptive_discovery_engine` (`INTEGRATION_TESTED`) & bump `cross_modal_fusion` |
| 17 | Distributed execution & accelerator support | `device=cpu/auto/gpu/hybrid` | `ResourceControllerV2` | `probe_gpu_bounded` (`nvidia-smi` without torch import) | No multi-node/multi-GPU orchestrator | `adaptive_compute.probe_gpu_bounded` | Keep CPU-first; multi-GPU/distributed placed in Level 3 roadmap |
| 18 | Developer experience, SDK & integration | `AMDEClassifier`/`Regressor` | `amde-v75` CLI | `amde-v8` CLI (`23.44 ms` cold import), `sdk.py`, `3` Domain Packs | `pipeline.py` CV-only (no `X_test` or multimodal discovery API) | `amde_v8.discovery_engine` | Clean additive `AdaptiveDiscoveryEngine` preserving `DiscoveryPipeline` untouched |
| 19 | Installation & deployment architecture | `amde-automl==7.1.1` (bundles GBDTs/`pandas`/`matplotlib`) | Clean `amde_v75` core | `v8-classic` verified via `--no-deps` wheel install | `pyproject.toml` base deps still pull GBDTs/`pandas`/`matplotlib` | `pyproject.toml` extras | Documented honestly; wheel split queued in Level 2 (preserves `v7.1.1` compat) |

---

## 2. Unified N-D Data & Modality Architecture (Preserving Classic Stability)

```mermaid
flowchart LR
    subgraph Input["Input Layer (Typed, Zero Silent Flattening)"]
        T["Tabular (N, F)"]
        M["Multimodal Dict + NDTensorContract"]
    end

    subgraph Intel["Intelligence & Guard Layer"]
        DQ["analyze_tabular_rows + DataQualityReport"]
        RP["select_adaptive_caruana_budget + plan_adaptive_compute"]
        FF["FailureFrontierStore + CapabilityRegistry"]
        RC["ResourceControllerV2 (MONITORED/ENFORCED truth)"]
    end

    subgraph Exec["Adaptive Execution Layer"]
        SH["1-Rung Low-Fidelity Screening (25% budget)"]
        OOF["Cost-Ordered GroupKFold OOF (72% budget)"]
        CE["OOF Caruana Ensemble (LogLoss / RMSE)"]
        CG["Cross-Fitted Platt Gate (Brier-guarded)"]
        MM["Early / Late / Hybrid Fusion + Drop-One Stress"]
    end

    subgraph Canonical["Canonical V7.5 Persistence (Zero Duplication)"]
        CAS["ArtifactRegistry (CAS SHA-256)"]
        EXP["ExperimentStore (SQLite)"]
        WAL["WalEventLedger (Hash-Chained)"]
        KA["KnowledgeAtlas (Provenance Graph)"]
    end

    T --> DQ --> RP --> SH --> OOF --> CE --> CG
    M --> FF --> MM
    RC --> Exec
    CG --> Canonical
    MM --> Canonical
```

- **Strict rank vs semantics separation:** `NDTensorContract.validate()` checks modality-specific `axis_roles` (e.g., `(N, C, H, W)` vs `(T, D, H, W)`) and required metadata (`color_space`, `encoding`, `units`, `coordinate_frame`, `time_unit`) before any execution begins.
- **Classic isolation:** `amde_v8.discovery_engine` has **zero eager imports** of `numpy`, `scipy`, `sklearn`, `lightgbm`, `xgboost`, `catboost`, `torch`, or `transformers` (`PR-010`).

---

## 3. Scored Selection of the Defining V8 Breakthrough

| Candidate | User Value | Scientific Value | Perf Impact | Arch Leverage | Feasibility | Compat Risk | Compute | Evidence | Maint Cost | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| **B1. `AdaptiveDiscoveryEngine` (`src/amde_v8/discovery_engine.py`)** | **5** | **5** | **5** | **5** | **5** | **1** | Low CPU | Direct V7.1.1 vs V8 Slice 1 vs V8 Adaptive benchmark + multimodal stress + replay | Low | **SELECTED & IMPLEMENTED** |
| B2. AIM V3 Non-OpenML Corpus (`+56` independent families) | 3 | 5 | 1 | 2 | 2 | 1 | Low | Requires 104 untouched holdouts with verified licenses | Med | Level 2 (requires external curation) |
| B3. Labeled Natural-Image / Speech Accuracy & Quantization | 4 | 3 | 4 | 2 | 3 | 1 | Med-High | Labeled ImageNet/LibriSpeech subset metrics | Med | Level 2 |

**Why B1 is the defining leap beyond V7.1.1:**
Instead of building another isolated helper module, B1 **integrates 7 previously disconnected V8 subsystems onto the single canonical V7.5 persistence/resource stack**, delivering real capabilities V7.1.1 lacks: N-D contract enforcement, leak-free train-only data-quality & drift diagnostics, single-rung multi-fidelity screening with cost-ordered linear anchor preservation, Pareto `(loss, elapsed_ms)` frontier reporting, leak-free OOF Caruana ensembling for **both** classification log-loss and regression RMSE, cross-fitted Brier-guarded Platt calibration, missing-modality stress testing, and hash-chained verifiable replay (`verify_and_replay_bundle`).

---

## 4. Scope Honesty & Subsystem Boundaries

- **Implemented & integration-tested:** `AdaptiveDiscoveryEngine` (`tabular` + `multimodal`), `verify_and_replay_bundle`, `amde_v8.capability_registry` updates.
- **Preserved unchanged:** `src/amde/wrapper.py` (V7.1.1), `src/amde_v8/pipeline.py` (Slice 1), all AIM V1/V2 holdout evidence, `SHA256SUMS.txt`.
- **Honest limitations / blockers:**
  - `ResourceControllerV2` reports `memory_limit_enforced: false` (`MONITORED`) unprivileged on WSL2/CI runners.
  - `VOI` remains `UNCALIBRATED` (`56` independent families short of frozen V3 target).
  - Pretrained vision/audio providers lack labeled natural-image accuracy and speech WER benchmarks; `video`, `graph` GNN, `3D`, `4D` remain non-neural baselines.
  - `pyproject.toml` base dependencies still bundle GBDTs/`pandas`/`matplotlib` for `v7.1.1` compatibility.
  - No cryptographic artifact signing yet (`UNSIGNED_SHA256_VERIFIED_ONLY`).
