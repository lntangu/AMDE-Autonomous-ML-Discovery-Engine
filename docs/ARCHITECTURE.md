# AMDE System Architecture

AMDE organizes three cleanly separated subsystems under `src/amde/` so stable tabular AutoML users never incur experimental dependencies, and benchmarking harnesses cannot cross-contaminate AutoML models.

---

## End-to-End Flow

```
  Input Data (X, y)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Track A: Tabular AutoML (amde.wrapper / amde.engine)                │
  │                                                                     │
  │  TabularPreprocessor (train-only fit)                               │
  │       │                                                             │
  │       ▼                                                             │
  │  duplicate_aware_train_val_split ──▶ Optional SealedHoldoutTest     │
  │       │                                                             │
  │       ▼                                                             │
  │  AMDE4Engine (EGADA Bandit + TPE/Evolution/Random/LocalRefinement)  │
  │       ├──▶ CandidateDeduplicator (canonical genome SHA-256)         │
  │       ├──▶ StandardEvaluationPipeline (LGBM, XGB, CatBoost, sk)     │
  │       ├──▶ ParetoArchive (val_loss, latency_ms, memory_mb)          │
  │       └──▶ EventLedger (SQLite WAL SHA-256 chain)                   │
  │       │                                                             │
  │       ▼                                                             │
  │  DynamicStackingEnsemble (Top-K OOF L2 Super Learner -> full refit) │
  └─────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────┐
  │ Track B: Symbolic Method Discovery (amde.v6)                        │
  │                                                                     │
  │  Typed AlgIR Optimizer AST (m_t, v_t, delta_t; 22 vectorized ops)   │
  │       ├──▶ EGraph Congruence Closure (algebraic deduplication)      │
  │       ├──▶ BehavioralProbe (zero-grad / non-descent filters)        │
  │       ├──▶ 4D BehavioralMAPElites + Wake-Sleep MotifLibrary         │
  │       └──▶ ControlledMetaDiscovery (strict validation rollback gate)│
  └─────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────┐
  │ Track C: Championship Arena (amde.arena, Protocol 1.0.0)            │
  │                                                                     │
  │  Pinned Suites ──▶ Category-Separated Runners ──▶ Bundle + SHA-256  │
  │  (AutoML / Discovery / Novelty)  + Holm-Adjusted Task Cluster Stats │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Module Ownership Map

| Package Path | Role | Details Reference |
|---|---|---|
| `src/amde/__init__.py` | PEP 562 lazy root exports (`__version__` `"7.1.1"`, `AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`, etc.) | [`src/amde/__init__.py`](../src/amde/__init__.py) |
| `src/amde/wrapper.py` | `AMDEClassifier`, `AMDERegressor`, `DynamicStackingEnsemble`, `DynamicStackingRegressor`, phase budget ledger | [`docs/AMDE_5_ARCHITECTURE.md`](AMDE_5_ARCHITECTURE.md) |
| `src/amde/engine.py` | Multi-objective search orchestrator (`AMDE4Engine`) | [`docs/AMDE_5_ARCHITECTURE.md`](AMDE_5_ARCHITECTURE.md) |
| `src/amde/runtime/amde2.py` | `AMDE2Manager` & `Guardian` lifecycle, hard-deadline enforcement, fault backoff, failure-atomic shutdown & Job Object cleanup | [`docs/AMDE2_ARCHITECTURE.md`](AMDE2_ARCHITECTURE.md) |
| `src/amde/hardware/profile.py` | Fast-path `HardwareProfile.detect()` (avoids cold `import torch` during CPU CLI/search) | [`docs/launch/PERFORMANCE_PROFILE.md`](launch/PERFORMANCE_PROFILE.md) |
| `src/amde/ledger/event_ledger.py` | Async SQLite WAL event logger with cumulative SHA-256 hashing | [`docs/v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md`](v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md) |
| `src/amde/evaluation/` | `StandardEvaluationPipeline` + single-use `SealedHoldoutTest` | [`src/amde/evaluation/pipeline.py`](../src/amde/evaluation/pipeline.py) |
| `src/amde/v6/` | Experimental SE-QDM symbolic discovery, `AlgIR`, `EGraph`, `AdaptiveExecutionPlanner`, portable C99 kernel | [`docs/AMDE_V6_ARCHITECTURE.md`](AMDE_V6_ARCHITECTURE.md) |
| `src/amde/v7/` & `rust/crates/amde_py/` | V7.1 CUDA-free Rust/PyO3 native bridge (`amde-v7-native`), validation-frozen OOD discovery, ACR dispatch & Python fallback | [`../ARCHITECTURE.md`](architecture/ARCHITECTURE.md) |
| `src/amde/arena/` | Category-separated AutoML/Discovery/Novelty Championship runner, verifier, leaderboard builder | [`docs/championship/MASTER_RULEBOOK.md`](championship/MASTER_RULEBOOK.md) |
| `web/` | 100% static Cloudflare Pages PWA (`v7_1_confirmatory.json`, `demo_runs.json`, historical `research_results.json` & `arena_display.json`) | [`web/README.md`](../web/README.md) |

---

## Architectural Guardrails

1. **Zero Cross-Split Leakage:** `TabularPreprocessor` fits imputers, scalers, and encoders strictly on training partitions before transforming validation/test splits.
2. **Process-Isolated Ledger Persistence:** Every `EventLedger` runs a dedicated writer thread with explicit `flush()`/`close()` lifecycle guarantees so Windows file locks (`WinError 32`) are eliminated before temp-dir cleanup.
3. **In-Process Holdout Scope:** `SealedHoldoutTest` enforces a single-use token check to prevent accidental leakage inside a search loop, while OS-level sandbox isolation belongs to `amde.v6.sandbox` and offline Docker execution in `amde.arena.runners.container_runner`.
