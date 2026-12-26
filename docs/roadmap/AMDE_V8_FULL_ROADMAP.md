# AMDE V8 FULL Roadmap & Phase Status

| Phase | Scope | Current State |
|---|---|---|
| **Handoff** | PR #45 merged to `main` (`fbab409763fcabcf84e5a241b2a3331ebde43296`), 5 branches synced, 10 PRs closed, Ruleset `30495101` active | `DONE` (post-merge CI notes: `51782710817` Windows `test_pure_time_budget_stacking_deadline_guard` timing overrun; `51782710911` macOS cancelled) |
| **AF** | `UniversalTaskSpec`, `ExecutionLifecycleRecord`, `CapabilityRegistry` | `IMPLEMENTED_AND_TESTED` |
| **AG** | `task_intelligence.py` (quality, leakage, safe abstention, router/frontier hooks) | `IMPLEMENTED_AND_TESTED` |
| **AH** | `nd_engine.py` (`ChunkedNDArrayStore`, `SparseCOO`, lazy NumPy/PyArrow/Parquet) | `IMPLEMENTED_AND_TESTED` |
| **AI** | 9 CPU-first end-to-end modalities + cross-modal early/late/hybrid fusion | `IMPLEMENTED_AND_TESTED` (neural backbones `DEFERRED`) |
| **AJ** | `primitive_library.py` (AST-free primitives, idempotent rewrite, held-out gate) | `IMPLEMENTED_AND_TESTED` |
| **AK** | `adaptive_compute.py` + `algorithm_ecosystem.py` (supervised/unsupervised/16 stdlib optimizers) | `IMPLEMENTED_AND_TESTED` (hard OS RAM cap unavailable unprivileged) |
| **AL** | `failure_diagnosis.py` (AGKTI-linked diagnosis + explicit backdoor `LinearSCM`) | `IMPLEMENTED_AND_TESTED` |
| **AM** | `sdk.py` + 5 new zero-heavy-ML `amde-v8` CLI commands | `IMPLEMENTED_AND_TESTED` |
| **AN** | `scripts/run_v8_global_benchmark.py` + `evidence/` matrices | `EXECUTED_WITH_ENV_LIMITATIONS` (AutoGluon/auto-sklearn/H2O absent; FLAML/LightGBM blocked by missing `libgomp.so.1`) |

## Next Milestones (Outside Current Pass)
1. Install `libgomp1` / clean benchmark container to execute fair multi-seed head-to-head runs against AutoGluon, Auto-sklearn, FLAML, and H2O.
2. Collect `n >= 42..104` independent dataset clusters for VOI probability calibration.
3. Optional neural provider packs (`full[vision]`, `full[nlp]`, `full[audio]`, `full[gnn]`) using `ModalityProvider`.
4. Plan a scoped `v7.5.x` delta addressing Windows `src/amde/wrapper.py:2319` finalization/stacking overhead (`test_pure_time_budget_stacking_deadline_guard`).
