# AMDE V8 Experiment Workstream

Structured research and experimental consolidation across Slice 2, V7.5 benchmarks, and Phases AA–AE. **Production boundary:** merging research records does **not** promote experimental code into production defaults.

## Directory Structure
- [`hypotheses/HYPOTHESES_LEDGER.md`](hypotheses/HYPOTHESES_LEDGER.md)
- [`algorithms/ALGORITHM_INVENTORY.md`](algorithms/ALGORITHM_INVENTORY.md)
- [`benchmarks/BENCHMARK_CATALOG.md`](benchmarks/BENCHMARK_CATALOG.md)
- [`datasets/DATASET_PROVENANCE.md`](datasets/DATASET_PROVENANCE.md)
- [`results/RESULTS_SUMMARY.json`](results/RESULTS_SUMMARY.json)
- [`negative-results/NEGATIVE_RESULTS_REGISTRY.md`](negative-results/NEGATIVE_RESULTS_REGISTRY.md)
- [`failed-experiments/FAILED_EXPERIMENTS_INDEX.md`](failed-experiments/FAILED_EXPERIMENTS_INDEX.md)
- [`reproducibility/REPRODUCIBILITY_GUIDE.md`](reproducibility/REPRODUCIBILITY_GUIDE.md)
- [`historical/HISTORICAL_ARCHIVE_NOTES.md`](historical/HISTORICAL_ARCHIVE_NOTES.md)
- Machine-readable index: [`INDEX.json`](INDEX.json)

| Experiment ID | Phase | State | Reproducibility | Promotion Status |
|---|---|---|---|---|
| `EXP-SLICE2-OPT-DISCOVERY` | Slice 2 + Phase H audit | `REJECTED` | `REPRODUCIBLE` | PARTIAL (norm_mom_rms retained in experimental pool; HYP-OPT-001 rejected; NO universal claim promoted) |
| `EXP-PHASE-AA-INITIAL-5DS` | Phase AA | `COMPLETED` | `REPRODUCIBLE` | HISTORICAL_BASELINE_ONLY |
| `EXP-PHASE-AB-CORPUS-VOI-1D` | Phase AB | `REPRODUCIBLE` | `REPRODUCIBLE` | DEFERRED (VOI remains uncalibrated) |
| `EXP-PHASE-AC-35FAM-VOI-SELECTOR` | Phase AC | `REPRODUCIBLE` | `REPRODUCIBLE` | DEFERRED (VOI uncalibrated; symmetric selector superseded in Phase AD) |
| `EXP-PHASE-AD-ASYMMETRIC-RISK` | Phase AD | `VALIDATED` | `REPRODUCIBLE` | VALIDATED_SELECTOR_OPT_IN (shadow mode only in pipeline.py, not enabled as default production optimizer) |
| `EXP-PHASE-AE-REGIME-ROUTER` | Phase AE (PR #1) | `VALIDATED` | `REPRODUCIBLE` | SHADOW_MODE_ONLY (integrated read-only in pipeline.py; NOT auto-enabled in production) |
| `EXP-V75-C6-EGRAPH-BATCH-BENCH` | V7.5 C6 | `COMPLETED` | `REPRODUCIBLE` | COMPLETED_BENCHMARK_REFERENCE |
