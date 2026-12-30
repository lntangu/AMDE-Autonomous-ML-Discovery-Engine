# `benchmarks/` — Benchmark Campaigns & Raw Evidence

> **Immutability rule:** Never overwrite or delete historical raw JSONL/CSV benchmark evidence. Create a new versioned directory for new campaigns.

| Path | Classification | Description |
|---|---|---|
| `benchmarks/v8_track_a/` | Current V8.0.0 evidence | Independent constrained Track-A campaign (`31` tasks × `3` folds × `9` systems = `837` fold-runs + `rerun5` reproducibility audit; participant: `amde_automl==8.0.0[v7-compat]`). Report: [`v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md). Note: `env_full/pip_freeze_*.txt` and `env_rerun5/pip_freeze_*.txt` are intentionally duplicated to prove `0/9` environment drift. |
| `benchmarks/independent_v711/` | V7.1.1 smoke protocol | Independent V7.1.1 smoke runner and protocol |
| Other historical files | Historical provenance | V7 OMEGA v3.0 / v3.1 suites & adapters |
