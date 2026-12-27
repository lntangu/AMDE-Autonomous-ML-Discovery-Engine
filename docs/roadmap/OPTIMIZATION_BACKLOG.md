# AMDE V8 Optimization Backlog

Dependency graph: [`evidence/optimization_dependency_graph.json`](../../evidence/optimization_dependency_graph.json).

## Completed in Current Campaign (`OPT-01`–`OPT-07`)

- `OPT-01`: Audio lazy `numpy.fft.rfft` fast path with `< 1e-12` pure-Python DFT fallback parity.
- `OPT-02`: Distributed WAL precomputed path strings + `commit_worker_results_batch` (durability & watermark preserved).
- `OPT-03`: 4D spatiotemporal streaming descriptor, supervised classification/regression/causal forecasting, FIFO & receipt-contract fixes.
- `OPT-04`: 3D spatial anisotropic spacing, Ridge regression, and finite-voxel guard.
- `OPT-05`: Cross-modal finite guards and modality-dropout stress test (`scores_calibrated: False`).
- `OPT-06`: Vectorized `_caruana_regression_weights` + opt-in FISTA `mode="simplex"` and `early_stop=False`.
- `OPT-07`: Cooperative timeout transparency in `AdaptiveDiscoveryEngine.resource_report`.

## Prioritized Remaining Backlog (`OPT-08`–`OPT-13`)

| ID | Priority | Gate / Dependency | Item | Acceptance Criterion |
|---|---|---|---|---|
| `OPT-08` | HIGH | `OPT-06` + `n >= 12` real regression datasets | Evaluate promoting `mode="simplex"` or `early_stop=False` to default | Holm-Bonferroni (`m=5`, `alpha=0.05`) across `>= 12` independent real regression families without variance/runtime regression |
| `OPT-09` | MEDIUM | `OPT-03` | Subprocess-isolated replay verification for 4D/multimodal pipelines | Flip `isolated_replay=True` only after fresh child-process verifier executes end-to-end |
| `OPT-10` | MEDIUM | `OPT-02` + staging infra | Live multi-node WAL / S3 / Redis integration testing | Fault-injection failover tests across separate hosts (never claim from local single-node SQLite) |
| `OPT-11` | MEDIUM | `OPT-01`, `OPT-03..05` | Real labeled audio, 3D, 4D, and multimodal external corpora evaluation | License-verified non-synthetic benchmarks with explicit train/val/test isolation |
| `OPT-12` | HIGH | Owner approval (V8.0.0 PR) | Manifest/layout bump & package identity transition — see [AMDE_V8_0_PACKAGE_IDENTITY_PLAN.md](../releases/AMDE_V8_0_PACKAGE_IDENTITY_PLAN.md) (`pyproject.toml` `7.1.1 -> 8.0.0`, split extras, `cryptography>=50.0.0`, `setuptools>=84.1.0`, `MANIFEST.in` pruning, 37 frozen root clutter files) | Updated `SHA256SUMS_V8.txt` + clean 3-profile offline install + cross-OS CI |
| `OPT-13` | HIGH | `OPT-06`, `OPT-07` + compute | Execute `benchmarks/run_amlb_v8_adapter.py` on external AMLB/TabArena suites | Multi-competitor comparison with full failure/timeout/RAM accounting |
