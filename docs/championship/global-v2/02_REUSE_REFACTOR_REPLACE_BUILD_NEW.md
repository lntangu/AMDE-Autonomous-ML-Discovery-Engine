# 02 — Mandatory Reuse / Refactor / Replace / Build New Analysis

**Machine-Readable Source of Truth:** [`reuse_matrix.json`](./reuse_matrix.json)  
**Total Estimated Engineering Effort:** **`150.0` Person-Days (PD)** (evaluated by actual engineering complexity, not LOC)

## 1. Subsystem Matrix

| # | Subsystem | Actual State | Effort (PD) | Reuse % | Refactor % | Replace % | Build New % | Sum | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Arena Protocol & Schemas | `protocol.py`, `config.py`, `schema.py` verified | 8.0 | 35% | 35% | 0% | 30% | 100% | Extend V2.1 with GC2 Protocol 2.0.0 & JSON Schemas |
| 2 | Competitor Registry & Adapters | `registry.py` + 3 AutoML & 7 model adapters | 18.0 | 25% | 35% | 10% | 30% | 100% | Refactor registry + add AMDE V7.1 + 5 new AutoML adapters |
| 3 | Dataset Registry & Preprocessing | `splits.py` + `leakage_audit.py` solid; 8-task staging | 14.0 | 30% | 30% | 15% | 25% | 100% | Keep split/audit; fix cat encoding; scale to 62 tasks + 8 shifts |
| 4 | Official Runner & Sandbox | Single Docker image + `container_runner.py` | 16.0 | 30% | 25% | 25% | 20% | 100% | Reuse Docker hardening; replace monolith with per-entrant images + fix RSS |
| 5 | Statistics & Ranking | Bootstrap + Holm valid; `-rmse`, fallback AUC, order-Elo flawed | 12.0 | 30% | 35% | 15% | 20% | 100% | Reuse bootstrap/Holm; replace `-rmse` & Elo with `norm_rmse_skill` & BT-MLE |
| 6 | Immutable Evidence & Provenance | `hashing.py`, `manifest.py`, `verifier.py` production-grade | 8.0 | 55% | 20% | 0% | 25% | 100% | Reuse write-once SHA-256 bundles; add append-only event hash chain |
| 7 | Execution Orchestration | Sequential `automl.py` seed shards | 16.0 | 15% | 15% | 10% | 60% | 100% | Build 1,367 budget enforcer, queue, idempotent retry, adaptive controller |
| 8 | Observatory Frontend | Static V7.1 PWA (`web/index.html`) | 20.0 | 15% | 10% | 0% | 75% | 100% | Preserve V7.1 PWA; build `web/observatory/` (9 views, 2D/3D, SSE) |
| 9 | Backend, Telemetry & Event Storage | Non-existent in V2.1 | 16.0 | 0% | 0% | 0% | 100% | 100% | Build SQLite WAL store + read-only FastAPI + SSE stream |
| 10 | Governance & Documentation | V2.1 Charter/Rulebook/Threat Model solid baseline | 10.0 | 30% | 25% | 0% | 45% | 100% | Extend with SAP, RFC amendments, COI, appeals, dataset challenges |
| 11 | CI & Release Integrity | `arena-validation.yml`, `verify_v7_1_public_surface.py` | 12.0 | 40% | 20% | 0% | 40% | 100% | Preserve existing gates; add GC2 schema, budget, stats, API, UI tests |

## 2. Effort-Weighted Totals & Refutation of the 45% Savings Hypothesis

- **Pure Reuse:** `37.50 PD` (**`25.00%`**)
- **Refactor:** `32.40 PD` (**`21.60%`**)
- **Replace:** `11.30 PD` (**`7.53%`**)
- **Build New:** `68.80 PD` (**`45.87%`**)
- **Effective Net Work Saved** (counting `100%` of Reuse + `40%` of Refactor effort avoided relative to greenfield): `37.50 + 0.40 * 32.40 = 50.46 PD` -> **`33.64%`** (`50.46 / 150.0`).

**Conclusion:** The earlier heuristic estimate of `~45%` total work saved is **over-optimistic and refuted**. While V2.1 provides high-leverage foundations in cryptographic bundle verification (`55%` reuse), dataset leakage auditing, clustered bootstrap/Holm primitives, and Docker hardening, Global Championship II requires net-new engineering for the entire Observatory backend/SSE (`100%` new), Observatory 2D/3D UI (`75%` new), adaptive 1,367 orchestration (`60%` new), and multi-container isolation for heterogeneous AutoML competitors.
