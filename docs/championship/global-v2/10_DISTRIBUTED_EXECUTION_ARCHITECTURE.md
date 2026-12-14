# 10 — Distributed Execution Architecture

## 1. 11-Component Separation of Concerns

| Component | Responsibility | Implementation Status |
|---|---|---|
| 1. **Control Plane** | Campaign registration, 1,367 budget enforcer, Stage A/B gate | Implemented (`budget.py`, `protocol.py`) |
| 2. **Scheduler** | Tiered, fairness-invariant job ordering (`AdaptiveBenchmarkController`) | Implemented (`adaptive.py`) |
| 3. **Queue** | Durable job queue with visibility timeouts & lease heartbeats | Architecture spec (local SQLite/Redis for cluster) |
| 4. **Worker Orchestration** | Fail-closed preflight + hardened `docker run` container dispatch (`--network=none --read-only --user 10001:10001`, zero pickle, zero `y_test` staging) | Implemented (`runner.py`, `scripts/gc2_container_worker.py`); blocked on host Docker daemon (`G6`) |
| 5. **Dataset Staging** | Pre-materialized SHA-256 Parquet + dtype schema JSON (native categorical/string/boolean preservation) across `62` verified OpenML tasks | Implemented & Verified (`datasets.py`, `dataset_staging_manifest.json`) |
| 6. **Competitor Runtime** | `11` pinned per-entrant non-root Dockerfiles (`python:3.11/3.12-slim-bookworm`) + V2.1 `Dockerfile.official` | Dockerfiles + static checks verified (`docker/gc2/*`); daemon builds blocked (`G6`) |
| 7. **Evaluation Service** | Post-fit scoring strictly outside competitor container | Implemented (`statistics.py`) |
| 8. **Evidence Store** | Write-once SHA-256 bundles + append-only hash-chained events | Implemented (`manifest.py`, `verifier.py`, `store.py`) |
| 9. **Statistical Engine** | Clustered bootstrap, BT-MLE, Holm-Bonferroni, 8 leaderboards | Implemented (`statistics.py`) |
| 10. **Public Read-Only API** | FastAPI `GET`-only REST + SSE `/api/v2/events/stream` | Implemented (`api.py`) |
| 11. **Observatory** | Static/live 9-view dashboard + 2D/3D visualizations | Implemented (`web/observatory/*`) |

## 2. Run Lifecycle, Idempotency & Recovery
- **7-State Machine:** `QUEUED -> INITIALIZING -> RUNNING -> EVALUATING -> COMPLETED | FAILED | CANCELLED` (enforced by `validate_state_transition()`; terminal states allow zero outgoing transitions).
- **Idempotency:** Primary attempts keyed uniquely by `(stage, entrant_id, dataset_id, seed)`; events deduplicated by `event_id`; retries require explicit `attempt_number + 1` and allowed `FailureClass`.
- **Public Boundary:** The Observatory frontend and public API are strictly read-only (`405` on mutations) and hold zero worker control credentials.
