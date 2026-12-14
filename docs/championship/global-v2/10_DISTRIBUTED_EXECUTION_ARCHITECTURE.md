# 10 — Distributed Execution Architecture

## 1. 11-Component Separation of Concerns

| Component | Responsibility | Implementation Status |
|---|---|---|
| 1. **Control Plane** | Campaign registration, 1,367 budget enforcer, Stage A/B gate | Implemented (`budget.py`, `protocol.py`) |
| 2. **Scheduler** | Tiered, fairness-invariant job ordering (`AdaptiveBenchmarkController`) | Implemented (`adaptive.py`) |
| 3. **Queue** | Durable job queue with visibility timeouts & lease heartbeats | Architecture spec (local SQLite/Redis for cluster) |
| 4. **Worker Orchestration** | Ephemeral per-entrant container dispatcher (`amde-gc2-*`) | V2.1 `container_runner.py` + per-entrant Dockerfiles needed |
| 5. **Dataset Staging** | Pre-materialized SHA-256 `.npz`/Parquet with native categorical metadata | V2.1 `staging.py` (needs string categorical preservation) |
| 6. **Competitor Runtime** | Isolated non-root container (`--network=none --read-only`) | V2.1 `Dockerfile.official` + per-entrant images |
| 7. **Evaluation Service** | Post-fit scoring strictly outside competitor container | Implemented (`statistics.py`) |
| 8. **Evidence Store** | Write-once SHA-256 bundles + append-only hash-chained events | Implemented (`manifest.py`, `verifier.py`, `store.py`) |
| 9. **Statistical Engine** | Clustered bootstrap, BT-MLE, Holm-Bonferroni, 8 leaderboards | Implemented (`statistics.py`) |
| 10. **Public Read-Only API** | FastAPI `GET`-only REST + SSE `/api/v2/events/stream` | Implemented (`api.py`) |
| 11. **Observatory** | Static/live 9-view dashboard + 2D/3D visualizations | Implemented (`web/observatory/*`) |

## 2. Run Lifecycle, Idempotency & Recovery
- **7-State Machine:** `QUEUED -> INITIALIZING -> RUNNING -> EVALUATING -> COMPLETED | FAILED | CANCELLED` (enforced by `validate_state_transition()`; terminal states allow zero outgoing transitions).
- **Idempotency:** Primary attempts keyed uniquely by `(stage, entrant_id, dataset_id, seed)`; events deduplicated by `event_id`; retries require explicit `attempt_number + 1` and allowed `FailureClass`.
- **Public Boundary:** The Observatory frontend and public API are strictly read-only (`405` on mutations) and hold zero worker control credentials.
