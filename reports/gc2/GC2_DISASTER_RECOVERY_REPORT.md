# GC2 Disaster Recovery & Persistence Report

**Date:** `2026-12-17`  
**Implementation:** `src/amde/arena/gc2/store.py`, `src/amde/arena/gc2/budget.py`, `src/amde/arena/gc2/runner.py`  
**Verdict:** **`PASS (Local SQLite WAL & Crash-Resume Controls)` / `NOT RUN (Production Host Backup/Restore)`**

---

## 1. Recovery Capabilities & Controlled Verification

| Scenario | Implementation & Evidence | Status |
|---|---|---|
| **Stranded In-Flight Runs After Crash** | `ObservatoryStore.reconcile_interrupted_runs()` transitions non-terminal runs (`QUEUED`, `INITIALIZING`, `RUNNING`, `EVALUATING`) to `FAILED` (`HARDWARE_INTERRUPT`) and appends hash-chained `RUN_FAILED` events. | `PASS` (`test_runner_crash_recovery_reconciles_stranded_runs_and_restores_budget`) |
| **Orchestrator Restart & Budget Cap Restoration** | `GC2CampaignRunner.resume_from_store()` + `CampaignBudgetEnforcer.restore_from_records()` reconstructs `total_attempts`, `scheduled_attempts`, `contingency_attempts`, `seen_primary_keys`, and `completed_keys` from durable SQLite records without resetting the `1,367` hard cap. | `PASS` (`test_runner_crash_recovery_reconciles_stranded_runs_and_restores_budget`) |
| **Duplicate Job / Bundle Overwrite Protection** | `execute_attempt()` rejects overwriting existing `evb_{run_id}` directories (`FileExistsError`), `append_event()` deduplicates by `event_id`, and `upsert_campaign()` blocks mutating frozen `OFFICIAL_SANDBOXED` campaign specs. | `PASS` (`test_official_sandboxed_dispatches_hardened_docker_container_without_y_test`, `test_official_campaign_spec_immutability_enforced`) |
| **Container Timeout Orphan Cleanup** | `_execute_in_official_container()` assigns unique `--name` and invokes `docker rm -f <container_name>` on `subprocess.TimeoutExpired`. | `PASS (Mocked)` (`test_official_sandbox_timeout_cleans_up_container_and_gvisor_runtime_flag`) |
| **Event Hash Chain & Bundle Integrity** | SQLite WAL (`PRAGMA busy_timeout=30000`, `BEGIN IMMEDIATE`) + `verify_event_chain()` detects SQL column tampering and payload mutations; `verify_run_bundle()` detects tampered `results.json`. | `PASS` (`test_state_transitions_idempotency_hash_chain_and_demo_isolation`, `test_observatory_api_readonly_sse_security_and_concurrency`) |
| **SSE Disconnect & Reconnect Replay** | `EventSource` tracks `lastSeq`; API honors `Last-Event-ID` / `since_seq` replay cleanly. | `PASS` (`test_observatory_api_readonly_sse_security_and_concurrency`) |
| **Off-Host DB Backup / Production Restore** | No production DB/host provisioned yet; live multi-worker failover & off-host snapshot restore drill not executed. | `NOT RUN` (Blocked on production host provisioning) |

---

## 2. Recovery Objectives (Target vs Measured)

- **RPO (Local SQLite WAL):** `0` committed events/runs lost across process restart (`WAL` + `BEGIN IMMEDIATE` per transition).
- **RTO (Local Runner Resume):** `< 1s` for SQLite reconciliation + enforcer state restoration on test DB (`62` datasets / `1,367` max rows).
- **Limitation:** Single-node SQLite WAL provides local crash durability only; production deployment must add periodic off-host backups (DB + `evb_*` evidence root) and verify restore prior to official launch.
