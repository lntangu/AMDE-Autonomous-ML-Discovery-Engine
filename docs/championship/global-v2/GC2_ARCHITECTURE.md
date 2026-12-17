# AMDE Global Championship II (Protocol 2.0.0) — Authoritative System Architecture

**Protocol Version:** `2.0.0` (`AMDE-GC2-ULTIMATE-001`)
**Frozen Candidate Baseline:** `3e3275546c6ddf63eccfd1aaa91424d73a7a7574` -> Remediated Python Branch `remediation/gc2-antigravity`
**Immutable Core Engine Baseline:** `v7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, PyPI `amde-automl==7.1.1` & `amde-v7-native==7.1.1`)

---

## 1. End-to-End Execution & Trust Boundary Architecture

```
  [Frozen 62-Dataset Staged Store + dataset_staging_manifest.json (SHA-256)]
                                      |
          (X_train, y_train, X_val, y_val, X_test ONLY — NO y_test)
                                      v
  +------------------------------------------------------------------------+
  | Federated Worker (cli.py cluster-worker / FederatedWorkerClient)       |
  | - OFFICIAL_SANDBOXED requires live `docker info` runsc runtime check   |
  | - Must run inside pinned container (`--network=none`, `--read-only`,   |
  |   non-root 10001:10001, `--memory-swap==--memory`, `--pids-limit=256`, |
  |   canonical `approved_image_digest` verification)                      |
  | - Emits predictions (`y_test_pred`, `y_test_proba`) + artifact SHA-256 |
  +------------------------------------------------------------------------+
                                      |
          POST /api/v2/control/tasks/artifact (EVALUATING; no y_test score)
                                      v
  +------------------------------------------------------------------------+
  | Control Plane (ClusterTaskRegistry / Cloudflare Worker + D1)           |
  | - Validates active lease (`task_id`, `lease_id`, `attempt_number`)     |
  | - Validates non-expired lease (`lease_expires_utc >= now`)             |
  | - Rejects synthetic pings & self-asserted official qualifications      |
  +------------------------------------------------------------------------+
                                      |
          Trusted Referee (referee-evaluate / referee_score_prediction_artifact)
                                      v
  +------------------------------------------------------------------------+
  | Evaluator Holdout Scoring & Evidence Ledger                            |
  | - Loads protected `y_test` + `y_train` from verified staged bundle     |
  | - Verifies `prediction_artifact_sha256`, `y_test_absent_verified`,     |
  |   prediction shapes/finiteness/probabilities (never silently clips)    |
  | - Computes fixed-baseline cohort-independent skill score in [-1, 1]    |
  | - Persists immutable SHA-256 evidence bundle & hash-chained event      |
  +------------------------------------------------------------------------+
```

---

## 2. Core Python Components (`src/amde/arena/gc2/`)

| Module | Primary Responsibility | Key Invariants Enforced |
|---|---|---|
| `protocol.py` | Frozen `2.0.0` constants, tier policy (`small` 60s / `medium` 180s / `large` 300s, `4` threads), lifecycle state machine, and budget caps | `MAX_CAMPAIGN_EXECUTIONS = 1367` (`1350` scheduled + `17` infra contingency), valid state transitions |
| `datasets.py` | 62-dataset OpenML catalog (`32` Stage A + `30` Stage B), split builders, SHA-256 verification, `FROZEN_STAGE_A_DATASET_IDS` & `FROZEN_STAGE_B_DATASET_IDS` | Zero train/val/test leakage, zero Stage A/B family overlap, dtype preservation (`Categorical`, nullable int, string) |
| `adapters.py` | Standardized 10 Main Track + 2 Track B AutoML adapters (`GC2_ADAPTER_REGISTRY`) | Offline operation, strict seed/thread enforcement, H2O class-column alignment, PyCaret multiclass `Log Loss` registration |
| `runner.py` | Container dispatch (`_execute_in_official_container`), `probe_live_gvisor_runtime()`, `execute_worker_task()`, `referee_score_prediction_artifact()`, `evaluate_campaign_preflight()` | Fail-closed live `runsc`, no `runc` fallback, host-measured authoritative wall time, runtime split leakage check, canonical `SHA256SUMS.txt` preflight |
| `statistics.py` | Fixed-baseline metrics, two-part failure accounting, paired sign-flip + Holm inference, ROPE (`±0.01`), clustered bootstrap (`2000` reps), Bradley-Terry MLE | Frozen 30-dataset Stage B denominator (`FROZEN_STAGE_B_DATASET_IDS`), non-clipping domain rejection (`INVALID_ARTIFACT`), synthetic telemetry -> `INVALIDATED` |
| `cluster.py` | SQLite control-plane state (`ClusterTaskRegistry`) and HTTP/local client (`FederatedWorkerClient`) | Identity-locked worker registration, canonical `approved_image_digest`, fenced `active_leases` heartbeats, expired-lease rejection, `17`-retry cap, `cluster_prediction_artifacts` |
| `store.py` | Persistent campaign/run/event/bundle storage (`ObservatoryStore`), secret scrubber, hash-chain & `remote://` blob SHA verification | Append-only event hash chain, `evidence_bundles` + `cluster_evidence_blobs` dual-table SHA verification, campaign-scoped leaderboard isolation |
| `api.py` & `cli.py` | FastAPI Observatory/control server and `amde-gc2` CLI entrypoints (`cluster-worker`, `referee-evaluate`, `preflight`, `run-staged-dry-run`) | Official vs demo token scoping, `KeyError -> 404`, no synthetic scoring on `OFFICIAL_SANDBOXED` |

---

## 3. Worker Lifecycle & Budget Invariants

1. **Enqueue (`cluster-seed` / `enqueue_stage_tasks`):** Disallows mixing officiality in an existing campaign; enforces canonical `sha256:<64 hex>` `approved_image_digest` on `OFFICIAL_SANDBOXED` tasks; enforces `scheduled_cap <= 1350`.
2. **Lease & Heartbeat:** Tasks transition `QUEUED -> LEASED -> RUNNING`. Heartbeats carry `active_leases: [{task_id, lease_id, attempt_number}]` and cannot extend expired leases (`lease_expires_utc >= now`).
3. **Contingency Reaper:** Expired `LEASED`/`RUNNING` leases consume up to `17` infra-only retry slots (`attempt_number == 1 -> attempt_number == 2`, `is_contingency_retry = 1`); additional expired leases transition terminally to `FAILED`.
4. **Artifact & Referee Completion:** Worker submits raw predictions (`LEASED|RUNNING -> EVALUATING`); trusted referee evaluates against `y_test` and transitions `EVALUATING -> COMPLETED|FAILED`. Only `referee_evaluated=True` + `REAL_GVISOR_CONTAINER` + `docker_runtime='runsc'` + `y_test_absent_verified=True` + matching `image_digest` + 64-char `prediction_artifact_sha256` may close an `OFFICIAL_SANDBOXED` task as `COMPLETED`.

---

## 4. Infrastructure & Governance Components (Codex-Owned / Open Boundaries)

- **Cloudflare Worker (`infra/cloudflare-gc2/src/index.mjs`) & D1 (`migrations/0001_init.sql`, WIP `0002_security_reservations.sql`):** Currently contains untested Codex WIP implementing OIDC token exchange (`/api/v2/control/worker-token`), `GC2_ADMIN_TOKEN` separation, D1 reservation tables, fenced `active_leases` heartbeats, and `approved_image_digest` checks. Must finish reconciliation, add `/api/v2/control/tasks/artifact` + referee-gated official scoring, fix `/api/v2/leaderboards` Option-A stats & `/overview?officiality=demo`, and pass Miniflare/D1 integration tests before deployment.
- **GitHub Actions (`.github/workflows/gc2-federated-worker.yml`):** Owned by Codex (`T09`); must migrate to `ubuntu-24.04` with live `runsc`, OIDC token exchange, `--submit-artifacts-only`, and shell-injection-safe inputs.
- **Public Observatory (`web/observatory/observatory.js`):** Owned by Codex (`T09`); must suppress demo/synthetic fallback when rendering `OFFICIAL_SANDBOXED` view.
