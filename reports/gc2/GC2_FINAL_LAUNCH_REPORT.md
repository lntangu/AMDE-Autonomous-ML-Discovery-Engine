# AMDE Global Championship II (Protocol 2.0.0) — Authoritative Remediation & Launch-Readiness Report

**Date:** 2026-12-17 (UTC)
**Remediation Lead (Agent A):** Antigravity (`remediation/gc2-antigravity`)
**Frozen Starting Candidate:** `3e3275546c6ddf63eccfd1aaa91424d73a7a7574`
**Immutable Baseline Release:** `v7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, PyPI `amde-automl==7.1.1` & `amde-v7-native==7.1.1`, preserved untouched)
**Authoritative Launch Recommendation:** **`NO-GO`**

> **Supersession Notice:** This report supersedes earlier pre-remediation reports in `reports/gc2/` (including the stale `3e327554` launch report that claimed `13/14` gates `PASS` and `11/11` qualified containers). Independent forensic audit (`GC2_REMEDIATION_COORDINATION/audits/ANTIGRAVITY_INITIAL_AUDIT.md`) identified 16 defects across candidate `3e327554`, including a synthetic SHA-256 score generator in `cluster-worker` (`GC2-F01`), missing Stage B 30-dataset confirmatory denominator enforcement (`GC2-F04`), misleading `tabicl_v2` predictive qualification labeling (`GC2-F09`), and Cloudflare D1 / workflow / UI gaps (`GC2-F02`, `GC2-F03`, `GC2-F05`–`GC2-F08`, `GC2-F11`, `GC2-F16`).

---

## 1. Completed Python Architecture Remediations (Agent A — Antigravity)

| Remediation Area | Findings Addressed | Implemented Changes | Status |
|---|---|---|---|
| **Real Execution & Trusted Referee Path** | `GC2-F01`, `GC2-F02`, `GC2-F10` | Replaced synthetic SHA-256 score loop in `src/amde/arena/gc2/cli.py` (`cluster-worker`) with genuine `GC2CampaignRunner.execute_worker_task(...)` over verified staged data (`load_staged_dataset_splits`) -> prediction artifact hashing (`compute_prediction_artifact_sha256`) -> `referee_score_prediction_artifact(...)` & `cli.py referee-evaluate`. Entrant containers receive `X_train, y_train, X_val, y_val, X_test` and NEVER `y_test`. Synthetic execution exists only behind `--synthetic-demo-only`, strictly blocked in `OFFICIAL_SANDBOXED`, labeled `SYNTHETIC_CONNECTIVITY_PING`, and automatically `INVALIDATED` by statistical aggregation. | `REMEDIATED (Python / CLI / Local DB)` |
| **Fail-Closed gVisor & Runtime Telemetry** | `GC2-F02`, `GC2-F10`, `GC2-F13` | Added live `probe_live_gvisor_runtime()` (`docker info --format '{{json .Runtimes}}'`) failing closed when `runsc` is absent; removed silent `runc` fallback on `OFFICIAL_SANDBOXED`; enforced host-measured authoritative wall time (`max(host_wall_time_s, reported_train_time_s)`); fixed `preflight` `evidence_store_verified` (actually runs `SHA256SUMS.txt` digest check) and live gVisor probe; aligned `GitHubActionsWorkerAdapter.dispatch` CLI inputs (`officiality`, `shard_id`, `max_tasks`). | `REMEDIATED` |
| **Stage B Denominator & Validation** | `GC2-F04`, `GC2-F12`, `GC2-F14` | Exported `FROZEN_STAGE_A_DATASET_IDS` (32) and `FROZEN_STAGE_B_DATASET_IDS` (30) in `datasets.py`. Enforced `expected_stage_b_datasets=FROZEN_STAGE_B_DATASET_IDS` default in `compute_gc2_leaderboards_and_verdict` (`statistics.py`) so partial Stage B coverage returns `INCOMPLETE` instead of shrinking the denominator. Rejected invalid shapes, non-finite values, `< 0` / `> 1` / unnormalized `y_proba`, and missing `y_train` (`require_train_baseline=True` in referee scoring) without silent probability clipping. Enforced `campaign_id` scoping & `bootstrap_reps=2000` in `store.py`. | `REMEDIATED` |
| **Cluster Lease, Contingency & Evidence Integrity** | `GC2-F02`, `GC2-F03`, `GC2-F06` | Added `cluster_prediction_artifacts` table + `submit_worker_prediction_artifact` + `referee_evaluate_task` in `cluster.py`; enforced `lease_expires_utc >= now` and atomic SQL CAS on submissions; fixed `reap_expired_leases` to enforce the `17`-attempt contingency cap across batch loops; recomputed canonical SHA-256 over remote evidence blobs in `store.py` (`verify_evidence_bundle`) requiring matching `evidence_bundles` + `cluster_evidence_blobs` payloads and `REAL_GVISOR_CONTAINER` + `referee_evaluated=True` on official bundles; separated optional `official_control_token` in `api.py` and fixed `cluster-status` `include_demo=False` default. | `REMEDIATED (Python Control Plane)` |
| **Entrant Eligibility & Adapter Parity** | `GC2-F09`, `GC2-F12` | Separated `container_isolation_passed` from `predictive_qualified` in `docker/gc2/build_and_qualify.py`; truthfully updated `tabicl_v2` to `eligibility_status="INELIGIBLE"`, `offline_feasible=false`, `predictive_qualified=false`, `container_smoke_passed=false`, and `excluded_from_predictive_comparisons=true` across `competitor_registry_draft.json`, `image_manifest.json`, and `adapter_qualification_report.json` (`10/10` Main Track entrants remain `ELIGIBLE` / qualified). Fixed `GC2AutoGluonAdapter` seeding, `GC2H2OAutoMLAdapter` class-column probability mapping, and `PyCaretCoreAdapter` multiclass `Log Loss` metric registration. | `REMEDIATED` |

---

## 2. Entrant Eligibility & Benchmark Honesty Boundaries

- **Main Track (`10/10` Qualified & Eligible):** `amde_v7_1_automl` (`7.1.1` pinned), `autogluon_tabular`, `flaml_automl`, `lightautoml`, `mljar_supervised`, `h2o_automl_oss`, `fedot_automl`, `tpot2_automl`, `pycaret_core`, `bluecast_automl`.
- **Track B (`tabicl_v2` — Excluded):** Passed Linux container isolation (`7/7` isolation probes on GHA `49994828951`), but **failed predictive smoke tests** (`unavailable_external_access`: offline HuggingFace checkpoints not cached). Marked `INELIGIBLE` and excluded from official comparisons unless pinned offline checkpoints are staged and full predictive qualification is re-run.
- **Public-Benchmark Disclosure:** All 62 staged benchmark datasets (32 Stage A, 30 Stage B, content-hashed in `dataset_staging_manifest.json`) originate from public OpenML tasks (`PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`). Claims are strictly scoped under pre-registered **Option A** (performance on this frozen 62-task finite suite) rather than claiming cryptographically secret unseen problems or population-wide generalization.

---

## 3. Blocking Items Preventing `GO` Verdict

| Blocker | Owner | Current Status |
|---|---|---|
| **Codex Remediation (`T02`, `T05`, `T09`)** | Codex (Agent B) | **OPEN / PENDING:** Cloudflare Worker (`infra/cloudflare-gc2/src/index.mjs`) & D1 still require fixes for full paginated `verifyEventChain`, separate official vs demo bearer secrets & attestation checks, atomic D1 lease/reap/contingency CAS, `lease_expires_utc` rejection, content-hash evidence verification, Option-A Stage B leaderboards, `cluster/status` official isolation, `.github/workflows/gc2-federated-worker.yml` (`ubuntu-24.04` + `runsc` + `--submit-artifacts-only`), and `web/observatory/observatory.js` official fallback guard. |
| **Cross-Review & Integration (`T10`, `T11`)** | Antigravity | **OPEN:** Dependent on completion and verification of Codex's remediation branch (`remediation/gc2-codex`). |
| **Live Federated `runsc` End-to-End Execution (`G5`)** | Integration / Ops | **BLOCKED LOCALLY / PENDING GHA:** Local WSL2 lacks unprivileged Docker socket access; the remediated `cluster-worker --submit-artifacts-only` -> `referee-evaluate` workflow under `gVisor runsc` on `ubuntu-24.04` must be verified end-to-end once integrated and PR `#27` enables default-branch `workflow_dispatch`. |
| **Independent External Review (`G13`)** | External Reviewer | **`NOT_VERIFIED`:** Must remain `NOT_VERIFIED` until a genuine independent external reviewer audits the frozen integrated candidate SHA against `docs/championship/global-v2/EXTERNAL_REVIEW_PACKET.md`. |

---

## 4. Phase 7 Separate Readiness Decisions

| Readiness Dimension | Decision | Justification |
|---|---|---|
| **Technical Remediation Readiness** | `PARTIAL (Python COMPLETE / CF & GHA PENDING_CODEX)` | All Agent A Python/stat/dataset/container-runner/referee fixes (`L-01`–`L-09`, `L-11`–`L-14`) are implemented and verified. Codex Cloudflare Worker/D1/GHA/UI fixes remain either untested WIP or open (`L-01`–`L-06`, `L-09`, `L-10`, `L-13`). |
| **End-to-End Verification Readiness** | `PARTIAL (Local Demo Pilot PASS / Live GHA runsc NOT_YET_RUN)` | Full non-official `cluster-seed` -> `cluster-worker --submit-artifacts-only` -> `referee-evaluate` -> `verify-chain` -> `cluster-status` passed on real staged OpenML tasks (`oml_diabetes` `0.808148`, `oml_kr_vs_kp` `0.999883`). Live `runsc` federated execution on `ubuntu-24.04` awaits integration & PR merge. |
| **Evidence Package Completeness** | `READY FOR CROSS-AGENT REVIEW (Pending Final Integrated SHA)` | All 8 Phase 6 documents (`GC2_REMEDIATION_LEDGER.md`, `GC2_ARCHITECTURE.md`, `GC2_SECURITY_EVIDENCE.md`, `GC2_STATISTICAL_VALIDATION.md`, `GC2_EXECUTION_EVIDENCE.md`, `GC2_REPRODUCTION_GUIDE.md`, `GC2_RELEASE_MANIFEST.json`, `INDEPENDENT_REVIEW_REPORT.md` template) are present under `docs/championship/global-v2/`. |
| **G13 Compliance Readiness** | **`NOT_VERIFIED`** | Internal engineering checks never satisfy `G13`. Awaiting genuine independent external reviewer audit and sign-off on the final frozen integrated SHA. |
| **Official Launch Readiness** | **`NO-GO`** | Official GC2 stays closed (`0` `OFFICIAL_SANDBOXED` executions) until Codex finishes & passes Miniflare/GHA integration tests, live `runsc` artifact->referee execution passes on the integrated SHA, and Gate `G13` receives independent sign-off. |
