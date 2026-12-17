# AMDE Global Championship II (Protocol 2.0.0) — Execution & Pilot Evidence

**Mode:** Non-Official Controlled Verification (`DEMO_NON_OFFICIAL` ONLY — `0` Official Executions)
**Branch:** `remediation/gc2-antigravity`
**Immutable Core Engine:** `amde-automl==7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`)

---

## 1. End-to-End Worker -> Prediction Artifact -> Trusted Referee Pilot (`DEMO_NON_OFFICIAL`)

Executed locally on verified staged OpenML datasets (`/mnt/c/Users/Admin/Downloads/AMDE_GC2_STAGED_DATA`, `dataset_staging_manifest.json` SHA-256 verified) using `amde_v7_1_automl` (`7.1.1`):

1. **Task Scheduling (`cluster-seed`):**
   - `campaign_id = gc2_phase4_demo_pilot`, `officiality = DEMO_NON_OFFICIAL`, `stage = stage_a_screening`, `scheduled = 2`, `inserted = 2`, `num_shards = 4`.
2. **Worker Registration & Execution (`cluster-worker --submit-artifacts-only`):**
   - Worker `phase4_local_worker` (`provider = local_docker`, clamped to `NON_OFFICIAL_ONLY`, `RUNC_TIER1_ONLY`).
   - Worker received `(X_train, y_train, X_val, y_val, X_test)` strictly without `y_test`, ran genuine `amde_v7_1_automl`, produced prediction artifacts, and transitioned both tasks to `EVALUATING`:
     - `oml_diabetes` (shard `2`): `prediction_artifact_sha256 = 83971a068419937a466ff00f7bd941e0b0b86f218f967812cdf4e958f3ce3a7b`
     - `oml_kr_vs_kp` (shard `0`): `prediction_artifact_sha256 = 7fef20c11aa3836e5a15dcdb33de7e3f5cd270390226cc3755231ca32ce48547`
3. **Trusted Referee Evaluation (`referee-evaluate`):**
   - `oml_diabetes`: `state = COMPLETED`, referee `roc_auc = 0.808148`, `train_time_s = 37.2709s`, `peak_rss_mb = 446.438`, `bundle_sha256 = 71bee0d34f14c0e9949d3b3f41a7fa377e97e4d77fa38b9801ecefa5db9927a7`
   - `oml_kr_vs_kp`: `state = COMPLETED`, referee `roc_auc = 0.999883`, `train_time_s = 150.2803s`, `peak_rss_mb = 452.355`, `bundle_sha256 = b693b7a4e7cb0b04af2be55037c35dd91c2293cf93f786b6c399e065cccc90f4`
4. **Integrity, Chain & Isolation Verification:**
   - `verify-chain`: `valid = true`, `checked_events = 6`, `head_hash = 4816f9749ed1e09293054ef754ceffe51b8aeb84a1a0226317467d76f379a8ff`.
   - `ObservatoryStore.verify_evidence_bundle(..., include_demo=True)`: `2/2` remote bundles `passed = true` (`errors = []`).
   - `cluster-status` (default `include_demo=False`): `total_tasks = 0`, `evidence_blobs_count = 0`, `workers = []` (strict Official/Demo isolation).
   - `cluster-status --include-demo`: `COMPLETED = 2`, `evidence_blobs_count = 2` (`3566` bytes), `total_tasks = 2`.

---

## 2. Historical & Staged Dry-Run Reference + Explicit Remaining Live Execution Gaps

- **Staged Runner Dry-Run (`run-staged-dry-run` on `oml_credit_g`, `oml_diabetes`):** Verified `2/2 COMPLETED` (`oml_credit_g` `skill_score = 0.547381`, `oml_diabetes` `skill_score = 0.62`, `10/10` events valid, `2/2` disk bundles verified across `5` files each).
- **Pre-Remediation GHA Container Qualification Reference (Run `49994828951` on `ubuntu-24.04`):** Historical evidence for Dockerfile isolation (`10/10` Main Track passed isolation + `amde`/`h2o` pins updated in `adapter_qualification_report.json`; `tabicl_v2` failed predictive smoke and was excluded).
- **Explicit Gap Preventing `PASS` on End-to-End Official Container Verification:**
  - Live local `docker run --runtime=runsc` could not run on WSL2 because `/var/run/docker.sock` denies unprivileged connection (`worker_isolation_verified = BLOCKED`).
  - Live end-to-end execution of the **post-remediation integrated SHA** under `gVisor runsc` via GitHub Actions `gc2-federated-worker.yml` + Cloudflare D1 Control Plane remains **`NOT_RUN / BLOCKED_ON_CODEX_AND_GHA_DISPATCH`**.
