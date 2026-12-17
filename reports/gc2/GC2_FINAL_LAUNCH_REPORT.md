# AMDE Global Championship II (Protocol 2.0.0) — Final Launch & Qualification Report

**Date:** 2026-12-17 (UTC)  
**PR / Branch:** `#27` (`research/amde-global-championship-ii` -> `release-amde-automl`)  
**Protocol Version:** `2.0.0` (`AMDE-GC2-ULTIMATE-001`)  
**Immutable Baseline Release:** `v7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, PyPI `amde-automl==7.1.1` & `amde-v7-native==7.1.1`, preserved untouched)  
**Launch Verdict:** **`NO-GO`** *(Engineering, Infrastructure, Security, Observatory & 11/11 gVisor Container Qualification = `PASS`; Blocked strictly on **Gate G13 Independent External Review = `NOT_VERIFIED`**, plus merging PR #27 to the default branch to activate `workflow_dispatch` on `gc2-federated-worker.yml`)*

---

## 1. Completed Phases (`P0`–`P6`)

| Phase | Scope & Outcome | Exact Verification Evidence |
|---|---|---|
| **P0 — PR #27 Reconcile & Isolation** | Merged `origin/release-amde-automl` (`7b033ec7`), resolved `SHA256SUMS.txt` conflict cleanly via `scripts/generate_manifest.py` (`46e23b4`), verified `pyproject.toml` pinned to `7.1.1`, zero non-GC2 source modifications (`git diff --name-only origin/release-amde-automl...HEAD -- src/amde/` shows only `src/amde/arena/gc2/*`). | `test_v7_1_public_surface.py`, `test_v7_1_1_gc2_and_lifecycle.py` (`8 passed, 10 subtests`), `scripts/verify_manifest.py` (`1366/1366 PASS`). |
| **P1 — Federated Cluster Control Plane** | Implemented `src/amde/arena/gc2/cluster.py`, `src/amde/arena/gc2/providers.py`, `api.py` (`control_token` Bearer guard + `/api/v2/cluster/status`), `cli.py` (`probe-providers`, `cluster-seed`, `cluster-status`, `cluster-worker`), `.github/workflows/gc2-federated-worker.yml`, and Cloudflare Workers + D1 backend (`infra/cloudflare-gc2/`). Fixed concurrent D1 CAS `events.seq` retry loop & worker failure release. | `tests/unit/test_gc2_cluster_and_providers.py` (`7/7 unittest` passing) + live D1 CAS stress check during P3 pilot. |
| **P2 — 11/11 gVisor (`runsc`) Fleet Qualification** | Added active resource-enforcement probes (`_RESOURCE_PROBE_PY` + 64MiB cgroup OOM test) and `runsc --platform=systrap` installation to `.github/workflows/gc2-container-qualification.yml`; fixed `_native_runtime.py` omission in `stage_minimal_runtime_payload()`. Qualified AMDE single runner (`49992797201`) then ALL `11/11` entrants (`49994828951` on `448f0e9`, `13/13` jobs green). | `docker/gc2/image_manifest.json` (`QUALIFIED_GVISOR_SANDBOXED`, `runsc version release-20261214.0`, `github_actions_gvisor_verified: true`). |
| **P3 — Live `DEMO_NON_OFFICIAL` Distributed Pilot** | Ran concurrent federated pilot against live Cloudflare D1 Control Plane across real remote **Kaggle Cloud** (`lntangu`) and concurrent **local WSL2** staged OpenML workers (`campaign_id = gc2_demo_pilot_20261217_062820`), including 33s lease-timeout crash recovery (`REQUEUED_CONTINGENCY`), `403` `OFFICIAL_SANDBOXED` rejection, `200` idempotent replay, `409` duplicate rejection, and D1 free-tier load test (`24/24` HTTP 200). | `distributed_pilot_report.json` (`OFFICIAL_DEFAULT_RUNS = 0`, `DEMO COMPLETED = 5`, `178.88 tasks/hr`, D1 `1,367`-run projection `1.65 MB / 500 MB`, chain `44/44 VERIFIED`). |
| **P4 — Production API & Public Observatory** | Deployed Cloudflare D1 (`amde-gc2-db`, `500 MB` free limit), Worker Control Plane (`amde-gc2-control-plane`), and separate static Observatory (`amde-gc2-observatory`). Zero billing, zero R2 (`code 10042` avoided), `amde-autonomous-ml-discovery-engine.pages.dev` preserved untouched (`HTTP/2 200`). Verified live in external headless Chromium across Official Mode (`NO_OFFICIAL_RUNS_RECORDED`), Demo Mode (`?officiality=demo`), Fleet panel, and `390x844` mobile layout (`0` console/network errors). | Live URLs & Chromium Browser Verification (`BROWSER_HOST_FACTS` confirmed). |
| **P5 — Scientific, Fairness & Security Verification** | Confirmed Option A finite 62-task suite estimand (`08_STATISTICAL_ANALYSIS_PLAN.md`), fixed-baseline skills, two-part failure accounting, equal resource flags, hash-chained audit ledger, and staged payload isolation. Created `docs/championship/global-v2/EXTERNAL_REVIEW_PACKET.md` with explicit `G13 = NOT_VERIFIED` external sign-off form. | `test_gc2_*.py` (`57/57 passed` excl. 2 Playwright skips where local browser pkg absent) + `run-staged-dry-run` (`2/2 COMPLETED`). |
| **P6 — Exact-SHA CI, Manifest & Preflight** | All `6` PR workflows on `448f0e9` (`AMDE CI` `12/12`, `Rust & CUDA-Free ACR CI`, `Arena Validation`, `Leaderboard Integrity`, `Web PWA`, `13/13 gVisor Matrix`) completed green before writing this final report & manifest commit. | Re-run on final report commit below (`preflight --mode OFFICIAL_SANDBOXED`). |

---

## 2. Provider Authentication & Qualification Matrix

| Provider | Auth State | Runtime Qualification | Official Execution Auth | Role & Notes |
|---|---|---|---|---|
| **Cloudflare Free Tier** | `AUTHENTICATED` | `NON_DOCKER_BATCH` | `NON_OFFICIAL_ONLY` (Control Plane) | D1 `amde-gc2-db` (`86aa864c-8e9f-415f-8a43-f9fe5c64ee50`) + Worker `amde-gc2-control-plane` + `amde-gc2-observatory`. Zero paid spend, zero R2. |
| **GitHub Actions (`lntangu`)** | `AUTHENTICATED` | **`QUALIFIED_GVISOR_SANDBOXED`** | **`OFFICIAL_AUTHORIZED`** | Verified on `ubuntu-24.04` (`Linux-7.0.0-1020-azure`) with `runsc version release-20261214.0` (`--platform=systrap`, `--systemd-cgroup`). Requires PR #27 merge to default branch for `workflow_dispatch` on `gc2-federated-worker.yml`. |
| **Kaggle (`lntangu`)** | `AUTHENTICATED` | `NON_DOCKER_BATCH` | `NON_OFFICIAL_ONLY` | Live remote kernel push/complete/download verified in P3 (`Score=0.963333`). Strictly blocked (`403` + `PermissionError`) from `OFFICIAL_SANDBOXED`. |
| **Local WSL2** | `AUTHENTICATED` | `UNQUALIFIED` (no sudo socket) / `RUNC_TIER1_ONLY` | `DENIED` (interactive `sudo` required for Docker socket) | `Docker 29.10.2` + `runsc release-20261214.0` installed; resumable local script generated without downgrading gVisor trust boundary. |
| **Hugging Face** | `NOT_CONNECTED` | `UNQUALIFIED` | `DENIED` | Optional Observatory mirror only; not connected. |
| **Google Colab** | `NOT_CONNECTED` | `UNQUALIFIED` | `DENIED` | Interactive validation notebooks only; never automated worker. |

---

## 3. Qualified Entrant Containers (`11/11` Under `gVisor runsc release-20261214.0`, Run `49994828951` @ `448f0e9`)

Every entrant below passed all `7/7` isolation probes (`non_root`, `network_none`, `read_only_root`, `no_host_secrets`, `runtime_payload_isolated`, `writable_output_mount`, `missing_y_test_contract`), all `4/4` resource-enforcement probes (`cpu_thread_env_enforced`, `tmpfs_noexec_enforced`, `pids_limit_enforced` @ `110–111` procs, `memory_limit_enforced` exit `137`), `gc2_container_worker.py` smoke (`ok`), and `gc2_qualify_adapters.py` (`qualified: true` / Track B offline guard):

| Entrant ID | Track | Verified Image Digest | Runtime | Verification |
|---|---|---|---|---|
| `amde_v7_1_automl` | `main_complete_automl` | `sha256:e45d5a6c49e0c6b2d016aef03e111b1356da7b74cc80678ab6475d961de8cf6b` | `runsc` | `PASS (7/7 iso, 4/4 res, 7.1.1 native gil_released)` |
| `autogluon_tabular` | `main_complete_automl` | `sha256:703a3461b48e9a31992bce47ea54dd596da9e45247f5927ef6ea5aec75c4fdd7` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `flaml_automl` | `main_complete_automl` | `sha256:6b3489a1a8d95cf05a8937b8aa5b95843f84b053532e89b90784f4062a2a6767` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `lightautoml` | `main_complete_automl` | `sha256:c2d0281ad8214fd291b64fb06303bd2b107674123085ff81a32a437ee25e285b` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `mljar_supervised` | `main_complete_automl` | `sha256:ec8f526b2927af69c3ba5e8b1a5d160e9dcc29d8ff46a4791466b424f703913a` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `h2o_automl_oss` | `main_complete_automl` | `sha256:6f69c0a3c63da174d06fd342d078e91dfe3dd3d7b6a7136f164256a803efdd89` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `fedot_automl` | `main_complete_automl` | `sha256:6e8fe2d67868b573c464cf8e85961b1c76a6d6be790f98ed7d6b60bd65ee6e8c` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `tpot2_automl` | `main_complete_automl` | `sha256:699f3ca59b9531e121cca52edafde42652de0ff1ec6b67d871470928b620b155` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `pycaret_core` | `main_complete_automl` | `sha256:f96fd3db21f0fbbf5e9c17e7694bd48916bb564eaf526c3b1407701087b1ff7c` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `bluecast_automl` | `main_complete_automl` | `sha256:20612e0f4af3fad508b77f47ae537b9d0ed252f6c966dafb73cf6d6af137b961` | `runsc` | `PASS (7/7 iso, 4/4 res)` |
| `tabicl_v2` | `track_b_tabular_foundation_models` | `sha256:3d6879bb9c9b200545d7918b98d08f78e8b9f964da47429f77e292da1d05cb01` | `runsc` | `PASS (7/7 iso, 4/4 res)` |

---

## 4. Production Endpoints, Distributed Pilot & Capacity Evidence

- **Control Plane API:** `https://amde-gc2-control-plane.lnta17092012.workers.dev` (`/api/v2/health`, `/api/v2/overview`, `/api/v2/cluster/status`, `/api/v2/events/stream`)
- **Public Observatory UI:** `https://amde-gc2-observatory.lnta17092012.workers.dev/` (`Official Mode` default) & `?officiality=demo` (`Demo Pilot`)
- **Preserved Stable V7.1.1 Site:** `https://amde-autonomous-ml-discovery-engine.pages.dev/` (`HTTP/2 200`, untouched)
- **Live Distributed Pilot Measurements:**
  - `4` concurrent workers (`1` remote Kaggle batch + `2` local WSL2 + `1` simulated crash recovery) executing `gc2_demo_pilot_20261217_062820`.
  - **Measured Throughput:** `178.88 tasks/hr` (`5` completed runs cleanly recorded in D1, `0` official runs touched: `total_recorded_runs = 0` on default official API).
  - **Cloudflare Free-Tier Load Test:** `24/24` concurrent requests returned `HTTP 200`, `P50 = 260.9 ms`, `P95 = 307.6 ms`, `max = 353.6 ms`.
  - **Cloudflare D1 Capacity Projection (`1,367` runs):** Measured compact evidence blobs = `8,110` bytes across `16` blobs -> projected `~1.65 MB` total for `1,367` runs (`<< 500 MB` D1 free-tier limit) and `~9,569` row writes (`<< 100,000` daily free-tier write limit).
- **Campaign Budget Status:** Official budget untouched (`0 / 1,367` executions used; `640` Stage A + `600` Stage B + `80` Stage C + `30` Stage D + `17` contingency available).

---

## 5. Gate Summary (`G1`–`G14`) & Official Launch Decision

- **PASS (`13/14`):** `G1` Source Integrity, `G2` Stable `7.1.1` Pinning, `G3` Option-A Finite-Suite Statistical Design, `G4` Equal-Rules Fairness, `G5` Docker + gVisor `runsc --platform=systrap` (`11/11` qualified), `G6` Security & Fail-Closed Token/Worker Isolation, `G7` Runtime Schedule Reconciled (`~14.2h` w/ `4` qualified GHA workers; `51.02h` serial compute cap), `G8` Live Cloudflare D1 Control Plane Verified, `G9` Persistence + Lease-Expiry Recovery Verified, `G10` Public Real-Time Observatory Verified in External Browser, `G11` Exact-SHA CI Green, `G12` Operational Controls & Campaign Isolation Verified, `G14` Production Deployment & Smoke Tests Passed.
- **BLOCKED / `NOT_VERIFIED` (`1/14`):**
  1. **`G13` — Independent External Review:** `NOT_VERIFIED` (`independent_readiness_audit = NOT_RUN`). An external reviewer must audit the frozen candidate SHA against `docs/championship/global-v2/EXTERNAL_REVIEW_PACKET.md` and record their independent sign-off in `INDEPENDENT_REVIEW_REPORT.md`.
  2. **Operational Prerequisite for Automated GHA Official Dispatch:** Merge PR `#27` into default branch `release-amde-automl` so GitHub Actions REST API exposes `workflow_dispatch` on `.github/workflows/gc2-federated-worker.yml` (`currently HTTP 404 prior to PR merge`).

**Decision: `NO-GO` for Official Championship Opening until Gate `G13` receives genuine independent external approval on the frozen SHA and PR #27 merges cleanly.**
