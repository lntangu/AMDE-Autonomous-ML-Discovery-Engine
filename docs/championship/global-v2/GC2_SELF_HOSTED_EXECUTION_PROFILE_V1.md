# GC2 Self-Hosted Execution Profile V1 (`GC2_SELF_HOSTED_EXECUTION_PROFILE_V1`)

- **Profile ID:** `GC2_SELF_HOSTED_EXECUTION_PROFILE_V1`
- **Protocol Baseline:** AMDE Global Championship II — Protocol `2.0.0` (62 OpenML tasks; Stage A: 32, Stage B: 30 disjoint; Frozen Budget: 1,367 = 640 + 600 + 80 + 30 + 17 contingency)
- **Immutable V7.1.1 Baseline:** `release-amde-automl` / `v7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`)
- **Referee Hardening Baseline:** `aab09d98aab85957def2a60eea847d115af166dc`
- **Deployment Scope:** Strictly isolated `SELF_HOSTED_LOCAL` execution on the owner's Windows + WSL2 host (`127.0.0.1`). Zero Cloudflare production mutations, zero remote `--remote` dispatch, zero paid R2 dependency.

---

## 1. Local Execution Architecture

1. **Control Plane (`infra/cloudflare-gc2/src/index.mjs`)**: Runs via `wrangler dev --local --persist-to <state_dir>` bound to `127.0.0.1:8787`.
   - Activates `SELF_HOSTED_LOCAL` **only** when `GC2_EXECUTION_PROFILE=SELF_HOSTED_LOCAL`, `GC2_ALLOW_PRODUCTION_OPENING!=1`, distinct >=24-character `GC2_ADMIN_TOKEN` and `GC2_SELF_HOSTED_REFEREE_SECRET` are configured locally in untracked `.dev.vars`, and the request URL hostname is `127.0.0.1` or `localhost`.
   - Fails closed (`HTTP 403`) on any non-localhost host header/URL. Remote Cloudflare production endpoints continue returning `read_only: true` and `CLOUDFLARE_READ_ONLY`.
2. **Local Persistent D1 & R2 (`GC2_DB`, `GC2_ARTIFACTS`)**:
   - Local D1 SQLite stores campaigns, 1,367-capped reservations, task leases, worker/referee sessions, prediction metadata, and hash-chained events under `.wrangler/state/v3/d1`.
   - Local R2 (`GC2_ARTIFACTS`) stores private prediction artifacts under `.wrangler/state/v3/r2` using attempt-bound upload IDs (`up_<hex>`) and verifies exact size + SHA-256 (`artifact_sha256` distinct from canonical `prediction_artifact_sha256`).
3. **Trusted Worker Execution (WSL2 + `runsc`)**:
   - Executes authorized frozen entrants (`flaml_automl`, `amde_v7_1_automl`, etc.; `tabicl_v2` remains excluded while `predictive_qualified=false`) inside Docker `--runtime=runsc` (`gVisor`, verified via `docker info` + real container check).
   - Never falls back to standard Docker `runc` for `OFFICIAL_SANDBOXED` or `GC2-SELFHOSTED-CANARY` workloads; if `/var/run/docker.sock` or `runsc` is inaccessible, the supervisor fails closed to `BLOCKED`.
   - Single-task sequential default (`max-concurrency=1`), CPU-only unless validated, guarding host RAM and disk headroom before each dispatch.
4. **Trusted Python Referee (`RemoteRefereeClient` + Protected Staging)**:
   - Evaluates predictions against protected local staging datasets (`AMDE_GC2_STAGED_DATA`) using authoritative Control Plane task metadata and dataset manifest hashes (`content_sha256`).
   - Workers never receive `y_test`; worker-supplied raw scores are never accepted as authoritative.
   - Local referee tokens are minted solely via `POST /api/v2/control/local/referee-session` requiring both `GC2_ADMIN_TOKEN` and distinct `X-GC2-Referee-Secret`.
5. **Local Observatory (`http://127.0.0.1:8052`)**:
   - Read-only UI configured with CSP `connect-src 'self' http://127.0.0.1:8787`, separating `DEMO_NON_OFFICIAL`, `GC2-SELFHOSTED-CANARY`, and self-hosted `OFFICIAL_SANDBOXED` campaigns.

---

## 2. Differences vs. Original Cloudflare Production Deployment & Formal Limitations

| Dimension | Cloudflare Production Profile | `SELF_HOSTED_LOCAL` Profile V1 |
|---|---|---|
| Cloud infrastructure | Cloudflare Workers + remote D1 + paid R2 | Local `wrangler dev --local` D1 + local persistent R2 |
| Workload identity | GitHub Actions RS256 OIDC JWTs (`token.actions.githubusercontent.com`) | Localhost-locked admin & separate `X-GC2-Referee-Secret` minting scoped DB tokens |
| Hardware / scheduling | Multi-runner GitHub Actions shards | Single Windows + WSL2 host (6 vCPU / ~11 GiB WSL2 RAM), sequential execution |
| Assurance (`G13`) | Remote GitHub `AMDE-GC2-Assurance` Cosign OIDC + staging | Separate `lntangu/AMDE-GC2-Assurance` trust root + local manifest/event-chain verification |
| Access scope | Public Cloudflare Edge | Local-only `127.0.0.1` (private; not publicly accessible) |
| Publication status | Distributed cloud championship | Explicitly labeled **Self-Hosted Edition** (cannot claim multi-region cloud independence or secret OpenML holdouts) |

- **Scientific Equivalence Preserved:** Task roster (62 datasets), disjoint Stage A/Stage B separation, deterministic seeds, primary metrics, frozen Option-A finite-suite statistics, 1,367 total budget (17 contingency cap), and tie-breaking rules are unchanged.
- **Independent External Assurance Boundary:** Automated self-hosted verification proves local code integrity, runtime isolation checks, storage persistence, and scoring provenance, but does **not** substitute for an independent external third-party audit when external review is required by G13.
