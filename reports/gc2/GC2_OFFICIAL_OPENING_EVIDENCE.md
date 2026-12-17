# GC2 Official Opening Evidence & Launch Decision

**Mission Deadline:** `2026-12-17T23:59:00+07:00` (`Asia/Ho_Chi_Minh`)  
**Evaluation Timestamp:** `2026-12-17T11:05:00+07:00` (`2026-12-17T04:05:00Z`)  
**Command Authority:** ACC1 (Principal Engineering, Scientific, Security, Release & Operations Commander)  
**Final Launch Decision:** **`NO-GO / BLOCKED — OFFICIAL COMPETITION NOT OPENED`**

---

## 1. Non-Negotiable Declaration

In strict accordance with Sections 0, 13, and 17 of the AMDE Global Championship II Mission Charter:
- **Official Championship II has NOT been opened.**
- **No official sandboxed workloads (`OFFICIAL_SANDBOXED`) have been dispatched.**
- **No live public real-time backend or production Observatory has been deployed.**
- **No fabricated preview, soft launch, demo, or simulated standings are presented as an official opening.**

---

## 2. Exact Blocking Gates Preventing Opening

1. **`G5` — Execution Sandbox (`BLOCKED`):**
   - Docker Engine and gVisor (`runsc`) are not installed in WSL2 Ubuntu `26.04.1 LTS` (`sudo -n true` requires interactive owner authentication); Windows `com.docker.service` is `STOPPED` (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable).
   - `0/11` GC2 images are built/qualified with `runsc` (`docker/gc2/image_manifest.json` -> `BLOCKED_DOCKER_DAEMON_UNAVAILABLE`, `gvisor_runsc_available: false`).
   - `python -m amde.arena.gc2.cli preflight --repo-root . --mode OFFICIAL_SANDBOXED` fails closed (`exit 2`, `ready_for_official_campaign: false`).
2. **`G8` / `G10` / `G14` — Production Backend, Public Real-Time Observatory & Deployment (`BLOCKED`):**
   - `https://amde-autonomous-ml-discovery-engine.pages.dev` currently serves `AMDE v6.0.0` (`/observatory/` -> `HTTP 404`); `https://amde.pages.dev` is unreachable (`HTTP 000`).
   - PR #28 static preview (`https://e68cd3c1.amde-autonomous-ml-discovery-engine.pages.dev/observatory/`) serves static assets only (`/api/v2/overview` -> `HTTP 404`).
   - No production Linux host, persistent database, reverse proxy/tunnel, or Cloudflare deployment API credentials are present in this environment.
3. **`G13` — Independent Review (`NOT VERIFIED`):**
   - Independent external statistical and production readiness review on the final frozen candidate SHA has not been completed.

---

## 3. Exact Owner Prerequisites to Unblock Opening

1. Provision a Linux x86_64 host (`16+` vCPUs, `32–64 GiB` RAM) with Docker Engine and gVisor (`runsc --platform=systrap`) installed, and run:
   ```bash
   PYTHONPATH=src python3 docker/gc2/build_and_qualify.py --build --out docker/gc2/image_manifest.json
   ```
2. Provision and expose the read-only Observatory API + SSE backend (`amde.arena.gc2.cli serve-observatory` behind TLS + persistent volume) and deploy the updated `web/observatory/` frontend to production Cloudflare Pages.
3. Complete exact-SHA independent statistical/readiness review (`INDEPENDENT_REVIEW_REPORT.md`) and verify `preflight --mode OFFICIAL_SANDBOXED` returns `exit 0` (`ready_for_official_campaign: true`) before authorizing official opening.
