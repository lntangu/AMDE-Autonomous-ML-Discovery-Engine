# GC2 Final Engineering Qualification Report

**Project:** AMDE Global Championship II (`Protocol 2.0.0`, `AMDE-GC2-ULTIMATE-001`)
**Branch:** `research/amde-global-championship-ii`
**Base Commit:** `0992659ee0a711a6ee0add88f6b0327b4e7f8374` (stabilized + hardened locally; exact final SHA verified on push)
**Immutable AMDE Release Pin:** `amde-automl==7.1.1` & `amde-v7-native==7.1.1` (upstream `refs/tags/v7.1.1` -> `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, untouched)
**Overall Launch Decision:** **`NO-GO / BLOCKED`** (Engineering foundation & 7.1.1 pinning verified; live gVisor sandbox, production backend, public real-time observatory, and final independent review remain blocked on external host/credentials)

---

## 1. Mandatory Gate Status (`G1`–`G14`)

| Gate | Status | Evidence & Remaining Blocker |
|---|---|---|
| **G1 — Source integrity** | `PASS` (local candidate) | `research/amde-global-championship-ii` @ `0992659ee0a7` + stabilized fixes; `git diff --check` clean; upstream `v7.1.1` (`7b033ec7`) untouched. Pending commit + exact-SHA CI re-run. |
| **G2 — Stable dependency** | `PASS` | `amde-automl==7.1.1` + `amde-v7-native==7.1.1` installed from PyPI (`cp312` Linux), C99 extension (`gil_released=True`), overlay coexistence, and staged `oml_diabetes` / `oml_credit_g` dry-run `2/2 COMPLETED`; pinned in `Dockerfile.amde_v7_1_automl`, `build_and_qualify.py`, `protocol_version_draft.json`, `competitor_registry_draft.json`, `api.py`. |
| **G3 — Statistical validity** | `PASS (Option A)` / `NOT VERIFIED (External Review)` | Scoped explicitly to Option A (predeclared 62-task finite OpenML suite); `estimand_scope` & `estimand_divergence_warning` added in `statistics.py` & `08_STATISTICAL_ANALYSIS_PLAN.md`. External independent statistical signoff `NOT VERIFIED`. |
| **G4 — Fairness** | `PASS` | Equal `FROZEN_TIER_RESOURCE_POLICY` (`4` vCPU, `4` threads, `4g`/`8g` RAM, `--memory-swap==--memory`), post-fit `X_test` guard, `y_test` exclusion, `17` infra-only contingency cap verified in unit tests. |
| **G5 — Sandbox (`Docker/gVisor`)** | `BLOCKED` | `runner.py` & `build_and_qualify.py` hardened (`--runtime=runsc`, `--name` + `docker rm -f` timeout cleanup, strict `gvisor_runsc_available` gate). **Blocker:** Docker Engine & `runsc` absent in WSL2 (`sudo` interactive required), Windows `com.docker.service` stopped; live `runsc` execution `NOT RUN`. |
| **G6 — Security** | `PASS (Code/API)` / `BLOCKED (Runtime)` | Read-only API (`405`), CSP, `X-Frame-Options: DENY`, sliding-window rate limit (`429`), SSE stream cap (`503`), HSTS, CORS allowlist, `OFFICIAL_SANDBOXED` spec immutability, secret/path scrubbing verified; runtime container isolation `BLOCKED` on G5. |
| **G7 — Runtime feasibility** | `ACCEPTED WITH DOCUMENTED RISK` | `1,367` worst-case single-worker compute = `51.02h` (`~56.72h` incl. `~15s` container overhead); `~14.2h` on `4`-worker `16`-vCPU/`64`-GiB server. Current workstation (`6` WSL2 vCPU / `11 GiB` RAM) cannot run `4` parallel workers (`~2.36 days` serial) and `runsc` overhead is `NOT VERIFIED`. |
| **G8 — Backend/API** | `PASS (Local)` / `BLOCKED (Prod)` | FastAPI + SQLite WAL + SSE (`Last-Event-ID`) verified locally (`48` tests incl. Playwright); **Blocker:** no production backend server/managed DB/reverse proxy provisioned. |
| **G9 — Persistence & Recovery** | `PASS` | `reconcile_interrupted_runs()`, `get_campaign_recovery_snapshot()`, `CampaignBudgetEnforcer.restore_from_records()`, and `GC2CampaignRunner.resume_from_store()` implemented & verified via controlled crash-recovery test; hash chain `valid: true`. |
| **G10 — Observatory** | `PASS (Local)` / `BLOCKED (Public Live)` | `web/observatory/` verified locally via Playwright Chromium (desktop + mobile `390x844`, `0` console/page errors); offline/static-snapshot fallback banner hardened. **Blocker:** production `pages.dev` serves V6 (`404` on `/observatory/`); preview serves static fallback (`404` on `/api/v2/*`); no Cloudflare deploy token or public API host. |
| **G11 — CI/artifacts** | `IN PROGRESS / PENDING PUSH` | Local `48` GC2 + V7 surface tests pass + `run-staged-dry-run` (`2/2 COMPLETED`, `10` events) pass; pending final `SHA256SUMS.txt` regeneration, commit, and GitHub Actions CI run on final frozen SHA. |
| **G12 — Operations** | `BLOCKED` | Blocked by G5, G8, G10, G13, G14. Official campaign cannot be opened. |
| **G13 — Independent Review** | `NOT VERIFIED` | Internal read-only subagent audit planned on final frozen SHA; external human/statistical review `NOT VERIFIED`. |
| **G14 — Deployment** | `BLOCKED` | No production Linux Docker/gVisor host, no backend deployment target, and no Cloudflare API credentials (`wrangler`/env absent). |

---

## 2. Verified Local Test & Qualification Evidence

- **Isolated PyPI `amde-automl==7.1.1` + `amde-v7-native==7.1.1` (`cp312` Linux venv outside checkout):**
  - `native_backend_info()`: `{'available': True, 'provider': 'cpython_ext', 'instr_bytes': 32, 'gil_released': True}`.
  - Overlay coexistence (`stage_minimal_runtime_payload` + installed `7.1.1` wheel): `PASS`.
  - `AMDEv71AutoMLAdapter` live binary (`Categorical`/`string`/`NaN`, `43` trials) & regression (`68` trials): `PASS` (`package_version == '7.1.1'`).
  - Staged OpenML dry-run (`oml_credit_g` `skill_score=0.202381`, `oml_diabetes` `skill_score=0.611111`, `DEMO_NON_OFFICIAL`, run on pre-audit candidate in external `cp312` PyPI `7.1.1` venv): `2/2 COMPLETED`, `2/2` write-once bundles verified (`5` files each), `10/10` hash-chained events verified (`head_hash=e322e25600aa3f361653c8cbc5377ba9d844db57e76f4bbfbd089362e47504fe`).
- **Windows `Python 3.14.7` Focused Qualification Suite:**
  - `48 passed` (`test_gc2_runner_and_preflight.py`, `test_gc2_security_reliability_store.py`, `test_gc2_statistics_and_adaptive.py`, `test_gc2_observatory_vertical_slice.py` incl. Playwright Chromium, `test_v7_1_public_surface.py`, `test_v7_discovery_and_packaging.py`).
- **Historical GitHub Actions Linux Docker (`runc`) Reference (Stale prior to current edits):**
  - Run `49460637468` (`0992659`, `ubuntu-22.04`) built and smoke-tested `11/11` Dockerfiles (`QUALIFIED_STANDARD_DOCKER_TIER1_ONLY`, `gvisor_runsc_available: False`). Must be re-run after committing `7.1.1` pin and requires `runsc` on production host.
