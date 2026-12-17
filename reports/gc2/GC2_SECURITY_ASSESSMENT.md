# GC2 Security Assessment & Supply-Chain Report

**Date:** `2026-12-17`  
**Scope:** GC2 API (`src/amde/arena/gc2/api.py`), Store (`store.py`), Runner/Containers (`runner.py`, `docker/gc2/*`), Observatory (`web/observatory/*`), Dependencies (`amde-automl==7.1.1`)  
**Verdict:** **`PASS (Code & API Controls)` / `BLOCKED (Live gVisor Sandbox Qualification)`**

---

## 1. Control Verification Matrix

| Attack Surface | Control Implemented | Verification Status |
|---|---|---|
| **API Mutations & Injection** | Middleware rejects non-`GET/HEAD/OPTIONS` (`405`), `_validate_id` regex rejects `..` & unsafe chars (`400`/`404`), `_sanitize_csv_cell` prefixes formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`). | `PASS` (tested in `test_gc2_observatory_vertical_slice.py`) |
| **API Abuse / DoS** | Per-IP sliding-window rate limiter (`429 Retry-After: 60`), `max_sse_connections=32` (`503`), query `limit` bounds (`<=500` runs, `<=1000` events). | `PASS` (`test_observatory_rate_limit_and_cors_allowlist`) |
| **Browser & Transport Headers** | Strict CSP (`default-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`, `form-action 'none'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, conditional `Strict-Transport-Security`, explicit CORS allowlist (disabled by default), DOM built via `textContent` (zero `innerHTML`). | `PASS` (Playwright Chromium `0` console/page errors) |
| **Secrets & Host Path Isolation** | `scrub_secrets()` redacts token patterns (`gh*_`, `sk-`, `AIza`, `AKIA`, `*TOKEN*/*KEY*/*SECRET*`) and Windows/POSIX host paths; `stage_minimal_runtime_payload()` excludes `.git`, `.env`, `docs/`, `tests/`, `runner.py`, `datasets.py`, `api.py`, `cli.py`. | `PASS` (`test_scrub_secrets_redacts_tokens_and_local_paths`, `test_stage_minimal_runtime_payload_excludes_secrets_and_imports_cleanly`) |
| **Holdout & Leakage Boundary** | `y_test` never staged in `/input`; `gc2_container_worker.py` aborts if `y_test.json` exists; `X_test` deferred post-`.fit()`. Note: OpenML tasks are public upstream (`PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`). | `PASS` (`test_official_sandboxed_dispatches_hardened_docker_container_without_y_test`, `test_post_fit_x_test_boundary_for_all_adapters`) |
| **Official Campaign Tampering** | `upsert_campaign()` forbids mutating `protocol_version`, `budgets`, or `spec_json` on existing `OFFICIAL_SANDBOXED` campaigns; append-only SQLite WAL SHA-256 event hash chain with SQL column parity checks + write-once `evb_*` bundles. | `PASS` (`test_official_campaign_spec_immutability_enforced`, `test_state_transitions_idempotency_hash_chain_and_demo_isolation`) |
| **Container Runtime Isolation (`G5`)** | Dockerfiles enforce `USER 10001:10001`, pinned bases, zero secrets; `runner.py` passes `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, `--memory-swap==--memory`, `--name` + `docker rm -f` timeout cleanup, `--runtime=runsc` when available, and `evaluate_campaign_preflight(require_gvisor=True)` blocks when `gvisor_runsc_available` is `False`. | `BLOCKED` (Docker daemon & `runsc` absent on host; live escape/resource-exhaustion tests `NOT RUN`) |
| **Supply Chain & Digests** | `amde-automl==7.1.1` & `amde-v7-native==7.1.1` pinned (`7b033ec7`); `docker/gc2/image_manifest.json` records `dockerfile_sha256` for all `11` Dockerfiles; `SHA256SUMS.txt` covers all tracked repo files. | `PARTIAL` (`image_digest: null` for `11/11` images until rebuilt on Linux Docker + `runsc` host) |

---

## 2. Residual Risks & Limitations

1. **Unverified Live Container Enforcement (`Critical` — Blocks Launch):** CPU, memory OOM (`137`), PID limit (`256`), `--read-only`, `--network=none`, and gVisor `runsc` syscall mediation have not been executed on this host (`ACCOUNT2_GC2_STATUS.md`: `BLOCKED`).
2. **Hash Chain Trust Root (`Medium`):** SQLite WAL SHA-256 chaining provides tamper evidence against partial mutation but does not replace off-host backups or cryptographic signatures if the host DB itself is compromised.
3. **Zero-Vulnerability Non-Claim:** Static/unit checks and pinned dependencies reduce known surface risks; full CVE scanning (`pip-audit`/`trivy`) inside built container images remains `NOT RUN` until images are built on Linux Docker.
