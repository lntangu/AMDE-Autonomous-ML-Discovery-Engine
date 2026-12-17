# Codex Infrastructure Remediation Record

**Candidate base:** `6bea36d499c0152325256d545171ac81ccb6ee89` (`origin/remediation/gc2-antigravity`)  
**Status:** Implemented locally and tested as recorded below; not a GC2 GO decision.

## Remediation ledger

| Finding area | Status | Evidence |
|---|---|---|
| Worker/admin privilege split and caller-asserted qualification | Implemented; local adversarial tests pass | OIDC signature/claim checks, one-use replay records, scoped token digest, worker identity binding, worker/admin negative tests in `infra/cloudflare-gc2/tests/security.test.mjs` |
| Prediction artifact contract and worker score rejection | Implemented at Worker boundary; Python artifact contract matched by source inspection | `/api/v2/control/tasks/artifact` accepts `{task_id, worker_id, lease_id, attempt_number, prediction_artifact_sha256, artifact}` and recomputes canonical digest; local contract test passes |
| Trusted referee end-to-end integration | **UNRESOLVED / NO-GO** | Python exposes local SQLite `referee_evaluate_task()` but no remote referee client or D1 artifact-fetch API. Worker referee route is protected by distinct OIDC, but no committed protected referee workflow bridges these systems. |
| Lease fencing, stale results, reaper races | Implemented; local SQLite adversarial interleaving passes | Attempt/lease/state/expiry conditional updates, D1 batch assertion; test covers A attempt 1, reaper, B attempt 2, stale A result |
| Global 1,350 scheduled / 1,367 total / 17 contingency budget | Implemented; local concurrent tests pass | Atomic reservation statements in enqueue/reaper and tests for parallel enqueue/reapers |
| Evidence hash and complete event-chain verification | Implemented; local tampering tests pass | Recomputed canonical stored bytes; chain pages at 500 and validates tail; test verifies 2,005 events and tail corruption |
| Statistics / Option-A leaderboard | **INCOMPLETE by design** | Campaign/mode-scoped endpoint returns `INCOMPLETE`; no trusted Option-A publication API is present in Python contract. No score is synthesized from worker runs. |
| Demo/official Observatory isolation | Implemented; source check + Worker regression test | Explicit demo query only; wrong-lane campaign gets 404; official offline fallback is empty `INCOMPLETE`, never demo snapshot |
| GitHub workflow input contract | Implemented; static source/YAML validation | `providers.py` adapter inputs match workflow fields including `control_plane_url`; destination requires exact HTTPS allowlist. Qualification run can be selected only for exact worker commit. |
| Qualification registry write access | Implemented structurally; not exercised on GitHub | PR-triggered path only plans a matrix; image publishing job runs only on manual dispatch behind `gc2-qualification` environment and protected-ref check |
| Actual gVisor execution on GitHub-hosted runner | **NOT VERIFIED** | Workflow installs/configures runsc and Python task runner uses it, but no GitHub Actions run was dispatched during this work. |
| Scheduled reaper | Implemented; local source/config check | Wrangler cron `* * * * *`; local scheduled handler not manually invoked in this report |

## Verification performed

- `node --test infra/cloudflare-gc2/tests/security.test.mjs`: **8 passed, 0 failed**.
- `node --check infra/cloudflare-gc2/src/index.mjs`: passed.
- `node --check web/observatory/observatory.js`: passed.
- SQLite in-memory execution of migrations `0001_init.sql` and `0002_security_reservations.sql`: passed.
- Wrangler 4.56.0 applied both migrations to an isolated local D1 database: **13 + 26 commands succeeded**. It warned that this older Wrangler runtime falls back from the configured `2026-12-01` compatibility date to `2025-12-17`.
- Wrangler local Worker smoke: `/api/v2/health` returned `ok`, `event_chain.complete=true`; `/api/v2/leaderboards` returned `INCOMPLETE`, `OFFICIAL_SANDBOXED`.
- PyYAML parsed both modified GitHub workflow files; workflow source contract checked against Python adapter.
- `git diff --check`: passed.

## Limits

Node's deterministic race suite uses an isolated SQLite-backed D1-compatible adapter; concurrent races have not been executed against Miniflare's D1 implementation. Wrangler local smoke validates actual Worker/D1 migration and read paths only. No test touched production D1. No remote workflow, GitHub-hosted runsc execution, referee bridge, Option-A publication, production deployment, official campaign or official task was used.
