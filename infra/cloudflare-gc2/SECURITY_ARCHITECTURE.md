# GC2 Control Plane Security Architecture

## Trust boundaries

- Administrator operations require `GC2_ADMIN_TOKEN`. Worker bearer credentials are stored only as SHA-256 digests and carry worker, campaign, action, expiry, and qualification scopes. They cannot authorize administrator routes.
- Worker credentials are exchanged from a signed GitHub Actions OIDC JWT. The Worker verifies the signature against GitHub's JWKS and checks issuer, audience, repository, protected ref, workflow identity, protected environment, commit/run claims, expiry, and single-use `jti`. A 40-character `GC2_APPROVED_WORKFLOW_SHA` deployment pin is mandatory; exchange fails closed when it is absent or differs.
- A worker record is created from verified claims. Re-registration is an authenticated identity check; it cannot replace capability. Worker IDs are bound to repository subject, workflow run and attempt, campaign, and qualification.
- Qualification records are accepted only from the protected qualification workflow and bind immutable allowlisted OCI digests to qualification evidence. A runtime string alone is not proof of runtime use. The worker workflow installs/configures `runsc`, while Python performs the live Docker runtime check and runs tasks with `--runtime=runsc`.
- Workers may upload prediction artifacts, never trusted scores or referee assertions. Official artifacts are staged in `EVALUATING`; only the protected referee identity can submit a terminal official result through the separate referee route.

## D1 consistency model

- Budget reservations, leases, artifacts, results, evidence, events and run records are changed with D1 batches. Conditional task updates fence state, worker, lease, attempt and expiry. A `CHECK(ok=1)` assertion in the same batch makes missing side effects roll back.
- Scheduled reservations are limited globally to 1,350 and all reservations to 1,367. Reaper retries reserve from a global 17-slot contingency pool in the same batch as the fenced requeue.
- Terminal task states are immutable. Idempotency binds a canonical hash of all result semantics. Artifact submission binds the artifact hash and active attempt.
- Evidence payload is stored as canonical JSON bytes; API verification recomputes SHA-256 and byte length from the stored payload. This proves stored-byte integrity relative to the recorded digest, not who originally produced the bytes or whether the computation was honest.
- Event verification pages the full sequence, checks sequence continuity, previous hashes, payload/column parity, canonical event hashes, expected count and head. Incomplete reads return `complete:false` and cannot claim validity.

## Public data and statistical status

- Public queries filter by officiality and campaign. A campaign in the other lane is rejected for a scoped leaderboard request.
- D1 does not synthesize protocol scores. Until a trusted Option-A statistical summary is integrated, leaderboard/statistics responses remain `INCOMPLETE` with null inferential outputs.
- If live official API data is unavailable, the Observatory shows an empty official `INCOMPLETE` state. The static demo snapshot is available only in explicit demo mode.

## Residual trust assumptions and blockers

- GitHub OIDC authenticates the workflow identity, not gVisor itself. The protected workflow code must remain reviewed and protected; live runtime checks must succeed on the actual runner.
- The current Python `referee_evaluate_task()` consumes locally staged SQLite state and protected labels. The Python commit does not expose a remote referee client or artifact-fetch API for D1. Therefore the Worker referee endpoint is not yet an end-to-end integrated referee path, and must not be used for official scoring until Antigravity adds and cross-tests that bridge.
- The current Cloudflare API has no authenticated Option-A summary publication contract. Official statistics remain incomplete until that contract and provenance validation are integrated.
- This work has not run a GitHub Actions job or a real gVisor container on a clean GitHub-hosted runner. No production D1, deployment, official task, or campaign was used.
