# GC2 Remote Artifact and Referee Trust Boundary

## Current candidate implementation

Workers authenticate with short-lived worker credentials minted only after the Worker verifies a GitHub Actions OIDC signature and checks repository, protected ref, approved caller workflow SHA, audience, environment, run claims, expiry, and replay identifier. Worker credentials are stored as SHA-256 hashes in D1, bound to campaign and allowed actions, and cannot invoke administrator or referee routes.

The official prediction artifact path uses a two-step declaration and upload for larger artifacts. The declaration binds campaign, task, worker, lease, attempt, image digest, format, size, canonical prediction hash, and expected raw-byte hash. The Worker accepts JSON only, caps artifact bytes at 64 MiB, hashes the exact uploaded bytes, stores them under an unguessable attempt-specific key in private R2, and atomically advances the D1 task/run/event state only while the original lease and attempt remain current. D1 stores the object key and immutable hashes, not the prediction bytes. Repeated identical declarations return the pending upload location; conflicting attempts fail.

Referee workload OIDC is exchanged once for a 15-minute campaign-scoped opaque session. D1 stores only the session token hash. The session is bound to a configured GitHub reusable workflow reference and immutable commit SHA, and permits only claim, artifact read, and result submission. A claim is bound to one task attempt, worker, lease, R2 object ID, byte hash, and prediction hash. Artifact retrieval requires the active claim and rechecks R2 byte length and SHA-256 before returning bytes. The referee result CAS requires the claim, staged hashes, task state, and current attempt to match; a completed claim cannot be replayed to create another run.

The Worker never accepts a worker score for an official task. The protected referee workflow must independently load protected labels, verify task type, metric, dataset hash, and image provenance, calculate metrics, and submit the resulting evidence. Worker metadata and its claimed gVisor status are still evidence inputs that require independent validation in the referee and protected qualification path.

## Required configuration and external controls

- `GC2_ARTIFACTS` must bind to a private R2 bucket. The candidate declares production and preview bucket names; this repository does not create either bucket or establish production access controls.
- `GC2_REFEREE_CALLER_WORKFLOW_REF`, `GC2_REFEREE_REUSABLE_WORKFLOW_REF`, and `GC2_REFEREE_REUSABLE_WORKFLOW_SHA` must be set to reviewed workflow identities. Production values are not configured by this local implementation.
- The assurance repository must be separately governed and its reusable workflow must be called by full commit SHA. Its current referee workflow is a fail-closed placeholder; it does not execute scoring.
- Protected GitHub environments, branch rules, D1/R2 access policy, evaluator labels, and live staging evidence require independent configuration and qualification.

## Evidence and limits

The SHA-256 values prove that the bytes fetched by the referee match the bytes declared and stored for the bound attempt. They do not prove that the worker's model or metadata is truthful. The hash chain proves ordered event integrity relative to its stored head; it does not prove the originator was honest. The runtime field `runsc` is not itself a cryptographic attestation; the server must rely on the separately protected qualification workflow, immutable image digest, and actual runtime qualification evidence.

The current tests exercise the Worker against an isolated SQLite-backed D1 adapter and an in-memory R2 binding fixture. Wrangler applied the migration locally and served health/status from a local Worker with local D1/R2 bindings. No production or staging D1/R2 mutation, deployment, official campaign, or official task was performed. A live isolated Cloudflare D1/R2 integration run remains required before this path can be considered operational.
