# One-Day security and Observatory audit

## Implemented and locally verified

- One-Day official mode loads its frozen campaign internally and rejects custom entrant lists, dataset rows, custom data loaders, runtime overrides, reduced fidelity ladders, and disabled Stage C/D.
- Official preflight checks the exact entrant registry, campaign/manifest alignment, stage disjointness, repository SHA-256 manifest, and actual staged data/schema bytes. Path resolution is constrained beneath the repository/staging roots.
- Official execution is fail-closed on statistical plan, container readiness, manifest integrity, and exact-HEAD independent review gates.
- The Observatory API routes in `src/amde/arena/gc2/api.py` are read-only GET endpoints. Local integration tests verify a 405 for mutation attempts, security headers/CSP, JSON responses, SSE delivery and `Last-Event-ID` replay, and official/demo separation.
- The local rehearsal verified the event hash chain and sampled evidence bundles. The SQLite store uses WAL and idempotent append by event id.
- Live resource telemetry is labeled `orchestrator_process_only`; GPU and VRAM values are `null` when not observed. Do not interpret missing values as zero or as container measurements.

## Not verified / blocked

- The available Docker daemon could not be reached. Image qualification, non-root execution, network isolation, read-only filesystems, dropped capabilities, PID/CPU/memory enforcement, and safe container shutdown were not exercised locally. Dockerfile digest checks alone do not prove these runtime controls.
- The rehearsal uses a lightweight custom executor and does not qualify any official adapter or container image.
- The public Cloudflare Pages host serves the static frontend, while the tested `/api/v2/health`, `/api/v2/overview`, `/api/v2/governance`, and `/api/v2/events/stream` API routes returned 404 during the HTTP check. A separate automated request path was blocked by Cloudflare bot protection (403/1010), so this is not a complete edge/network audit. **PUBLIC REAL-TIME NOT YET OPERATIONAL.**
- Public Stage B metadata/data are not secret. API access control cannot turn that split into a blinded holdout.
- Campaign-level crash recovery/resume is not implemented or tested. The event ledger is durable evidence, not a campaign checkpoint/recovery protocol. See `INCIDENT_RECOVERY_RUNBOOK.md`.
- A valid SHA-256 event chain detects accidental or unauthorized changes only if its trusted head is preserved; the chain is not a digital signature or external timestamp.

## Reproducible local backend connection

Install the repository's observatory extra, then launch the API bound to loopback for local work:

```powershell
python -m pip install -e ".[observatory]"
python -m amde.arena.gc2.cli serve-observatory `
  --db <path-to-local-observatory.sqlite> `
  --repo-root . `
  --static-dir web/observatory `
  --host 127.0.0.1 `
  --port 8052
```

`--include-demo` is an explicit development-only opt-in. For any future public deployment, keep the service read-only, put it behind authenticated transport and rate limits, configure a single trusted static origin, use a persistent SQLite volume or a reviewed managed database, preserve event-chain heads and evidence off-host, and set the frontend API base URL to the deployed read-only API. Add deployment health checks for `/api/v2/health`, `/api/v2/overview`, and `/api/v2/events/stream`, including reconnect replay. This specification is preparatory only; no public backend or production service was deployed.
