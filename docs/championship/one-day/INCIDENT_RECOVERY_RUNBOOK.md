# One-Day incident and recovery runbook

**Recovery status:** evidence recording exists; campaign-level durable resume is not implemented. Treat a process/host interruption as an incomplete campaign and preserve it for reconciliation. Do not restart the same campaign id and imply that the result is a continuous run.

## On interruption or suspected corruption

1. Stop dispatching new jobs and stop the runner cleanly if it is responsive. Record the incident time in UTC, host identity, candidate SHA, campaign id, current stage, and reason.
2. Preserve the SQLite database and its `-wal`/`-shm` companions, event log, evidence directory, runner stdout/stderr, host telemetry, and Docker/container logs. Copy them to an access-controlled incident directory and calculate SHA-256 digests before analysis.
3. Do not edit or delete partial run rows, event rows, artifacts, or evidence bundles. Do not reuse or replace a seed, dataset, or failed result by hand.
4. Run `python -m amde.arena.gc2.cli verify-chain --db <incident-db>` against a copy and retain the JSON output. Also run SQLite `PRAGMA integrity_check` against a copy after preserving the original files.
5. Reconcile the event chain and run table. A started run with no terminal event is an interrupted run; do not silently classify it as a model failure or infrastructure invalid without the protocol's adjudication evidence.
6. Mark the campaign outcome `INCONCLUSIVE`/aborted in the incident record. Preserve officiality labels and keep it out of demo or replacement campaign views.
7. Escalate container/host faults through the pre-registered infrastructure adjudication process. Do not spend contingency capacity on a contestant failure or for a discretionary rerun.
8. Do not resume an official One-Day campaign with a new process until a tested checkpoint/recovery implementation can reconstruct scheduler, statistical, budget, and evidence state from a durable checkpoint and an independent reviewer has approved that implementation.

## Recovery limitations

The existing event store provides WAL persistence, idempotent event append, and hash-chain verification. Those capabilities do not restore the BAI state, adaptive schedule, remaining deadline, exact in-flight run set, confirmation coverage, or frozen policy after a crash. One-Day currently has no campaign checkpoint schema, replay validator, or resume command. Reusing a campaign id could therefore create a misleading mixed history; use a new incident identifier and preserve the original database.

## Shutdown and service outage

For the read-only Observatory, stop the API process, preserve the database and WAL files, verify the chain from a copy, and keep the static snapshot labeled `STATIC SNAPSHOT / OFFLINE`. Do not show a live indicator when the SSE connection is unavailable. Reconnect tests belong to the local backend qualification, not a claim about the public static deployment.
