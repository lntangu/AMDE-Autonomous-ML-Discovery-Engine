# ADR-0003 — Canonical `WalEventLedger` & `ResourceControllerV2`

- **Status:** `ACCEPTED`
- **AGKTI References:** `PR-001`, `PR-005`, `PR-017`, `PR-022`, `AGKTI-LIVE-007`, `aim-ultra-ga-20261224` (`8122a33`).
- **Decision:**
  - Preserve the verified `WalEventLedger` design (`PRAGMA journal_mode=WAL`, `synchronous=FULL`, `BEGIN IMMEDIATE`, symlink rejection, O(1) `ledger_meta` head, streaming chain verifier, explicit `close()`, atomic `fsync` + `os.replace` anchor sidecar).
  - Preserve the verified `ResourceControllerV2` contract (`ResourceProfile`, `MemoryReport`, `enforcement_level` enum, `memory_limit_enforced: bool`). On unprivileged WSL2 Linux where root `cgroup.procs` is non-writable, report `enforcement_level = "RUNTIME_MONITORED"` and `memory_limit_enforced = False` truthfully.
  - Zero parallel competing ledgers or resource controllers.
