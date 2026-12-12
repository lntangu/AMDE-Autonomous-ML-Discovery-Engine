# AMDE's Hash-Chained Audit Ledger: Architecture, Tamper Evidence & Threat Boundaries

Modern AutoML and autonomous algorithm-discovery runs evaluate dozens to thousands of candidate hypotheses under tight wall-clock or evaluation budgets. When comparing systems or auditing a winning model, practitioners need two distinct assurances:

1. **Structural integrity of the recorded run** — every candidate evaluation, validation check, and stacking transition actually recorded is still present, ordered, and unmodified.
2. **Leakage & workflow discipline** — sealed holdout splits and OOD suites are not accidentally queried multiple times during hyperparameter tuning.

AMDE addresses both concerns explicitly while drawing a hard line between **what software cryptography proves** and **what it cannot prove** on an untrusted local workstation.

---

## 1. Architecture of `EventLedger`

Implemented in [`src/amde/ledger/event_ledger.py`](../../src/amde/ledger/event_ledger.py), `EventLedger` persists `ExperimentEvent` records into an append-only SQLite database configured with:

- `PRAGMA journal_mode=WAL;`
- `PRAGMA synchronous=NORMAL;`
- `PRAGMA busy_timeout = 5000;`

To avoid blocking AutoML worker threads on synchronous disk fsyncs after every candidate evaluation, `append_event(event_id, experiment_id, event_type, payload)` assigns monotonic sequence numbers and hashes under an in-process mutex (`self._lock`) and enqueues batches to a dedicated daemon writer thread (`amde-ledger-writer-<name>`).

When an engine finishes (or when `close()` / `flush()` runs), AMDE drains the queue cleanly via a sentinel flush and accounts finalization inside `budget_ledger_["phases"]["finalization"]` and `total_wallclock_duration_s`.

### 1.1 Deterministic SHA-256 Chain Formula

Each committed row in `experiment_events` stores:
- `seq` (`1, 2, ..., N`, strictly contiguous)
- `event_id` (unique string key ensuring idempotent deduplication across retries)
- `experiment_id`, `event_type`, `payload_json` (canonical JSON via `amde.core.identity.canonical_json`), `timestamp`
- `prev_hash` (`"GENESIS"` for `seq == 1`, otherwise previous row's `event_hash`)
- `event_hash`:

```text
event_hash = SHA256(f"{seq}|{prev_hash}|{event_id}|{experiment_id}|{event_type}|{payload_json}|{timestamp}")
```

`verify_chain()` flushes pending writes, queries `ORDER BY seq ASC`, and checks:
1. Monotonic sequence continuity (`seq == expected_seq`, preventing silent `DELETE` or row skipping).
2. Preceding-link match (`prev_hash == last_hash`).
3. Recomputed `event_hash == stored_hash`.

An empty table returns `(True, "VALID_EMPTY")`; an intact ledger returns `(True, f"VALID_{N}_EVENTS")`. Any deleted row, reordered row, modified metric payload, or broken link immediately fails verification with a diagnostic message citing the exact failing `seq` and `event_id`.

---

## 2. Offline Verification & Keyed Audit Bundles

Requiring SQLite during external audits adds friction when sharing results across CI jobs or independent reviewers. `EventLedger` therefore provides offline JSONL and HMAC-authenticated export/verification APIs:

1. **`export_audit_bundle(out_dir, hmac_key=None)`**:
   - First calls `verify_chain()`, refusing to export if the database chain is corrupt (`RuntimeError`).
   - Writes `events.jsonl` and `audit_anchor.json` (`schema = "amde.audit_bundle.v1"`), recording:
     - `event_count`, `first_event_hash`, `head_event_hash`
     - `ledger_sha256` and `events_jsonl_sha256`
     - `chain_status`
     - explicit `security_guarantees` and `security_non_claims`
   - When `hmac_key` is supplied, signs the sorted canonical JSON anchor metadata (excluding `hmac_sha256`) using `hmac.new(bytes(hmac_key), core_msg, hashlib.sha256).hexdigest()`.
2. **`verify_jsonl_chain(jsonl_path)`**:
   - Re-validates the entire exported `events.jsonl` stream from `"GENESIS"` with **zero SQLite dependency**, recomputing canonical payload JSON and SHA-256 digests line by line.
3. **`verify_audit_bundle(bundle_dir, hmac_key=None)`**:
   - Verifies `audit_anchor.json` exists, re-hashes `events.jsonl` against `events_jsonl_sha256`, executes `verify_jsonl_chain(events.jsonl)`, confirms `event_count`, and—when `hmac_key` is passed—validates `hmac_sha256` with `hmac.compare_digest`.

---

## 3. Threat Model: Exact Guarantees vs Non-Claims

Scientific credibility requires stating security boundaries without inflation:

### What `EventLedger` Proves
- **Sequential & payload integrity relative to an anchor:** Given a trusted `head_event_hash` (or external CI artifact log / remote HMAC key), nobody altered scores, deleted failed candidates, or reordered trials inside SQLite or `events.jsonl` after anchoring.
- **Duplicate/idempotency accounting:** Repeated `event_id` submissions are ignored identically rather than double-counted.

### What `EventLedger` Does NOT Prove
- **No host-OS integrity guarantee:** If a malicious operator controls the local machine *and* the stored anchor *and* lacks any external HMAC secret, they can edit earlier rows and recompute a valid local SHA-256 chain from scratch.
- **No omission proof across unlogged scripts:** A hash chain over logged events cannot detect if an author ran undocumented tuning runs in a separate process without logging them.
- **Not a hardware TEE or DRM sandbox:** External independent credibility in AMDE Arena or V7 confirmatory runs still depends on deterministic code, frozen suite SHA-256 digests (`CONFIRMATORY_SUITE_SHA256`), and CI/container provenance.

---

## 4. Holdout & Confirmatory OOD Workflow Guards

AMDE pairs `EventLedger` with two in-process single-use holdout guards:

- **`SealedHoldoutTest`** (`src/amde/evaluation/sealed.py`) for Tabular AutoML (`AMDEClassifier` & `AMDERegressor`): gates held-out test data behind a runtime random token (`secrets.token_hex`) and single-evaluation state flag (`_evaluated`), logging access and refusing repeated evaluations on the same `SealedHoldoutTest` object.
- **`ConfirmatoryOODGuard`** (`src/amde/v7/confirmatory_suite.py`) and **`SealedOODSuite`** (`src/amde/v6/benchmarks.py`) for symbolic optimizer discovery (`C1..C8` and `OOD1..OOD8`): verify suite disjointness via `CONFIRMATORY_SUITE_SHA256` and allow strictly one `open_tasks(token)` call per guard instance.

As documented in `sealed.py` and `confirmatory_suite.py`, these classes are **software workflow guards preventing accidental adaptive overfitting / repeated test peeking in-process**—not adversarial DRM against a developer holding the Python source code.

---

## 5. Minimal Audit Verification Snippet

```python
from pathlib import Path
from amde import AMDEClassifier
from amde.ledger import EventLedger, verify_audit_bundle

clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="run_ledger.sqlite3")
clf.fit(X_train, y_train)

ledger = EventLedger(Path("run_ledger.sqlite3"))
try:
    ok, status = ledger.verify_chain()
    assert ok, status
    ledger.export_audit_bundle(Path("audit_bundle"), hmac_key=b"ci-signing-key")
finally:
    ledger.close()

bundle_ok, msg = verify_audit_bundle(Path("audit_bundle"), hmac_key=b"ci-signing-key")
print(bundle_ok, msg)  # True, 'VALID_BUNDLE_..._EVENTS'
```
