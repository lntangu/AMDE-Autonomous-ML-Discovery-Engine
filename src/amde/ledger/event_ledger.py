"""AMDE Append-Only Tamper-Evident Experiment Evidence Ledger.

Exact Cryptographic Guarantees vs Non-Claims:
PROVES (assuming trusted capture time & safe custody of head hash / HMAC key):
1. Sequential integrity (`seq == 1..N`) with no silent row deletions, insertions, or reorderings.
2. Post-hoc tamper detection via SHA-256 hash chaining from `"GENESIS"` (`prev_hash -> event_hash`),
   verifyable offline from exported `events.jsonl` or `audit_anchor.json` (plus optional HMAC).
3. Idempotent event commits keyed by `event_id` over SQLite WAL mode.

DOES NOT PROVE:
- Does NOT prove the host OS was uncompromised or that an author never ran extra undisclosed experiments
  outside this ledger file.
- An attacker who controls both the local filesystem and any locally saved anchor hash can regenerate
  a consistent fake chain unless an external anchor hash or private HMAC key is kept separately.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import hmac
import json
from pathlib import Path
import queue
import sqlite3
import threading
import uuid
import weakref
from typing import Any, Iterator, List, Mapping, Optional, Tuple

from amde.core.contracts import ExperimentEvent, utc_now_iso
from amde.core.identity import canonical_json
from amde.util import atomic_write_text, robust_replace, safe_fsync


class EventLedger:
    """Append-only, verifiable event ledger managing experiment provenance with async batching."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seen_event_ids: set[str] = set()
        self._max_cached_events = 4096
        self._seen_event_map: OrderedDict[str, ExperimentEvent] = OrderedDict()
        self._current_seq = 0
        self._last_hash = "GENESIS"
        self._closed = False
        self._closing = False
        self._worker_stopped = threading.Event()

        self._init_db()

        self._write_queue: queue.Queue[Optional[tuple]] = queue.Queue()
        self._worker_thread = threading.Thread(
            target=self._writer_loop, name=f"amde-ledger-writer-{self.db_path.name}", daemon=True
        )
        self._worker_thread.start()

        ledger_ref = weakref.ref(self)

        def _atexit_close(ref: Any = ledger_ref) -> None:
            inst = ref()
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

        self._atexit_handler = _atexit_close
        atexit.register(self._atexit_handler)

    def __enter__(self) -> EventLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Managed SQLite connection ensuring PRAGMA busy_timeout and deterministic closure."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initializes SQLite database with WAL mode and schema."""
        self._writer_exception: Optional[Exception] = None
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    experiment_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
            """)
            conn.commit()

            cursor = conn.cursor()
            cursor.execute("SELECT seq, event_hash, event_id FROM experiment_events ORDER BY seq ASC;")
            rows = cursor.fetchall()
            if rows:
                self._current_seq = rows[-1][0]
                self._last_hash = rows[-1][1]
                for r in rows:
                    self._seen_event_ids.add(r[2])
            else:
                self._current_seq = 0
                self._last_hash = "GENESIS"

    @property
    def is_closed(self) -> bool:
        """Returns True if the ledger has been closed cleanly."""
        return bool(getattr(self, "_closed", False))

    @property
    def is_worker_alive(self) -> bool:
        """Returns True if the background SQLite writer thread is currently alive."""
        t = getattr(self, "_worker_thread", None)
        return bool(t is not None and t.is_alive())

    def _writer_loop(self) -> None:
        """Dedicated background thread worker executing batched commits to SQLite."""
        conn: Optional[sqlite3.Connection] = None
        try:
            try:
                conn = sqlite3.connect(self.db_path, timeout=10.0)
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout = 5000;")
            except Exception as exc:
                self._writer_exception = exc
                return

            while True:
                item = self._write_queue.get()
                if item is None:
                    self._write_queue.task_done()
                    break

                batch = [item]
                # Drain any additional pending writes into a single high-efficiency batch
                while not self._write_queue.empty() and len(batch) < 100:
                    try:
                        next_item = self._write_queue.get_nowait()
                        if next_item is None:
                            self._write_queue.put(None)
                            self._write_queue.task_done()
                            break
                        batch.append(next_item)
                    except queue.Empty:
                        break

                try:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO experiment_events
                        (event_id, experiment_id, event_type, payload_json, prev_hash, event_hash, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        batch,
                    )
                    conn.commit()
                except Exception as exc:
                    self._writer_exception = exc
                finally:
                    for _ in batch:
                        self._write_queue.task_done()
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as exc:
                    if getattr(self, "_writer_exception", None) is None:
                        self._writer_exception = exc
            if hasattr(self, "_worker_stopped"):
                self._worker_stopped.set()

    def flush(self) -> None:
        """Flushes all queued events to persistent SQLite storage."""
        if hasattr(self, "_write_queue") and hasattr(self, "_worker_thread"):
            q = self._write_queue
            with q.all_tasks_done:
                while q.unfinished_tasks:
                    if not self._worker_thread.is_alive():
                        break
                    q.all_tasks_done.wait(timeout=0.1)
                pending = q.unfinished_tasks
            if pending and not self._worker_thread.is_alive():
                while True:
                    try:
                        q.get_nowait()
                        q.task_done()
                    except queue.Empty:
                        break
                exc = getattr(self, "_writer_exception", None)
                self._writer_exception = None
                raise RuntimeError(
                    f"EventLedger writer thread terminated with {pending} pending event(s) unflushed: {exc}"
                )
        if getattr(self, "_writer_exception", None) is not None:
            exc = self._writer_exception
            self._writer_exception = None
            raise RuntimeError(f"EventLedger writer worker failed: {exc}") from exc

    def close(self) -> None:
        """Flushes pending events and terminates the background writer worker cleanly."""
        with self._lock:
            if getattr(self, "_closed", False) and not self.is_worker_alive:
                return
            self._closing = True

        atexit_cb = getattr(self, "_atexit_handler", None)
        if atexit_cb is not None:
            try:
                atexit.unregister(atexit_cb)
            except Exception:
                pass
            self._atexit_handler = None

        flush_error: Optional[Exception] = None
        if hasattr(self, "_write_queue") and hasattr(self, "_worker_thread"):
            try:
                self.flush()
            except Exception as exc:
                flush_error = exc

            if self._worker_thread.is_alive():
                self._write_queue.put(None)
                # Exceed sqlite3 connect(timeout=10.0) + busy_timeout + Windows NTFS WAL checkpoint latency
                self._worker_thread.join(timeout=20.0)

            if self._worker_thread.is_alive():
                raise RuntimeError(
                    f"EventLedger writer thread for '{self.db_path}' failed to terminate cleanly within timeout."
                )

        if hasattr(self, "_worker_stopped"):
            self._worker_stopped.wait(timeout=1.0)

        with self._lock:
            self._closed = True

        if flush_error is not None:
            raise flush_error

    def append_event(
        self,
        event_id: str,
        experiment_id: str,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> ExperimentEvent:
        """Appends an idempotent event with in-memory SHA-256 state chaining and non-blocking I/O."""
        with self._lock:
            if getattr(self, "_closed", False) or getattr(self, "_closing", False):
                raise RuntimeError("Cannot append event to a closed EventLedger.")
            # Idempotency check
            if event_id in self._seen_event_ids:
                if event_id in self._seen_event_map:
                    return self._seen_event_map[event_id]
                self.flush()
                with self._connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT event_id, experiment_id, event_type, payload_json, seq, timestamp FROM experiment_events WHERE event_id = ?;",
                        (event_id,),
                    )
                    row = cursor.fetchone()
                    if row:
                        ev = ExperimentEvent(
                            event_id=row[0],
                            experiment_id=row[1],
                            event_type=row[2],
                            payload=json.loads(row[3]),
                            sequence_number=row[4],
                            timestamp=row[5],
                        )
                        self._cache_event(event_id, ev)
                        return ev

            payload_str = canonical_json(dict(payload))
            ts = utc_now_iso()
            self._current_seq += 1
            current_seq = self._current_seq
            prev_hash = self._last_hash

            raw_hash_data = f"{current_seq}|{prev_hash}|{event_id}|{experiment_id}|{event_type}|{payload_str}|{ts}"
            event_hash = hashlib.sha256(raw_hash_data.encode("utf-8")).hexdigest()
            self._last_hash = event_hash

            record = (event_id, experiment_id, event_type, payload_str, prev_hash, event_hash, ts)
            self._seen_event_ids.add(event_id)

            event = ExperimentEvent(
                event_id=event_id,
                experiment_id=experiment_id,
                event_type=event_type,
                payload=dict(payload),
                sequence_number=current_seq,
                timestamp=ts,
            )
            self._cache_event(event_id, event)
            self._write_queue.put(record)

        return event

    def _cache_event(self, event_id: str, event: ExperimentEvent) -> None:
        self._seen_event_map[event_id] = event
        self._seen_event_map.move_to_end(event_id)
        while len(self._seen_event_map) > self._max_cached_events:
            self._seen_event_map.popitem(last=False)

    def get_events(self, experiment_id: str) -> List[ExperimentEvent]:
        """Retrieves ordered event stream for an experiment."""
        self.flush()
        events = []
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT event_id, experiment_id, event_type, payload_json, seq, timestamp
                FROM experiment_events
                WHERE experiment_id = ?
                ORDER BY seq ASC;
                """,
                (experiment_id,),
            )
            for row in cursor.fetchall():
                events.append(
                    ExperimentEvent(
                        event_id=row[0],
                        experiment_id=row[1],
                        event_type=row[2],
                        payload=json.loads(row[3]),
                        sequence_number=row[4],
                        timestamp=row[5],
                    )
                )
        return events

    def compute_ledger_sha256(self) -> str:
        """Computes a cryptographic fingerprint over the entire event history."""
        self.flush()
        hasher = hashlib.sha256()
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT event_hash FROM experiment_events ORDER BY seq ASC;")
            for row in cursor.fetchall():
                hasher.update(row[0].encode("utf-8"))
        return hasher.hexdigest()

    def export_jsonl(self, jsonl_path: Path) -> None:
        """Exports the event stream atomically to standard JSON Lines."""
        self.flush()
        out_path = Path(jsonl_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with self._connection() as conn, open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT seq, event_id, experiment_id, event_type, payload_json, prev_hash, event_hash, timestamp
                    FROM experiment_events ORDER BY seq ASC;
                    """
                )
                for row in cursor.fetchall():
                    record = {
                        "seq": row[0],
                        "event_id": row[1],
                        "experiment_id": row[2],
                        "event_type": row[3],
                        "payload": json.loads(row[4]),
                        "prev_hash": row[5],
                        "event_hash": row[6],
                        "timestamp": row[7],
                    }
                    f.write(json.dumps(record) + "\n")
                f.flush()
                safe_fsync(f.fileno())
            robust_replace(tmp_path, out_path)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def verify_chain(self) -> Tuple[bool, str]:
        """Performs full cryptographic audit over the entire ledger.

        Validates:
        1. Monotonic sequence continuity with no gaps or reordering.
        2. Cryptographic hash chaining: genesis prev_hash is GENESIS, each event's
           prev_hash matches the preceding event's event_hash.
        3. Recalculation and validation of every event hash over:
           (seq, prev_hash, event_id, experiment_id, event_type, payload_json, timestamp).
        """
        self.flush()
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT seq, event_id, experiment_id, event_type, payload_json, prev_hash, event_hash, timestamp
                FROM experiment_events ORDER BY seq ASC;
                """
            )
            rows = cursor.fetchall()

        if not rows:
            return True, "VALID_EMPTY"

        expected_seq = 1
        last_hash = "GENESIS"

        for row in rows:
            seq, ev_id, exp_id, ev_type, payload_str, p_hash, stored_hash, ts = row

            # 1. Sequence check
            if seq != expected_seq:
                return False, f"Sequence discontinuity: expected seq {expected_seq}, got {seq}"

            # 2. Hash chaining check
            if p_hash != last_hash:
                return False, f"Broken chain at seq {seq}: prev_hash '{p_hash}' != expected '{last_hash}'"

            # 3. Hash integrity check
            raw_hash_data = f"{seq}|{p_hash}|{ev_id}|{exp_id}|{ev_type}|{payload_str}|{ts}"
            recomputed = hashlib.sha256(raw_hash_data.encode("utf-8")).hexdigest()
            if recomputed != stored_hash:
                return False, f"Tamper detected at seq {seq} (event_id '{ev_id}'): recomputed hash '{recomputed}' != stored '{stored_hash}'"

            last_hash = stored_hash
            expected_seq += 1

        return True, f"VALID_{len(rows)}_EVENTS"

    def export_audit_bundle(
        self,
        out_dir: Path,
        hmac_key: Optional[bytes] = None,
    ) -> dict[str, Any]:
        """Export self-contained JSONL + audit anchor manifest (+ optional HMAC-SHA256)."""
        ok, status = self.verify_chain()
        if not ok:
            raise RuntimeError(f"Refusing audit bundle export on invalid chain: {status}")

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_path / "events.jsonl"
        self.export_jsonl(jsonl_path)
        jsonl_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()

        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT seq, event_hash FROM experiment_events ORDER BY seq ASC;")
            rows = cursor.fetchall()

        first_hash = str(rows[0][1]) if rows else "GENESIS"
        head_hash = str(rows[-1][1]) if rows else "GENESIS"
        ledger_sha = self.compute_ledger_sha256()

        anchor: dict[str, Any] = {
            "schema": "amde.audit_bundle.v1",
            "event_count": len(rows),
            "genesis": "GENESIS",
            "first_event_hash": first_hash,
            "head_event_hash": head_hash,
            "ledger_sha256": ledger_sha,
            "events_jsonl_sha256": jsonl_sha,
            "chain_status": status,
            "security_guarantees": [
                "Detects post-hoc deletion, reordering, or byte modification in SQLite/JSONL relative to head_event_hash and events_jsonl_sha256."
            ],
            "security_non_claims": [
                "Local SHA-256 chaining does NOT prove OS isolation or prevent hidden out-of-band runs without external custody of head_event_hash or hmac_key."
            ],
        }
        if hmac_key is not None:
            core_msg = canonical_json({k: anchor[k] for k in sorted(anchor) if k != "hmac_sha256"}).encode("utf-8")
            anchor["hmac_sha256"] = hmac.new(bytes(hmac_key), core_msg, hashlib.sha256).hexdigest()

        atomic_write_text(
            out_path / "audit_anchor.json",
            json.dumps(anchor, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return anchor


def verify_jsonl_chain(jsonl_path: Path) -> Tuple[bool, str]:
    """Independently verify an exported EventLedger JSONL stream without SQLite access."""
    path = Path(jsonl_path)
    if not path.is_file():
        return False, f"Missing JSONL file: {path}"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return True, "VALID_EMPTY"

    expected_seq = 1
    last_hash = "GENESIS"
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, f"Malformed JSON line: {exc}"
        if not isinstance(rec, Mapping):
            return False, "Malformed JSONL record: expected JSON object"
        try:
            seq = int(rec.get("seq", -1))
        except (TypeError, ValueError):
            return False, f"Malformed sequence number in JSONL at expected seq {expected_seq}"
        if seq != expected_seq:
            return False, f"Sequence discontinuity in JSONL: expected {expected_seq}, got {seq}"
        p_hash = str(rec.get("prev_hash", ""))
        if p_hash != last_hash:
            return False, f"Broken hash chain in JSONL at seq {seq}"
        ev_id = str(rec.get("event_id", ""))
        exp_id = str(rec.get("experiment_id", ""))
        ev_type = str(rec.get("event_type", ""))
        raw_payload = rec.get("payload", {})
        if not isinstance(raw_payload, Mapping):
            return False, f"Malformed payload in JSONL at seq {seq}: expected mapping"
        try:
            payload_str = canonical_json(dict(raw_payload))
        except (TypeError, ValueError) as exc:
            return False, f"Non-canonical payload in JSONL at seq {seq}: {exc}"
        ts = str(rec.get("timestamp", ""))
        stored_hash = str(rec.get("event_hash", ""))
        raw = f"{seq}|{p_hash}|{ev_id}|{exp_id}|{ev_type}|{payload_str}|{ts}"
        recomputed = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if recomputed != stored_hash:
            return False, f"Tamper detected in JSONL at seq {seq} (event_id={ev_id!r})"
        last_hash = stored_hash
        expected_seq += 1
    return True, f"VALID_{len(lines)}_EVENTS"


def verify_audit_bundle(
    bundle_dir: Path,
    hmac_key: Optional[bytes] = None,
) -> Tuple[bool, str]:
    """Verify exported `events.jsonl` + `audit_anchor.json` (+ optional HMAC-SHA256)."""
    bdir = Path(bundle_dir)
    jsonl_path = bdir / "events.jsonl"
    anchor_path = bdir / "audit_anchor.json"
    if not jsonl_path.is_file() or not anchor_path.is_file():
        return False, "Missing events.jsonl or audit_anchor.json"

    ok, msg = verify_jsonl_chain(jsonl_path)
    if not ok:
        return False, msg

    try:
        anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Malformed audit_anchor.json: {exc}"
    if not isinstance(anchor, Mapping):
        return False, "Malformed audit_anchor.json: expected JSON object"
    actual_jsonl_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    if actual_jsonl_sha != anchor.get("events_jsonl_sha256"):
        return False, "events.jsonl SHA-256 does not match audit_anchor.json"

    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        expected_count = int(anchor.get("event_count", -1))
    except (TypeError, ValueError):
        return False, "Invalid event_count in audit_anchor.json"
    if len(lines) != expected_count:
        return False, f"Event count mismatch: JSONL={len(lines)} vs anchor={anchor.get('event_count')}"
    if lines:
        head = json.loads(lines[-1]).get("event_hash")
        if head != anchor.get("head_event_hash"):
            return False, "Head event hash mismatch vs audit_anchor.json"

    if hmac_key is not None:
        stored_sig = anchor.get("hmac_sha256")
        if not stored_sig:
            return False, "Missing hmac_sha256 in audit_anchor.json"
        core_msg = canonical_json({k: anchor[k] for k in sorted(anchor) if k != "hmac_sha256"}).encode("utf-8")
        expected_sig = hmac.new(bytes(hmac_key), core_msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(str(stored_sig), expected_sig):
            return False, "HMAC-SHA256 verification failed"

    return True, f"VALID_BUNDLE_{len(lines)}_EVENTS"
