"""AMDE 4.0 Append-Only Immutable Evidence Ledger.

Guarantees:
1. SQLite WAL mode with atomic transactional integrity.
2. Idempotent event writes preventing duplicate commits across worker retries.
3. Cryptographic SHA-256 state chain linking all experiment events.
4. Export to canonical JSONL for transparency and external audits.
5. High-throughput asynchronous background batching eliminating main-thread disk I/O bottlenecks.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import queue
import sqlite3
import threading
import weakref
from typing import Any, Iterator, List, Mapping, Optional, Tuple

from amde.core.contracts import ExperimentEvent, utc_now_iso
from amde.core.identity import canonical_json


class EventLedger:
    """Append-only, verifiable event ledger managing experiment provenance with async batching."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seen_event_ids: set[str] = set()
        self._seen_event_map: dict[str, ExperimentEvent] = {}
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
                self._worker_thread.join(timeout=5.0)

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
                        self._seen_event_map[event_id] = ev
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
            self._seen_event_map[event_id] = event
            self._write_queue.put(record)

        return event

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
        """Exports the event stream to standard JSON Lines."""
        self.flush()
        with self._connection() as conn, open(jsonl_path, "w", encoding="utf-8") as f:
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
