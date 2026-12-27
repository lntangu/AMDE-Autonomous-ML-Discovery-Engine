"""Synchronous, crash-consistent SQLite WAL hash-chained event ledger (M1).

Design lineage:
- Reuses architectural patterns from V7.1.1 `src/amde/ledger/event_ledger.py`:
  SQLite WAL mode, `PRAGMA busy_timeout`, UNIQUE event identity, hash chaining,
  and offline anchor/JSONL export.
- Deliberately DOES NOT reuse `src/amde/ledger/event_ledger.py`'s async background
  writer queue, `PRAGMA synchronous=NORMAL`, or in-memory full-history
  `self._seen_event_ids` / `self._last_hash` cache because AIM ULTRA's durability
  contract requires:
    1. Synchronous durable commit (`PRAGMA synchronous=FULL`) before `append()` returns.
    2. Multi-process linearizable chaining (`BEGIN IMMEDIATE` reading persisted head).
    3. O(1)-RAM normal startup via persisted single-row `ledger_meta` table.
    4. Exact schema parity with `AppendOnlyEventLedger` (`evidence.py`) JSONL exports.

Guarantee distinction:
- `fast_head()` reads only the persisted `ledger_meta` row in O(1) memory; it does
  NOT verify historical rows.
- `verify_chain_streaming()` streams every event ordered by `seq`, checks monotonic
  `1..N`, `prev_sha256` linkage from `GENESIS_HASH`, recomputes every `event_sha256`,
  and cross-checks `ledger_meta` (plus optional anchor sidecar).
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any, Iterator, Mapping
import uuid

from .contracts import (
    AimUltraError,
    AuthorityRole,
    BrokenChainError,
    GENESIS_HASH,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)

_BUSY_TIMEOUT_MS = 30000
_SQLITE_CONNECT_TIMEOUT_S = 30.0


class IdempotencyConflictError(AimUltraError):
    """Raised when an existing event_id is reused with different canonical content."""


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_wal_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class WalEventLedger:
    """Synchronous, multi-process-safe SQLite WAL event ledger with strict durability."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        anchor_path: str | Path | None = None,
        mmap_size_bytes: int = 0,
        cache_size_kib: int = 8192,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL ledger path: {self.db_path}")
        for suf in ("-wal", "-shm"):
            sc = self.db_path.with_name(self.db_path.name + suf)
            if sc.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at WAL sidecar path: {sc}")
        self.anchor_path = Path(anchor_path) if anchor_path is not None else self.db_path.with_suffix(".anchor.json")
        if self.anchor_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL anchor path: {self.anchor_path}")
        self._mmap_size_bytes = max(0, int(mmap_size_bytes))
        self._cache_size_kib = max(1024, int(cache_size_kib))
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._closed = False
        self._init_schema()

    def __enter__(self) -> WalEventLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all thread-local SQLite connections cleanly (safe on Windows NTFS)."""
        with self._conn_lock:
            self._closed = True
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            try:
                delattr(self._local, "conn")
            except AttributeError:
                pass

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=_SQLITE_CONNECT_TIMEOUT_S,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
            check_same_thread=False,
        )
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA cache_size = -{self._cache_size_kib};")
        conn.execute(f"PRAGMA mmap_size = {self._mmap_size_bytes};")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Reuse a persistent thread-local connection (avoids per-append WAL close/checkpoint churn).

        Still executes `BEGIN IMMEDIATE ... COMMIT` with `PRAGMA synchronous=FULL` per event
        for strict multi-process linearizability and crash durability.
        """
        if self._closed:
            raise RuntimeError("WalEventLedger is closed")
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_conn()
            with self._conn_lock:
                if self._closed:
                    conn.close()
                    raise RuntimeError("WalEventLedger is closed")
                self._all_conns.append(conn)
            self._local.conn = conn
        yield conn

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        seq INTEGER PRIMARY KEY,
                        event_id TEXT UNIQUE NOT NULL,
                        schema_version TEXT NOT NULL,
                        prev_sha256 TEXT NOT NULL,
                        ts TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        actor_role TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        event_sha256 TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ledger_meta (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        head_seq INTEGER NOT NULL,
                        head_sha256 TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                row = conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE id = 1;").fetchone()
                if row is None:
                    # If events table is truly empty, initialize genesis metadata normally.
                    # If events exist without ledger_meta, NEVER trust COUNT/MAX/latest alone:
                    # stream-verify the complete chain before recovering ledger_meta!
                    expected_prev = GENESIS_HASH
                    count = 0
                    cur = conn.execute(
                        "SELECT seq, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                        "FROM events ORDER BY seq ASC;"
                    )
                    for erow in cur:
                        count += 1
                        seq, sv, prev_sha, ts, etype, arole, pjson, rec_sha = erow
                        if isinstance(seq, bool) or int(seq) != count:
                            raise BrokenChainError(
                                f"Cannot recover missing ledger_meta: non-monotonic seq at pos {count}: got {seq!r}"
                            )
                        if str(prev_sha) != expected_prev:
                            raise BrokenChainError(
                                f"Cannot recover missing ledger_meta: prev_sha256 chain break at seq {count}"
                            )
                        try:
                            payload_obj = strict_json_loads(pjson)
                        except Exception as exc:
                            raise BrokenChainError(
                                f"Cannot recover missing ledger_meta: invalid payload_json at seq {count}: {exc}"
                            ) from exc
                        body = {
                            "schema_version": sv,
                            "seq": int(seq),
                            "prev_sha256": prev_sha,
                            "ts": ts,
                            "event_type": etype,
                            "actor_role": arole,
                            "payload": payload_obj,
                        }
                        recomputed = self._event_digest(body)
                        if str(rec_sha) != recomputed:
                            raise BrokenChainError(
                                f"Cannot recover missing ledger_meta: tampered event at seq {count}"
                            )
                        expected_prev = recomputed
                    conn.execute(
                        "INSERT INTO ledger_meta (id, head_seq, head_sha256, updated_at) VALUES (1, ?, ?, ?);",
                        (count, expected_prev if count > 0 else GENESIS_HASH, utc_now_iso()),
                    )
                    head_sha_rec = expected_prev if count > 0 else GENESIS_HASH
                    self._check_anchor_matches_locked(count, head_sha_rec)
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

    def _check_anchor_matches_locked(self, cur_seq: int, cur_sha: str) -> None:
        if self.anchor_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at anchor sidecar: {self.anchor_path}")
        if not self.anchor_path.exists():
            return
        try:
            anchor = strict_json_loads(self.anchor_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TamperDetectedError(f"Malformed anchor sidecar: {exc}") from exc
        if not isinstance(anchor, dict):
            raise TamperDetectedError(f"Anchor sidecar must be JSON object, got {type(anchor).__name__}")
        anc_seq = anchor.get("ledger_seq", -1)
        if isinstance(anc_seq, bool) or not isinstance(anc_seq, int) or anc_seq != cur_seq or anchor.get("head_sha256") != cur_sha:
            raise TamperDetectedError(
                f"Anchor sidecar mismatch against WAL head (anchor=({anc_seq}, {anchor.get('head_sha256')}), db=({cur_seq}, {cur_sha})); refusing to overwrite tamper evidence"
            )

    @staticmethod
    def _event_digest(body: Mapping[str, Any], *, check_forbidden_keys: bool = True) -> str:
        return sha256_canonical(dict(body), check_forbidden_keys=check_forbidden_keys)

    def pragma_status(self) -> dict[str, Any]:
        """Return actual active SQLite durability pragmas."""
        with self._connection() as conn:
            jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
            bt = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        return {"journal_mode": str(jm).lower(), "synchronous": int(sync), "busy_timeout_ms": int(bt)}

    def fast_head(self) -> dict[str, Any]:
        """O(1)-memory startup head read from persisted `ledger_meta` (NOT a full-history audit!)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT head_seq, head_sha256, updated_at FROM ledger_meta WHERE id = 1;"
            ).fetchone()
        if row is None:
            raise BrokenChainError("ledger_meta row missing")
        return {
            "head_seq": int(row[0]),
            "head_sha256": str(row[1]),
            "updated_at": str(row[2]),
            "full_history_verified": False,
        }

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        actor_role: AuthorityRole,
        event_id: str | None = None,
        ts: str | None = None,
    ) -> dict[str, Any]:
        """Synchronously persist an event inside `BEGIN IMMEDIATE ... COMMIT` with FULL sync durability."""
        etype = require_non_empty_str(event_type, "event_type", max_len=128)
        if not isinstance(actor_role, AuthorityRole):
            raise ValueError(f"actor_role must be AuthorityRole, got {actor_role!r}")
        eid = require_non_empty_str(event_id, "event_id", max_len=128) if event_id is not None else uuid.uuid4().hex
        payload_json = strict_canonical_json(dict(payload))
        # Freeze payload from canonical serialized JSON so concurrent caller mutation of nested
        # dicts/lists cannot commit mismatched (payload_json, event_sha256) pairs!
        frozen_payload = strict_json_loads(payload_json, check_forbidden_keys=False)
        event_ts = require_non_empty_str(ts, "ts", max_len=128) if ts is not None else utc_now_iso()

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT seq, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                    "FROM events WHERE event_id = ?;",
                    (eid,),
                ).fetchone()
                if existing is not None:
                    ex_seq, ex_sv, ex_prev, ex_ts, ex_type, ex_role, ex_pjson, ex_sha = existing
                    # If caller supplied an explicit timestamp, mismatch MUST be rejected as conflict.
                    ts_matches = (ts is None) or (str(ex_ts) == str(event_ts))
                    if (
                        ts_matches
                        and ex_type == etype
                        and ex_role == actor_role.value
                        and ex_pjson == payload_json
                        and ex_sv == SCHEMA_VERSION
                    ):
                        # Confirm existing stored row digest is untampered before returning idempotent replay.
                        ex_body = {
                            "schema_version": ex_sv,
                            "seq": int(ex_seq),
                            "prev_sha256": ex_prev,
                            "ts": ex_ts,
                            "event_type": ex_type,
                            "actor_role": ex_role,
                            "payload": strict_json_loads(ex_pjson),
                        }
                        if self._event_digest(ex_body) != str(ex_sha):
                            raise BrokenChainError(
                                f"Stored event for idempotent event_id {eid!r} (seq={ex_seq}) failed digest check"
                            )
                        conn.execute("COMMIT;")
                        return {
                            "schema_version": ex_sv,
                            "seq": int(ex_seq),
                            "event_id": eid,
                            "prev_sha256": ex_prev,
                            "ts": ex_ts,
                            "event_type": ex_type,
                            "actor_role": ex_role,
                            "payload": ex_body["payload"],
                            "event_sha256": ex_sha,
                            "idempotent_replay": True,
                        }
                    raise IdempotencyConflictError(
                        f"Duplicate event_id {eid!r} submitted with conflicting content"
                        + (" (explicit timestamp mismatch)" if not ts_matches else "")
                    )

                meta = conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE id = 1;").fetchone()
                if meta is None:
                    raise BrokenChainError("ledger_meta row missing during append")
                cur_seq = int(meta[0])
                prev_sha = str(meta[1])
                had_anchor = self.anchor_path.exists() or self.anchor_path.is_symlink()
                self._check_anchor_matches_locked(cur_seq, prev_sha)
                seq = cur_seq + 1

                body = {
                    "schema_version": SCHEMA_VERSION,
                    "seq": seq,
                    "prev_sha256": prev_sha,
                    "ts": event_ts,
                    "event_type": etype,
                    "actor_role": actor_role.value,
                    "payload": frozen_payload,
                }
                event_sha = self._event_digest(body, check_forbidden_keys=False)
                conn.execute(
                    "INSERT INTO events "
                    "(seq, event_id, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (seq, eid, SCHEMA_VERSION, prev_sha, event_ts, etype, actor_role.value, payload_json, event_sha),
                )
                conn.execute(
                    "UPDATE ledger_meta SET head_seq = ?, head_sha256 = ?, updated_at = ? WHERE id = 1;",
                    (seq, event_sha, event_ts),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            if had_anchor:
                anchor = {
                    "schema_version": SCHEMA_VERSION,
                    "ledger_seq": seq,
                    "head_sha256": event_sha,
                    "updated_at": event_ts,
                    "source_kind": "sqlite_wal",
                }
                _atomic_write_text(self.anchor_path, strict_canonical_json(anchor) + "\n")

        rec = dict(body)
        rec["event_sha256"] = event_sha
        rec["event_id"] = eid
        rec["idempotent_replay"] = False
        return rec

    def verify_chain_streaming(self, *, require_anchor: bool = False) -> dict[str, Any]:
        """Stream and cryptographically verify every event row inside a consistent read snapshot.

        NOTE: This is a full O(N)-time streaming audit over all rows (NOT O(1)).
        The explicit `BEGIN ... COMMIT` read transaction pins a single SQLite WAL
        snapshot so concurrent appends never cause false meta-vs-stream mismatches.
        """
        expected_prev = GENESIS_HASH
        count = 0
        with self._connection() as conn:
            conn.execute("BEGIN;")
            try:
                meta = conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE id = 1;").fetchone()
                if meta is None:
                    raise BrokenChainError("ledger_meta row missing")
                meta_seq, meta_sha = int(meta[0]), str(meta[1])
                cur = conn.execute(
                    "SELECT seq, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                    "FROM events ORDER BY seq ASC;"
                )
                for row in cur:
                    count += 1
                    seq, sv, prev_sha, ts, etype, arole, pjson, rec_sha = row
                    if isinstance(seq, bool) or int(seq) != count:
                        raise BrokenChainError(f"Non-monotonic seq at position {count}: got {seq!r}")
                    if str(prev_sha) != expected_prev:
                        raise BrokenChainError(f"Chain break at seq {count}: prev_sha256 mismatch")
                    try:
                        payload_obj = strict_json_loads(pjson)
                    except Exception as exc:
                        raise BrokenChainError(f"Invalid payload_json at seq {count}: {exc}") from exc
                    body = {
                        "schema_version": sv,
                        "seq": int(seq),
                        "prev_sha256": prev_sha,
                        "ts": ts,
                        "event_type": etype,
                        "actor_role": arole,
                        "payload": payload_obj,
                    }
                    # payload_obj already passed strict_json_loads(pjson) forbidden-key scan above.
                    recomputed = self._event_digest(body, check_forbidden_keys=False)
                    if str(rec_sha) != recomputed:
                        raise BrokenChainError(f"Event tampered at seq {count}: {rec_sha} != {recomputed}")
                    expected_prev = recomputed
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        head_sha = expected_prev if count > 0 else GENESIS_HASH
        if meta_seq != count or meta_sha != head_sha:
            raise BrokenChainError(
                f"ledger_meta mismatch: meta=({meta_seq}, {meta_sha}) != stream=({count}, {head_sha})"
            )

        anchor_verified: bool | None = None
        if require_anchor or self.anchor_path.exists() or self.anchor_path.is_symlink():
            if self.anchor_path.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at anchor sidecar: {self.anchor_path}")
            if not self.anchor_path.exists():
                if require_anchor:
                    raise BrokenChainError(f"External anchor sidecar missing: {self.anchor_path}")
            else:
                try:
                    anchor = strict_json_loads(self.anchor_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    if require_anchor:
                        raise BrokenChainError(f"Malformed anchor sidecar: {exc}") from exc
                    anchor = None
                if not isinstance(anchor, dict):
                    if require_anchor:
                        raise BrokenChainError(f"Anchor sidecar must be JSON object, got {type(anchor).__name__}")
                    anchor_verified = False
                else:
                    anc_seq = anchor.get("ledger_seq", -1)
                    valid_seq = not isinstance(anc_seq, bool) and isinstance(anc_seq, int)
                    matches = valid_seq and anc_seq == count and anchor.get("head_sha256") == head_sha
                    if require_anchor and not matches:
                        raise BrokenChainError("Anchor sidecar mismatch against verified WAL head")
                    anchor_verified = matches

        return {
            "valid": True,
            "count": count,
            "head_sha256": head_sha,
            "full_history_verified": True,
            "anchor_verified": anchor_verified,
        }

    def verify_chain(self, *, require_anchor: bool = False) -> dict[str, Any]:
        """Protocol-compatible alias for full O(N) `verify_chain_streaming()`."""
        return self.verify_chain_streaming(require_anchor=require_anchor)

    def get_verified_event(self, seq: int, event_sha256: str) -> dict[str, Any] | None:
        """Fetch a single event inside a consistent WAL snapshot after verifying its digest and immediate link.

        NOTE: Unlike `verify_chain_streaming()`, this verifies only the requested row and its
        `prev_sha256` link to `seq - 1` (or `GENESIS_HASH` for `seq == 1`). Callers requiring
        full-history integrity MUST call `verify_chain()` / `verify_chain_streaming()`.
        """
        require_int_not_bool(seq, "seq", min_value=1)
        require_sha256(event_sha256, "event_sha256")
        with self._connection() as conn:
            conn.execute("BEGIN;")
            try:
                row = conn.execute(
                    "SELECT seq, event_id, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                    "FROM events WHERE seq = ?;",
                    (seq,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return None
                prev_expected = GENESIS_HASH
                if seq > 1:
                    prev_row = conn.execute(
                        "SELECT event_sha256 FROM events WHERE seq = ?;",
                        (seq - 1,),
                    ).fetchone()
                    if prev_row is None:
                        raise BrokenChainError(f"Chain gap detected before seq {seq}: missing seq {seq - 1}")
                    prev_expected = str(prev_row[0])
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        r_seq, eid, sv, prev_sha, ts, etype, arole, pjson, rec_sha = row
        if isinstance(r_seq, bool) or int(r_seq) != seq:
            raise BrokenChainError(f"Stored seq mismatch for requested seq {seq}: got {r_seq!r}")
        if str(prev_sha) != prev_expected:
            raise BrokenChainError(f"Chain link break at seq {seq}: prev_sha256 mismatch")
        try:
            payload_obj = strict_json_loads(pjson)
        except Exception as exc:
            raise BrokenChainError(f"Invalid payload_json at seq {seq}: {exc}") from exc
        body = {
            "schema_version": sv,
            "seq": int(r_seq),
            "prev_sha256": prev_sha,
            "ts": ts,
            "event_type": etype,
            "actor_role": arole,
            "payload": payload_obj,
        }
        recomputed = self._event_digest(body)
        if str(rec_sha) != recomputed:
            raise BrokenChainError(f"Event tampered at seq {seq}: {rec_sha} != {recomputed}")
        if recomputed != event_sha256:
            return None
        return {
            **body,
            "event_id": str(eid),
            "event_sha256": recomputed,
        }

    def contains_event(self, seq: int, event_sha256: str) -> bool:
        """Cross-check membership against snapshot-verified row digest."""
        return self.get_verified_event(seq, event_sha256) is not None

    def iter_events(
        self,
        *,
        event_type: str | None = None,
        from_seq: int = 1,
    ) -> list[dict[str, Any]]:
        """Read and digest-verify ordered events inside a consistent WAL snapshot."""
        require_int_not_bool(from_seq, "from_seq", min_value=1)
        etype_filter: str | None = None
        if event_type is not None:
            etype_filter = require_non_empty_str(event_type, "event_type", max_len=128)

        rows: list[tuple[Any, ...]]
        with self._connection() as conn:
            conn.execute("BEGIN;")
            try:
                if etype_filter is not None:
                    rows = conn.execute(
                        "SELECT seq, event_id, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                        "FROM events WHERE seq >= ? AND event_type = ? ORDER BY seq ASC;",
                        (from_seq, etype_filter),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT seq, event_id, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                        "FROM events WHERE seq >= ? ORDER BY seq ASC;",
                        (from_seq,),
                    ).fetchall()
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        events: list[dict[str, Any]] = []
        check_full_chain = (etype_filter is None and from_seq == 1)
        expected_prev = GENESIS_HASH
        for idx, row in enumerate(rows, start=1):
            seq, eid, sv, prev_sha, ts, etype, arole, pjson, rec_sha = row
            if isinstance(seq, bool):
                raise BrokenChainError(f"Invalid boolean seq in WAL events: {seq!r}")
            seq_int = int(seq)
            if seq_int < from_seq:
                raise BrokenChainError(f"Unexpected seq {seq_int} < from_seq {from_seq}")
            if check_full_chain:
                if seq_int != idx:
                    raise BrokenChainError(f"Non-monotonic seq at position {idx}: got {seq!r}")
                if str(prev_sha) != expected_prev:
                    raise BrokenChainError(f"Chain break at seq {seq_int}: prev_sha256 mismatch")
            elif seq_int == 1 and str(prev_sha) != GENESIS_HASH:
                raise BrokenChainError("Chain break at seq 1: prev_sha256 != GENESIS_HASH")

            try:
                payload_obj = strict_json_loads(pjson)
            except Exception as exc:
                raise BrokenChainError(f"Invalid payload_json at seq {seq_int}: {exc}") from exc

            body = {
                "schema_version": sv,
                "seq": seq_int,
                "prev_sha256": str(prev_sha),
                "ts": str(ts),
                "event_type": str(etype),
                "actor_role": str(arole),
                "payload": payload_obj,
            }
            recomputed = self._event_digest(body)
            if str(rec_sha) != recomputed:
                raise BrokenChainError(f"Event tampered at seq {seq_int}: {rec_sha} != {recomputed}")
            expected_prev = recomputed
            events.append(
                {
                    **body,
                    "event_id": str(eid),
                    "event_sha256": recomputed,
                }
            )
        return events

    def export_anchor(self, target_path: str | Path | None = None) -> dict[str, Any]:
        """Verify WAL chain (and existing anchor sidecar) then write atomic head anchor."""
        anchor_target = Path(target_path) if target_path is not None else self.anchor_path
        if anchor_target.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at anchor path: {anchor_target}")
        verify_res = self.verify_chain_streaming(
            require_anchor=(anchor_target == self.anchor_path and anchor_target.exists())
        )
        anchor = {
            "schema_version": SCHEMA_VERSION,
            "ledger_seq": verify_res["count"],
            "head_sha256": verify_res["head_sha256"],
            "updated_at": utc_now_iso(),
            "source_kind": "sqlite_wal",
        }
        _atomic_write_text(anchor_target, strict_canonical_json(anchor) + "\n")
        return anchor

    def export_jsonl(
        self,
        jsonl_path: str | Path,
        *,
        anchor_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Stream-export events to AppendOnlyEventLedger-compatible LF-only JSONL + anchor sidecar.

        Uses exact fields (`schema_version`, `seq`, `prev_sha256`, `ts`, `event_type`,
        `actor_role`, `payload`, `event_sha256`) so `AppendOnlyEventLedger(jsonl_path).verify_chain()`
        verifies exported history bit-for-bit without changing legacy replay consumers.
        """
        out_path = Path(jsonl_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at export path: {out_path}")
        anc_path = Path(anchor_path) if anchor_path is not None else out_path.with_suffix(".anchor.json")
        if anc_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at export anchor path: {anc_path}")

        count = 0
        expected_prev = GENESIS_HASH
        meta_seq = 0
        meta_sha = GENESIS_HASH
        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=".tmp_export_", suffix=".jsonl")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                with self._connection() as conn:
                    conn.execute("BEGIN;")
                    try:
                        meta = conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE id = 1;").fetchone()
                        if meta is None:
                            raise BrokenChainError("ledger_meta row missing during export")
                        meta_seq, meta_sha = int(meta[0]), str(meta[1])
                        cur = conn.execute(
                            "SELECT seq, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                            "FROM events ORDER BY seq ASC;"
                        )
                        for row in cur:
                            count += 1
                            seq, sv, prev_sha, ts, etype, arole, pjson, rec_sha = row
                            if isinstance(seq, bool) or int(seq) != count or str(prev_sha) != expected_prev:
                                raise BrokenChainError(f"Chain break during export at seq {count}")
                            try:
                                payload_obj = strict_json_loads(pjson)
                            except Exception as exc:
                                raise BrokenChainError(f"Invalid payload_json during export at seq {count}: {exc}") from exc
                            rec = {
                                "schema_version": sv,
                                "seq": int(seq),
                                "prev_sha256": prev_sha,
                                "ts": ts,
                                "event_type": etype,
                                "actor_role": arole,
                                "payload": payload_obj,
                                "event_sha256": rec_sha,
                            }
                            # Verify digest on export as well (never emit corrupt rows!)
                            body = {k: v for k, v in rec.items() if k != "event_sha256"}
                            if self._event_digest(body) != str(rec_sha):
                                raise BrokenChainError(f"Digest mismatch during export at seq {count}")
                            fh.write(strict_canonical_json(rec) + "\n")
                            expected_prev = str(rec_sha)
                        conn.execute("COMMIT;")
                    except Exception:
                        conn.execute("ROLLBACK;")
                        raise
                head_sha_chk = expected_prev if count > 0 else GENESIS_HASH
                if meta_seq != count or meta_sha != head_sha_chk:
                    raise BrokenChainError(
                        f"ledger_meta mismatch during export: meta=({meta_seq}, {meta_sha}) != stream=({count}, {head_sha_chk})"
                    )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, out_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        head_sha = expected_prev if count > 0 else GENESIS_HASH
        file_sha = sha256_file(out_path)
        anchor = {
            "schema_version": SCHEMA_VERSION,
            "ledger_seq": count,
            "head_sha256": head_sha,
            "file_sha256": file_sha,
            "updated_at": utc_now_iso(),
        }
        _atomic_write_text(anc_path, strict_canonical_json(anchor) + "\n")
        return {
            "count": count,
            "head_sha256": head_sha,
            "file_sha256": file_sha,
            "jsonl_path": str(out_path),
            "anchor_path": str(anc_path),
        }

    def checkpoint(self) -> None:
        """Force WAL checkpoint (`PASSIVE` -> `TRUNCATE` best effort) for clean offline snapshots."""
        with self._connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
