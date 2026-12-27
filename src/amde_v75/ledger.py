"""Canonical synchronous SQLite WAL hash-chained event ledger (`WalEventLedger`).

Preserves the verified AIM ULTRA GA `8122a33:src/amde/aim_ultra/ledger_wal.py` contract:
- `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=FULL`, `BEGIN IMMEDIATE` multi-process chaining.
- O(1) startup head via `ledger_meta` table.
- Streaming `verify_chain_streaming()` verifying every link from `GENESIS_HASH`.
- Symlink rejection, atomic `fsync` + `os.replace` anchor sidecar, explicit `close()` (PR-001).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping

try:
    import fcntl as _fcntl  # type: ignore[import-not-found]
except ImportError:
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt  # type: ignore[import-not-found]
except ImportError:
    _msvcrt = None  # type: ignore[assignment]

from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_dumps, utc_now_iso

GENESIS_HASH = "0" * 64
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _get_thread_lock(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def _cross_process_anchor_lock(anchor_path: Path, timeout_s: float = 30.0) -> Iterator[None]:
    """Serialize SQLite WAL commit + anchor sidecar replacement across threads and processes.

    Eliminates the TOCTOU regression where Writer A commits seq=3, Writer B commits seq=4 and
    writes anchor seq=4, and Writer A then overwrites anchor back to seq=3.
    """
    if anchor_path.is_symlink():
        raise TamperDetectedError(f"Symlink rejected at WAL anchor path: {anchor_path}")
    resolved = str(anchor_path.resolve())
    tlock = _get_thread_lock(resolved)
    with tlock:
        lock_path = anchor_path.with_suffix(anchor_path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL anchor lock path: {lock_path}")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(lock_path), flags, 0o600)
        except OSError as exc:
            if getattr(exc, "errno", None) == 40:  # ELOOP on POSIX symlink race
                raise TamperDetectedError(f"Symlink rejected at WAL anchor lock path: {lock_path}") from exc
            raise
        fh = os.fdopen(fd, "r+b")
        locked = False
        try:
            if _fcntl is not None:
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring WAL anchor lock: {lock_path}") from None
                        time.sleep(0.005)
            elif _msvcrt is not None:
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        fh.seek(0)
                        _msvcrt.locking(fh.fileno(), _msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring WAL anchor lock: {lock_path}") from None
                        time.sleep(0.005)
                # Only initialize the 1-byte lock file while holding the lock so concurrent
                # openers cannot hit PermissionError (Errno 13) on a mandatory locked byte 0.
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\0")
                    fh.flush()
            yield
        finally:
            if locked:
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
                    elif _msvcrt is not None:
                        fh.seek(0)
                        _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            fh.close()


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_wal_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
        if os.name == "posix":
            dir_fd: int | None = None
            try:
                dir_fd = os.open(str(target.parent), os.O_RDONLY)
                os.fsync(dir_fd)
            except OSError:
                pass
            finally:
                if dir_fd is not None:
                    os.close(dir_fd)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class TamperDetectedError(SecurityBoundaryError):
    """Raised when ledger symlink, anchor, or hash-chain tamper is detected."""


class IdempotencyConflictError(ValidationError):
    """Raised when an event_id is reused with different canonical content."""


class WalEventLedger:
    """Single canonical append-only event/audit ledger for AMDE V7.5 Foundation."""

    def __init__(self, db_path: str | Path, *, anchor_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL ledger path: {self.db_path}")
        for suf in ("-wal", "-shm"):
            sidecar = self.db_path.with_name(self.db_path.name + suf)
            if sidecar.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at WAL sidecar path: {sidecar}")
        self.anchor_path = Path(anchor_path) if anchor_path is not None else self.db_path.with_suffix(".anchor.json")
        if self.anchor_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL anchor path: {self.anchor_path}")
        lock_path = self.anchor_path.with_suffix(self.anchor_path.suffix + ".lock")
        if lock_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at WAL anchor lock path: {lock_path}")
        self._conn: sqlite3.Connection | None = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        try:
            with _cross_process_anchor_lock(self.anchor_path):
                self._conn.execute("PRAGMA busy_timeout=30000")
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=FULL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._init_schema()
        except Exception:
            self.close()
            raise

    def _init_schema(self) -> None:
        assert self._conn is not None
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY,
                    event_id TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_sha256 TEXT NOT NULL,
                    event_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_meta (
                    singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),
                    head_seq INTEGER NOT NULL,
                    head_sha256 TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO ledger_meta(singleton_id, head_seq, head_sha256) VALUES (1, 0, ?)",
                (GENESIS_HASH,),
            )
            self._conn.execute("COMMIT")
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "WalEventLedger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def fast_head(self) -> tuple[int, str]:
        """O(1) head lookup from ledger_meta (does NOT verify full historical chain)."""
        assert self._conn is not None
        row = self._conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE singleton_id = 1").fetchone()
        return int(row["head_seq"]), str(row["head_sha256"])

    def append(self, event_id: str, event_type: str, payload: Mapping[str, Any], *, actor: str = "amde-v75") -> dict[str, Any]:
        assert self._conn is not None
        if not event_id or not event_type:
            raise ValidationError("event_id and event_type must be non-empty")
        payload_json = strict_json_dumps(dict(payload))
        with _cross_process_anchor_lock(self.anchor_path):
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
                if existing is not None:
                    if existing["event_type"] == event_type and existing["payload_json"] == payload_json and existing["actor"] == actor:
                        self._conn.execute("COMMIT")
                        return dict(existing)
                    raise IdempotencyConflictError(f"event_id '{event_id}' already exists with different payload/actor")

                meta = self._conn.execute("SELECT head_seq, head_sha256 FROM ledger_meta WHERE singleton_id = 1").fetchone()
                cur_head_seq = int(meta["head_seq"])
                cur_head_sha = str(meta["head_sha256"])
                if self.anchor_path.is_symlink():
                    raise TamperDetectedError("anchor sidecar symlink rejected before append")
                if self.anchor_path.is_file():
                    try:
                        anc = strict_json_dumps_check(self.anchor_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError, ValidationError) as exc:
                        raise TamperDetectedError(f"corrupt anchor sidecar before append: {exc}") from exc
                    anc_seq = anc.get("head_seq", -1)
                    if isinstance(anc_seq, bool) or not isinstance(anc_seq, int) or anc_seq != cur_head_seq or anc.get("head_sha256") != cur_head_sha:
                        raise TamperDetectedError(
                            f"anchor sidecar mismatch before append (anchor={anc_seq}, db={cur_head_seq}); refusing to overwrite tamper evidence"
                        )
                seq = cur_head_seq + 1
                prev_hash = cur_head_sha
                created_at = utc_now_iso()
                body = f"{seq}|{event_id}|{event_type}|{actor}|{created_at}|{prev_hash}|{payload_json}"
                ev_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
                self._conn.execute(
                    """
                    INSERT INTO events(seq, event_id, event_type, actor, payload_json, prev_sha256, event_sha256, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (seq, event_id, event_type, actor, payload_json, prev_hash, ev_hash, created_at),
                )
                self._conn.execute(
                    "UPDATE ledger_meta SET head_seq = ?, head_sha256 = ? WHERE singleton_id = 1",
                    (seq, ev_hash),
                )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            _atomic_write_text(
                self.anchor_path,
                strict_json_dumps({"head_seq": seq, "head_sha256": ev_hash, "updated_at": created_at}, indent=2) + "\n",
            )
        return {
            "seq": seq,
            "event_id": event_id,
            "event_type": event_type,
            "actor": actor,
            "payload_json": payload_json,
            "prev_sha256": prev_hash,
            "event_sha256": ev_hash,
            "created_at": created_at,
        }

    def verify_chain_streaming(self) -> tuple[bool, int, str]:
        assert self._conn is not None
        prev_hash = GENESIS_HASH
        expected_seq = 0
        with _cross_process_anchor_lock(self.anchor_path):
            self._conn.execute("BEGIN")
            try:
                for row in self._conn.execute("SELECT * FROM events ORDER BY seq ASC"):
                    expected_seq += 1
                    if int(row["seq"]) != expected_seq:
                        return False, expected_seq, f"non-monotonic seq: got {row['seq']}"
                    if row["prev_sha256"] != prev_hash:
                        return False, expected_seq, f"prev_sha256 mismatch at seq={expected_seq}"
                    body = f"{row['seq']}|{row['event_id']}|{row['event_type']}|{row['actor']}|{row['created_at']}|{row['prev_sha256']}|{row['payload_json']}"
                    recomputed = hashlib.sha256(body.encode("utf-8")).hexdigest()
                    if row["event_sha256"] != recomputed:
                        return False, expected_seq, f"event_sha256 mismatch at seq={expected_seq}"
                    try:
                        strict_json_dumps_check(str(row["payload_json"]))
                    except (ValueError, TypeError, ValidationError):
                        return False, expected_seq, f"corrupt payload_json at seq={expected_seq}"
                    prev_hash = recomputed
                head_seq, head_sha = self.fast_head()
                if head_seq != expected_seq or head_sha != prev_hash:
                    return False, expected_seq, "ledger_meta head mismatch"
                if self.anchor_path.is_symlink():
                    return False, expected_seq, "anchor sidecar symlink rejected"
                if self.anchor_path.is_file():
                    try:
                        anc = strict_json_dumps_check(self.anchor_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError, ValidationError):
                        return False, expected_seq, "corrupt anchor sidecar"
                    anc_seq = anc.get("head_seq", -1)
                    if isinstance(anc_seq, bool) or not isinstance(anc_seq, int):
                        return False, expected_seq, "corrupt anchor sidecar head_seq"
                    if anc_seq != head_seq or anc.get("head_sha256") != head_sha:
                        return False, expected_seq, "anchor sidecar mismatch"
                return True, expected_seq, "OK"
            finally:
                self._conn.execute("COMMIT")


def strict_json_dumps_check(text: str) -> dict[str, Any]:
    from amde_v75.core import strict_json_loads

    parsed = strict_json_loads(text)
    if not isinstance(parsed, dict):
        raise ValidationError(f"Expected JSON object in anchor sidecar, got {type(parsed).__name__}")
    return parsed
