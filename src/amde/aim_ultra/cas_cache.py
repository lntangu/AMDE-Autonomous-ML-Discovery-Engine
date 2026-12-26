"""Content-addressed memoization cache with complete provenance and blind-holdout isolation (M1).

Hard invariants:
1. Every cache key encodes full execution/semantic provenance (`CacheKey`).
2. `ExecutionMode.BLIND_HOLDOUT` strictly forbids result-cache reads (returns
   `CACHE_BYPASSED_BLIND_HOLDOUT`, increments audit counter) and refuses caching
   blind-holdout result payloads.
3. Every cache hit carries `requires_independent_verification=True` — a cache hit
   NEVER grants verified status or bypasses `IndependentVerificationAuthority`.
4. Atomic temp+fsync+`os.replace` writes, symlink/path-traversal/ADS/reserved-name guards,
   SHA-256 verification on read, and deterministic quarantine+recovery on corruption.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Iterator
import uuid

from .contracts import (
    AimUltraError,
    CanonicalRecord,
    ContractValidationError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)

_BUSY_TIMEOUT_MS = 30000
_UNSET: Any = object()
_ACTIVE_EXECUTION_MODE: contextvars.ContextVar[ExecutionMode | None] = contextvars.ContextVar(
    "aim_ultra_cas_execution_mode",
    default=None,
)


class CacheConflictError(AimUltraError):
    """Raised when conflicting payload bytes/content are written under an identical CacheKey."""


@contextmanager
def bind_execution_mode(mode: ExecutionMode) -> Iterator[ExecutionMode]:
    """Bind an explicit ambient execution context; BLIND_HOLDOUT dominates inner calls."""
    if not isinstance(mode, ExecutionMode):
        raise ContractValidationError(f"bind_execution_mode requires ExecutionMode, got {mode!r}")
    prev = _ACTIVE_EXECUTION_MODE.get()
    # Never allow downgrading an active BLIND_HOLDOUT scope!
    effective = ExecutionMode.BLIND_HOLDOUT if prev == ExecutionMode.BLIND_HOLDOUT else mode
    token = _ACTIVE_EXECUTION_MODE.set(effective)
    try:
        yield effective
    finally:
        _ACTIVE_EXECUTION_MODE.reset(token)


class ExecutionMode(str, Enum):
    DEV = "DEV"
    RESEARCH = "RESEARCH"
    BLIND_HOLDOUT = "BLIND_HOLDOUT"
    REPLAY = "REPLAY"
    VERIFICATION = "VERIFICATION"


class CacheStatus(str, Enum):
    CACHE_HIT = "CACHE_HIT"
    CACHE_MISS = "CACHE_MISS"
    CACHE_CORRUPT_RECOVERED = "CACHE_CORRUPT_RECOVERED"
    CACHE_BYPASSED_BLIND_HOLDOUT = "CACHE_BYPASSED_BLIND_HOLDOUT"
    CACHE_WRITE_REFUSED_BLIND_HOLDOUT = "CACHE_WRITE_REFUSED_BLIND_HOLDOUT"


@dataclass(frozen=True)
class CacheKey(CanonicalRecord):
    """Complete semantic + execution provenance key preventing cross-protocol contamination."""

    namespace: str
    dataset_materialized_sha256: str
    schema_split_id: str
    candidate_canonical_sha256: str
    model_checkpoint_sha256: str
    dependencies_sha256: str
    compiler_runtime_sha256: str
    seed: int
    protocol_version: str
    config_sha256: str
    hw_profile: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.namespace, "namespace", max_len=64)
        for field_name in (
            "dataset_materialized_sha256",
            "candidate_canonical_sha256",
            "model_checkpoint_sha256",
            "dependencies_sha256",
            "compiler_runtime_sha256",
            "config_sha256",
        ):
            require_sha256(getattr(self, field_name), field_name)
        require_non_empty_str(self.schema_split_id, "schema_split_id", max_len=128)
        require_non_empty_str(self.protocol_version, "protocol_version", max_len=64)
        require_non_empty_str(self.hw_profile, "hw_profile", max_len=64)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ContractValidationError(f"seed must be int (not bool), got {self.seed!r}")
        # Validate namespace as safe path segment too.
        validate_safe_relpath(self.namespace)

    def digest(self) -> str:
        return sha256_canonical(self.to_dict())


@dataclass(frozen=True)
class CacheLookupResult:
    status: CacheStatus
    key_sha256: str
    value: Any | None
    blob_sha256: str | None
    execution_mode: ExecutionMode
    requires_independent_verification: bool = True
    detail: str = ""


def _atomic_write_bytes_strict(target: Path, data: bytes, staging_dir: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(staging_dir), prefix=".tmp_cas_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


_CAS_LOCKS_GUARD = threading.Lock()
_CAS_LOCKS: dict[str, threading.RLock] = {}

try:
    import fcntl as _cas_fcntl  # type: ignore[import-not-found]
except ImportError:
    _cas_fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _cas_msvcrt  # type: ignore[import-not-found]
except ImportError:
    _cas_msvcrt = None  # type: ignore[assignment]


@contextmanager
def _cas_cross_process_lock(lock_path: Path, timeout_s: float = 30.0) -> Iterator[None]:
    if lock_path.is_symlink():
        raise TamperDetectedError(f"Symlink rejected at CAS lock path: {lock_path}")
    resolved = str(lock_path.resolve())
    with _CAS_LOCKS_GUARD:
        tlock = _CAS_LOCKS.setdefault(resolved, threading.RLock())
    with tlock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(lock_path), flags, 0o600)
        fh = os.fdopen(fd, "r+b")
        locked = False
        try:
            if _cas_fcntl is not None:
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        _cas_fcntl.flock(fh.fileno(), _cas_fcntl.LOCK_EX | _cas_fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring CAS lock: {lock_path}") from None
                        time.sleep(0.005)
            elif _cas_msvcrt is not None:
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\0")
                    fh.flush()
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        fh.seek(0)
                        _cas_msvcrt.locking(fh.fileno(), _cas_msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring CAS lock: {lock_path}") from None
                        time.sleep(0.005)
            yield
        finally:
            if locked:
                try:
                    if _cas_fcntl is not None:
                        _cas_fcntl.flock(fh.fileno(), _cas_fcntl.LOCK_UN)
                    elif _cas_msvcrt is not None:
                        fh.seek(0)
                        _cas_msvcrt.locking(fh.fileno(), _cas_msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            fh.close()


class ContentAddressedCache:
    """Thread- & process-safe CAS result cache backed by SQLite WAL + sharded SHA-256 blobs."""

    def __init__(self, root_dir: str | Path, *, max_entries: int = 100000) -> None:
        self.root_dir = Path(root_dir)
        if self.root_dir.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at cache root: {self.root_dir}")
        self.blobs_dir = self.root_dir / "blobs"
        self.staging_dir = self.root_dir / "staging"
        self.quarantine_dir = self.root_dir / "quarantine"
        self.db_path = self.root_dir / "cas_index.sqlite"
        self._lock_path = self.root_dir / ".cas_io.lock"
        for d in (self.blobs_dir, self.staging_dir, self.quarantine_dir):
            if d.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at cache subdir: {d}")
            d.mkdir(parents=True, exist_ok=True)
        if self.db_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at cache index DB: {self.db_path}")
        for suf in ("-wal", "-shm"):
            sc = self.db_path.with_name(self.db_path.name + suf)
            if sc.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at cache DB sidecar: {sc}")
        if self._lock_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at CAS lock path: {self._lock_path}")
        self.max_entries = max(1, int(max_entries))
        self._init_db()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_conn()
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_entries (
                        key_sha256 TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        blob_sha256 TEXT NOT NULL,
                        key_json TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        last_hit_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_audit (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        hits INTEGER NOT NULL,
                        misses INTEGER NOT NULL,
                        corrupt_recovered INTEGER NOT NULL,
                        blind_holdout_reads_blocked INTEGER NOT NULL,
                        blind_holdout_writes_blocked INTEGER NOT NULL,
                        invalid_context_blocked INTEGER NOT NULL DEFAULT 0,
                        conflict_rejected INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                cols = {r[1] for r in conn.execute("PRAGMA table_info(cache_audit);").fetchall()}
                if "invalid_context_blocked" not in cols:
                    conn.execute("ALTER TABLE cache_audit ADD COLUMN invalid_context_blocked INTEGER NOT NULL DEFAULT 0;")
                if "conflict_rejected" not in cols:
                    conn.execute("ALTER TABLE cache_audit ADD COLUMN conflict_rejected INTEGER NOT NULL DEFAULT 0;")
                conn.execute(
                    "INSERT OR IGNORE INTO cache_audit "
                    "(id, hits, misses, corrupt_recovered, blind_holdout_reads_blocked, "
                    "blind_holdout_writes_blocked, invalid_context_blocked, conflict_rejected) "
                    "VALUES (1, 0, 0, 0, 0, 0, 0, 0);"
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def _blob_path(self, blob_sha256: str) -> Path:
        digest = require_sha256(blob_sha256, "blob_sha256")
        shard = self.blobs_dir / digest[:2]
        if shard.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at cache shard dir: {shard}")
        target = shard / digest
        if target.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at cache blob path: {target}")
        resolved_root = self.blobs_dir.resolve()
        resolved = target.resolve()
        if resolved_root not in resolved.parents:
            raise TamperDetectedError(f"Cache blob path escaped store root: {target}")
        return target

    def _quarantine_blob(self, blob_sha256: str, path: Path) -> None:
        if path.exists() and not path.is_symlink():
            q_target = self.quarantine_dir / f"{blob_sha256}_{utc_now_iso().replace(':', '-')}_{uuid.uuid4().hex[:8]}.corrupt"
            try:
                os.replace(path, q_target)
            except OSError:
                pass

    def _bump_audit(self, column: str) -> None:
        allowed = {
            "hits",
            "misses",
            "corrupt_recovered",
            "blind_holdout_reads_blocked",
            "blind_holdout_writes_blocked",
            "invalid_context_blocked",
            "conflict_rejected",
        }
        if column not in allowed:
            raise ValueError(f"Invalid audit column: {column}")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(f"UPDATE cache_audit SET {column} = {column} + 1 WHERE id = 1;")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def _resolve_mode(self, mode: Any) -> ExecutionMode:
        """Fail closed on omitted/unknown mode; active BLIND_HOLDOUT ambient context always dominates."""
        ambient = _ACTIVE_EXECUTION_MODE.get()
        if ambient == ExecutionMode.BLIND_HOLDOUT:
            return ExecutionMode.BLIND_HOLDOUT
        if mode is _UNSET or mode is None:
            if ambient is not None:
                return ambient
            self._bump_audit("invalid_context_blocked")
            raise ContractValidationError(
                "Cache operation requires an explicit ExecutionMode (or active bind_execution_mode context)"
            )
        if not isinstance(mode, ExecutionMode):
            self._bump_audit("invalid_context_blocked")
            raise ContractValidationError(f"Invalid or unknown ExecutionMode: {mode!r}")
        if ambient is not None and mode != ambient:
            self._bump_audit("invalid_context_blocked")
            raise ContractValidationError(
                f"ExecutionMode mismatch: explicit mode={mode.value} conflicts with bound context={ambient.value}"
            )
        return mode

    def audit_counts(self) -> dict[str, int]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT hits, misses, corrupt_recovered, blind_holdout_reads_blocked, "
                "blind_holdout_writes_blocked, invalid_context_blocked, conflict_rejected "
                "FROM cache_audit WHERE id = 1;"
            ).fetchone()
        return {
            "hits": int(row[0]),
            "misses": int(row[1]),
            "corrupt_recovered": int(row[2]),
            "blind_holdout_reads_blocked": int(row[3]),
            "blind_holdout_writes_blocked": int(row[4]),
            "invalid_context_blocked": int(row[5]),
            "conflict_rejected": int(row[6]),
        }

    def put_json(
        self,
        key: CacheKey,
        value: Any,
        *,
        mode: Any = _UNSET,
    ) -> dict[str, Any]:
        """Store a JSON-serializable result addressed by key provenance + payload SHA-256.

        Fails closed when `mode` is omitted/unknown. Rejects conflicting payloads for an
        existing identical `CacheKey` instead of silently overwriting.
        """
        eff_mode = self._resolve_mode(mode)
        key_sha = key.digest()
        if eff_mode == ExecutionMode.BLIND_HOLDOUT:
            self._bump_audit("blind_holdout_writes_blocked")
            return {
                "status": CacheStatus.CACHE_WRITE_REFUSED_BLIND_HOLDOUT.value,
                "key_sha256": key_sha,
                "blob_sha256": None,
                "requires_independent_verification": True,
            }
        raw = (strict_canonical_json(value) + "\n").encode("utf-8")
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError(f"Cache payload size {len(raw)} exceeds max_bytes={4 * 1024 * 1024}")
        blob_sha = sha256_bytes(raw)
        target = self._blob_path(blob_sha)
        now = utc_now_iso()
        key_json = strict_canonical_json(key.to_dict())

        # Check key existence/conflict BEFORE writing blob bytes to disk so rejected
        # conflicts never leave orphaned unreferenced blobs behind.
        evicted_blobs: list[str] = []
        with _cas_cross_process_lock(self._lock_path):
            with self._connection() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    existing = conn.execute(
                        "SELECT blob_sha256, key_json FROM cache_entries WHERE key_sha256 = ?;",
                        (key_sha,),
                    ).fetchone()
                    if existing is not None:
                        ex_blob_sha, ex_key_json = str(existing[0]), str(existing[1])
                        if ex_key_json != key_json:
                            raise TamperDetectedError(f"Cache index key_json collision/tamper for {key_sha}")
                        if ex_blob_sha == blob_sha:
                            if target.is_dir():
                                raise TamperDetectedError(f"Directory found at cache blob path: {target}")
                            if target.exists():
                                if sha256_file(target) != blob_sha:
                                    self._quarantine_blob(blob_sha, target)
                                    conn.execute("UPDATE cache_audit SET corrupt_recovered = corrupt_recovered + 1 WHERE id = 1;")
                                    _atomic_write_bytes_strict(target, raw, self.staging_dir)
                            else:
                                _atomic_write_bytes_strict(target, raw, self.staging_dir)
                            conn.execute(
                                "UPDATE cache_entries SET last_hit_at = ? WHERE key_sha256 = ?;",
                                (now, key_sha),
                            )
                            conn.execute("COMMIT;")
                            return {
                                "status": "IDEMPOTENT_EXISTS",
                                "key_sha256": key_sha,
                                "blob_sha256": blob_sha,
                                "size_bytes": len(raw),
                                "requires_independent_verification": True,
                            }
                        conn.execute("UPDATE cache_audit SET conflict_rejected = conflict_rejected + 1 WHERE id = 1;")
                        conn.execute("COMMIT;")
                        raise CacheConflictError(
                            f"Conflicting payload written under identical CacheKey {key_sha}: "
                            f"existing={ex_blob_sha} != new={blob_sha}"
                        )

                    if target.is_dir():
                        raise TamperDetectedError(f"Directory found at cache blob path: {target}")
                    if target.exists():
                        if sha256_file(target) != blob_sha:
                            self._quarantine_blob(blob_sha, target)
                            conn.execute("UPDATE cache_audit SET corrupt_recovered = corrupt_recovered + 1 WHERE id = 1;")
                            _atomic_write_bytes_strict(target, raw, self.staging_dir)
                    else:
                        _atomic_write_bytes_strict(target, raw, self.staging_dir)
                    if sha256_file(target) != blob_sha:
                        raise TamperDetectedError(f"Post-write SHA-256 mismatch for cache blob {blob_sha}")

                    cur_count = int(conn.execute("SELECT COUNT(*) FROM cache_entries;").fetchone()[0])
                    if cur_count >= self.max_entries:
                        to_evict = cur_count - self.max_entries + 1
                        old_rows = conn.execute(
                            "SELECT key_sha256, blob_sha256 FROM cache_entries ORDER BY last_hit_at ASC, created_at ASC LIMIT ?;",
                            (to_evict,),
                        ).fetchall()
                        for old_k, old_b in old_rows:
                            conn.execute("DELETE FROM cache_entries WHERE key_sha256 = ?;", (old_k,))
                            evicted_blobs.append(str(old_b))

                    conn.execute(
                        "INSERT INTO cache_entries (key_sha256, namespace, blob_sha256, key_json, size_bytes, created_at, last_hit_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?);",
                        (key_sha, key.namespace, blob_sha, key_json, len(raw), now, now),
                    )
                    to_unlink: list[str] = []
                    for cand_b in set(evicted_blobs):
                        ref_cnt = int(
                            conn.execute("SELECT COUNT(*) FROM cache_entries WHERE blob_sha256 = ?;", (cand_b,)).fetchone()[0]
                        )
                        if ref_cnt == 0:
                            to_unlink.append(cand_b)
                    conn.execute("COMMIT;")
                except CacheConflictError:
                    raise
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise

            for dead_sha in to_unlink:
                try:
                    p = self._blob_path(dead_sha)
                    if p.exists() and not p.is_symlink():
                        p.unlink()
                except (OSError, TamperDetectedError):
                    pass
        return {
            "status": "STORED",
            "key_sha256": key_sha,
            "blob_sha256": blob_sha,
            "size_bytes": len(raw),
            "requires_independent_verification": True,
        }

    def get_json(
        self,
        key: CacheKey,
        *,
        mode: Any = _UNSET,
    ) -> CacheLookupResult:
        """Look up a cached result. Fails closed on omitted/unknown mode; ALWAYS blocks `BLIND_HOLDOUT`."""
        eff_mode = self._resolve_mode(mode)
        key_sha = key.digest()
        if eff_mode == ExecutionMode.BLIND_HOLDOUT:
            self._bump_audit("blind_holdout_reads_blocked")
            return CacheLookupResult(
                status=CacheStatus.CACHE_BYPASSED_BLIND_HOLDOUT,
                key_sha256=key_sha,
                value=None,
                blob_sha256=None,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail="Result cache reads are strictly forbidden in BLIND_HOLDOUT mode",
            )

        with self._connection() as conn:
            row = conn.execute(
                "SELECT blob_sha256, key_json FROM cache_entries WHERE key_sha256 = ?;",
                (key_sha,),
            ).fetchone()
        if row is None:
            self._bump_audit("misses")
            return CacheLookupResult(
                status=CacheStatus.CACHE_MISS,
                key_sha256=key_sha,
                value=None,
                blob_sha256=None,
                execution_mode=eff_mode,
                requires_independent_verification=True,
            )

        blob_sha, stored_key_json = str(row[0]), str(row[1])
        expected_key_json = strict_canonical_json(key.to_dict())
        if stored_key_json != expected_key_json:
            raise TamperDetectedError(f"Cache index key_json collision/tamper for {key_sha}")

        target = self._blob_path(blob_sha)
        if not target.exists():
            self._evict_corrupt_entry(key_sha, blob_sha, target)
            return CacheLookupResult(
                status=CacheStatus.CACHE_CORRUPT_RECOVERED,
                key_sha256=key_sha,
                value=None,
                blob_sha256=blob_sha,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail="Indexed blob missing on disk; evicted deterministically",
            )

        # Single bounded binary read eliminates TOCTOU between sha256_file() and read_text()
        # and prevents unbounded RAM reads on corrupt/oversized blobs.
        max_bytes = 4 * 1024 * 1024
        try:
            with target.open("rb") as fh:
                raw_bytes = fh.read(max_bytes + 1)
        except OSError:
            self._evict_corrupt_entry(key_sha, blob_sha, target)
            return CacheLookupResult(
                status=CacheStatus.CACHE_CORRUPT_RECOVERED,
                key_sha256=key_sha,
                value=None,
                blob_sha256=blob_sha,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail="Blob unreadable on disk; evicted deterministically",
            )
        if len(raw_bytes) > max_bytes:
            self._evict_corrupt_entry(key_sha, blob_sha, target)
            return CacheLookupResult(
                status=CacheStatus.CACHE_CORRUPT_RECOVERED,
                key_sha256=key_sha,
                value=None,
                blob_sha256=blob_sha,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail="Blob exceeds max_bytes; quarantined and evicted",
            )
        actual_sha = sha256_bytes(raw_bytes)
        if actual_sha != blob_sha:
            self._evict_corrupt_entry(key_sha, blob_sha, target)
            return CacheLookupResult(
                status=CacheStatus.CACHE_CORRUPT_RECOVERED,
                key_sha256=key_sha,
                value=None,
                blob_sha256=blob_sha,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail=f"Blob SHA-256 mismatch (expected={blob_sha}, actual={actual_sha}); quarantined and evicted",
            )

        try:
            parsed = strict_json_loads(raw_bytes.decode("utf-8"), max_bytes=max_bytes)
        except Exception as exc:
            self._evict_corrupt_entry(key_sha, blob_sha, target)
            return CacheLookupResult(
                status=CacheStatus.CACHE_CORRUPT_RECOVERED,
                key_sha256=key_sha,
                value=None,
                blob_sha256=blob_sha,
                execution_mode=eff_mode,
                requires_independent_verification=True,
                detail=f"Corrupt JSON payload ({type(exc).__name__}); quarantined and evicted",
            )

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    "UPDATE cache_entries SET last_hit_at = ? WHERE key_sha256 = ?;",
                    (utc_now_iso(), key_sha),
                )
                conn.execute("UPDATE cache_audit SET hits = hits + 1 WHERE id = 1;")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        return CacheLookupResult(
            status=CacheStatus.CACHE_HIT,
            key_sha256=key_sha,
            value=parsed,
            blob_sha256=blob_sha,
            execution_mode=eff_mode,
            requires_independent_verification=True,
        )

    def _evict_corrupt_entry(self, key_sha: str, blob_sha: str, target: Path) -> None:
        with _cas_cross_process_lock(self._lock_path):
            with self._connection() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    cur = conn.execute("DELETE FROM cache_entries WHERE key_sha256 = ? AND blob_sha256 = ?;", (key_sha, blob_sha))
                    if cur.rowcount:
                        conn.execute("UPDATE cache_audit SET corrupt_recovered = corrupt_recovered + 1 WHERE id = 1;")
                    ref_cnt = int(
                        conn.execute("SELECT COUNT(*) FROM cache_entries WHERE blob_sha256 = ?;", (blob_sha,)).fetchone()[0]
                    )
                    conn.execute("COMMIT;")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
            if ref_cnt == 0:
                self._quarantine_blob(blob_sha, target)
