"""AMDE V8 Distributed Computing Abstractions, Local Multi-Worker Adapter & Optional Contracts.

Clean separation of concerns (zero mandatory Ray, Slurm, Redis, S3, or GPU dependencies):
1. `ObjectStoreProtocol` — immutable content-addressed artifact store (`put_bytes`, `get_bytes`,
   `exists`, `put_if_absent`, `list_prefix`).
2. `ConditionalCommitStore` — optimistic CAS commit on `(expected_seq, expected_head_sha256)`
   so thousands of workers can NEVER overwrite one canonical ledger head blindly.
3. `PartitionedEventLog` — per-worker/per-partition hash-chained `WalEventLedger` shards
   merged deterministically by a single coordinator.
4. `WorkerResultArtifact` — immutable, content-addressed task result carrying `attempt`,
   `parent_head_sha256` (stale-worker detection!), and `partition_id`.
5. `LocalCasObjectStore`, `LocalConditionalCommitStore`, `LocalPartitionedWalLog`, and
   `LocalMultiProcessCoordinator` — working local implementations wrapping V7.5 unchanged.
6. Optional external adapter contracts (`RayExecutorAdapter`, `SlurmExecutorAdapter`,
   `RedisQueueAdapter`, `S3ObjectStoreAdapter`) — lazy-imported, fail honestly when unavailable.

Honest scale statement: Multi-node Ray/Slurm/Redis/S3 cluster execution is
`INTERFACE_READY_UNQUALIFIED_NO_CLUSTER`. Local multi-worker consistency, idempotency,
stale-worker rejection, conflict detection, and recovery are integration-tested locally.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import errno
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from typing import Any, Iterator, Protocol, runtime_checkable

from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso
from amde_v75.data import ArtifactRegistry, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v8.replay_contract import canonical_digest_sha256


GENESIS_HASH = "0" * 64


class ConflictError(RuntimeError):
    """Raised when optimistic conditional commit detects a stale parent state or head mismatch."""


class BackendUnavailableError(RuntimeError):
    """Raised when an optional distributed backend (Ray, Slurm, Redis, S3) is not installed/configured."""


@dataclass(frozen=True)
class WorkerTaskSpec:
    task_id: str
    partition_id: str
    parent_head_seq: int
    parent_head_sha256: str
    payload_sha256: str
    attempt: int = 1
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if not self.task_id or not self.partition_id:
            raise ValidationError("task_id and partition_id must be non-empty")
        if isinstance(self.parent_head_seq, bool) or not isinstance(self.parent_head_seq, int) or self.parent_head_seq < 0:
            raise ValidationError("parent_head_seq must be an integer >= 0")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise ValidationError("attempt must be an integer >= 1")
        if len(self.payload_sha256) != 64:
            raise ValidationError("payload_sha256 must be 64-hex SHA-256")


@dataclass(frozen=True)
class WorkerResultArtifact:
    task_id: str
    worker_id: str
    partition_id: str
    attempt: int
    parent_head_seq: int
    parent_head_sha256: str
    input_payload_sha256: str
    result_artifact_sha256: str
    status: str  # "OK" | "ERROR" | "STALE_REJECTED"
    metrics: dict[str, Any]
    elapsed_ms: float
    created_at: str

    def event_id(self) -> str:
        return f"dist:{self.partition_id}:{self.task_id}:a{self.attempt}:{self.result_artifact_sha256[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class ObjectStoreProtocol(Protocol):
    def put_bytes(self, data: bytes) -> str: ...
    def get_bytes(self, digest: str) -> bytes: ...
    def exists(self, digest: str) -> bool: ...
    def put_if_absent(self, data: bytes) -> tuple[str, bool]: ...
    def list_digests(self, *, prefix: str = "") -> list[str]: ...


@runtime_checkable
class ConditionalCommitStoreProtocol(Protocol):
    def get_head(self, key: str) -> tuple[int, str]: ...
    def cas_commit(
        self,
        key: str,
        *,
        expected_seq: int,
        expected_head_sha256: str,
        new_event_id: str,
        new_artifact_sha256: str,
        payload: Mapping[str, Any],
        actor: str,
    ) -> dict[str, Any]: ...


class LocalCasObjectStore:
    """Thread-safe local CAS adapter wrapping `amde_v75.data.ArtifactRegistry` unchanged."""

    def __init__(self, cas_dir: str | Path) -> None:
        self.root = Path(cas_dir)
        self._registry = ArtifactRegistry(self.root)
        self._lock = threading.Lock()

    def put_bytes(self, data: bytes) -> str:
        return self._registry.put_bytes(data)

    def get_bytes(self, digest: str) -> bytes:
        return self._registry.get_bytes(digest)

    def exists(self, digest: str) -> bool:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return False
        shard = self.root / digest[:2]
        if shard.is_symlink() or not shard.is_dir():
            return False
        p = shard / digest
        return p.is_file() and not p.is_symlink()

    def put_if_absent(self, data: bytes) -> tuple[str, bool]:
        digest = sha256_bytes(data)
        with self._lock:
            if self.exists(digest):
                return digest, False
            return self._registry.put_bytes(data), True

    def list_digests(self, *, prefix: str = "") -> list[str]:
        out: list[str] = []
        if not self.root.is_dir():
            return out
        for sub in sorted(self.root.iterdir()):
            if not sub.is_dir() or sub.is_symlink() or len(sub.name) != 2:
                continue
            for item in sorted(sub.iterdir()):
                if item.is_file() and not item.is_symlink() and len(item.name) == 64 and (not prefix or item.name.startswith(prefix)):
                    out.append(item.name)
        return out


class LocalPartitionedWalLog:
    """Per-partition hash-chained V7.5 WAL shards with single-coordinator merge."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.partitions_dir = self.base_dir / "partitions"
        self.partitions_dir.mkdir(parents=True, exist_ok=True)
        self.coordinator_db = self.base_dir / "coordinator_ledger.sqlite3"
        # Companion restart-safe dedup index (keeps V7.5 WalEventLedger schema 100% pure).
        self.dedup_db = self.base_dir / "coordinator_dedup.sqlite3"
        self._lock_path = self.base_dir / ".coordinator.lock"
        # Precompute stringified paths to eliminate per-commit pathlib overhead (cProfile hot spot).
        self._coord_db_str = str(self.coordinator_db)
        self._dedup_db_str = str(self.dedup_db)
        self._lock_path_str = str(self._lock_path)
        self._coord_sidecars = tuple(f"{self._coord_db_str}{s}" for s in ("", "-wal", "-shm", "-journal"))
        self._dedup_sidecars = tuple(f"{self._dedup_db_str}{s}" for s in ("", "-wal", "-shm", "-journal"))
        self._commit_lock = threading.Lock()
        self._reject_symlinks_str(self._coord_sidecars)
        self._reject_symlinks_str(self._dedup_sidecars)
        self._ensure_dedup_schema()

    @staticmethod
    def _reject_symlinks_str(candidates: tuple[str, ...]) -> None:
        for cand in candidates:
            if os.path.islink(cand):
                raise SecurityBoundaryError(f"Symlink database/sidecar rejected: {cand}")

    @staticmethod
    def _reject_symlinks(db_path: Path) -> None:
        base = str(db_path)
        for suffix in ("", "-wal", "-shm", "-journal"):
            cand = f"{base}{suffix}"
            if os.path.islink(cand):
                raise SecurityBoundaryError(f"Symlink database/sidecar rejected: {cand}")

    @contextmanager
    def _cross_process_lock(self) -> Iterator[None]:
        """Serialize CAS checks & multi-DB commits across threads AND processes (POSIX/Win32)."""
        self._reject_symlinks_str(self._coord_sidecars)
        self._reject_symlinks_str(self._dedup_sidecars)
        if os.path.islink(self._lock_path_str):
            raise SecurityBoundaryError(f"Symlink coordinator lock rejected: {self._lock_path_str}")
        lock_flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        with self._commit_lock:
            try:
                lock_fd = os.open(self._lock_path_str, lock_flags, 0o600)
            except OSError as exc:
                if getattr(exc, "errno", None) == errno.ELOOP:
                    raise SecurityBoundaryError(f"Symlink coordinator lock rejected: {self._lock_path_str}") from exc
                raise
            try:
                lock_fh = os.fdopen(lock_fd, "a+b")
            except BaseException:
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
                raise
            with lock_fh as fh:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0, os.SEEK_END)
                    if fh.tell() == 0:
                        fh.write(b"0")
                        fh.flush()
                    deadline = time.monotonic() + 30.0
                    while True:
                        try:
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError as exc:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("Timed out acquiring coordinator cross-process lock") from exc
                            time.sleep(0.01)
                    try:
                        yield
                    finally:
                        try:
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _ensure_dedup_schema(self) -> None:
        self._reject_symlinks(self.dedup_db)
        with closing(sqlite3.connect(str(self.dedup_db), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS committed_tasks (
                        task_id TEXT PRIMARY KEY,
                        event_id TEXT NOT NULL,
                        artifact_sha256 TEXT NOT NULL,
                        partition_id TEXT NOT NULL,
                        committed_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS dedup_meta (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        last_reconciled_seq INTEGER NOT NULL,
                        last_reconciled_sha256 TEXT NOT NULL
                    );
                    """
                )

    def _reconcile_dedup_from_coordinator_unlocked(self, coord: WalEventLedger) -> dict[str, Any]:
        """Incrementally reconcile dedup index using watermark (O(1) steady state, O(delta) recovery).

        Verifies head continuity against `coordinator_ledger.sqlite3` to fail closed on
        rollback or chain divergence at the watermark.
        """
        self._reject_symlinks(self.dedup_db)
        if not self.dedup_db.exists():
            self._ensure_dedup_schema()
        coord_seq, coord_head = coord.fast_head()
        with closing(sqlite3.connect(str(self.dedup_db), timeout=30.0)) as conn:
            meta = conn.execute(
                "SELECT last_reconciled_seq, last_reconciled_sha256 FROM dedup_meta WHERE id = 1"
            ).fetchone()
            last_seq = int(meta[0]) if meta is not None else 0
            last_sha = str(meta[1]) if meta is not None else GENESIS_HASH

            if coord_seq < last_seq:
                raise SecurityBoundaryError(
                    f"Coordinator ledger rolled back behind dedup watermark: coord_seq={coord_seq} < last_seq={last_seq}"
                )
            if coord_seq == last_seq:
                if coord_head != last_sha:
                    raise SecurityBoundaryError(
                        f"Coordinator ledger chain divergence at seq={coord_seq}: "
                        f"expected={last_sha[:12]}, actual={coord_head[:12]}"
                    )
                return {"mode": "fast_path_noop", "rows_scanned": 0, "watermark_seq": last_seq}

            if not self.coordinator_db.exists():
                raise SecurityBoundaryError("Coordinator ledger file missing during dedup reconciliation")
            with closing(sqlite3.connect(str(self.coordinator_db), timeout=30.0)) as c_ro:
                if last_seq > 0:
                    wm_row = c_ro.execute(
                        "SELECT event_sha256 FROM events WHERE seq = ?", (last_seq,)
                    ).fetchone()
                    if wm_row is None or str(wm_row[0]) != last_sha:
                        raise SecurityBoundaryError(
                            f"Coordinator ledger watermark mismatch at seq={last_seq}"
                        )
                rows = c_ro.execute(
                    "SELECT seq, event_id, event_type, actor, prev_sha256, event_sha256, payload_json, created_at "
                    "FROM events WHERE seq > ? ORDER BY seq ASC",
                    (last_seq,),
                ).fetchall()

            new_seq, new_sha = last_seq, last_sha
            with conn:
                for seq_v, ev_id_row, ev_type, actor_row, prev_sha, ev_sha, payload_json, created_at in rows:
                    if int(seq_v) != new_seq + 1:
                        raise SecurityBoundaryError(
                            f"Non-monotonic sequence gap during dedup reconciliation: expected={new_seq + 1}, got={seq_v}"
                        )
                    if str(prev_sha) != new_sha:
                        raise SecurityBoundaryError(
                            f"Coordinator ledger prev_sha256 break at seq={seq_v}: "
                            f"expected={new_sha[:12]}, actual={str(prev_sha)[:12]}"
                        )
                    body = f"{seq_v}|{ev_id_row}|{ev_type}|{actor_row}|{created_at}|{prev_sha}|{payload_json}"
                    recomputed = hashlib.sha256(body.encode("utf-8")).hexdigest()
                    if recomputed != str(ev_sha):
                        raise SecurityBoundaryError(
                            f"Coordinator ledger event_sha256 content tampering at seq={seq_v}: "
                            f"expected={str(ev_sha)[:12]}, recomputed={recomputed[:12]}"
                        )
                    if ev_type == "PARTITION_CHECKPOINT_COMMITTED":
                        pl = strict_json_loads(payload_json)
                        tid = pl.get("task_id")
                        if tid:
                            ev_id = str(pl.get("event_id", f"recovered:{tid}"))
                            art_sha = str(pl.get("result_artifact_sha256", ""))
                            part_id = str(pl.get("partition_id", ""))
                            conn.execute(
                                "INSERT OR IGNORE INTO committed_tasks(task_id, event_id, artifact_sha256, partition_id, committed_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (str(tid), ev_id, art_sha, part_id, str(created_at)),
                            )
                    new_seq = int(seq_v)
                    new_sha = str(ev_sha)
                if new_seq != coord_seq or new_sha != coord_head:
                    raise SecurityBoundaryError(
                        f"Reconciled head mismatch: got=({new_seq},{new_sha[:12]}), expected=({coord_seq},{coord_head[:12]})"
                    )
                conn.execute(
                    "INSERT INTO dedup_meta(id, last_reconciled_seq, last_reconciled_sha256) VALUES (1, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET last_reconciled_seq=excluded.last_reconciled_seq, "
                    "last_reconciled_sha256=excluded.last_reconciled_sha256",
                    (new_seq, new_sha),
                )
            return {"mode": "incremental", "rows_scanned": len(rows), "watermark_seq": new_seq}

    def has_committed_task(self, task_id: str) -> bool:
        self._reject_symlinks(self.dedup_db)
        with closing(sqlite3.connect(str(self.dedup_db), timeout=30.0)) as conn:
            row = conn.execute("SELECT 1 FROM committed_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return row is not None

    @staticmethod
    def _safe_partition(partition_id: str) -> str:
        cleaned = "".join(ch for ch in partition_id if ch.isalnum() or ch in ("_", "-"))
        if not cleaned or cleaned != partition_id or len(cleaned) > 64:
            raise ValidationError(f"Invalid partition_id: {partition_id!r}")
        return cleaned

    def partition_db_path(self, partition_id: str) -> Path:
        pid = self._safe_partition(partition_id)
        return self.partitions_dir / f"{pid}.sqlite3"

    def append_partition(
        self,
        partition_id: str,
        event_id: str,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        actor: str,
    ) -> tuple[int, str]:
        p_db = self.partition_db_path(partition_id)
        with WalEventLedger(p_db) as led:
            led.append(event_id, event_type, dict(payload), actor=actor)
            seq, head = led.fast_head()
            return seq, head

    def partition_head(self, partition_id: str) -> tuple[int, str]:
        p_db = self.partition_db_path(partition_id)
        if not p_db.exists():
            return 0, GENESIS_HASH
        with WalEventLedger(p_db) as led:
            return led.fast_head()

    def get_head(self, key: str = "coordinator") -> tuple[int, str]:
        if key != "coordinator":
            return self.partition_head(key)
        if not self.coordinator_db.exists():
            return 0, GENESIS_HASH
        with WalEventLedger(self.coordinator_db) as led:
            return led.fast_head()

    def cas_commit(
        self,
        key: str = "coordinator",
        *,
        expected_seq: int,
        expected_head_sha256: str,
        new_event_id: str,
        new_artifact_sha256: str,
        payload: Mapping[str, Any],
        actor: str = "amde_v8.coordinator",
    ) -> dict[str, Any]:
        """Optimistic CAS commit onto the single canonical coordinator ledger."""
        if key != "coordinator":
            raise ValidationError("cas_commit targets 'coordinator' canonical log only")
        with self._cross_process_lock(), WalEventLedger(self.coordinator_db) as led:
            cur_seq, cur_head = led.fast_head()
            if cur_seq != expected_seq or cur_head != expected_head_sha256:
                raise ConflictError(
                    f"Stale parent head: expected=({expected_seq},{expected_head_sha256[:12]}), "
                    f"actual=({cur_seq},{cur_head[:12]})"
                )
            led.append(
                new_event_id,
                "COORDINATOR_COMMIT",
                {**dict(payload), "artifact_sha256": new_artifact_sha256},
                actor=actor,
            )
            new_seq, new_head = led.fast_head()
            return {"seq": new_seq, "head_sha256": new_head, "event_id": new_event_id}

    def commit_worker_result(
        self,
        result: WorkerResultArtifact,
        *,
        object_store: ObjectStoreProtocol,
        seen_task_ids: set[str] | None = None,
        allow_stale_parent: bool = False,
    ) -> dict[str, Any]:
        """Idempotently verify artifact integrity, reject stale workers, append shard & coordinator."""
        # 0. Reject failed/non-OK worker results from being committed as valid checkpoints.
        if result.status != "OK":
            return {"status": "REJECTED_NON_OK_RESULT", "task_id": result.task_id, "worker_status": result.status}

        # 1. Verify immutable result artifact integrity in CAS first.
        if not object_store.exists(result.result_artifact_sha256):
            raise SecurityBoundaryError(f"Result artifact missing from CAS: {result.result_artifact_sha256}")
        raw = object_store.get_bytes(result.result_artifact_sha256)
        if sha256_bytes(raw) != result.result_artifact_sha256:
            raise SecurityBoundaryError("Result artifact SHA-256 mismatch")

        with self._cross_process_lock(), WalEventLedger(self.coordinator_db) as coord:
            # Reconcile dedup table from authoritative coordinator ledger before checking duplicates.
            self._reconcile_dedup_from_coordinator_unlocked(coord)

            # 2. Idempotency / duplicate task suppression (in-memory + reconciled SQLite dedup index).
            if (seen_task_ids is not None and result.task_id in seen_task_ids) or self.has_committed_task(result.task_id):
                if seen_task_ids is not None:
                    seen_task_ids.add(result.task_id)
                return {"status": "DUPLICATE_IGNORED", "task_id": result.task_id}

            cur_seq, cur_head = coord.fast_head()
            if not allow_stale_parent and (
                result.parent_head_seq != cur_seq or result.parent_head_sha256 != cur_head
            ):
                return {
                    "status": "STALE_REJECTED",
                    "task_id": result.task_id,
                    "expected_head": [result.parent_head_seq, result.parent_head_sha256],
                    "actual_head": [cur_seq, cur_head],
                }
            # Append partition shard idempotently using deterministic content-only payload
            # so a retry after crash between shard write and coordinator write succeeds cleanly!
            ev_id = result.event_id()
            p_db = self.partition_db_path(result.partition_id)
            self._reject_symlinks(p_db)
            shard_payload = {
                "task_id": result.task_id,
                "partition_id": result.partition_id,
                "attempt": result.attempt,
                "input_payload_sha256": result.input_payload_sha256,
                "result_artifact_sha256": result.result_artifact_sha256,
                "status": result.status,
            }
            with WalEventLedger(p_db) as p_led:
                p_led.append(ev_id, "WORKER_RESULT_RECORDED", shard_payload, actor="amde_v8.coordinator")
                p_seq, p_head = p_led.fast_head()
            coord_ev = coord.append(
                f"merge:{ev_id}",
                "PARTITION_CHECKPOINT_COMMITTED",
                {
                    "task_id": result.task_id,
                    "event_id": ev_id,
                    "partition_id": result.partition_id,
                    "partition_head_seq": p_seq,
                    "partition_head_sha256": p_head,
                    "result_artifact_sha256": result.result_artifact_sha256,
                },
                actor="amde_v8.coordinator",
            )
            # Advance watermark from the exact appended event (not a separate fast_head() read).
            c_seq, c_head = int(coord_ev["seq"]), str(coord_ev["event_sha256"])
            with closing(sqlite3.connect(str(self.dedup_db), timeout=30.0)) as conn, conn:
                conn.execute(
                    "INSERT OR IGNORE INTO committed_tasks(task_id, event_id, artifact_sha256, partition_id, committed_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (result.task_id, ev_id, result.result_artifact_sha256, result.partition_id, utc_now_iso()),
                )
                # Advance watermark atomically inside the same dedup DB transaction
                # so the subsequent commit hits the O(1) fast-path noop.
                conn.execute(
                    "INSERT INTO dedup_meta(id, last_reconciled_seq, last_reconciled_sha256) VALUES (1, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET last_reconciled_seq=excluded.last_reconciled_seq, "
                    "last_reconciled_sha256=excluded.last_reconciled_sha256",
                    (c_seq, c_head),
                )
            if seen_task_ids is not None:
                seen_task_ids.add(result.task_id)
            return {
                "status": "COMMITTED",
                "task_id": result.task_id,
                "partition_head_seq": p_seq,
                "coordinator_head_seq": c_seq,
                "coordinator_head_sha256": c_head,
            }

    def commit_worker_results_batch(
        self,
        results: Sequence[WorkerResultArtifact],
        *,
        object_store: ObjectStoreProtocol,
        seen_task_ids: set[str] | None = None,
        allow_stale_parent: bool = False,
    ) -> list[dict[str, Any]]:
        """Batch-commit verified worker results under one lock & one dedup transaction.

        Preserves full V7.5 `WalEventLedger` `synchronous=FULL` durability, `event_sha256`
        verification, symlink checks, idempotency, and sequential stale-parent detection.
        """
        if not results:
            return []
        validated: list[WorkerResultArtifact | dict[str, Any]] = []
        valid_task_ids: list[str] = []
        seen_valid_ids: set[str] = set()
        for res in results:
            if res.status != "OK":
                validated.append({"status": "REJECTED_NON_OK_RESULT", "task_id": res.task_id, "worker_status": res.status})
                continue
            # Pre-validate partition paths and symlinks before acquiring lock or mutating any WAL.
            p_db_pre = self.partition_db_path(res.partition_id)
            self._reject_symlinks(p_db_pre)
            if not object_store.exists(res.result_artifact_sha256):
                raise SecurityBoundaryError(f"Result artifact missing from CAS: {res.result_artifact_sha256}")
            raw = object_store.get_bytes(res.result_artifact_sha256)
            if sha256_bytes(raw) != res.result_artifact_sha256:
                raise SecurityBoundaryError("Result artifact SHA-256 mismatch")
            validated.append(res)
            if res.task_id not in seen_valid_ids:
                seen_valid_ids.add(res.task_id)
                valid_task_ids.append(res.task_id)

        outcomes: list[dict[str, Any]] = []
        with self._cross_process_lock(), WalEventLedger(self.coordinator_db) as coord:
            self._reconcile_dedup_from_coordinator_unlocked(coord)
            with closing(sqlite3.connect(self._dedup_db_str, timeout=30.0)) as dconn:
                dconn.execute("PRAGMA synchronous=FULL")
                existing_rows: set[str] = set()
                for i in range(0, len(valid_task_ids), 500):
                    chunk = valid_task_ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = dconn.execute(
                        f"SELECT task_id FROM committed_tasks WHERE task_id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    existing_rows.update(str(r[0]) for r in rows)
                cur_seq, cur_head = coord.fast_head()
                pending_dedup: list[tuple[str, str, str, str, str]] = []
                pending_seen: set[str] = set()
                last_c_seq, last_c_head = cur_seq, cur_head
                open_parts: OrderedDict[str, WalEventLedger] = OrderedDict()
                max_open_parts = 16
                active_exc = False
                try:
                    for item in validated:
                        if isinstance(item, dict):
                            outcomes.append(item)
                            continue
                        if (seen_task_ids is not None and item.task_id in seen_task_ids) or item.task_id in existing_rows:
                            pending_seen.add(item.task_id)
                            outcomes.append({"status": "DUPLICATE_IGNORED", "task_id": item.task_id})
                            continue
                        if not allow_stale_parent and (
                            item.parent_head_seq != cur_seq or item.parent_head_sha256 != cur_head
                        ):
                            outcomes.append({
                                "status": "STALE_REJECTED",
                                "task_id": item.task_id,
                                "expected_head": [item.parent_head_seq, item.parent_head_sha256],
                                "actual_head": [cur_seq, cur_head],
                            })
                            continue
                        p_led = open_parts.get(item.partition_id)
                        if p_led is not None:
                            open_parts.move_to_end(item.partition_id)
                        else:
                            if len(open_parts) >= max_open_parts:
                                _, old_led = open_parts.popitem(last=False)
                                old_led.close()
                            p_db = self.partition_db_path(item.partition_id)
                            self._reject_symlinks(p_db)
                            p_led = WalEventLedger(p_db).__enter__()
                            open_parts[item.partition_id] = p_led
                        ev_id = item.event_id()
                        shard_payload = {
                            "task_id": item.task_id,
                            "partition_id": item.partition_id,
                            "attempt": item.attempt,
                            "input_payload_sha256": item.input_payload_sha256,
                            "result_artifact_sha256": item.result_artifact_sha256,
                            "status": item.status,
                        }
                        p_ev = p_led.append(ev_id, "WORKER_RESULT_RECORDED", shard_payload, actor="amde_v8.coordinator")
                        p_seq, p_head = int(p_ev["seq"]), str(p_ev["event_sha256"])
                        c_ev = coord.append(
                            f"merge:{ev_id}",
                            "PARTITION_CHECKPOINT_COMMITTED",
                            {
                                "task_id": item.task_id,
                                "event_id": ev_id,
                                "partition_id": item.partition_id,
                                "partition_head_seq": p_seq,
                                "partition_head_sha256": p_head,
                                "result_artifact_sha256": item.result_artifact_sha256,
                            },
                            actor="amde_v8.coordinator",
                        )
                        cur_seq, cur_head = int(c_ev["seq"]), str(c_ev["event_sha256"])
                        last_c_seq, last_c_head = cur_seq, cur_head
                        existing_rows.add(item.task_id)
                        pending_seen.add(item.task_id)
                        pending_dedup.append((item.task_id, ev_id, item.result_artifact_sha256, item.partition_id, utc_now_iso()))
                        outcomes.append({
                            "status": "COMMITTED",
                            "task_id": item.task_id,
                            "partition_head_seq": p_seq,
                            "coordinator_head_seq": cur_seq,
                            "coordinator_head_sha256": cur_head,
                        })
                except BaseException:
                    active_exc = True
                    raise
                finally:
                    first_close_err: Exception | None = None
                    for p_led in open_parts.values():
                        try:
                            p_led.close()
                        except Exception as exc:
                            if first_close_err is None:
                                first_close_err = exc
                    dedup_flushed = True
                    if pending_dedup:
                        try:
                            with dconn:
                                dconn.executemany(
                                    "INSERT OR IGNORE INTO committed_tasks(task_id, event_id, artifact_sha256, partition_id, committed_at) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    pending_dedup,
                                )
                                dconn.execute(
                                    "INSERT INTO dedup_meta(id, last_reconciled_seq, last_reconciled_sha256) VALUES (1, ?, ?) "
                                    "ON CONFLICT(id) DO UPDATE SET last_reconciled_seq=excluded.last_reconciled_seq, "
                                    "last_reconciled_sha256=excluded.last_reconciled_sha256",
                                    (last_c_seq, last_c_head),
                                )
                        except Exception as exc:
                            dedup_flushed = False
                            if first_close_err is None:
                                first_close_err = exc
                    if dedup_flushed and seen_task_ids is not None and pending_seen:
                        seen_task_ids.update(pending_seen)
                    if not active_exc and first_close_err is not None:
                        raise first_close_err
        return outcomes

    def verify_all(self) -> dict[str, Any]:
        with self._cross_process_lock():
            parts: dict[str, Any] = {}
            ok_all = True
            for p_db in sorted(self.partitions_dir.glob("*.sqlite3")):
                with WalEventLedger(p_db) as led:
                    ok, cnt, msg = led.verify_chain_streaming()
                    parts[p_db.stem] = {"ok": ok, "count": cnt, "msg": msg}
                    ok_all = ok_all and ok
            if self.coordinator_db.exists():
                with WalEventLedger(self.coordinator_db) as coord:
                    c_ok, c_cnt, c_msg = coord.verify_chain_streaming()
                    c_seq, c_head = coord.fast_head()
            else:
                c_ok, c_cnt, c_msg = True, 0, "EMPTY"
                c_seq, c_head = 0, GENESIS_HASH
            dedup_ok, dedup_seq, dedup_msg = True, 0, ("NO_WATERMARK_REBUILD_PENDING:" + str(c_seq) if c_seq > 0 else "EMPTY")
            if self.dedup_db.exists():
                try:
                    self._reject_symlinks(self.dedup_db)
                    with closing(sqlite3.connect(str(self.dedup_db), timeout=30.0)) as conn:
                        meta = conn.execute(
                            "SELECT last_reconciled_seq, last_reconciled_sha256 FROM dedup_meta WHERE id = 1"
                        ).fetchone()
                    if meta is not None:
                        dedup_seq = int(meta[0])
                        dedup_sha = str(meta[1])
                        if dedup_seq < 0:
                            dedup_ok, dedup_msg = False, f"WATERMARK_NEGATIVE:{dedup_seq}"
                        elif dedup_seq == 0 and dedup_sha != GENESIS_HASH:
                            dedup_ok, dedup_msg = False, "WATERMARK_GENESIS_MISMATCH"
                        elif dedup_seq > c_seq:
                            dedup_ok, dedup_msg = False, f"WATERMARK_AHEAD:{dedup_seq}>{c_seq}"
                        elif dedup_seq == c_seq and dedup_sha != c_head:
                            dedup_ok, dedup_msg = False, f"WATERMARK_DIVERGED_AT:{dedup_seq}"
                        elif dedup_seq < c_seq:
                            if dedup_seq > 0:
                                with closing(sqlite3.connect(str(self.coordinator_db), timeout=30.0)) as c_ro:
                                    wm_row = c_ro.execute(
                                        "SELECT event_sha256 FROM events WHERE seq = ?", (dedup_seq,)
                                    ).fetchone()
                                if wm_row is None or str(wm_row[0]) != dedup_sha:
                                    dedup_ok, dedup_msg = False, f"WATERMARK_DIVERGED_AT:{dedup_seq}"
                                else:
                                    dedup_ok, dedup_msg = True, f"BEHIND_CATCHUP_PENDING:{dedup_seq}<{c_seq}"
                            else:
                                dedup_ok, dedup_msg = True, f"BEHIND_CATCHUP_PENDING:{dedup_seq}<{c_seq}"
                        else:
                            dedup_ok, dedup_msg = True, "SYNCED"
                    elif c_seq > 0:
                        dedup_msg = f"NO_WATERMARK_REBUILD_PENDING:{c_seq}"
                except (SecurityBoundaryError, sqlite3.Error, ValueError) as exc:
                    dedup_ok, dedup_msg = False, f"DEDUP_ERROR:{type(exc).__name__}"
            return {
                "ok": bool(ok_all and c_ok and dedup_ok),
                "coordinator": {"ok": c_ok, "count": c_cnt, "msg": c_msg},
                "dedup_watermark": {"ok": dedup_ok, "seq": dedup_seq, "msg": dedup_msg},
                "partitions": parts,
            }


def _mp_worker_exec(args: tuple[str, dict[str, Any], str, str, int, str, int, str]) -> dict[str, Any]:
    """Top-level pickleable worker executing pure deterministic numeric tasks via CAS."""
    cas_dir, spec_dict, task_op, payload_sha, head_seq, head_sha, attempt, worker_id = args
    t0 = time.perf_counter()
    store = LocalCasObjectStore(cas_dir)
    raw = store.get_bytes(payload_sha)
    if sha256_bytes(raw) != payload_sha:
        raise SecurityBoundaryError("Worker detected input CAS tampering")
    payload = strict_json_loads(raw.decode("utf-8"))
    if task_op == "sum_squares":
        vals = [float(v) for v in payload["values"]]
        out_obj = {"result": sum(v * v for v in vals), "n": len(vals), "task_id": spec_dict["task_id"]}
    elif task_op == "digest_echo":
        out_obj = {"echo_sha256": canonical_digest_sha256(payload), "task_id": spec_dict["task_id"]}
    else:
        raise ValidationError(f"Unsupported worker task_op: {task_op!r}")
    out_bytes = strict_json_dumps(out_obj).encode("utf-8")
    res_sha, _ = store.put_if_absent(out_bytes)
    return {
        "task_id": spec_dict["task_id"],
        "worker_id": worker_id,
        "partition_id": spec_dict["partition_id"],
        "attempt": attempt,
        "parent_head_seq": head_seq,
        "parent_head_sha256": head_sha,
        "input_payload_sha256": payload_sha,
        "result_artifact_sha256": res_sha,
        "status": "OK",
        "metrics": {"result_bytes": len(out_bytes)},
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "created_at": utc_now_iso(),
    }


class LocalMultiProcessCoordinator:
    """Single-coordinator multi-process executor with CAS artifacts, idempotency & WAL merge."""

    def __init__(self, workspace_dir: str | Path, *, max_workers: int = 2) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValidationError("max_workers must be a non-bool integer >= 1")
        self.workspace_dir = Path(workspace_dir)
        self.store = LocalCasObjectStore(self.workspace_dir / "cas")
        self.log = LocalPartitionedWalLog(self.workspace_dir / "wal")
        self.max_workers = min(max_workers, max(1, os.cpu_count() or 1))
        self._committed_ids: set[str] = set()

    def run_batch(
        self,
        tasks: Sequence[tuple[str, str, str, Mapping[str, Any]]],
    ) -> dict[str, Any]:
        """Run `(task_id, partition_id, task_op, payload)` across worker processes and merge via coordinator."""
        head_seq, head_sha = self.log.get_head("coordinator")
        jobs = []
        for idx, (tid, pid, op, payload) in enumerate(tasks):
            p_bytes = strict_json_dumps(dict(payload)).encode("utf-8")
            p_sha, _ = self.store.put_if_absent(p_bytes)
            spec = WorkerTaskSpec(tid, pid, head_seq, head_sha, p_sha, attempt=1)
            jobs.append((str(self.store.root), asdict(spec), op, p_sha, head_seq, head_sha, 1, f"mp_worker_{idx % self.max_workers}"))

        raw_results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(_mp_worker_exec, j): j[1]["task_id"] for j in jobs}
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    raw_results.append(fut.result())
                except Exception as exc:
                    errors.append({"task_id": tid, "error": f"{type(exc).__name__}:{exc}"})

        # Deterministic commit order by task_id, advancing expected parent head sequentially.
        # Only reject if an EXTERNAL concurrent writer moved the head unexpectedly mid-batch.
        raw_results.sort(key=lambda r: r["task_id"])
        commits = []
        expected_seq, expected_sha = head_seq, head_sha
        for r in raw_results:
            r_checked = dict(r)
            # Re-base only to our own prior commit within this single coordinator batch.
            cur_seq, cur_sha = self.log.get_head("coordinator")
            if cur_seq != expected_seq or cur_sha != expected_sha:
                commits.append(
                    {
                        "status": "STALE_REJECTED",
                        "task_id": r_checked["task_id"],
                        "expected_head": [expected_seq, expected_sha],
                        "actual_head": [cur_seq, cur_sha],
                    }
                )
                continue
            r_checked["parent_head_seq"] = expected_seq
            r_checked["parent_head_sha256"] = expected_sha
            art = WorkerResultArtifact(**r_checked)
            c_res = self.log.commit_worker_result(
                art,
                object_store=self.store,
                seen_task_ids=self._committed_ids,
                allow_stale_parent=False,
            )
            commits.append(c_res)
            if c_res["status"] == "COMMITTED":
                expected_seq = int(c_res["coordinator_head_seq"])
                expected_sha = str(c_res["coordinator_head_sha256"])
        return {
            "status": "OK" if not errors else "PARTIAL_ERROR",
            "workers": self.max_workers,
            "submitted": len(tasks),
            "committed": sum(1 for c in commits if c["status"] == "COMMITTED"),
            "duplicates_ignored": sum(1 for c in commits if c["status"] == "DUPLICATE_IGNORED"),
            "errors": errors,
            "commits": commits,
            "wal_verification": self.log.verify_all(),
            "scale_qualification": "LOCAL_MULTIPROCESS_VERIFIED_ONLY",
        }


# ---- Optional External Distributed Adapter Contracts (lazy, zero hard deps!) ----

def _make_unavailable_status(name: str, pkg_or_bin: str, reason: str) -> dict[str, Any]:
    return {
        "backend": name,
        "available": False,
        "dependency": pkg_or_bin,
        "qualification_status": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
        "reason": reason,
    }


class RayExecutorAdapter:
    """Optional Ray backend contract (never silently mocks execution)."""

    name = "ray"

    def probe(self) -> dict[str, Any]:
        if importlib.util.find_spec("ray") is None:
            return _make_unavailable_status(self.name, "ray", "optional_package_ray_not_installed")
        return {
            "backend": self.name,
            "available": True,
            "dependency": "ray",
            "qualification_status": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
            "reason": "ray_installed_but_no_multi_node_cluster_qualification",
        }

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        info = self.probe()
        if not info["available"]:
            raise BackendUnavailableError(info["reason"])
        raise BackendUnavailableError("Ray distributed submission requires explicit cluster address and qualification")


class SlurmExecutorAdapter:
    """Optional Slurm HPC scheduler adapter contract."""

    name = "slurm"

    def probe(self) -> dict[str, Any]:
        if shutil.which("sbatch") is None or shutil.which("sacct") is None:
            return _make_unavailable_status(self.name, "sbatch/sacct", "slurm_cli_not_found")
        return {
            "backend": self.name,
            "available": True,
            "dependency": "sbatch/sacct",
            "qualification_status": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
            "reason": "slurm_cli_present_but_unqualified_in_ci",
        }

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        info = self.probe()
        if not info["available"]:
            raise BackendUnavailableError(info["reason"])
        raise BackendUnavailableError("Slurm submission requires explicit site partition/account configuration")


class RedisQueueAdapter:
    """Optional Redis queue/cache adapter contract (never silently mocks execution)."""

    name = "redis"

    def probe(self) -> dict[str, Any]:
        if importlib.util.find_spec("redis") is None:
            return _make_unavailable_status(self.name, "redis", "optional_package_redis_not_installed")
        return {
            "backend": self.name,
            "available": True,
            "dependency": "redis",
            "qualification_status": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
            "reason": "redis_installed_but_no_broker_configured",
        }

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        info = self.probe()
        if not info["available"]:
            raise BackendUnavailableError(info["reason"])
        raise BackendUnavailableError("Redis queue submission requires explicit broker URL and cluster qualification")


class S3ObjectStoreAdapter:
    """Optional S3-compatible CAS adapter contract (requires conditional IfNoneMatch='*')."""

    name = "s3_compatible"

    def probe(self) -> dict[str, Any]:
        if importlib.util.find_spec("boto3") is None:
            return _make_unavailable_status(self.name, "boto3", "optional_package_boto3_not_installed")
        return {
            "backend": self.name,
            "available": True,
            "dependency": "boto3",
            "qualification_status": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
            "reason": "boto3_installed_but_no_endpoint_configured",
        }

    def _require_configured(self, op: str) -> None:
        info = self.probe()
        if not info["available"]:
            raise BackendUnavailableError(info["reason"])
        raise BackendUnavailableError(f"S3 CAS {op} requires explicit bucket/endpoint and conditional IfNoneMatch qualification")

    def put_bytes(self, data: bytes) -> str:
        self._require_configured("put_bytes")
        raise AssertionError("unreachable")

    def get_bytes(self, digest: str) -> bytes:
        self._require_configured("get_bytes")
        raise AssertionError("unreachable")

    def exists(self, digest: str) -> bool:
        self._require_configured("exists")
        raise AssertionError("unreachable")

    def put_if_absent(self, data: bytes) -> tuple[str, bool]:
        self._require_configured("put_if_absent")
        raise AssertionError("unreachable")

    def list_digests(self, *, prefix: str = "") -> list[str]:
        self._require_configured("list_digests")
        raise AssertionError("unreachable")


def list_distributed_backends() -> list[dict[str, Any]]:
    return [
        {
            "backend": "local_cas_multiprocess",
            "available": True,
            "dependency": "stdlib",
            "qualification_status": "LOCAL_MULTIPROCESS_INTEGRATION_TESTED",
            "reason": "wraps_v75_artifact_registry_and_partitioned_wal",
        },
        RayExecutorAdapter().probe(),
        SlurmExecutorAdapter().probe(),
        RedisQueueAdapter().probe(),
        S3ObjectStoreAdapter().probe(),
    ]


__all__ = [
    "BackendUnavailableError",
    "ConditionalCommitStoreProtocol",
    "ConflictError",
    "GENESIS_HASH",
    "LocalCasObjectStore",
    "LocalMultiProcessCoordinator",
    "LocalPartitionedWalLog",
    "ObjectStoreProtocol",
    "RayExecutorAdapter",
    "RedisQueueAdapter",
    "S3ObjectStoreAdapter",
    "SlurmExecutorAdapter",
    "WorkerResultArtifact",
    "WorkerTaskSpec",
    "list_distributed_backends",
]
