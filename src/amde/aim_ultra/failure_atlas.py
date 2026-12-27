"""Failure Atlas — typed, deterministic preservation of negative/failed/skipped outcomes (M1).

Hard invariant: unsuccessful, timed-out, blocked, skipped, or incomplete runs can
NEVER be recorded as success/passed. Zero silent exception swallowing.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    ContractValidationError,
    EvidencePointer,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_non_empty_str,
    sha256_canonical,
    sha256_text,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
from .ledger_wal import WalEventLedger


class FailureCategory(str, Enum):
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    OOM_KILLED = "OOM_KILLED"
    DIVERGED = "DIVERGED"
    INVALID_TASK = "INVALID_TASK"
    SKIPPED = "SKIPPED"
    SKIPPED_BY_WORLD_MODEL = "SKIPPED_BY_WORLD_MODEL"
    BLOCKED_PLATFORM = "BLOCKED_PLATFORM"
    INCOMPLETE = "INCOMPLETE"
    CORRUPT_CACHE = "CORRUPT_CACHE"
    CONTRACT_VIOLATION = "CONTRACT_VIOLATION"
    SECURITY_REJECTED = "SECURITY_REJECTED"


_FORBIDDEN_SUCCESS_TOKENS = frozenset({"PASSED", "PASS", "SUCCESS", "OK", "VERIFIED_MATCH"})


@dataclass(frozen=True)
class FailureRecord(CanonicalRecord):
    failure_id: str
    category: FailureCategory
    component: str
    error_type: str
    summary: str
    task_family: str | None = None
    remediation_hint: str | None = None
    evidence_pointer: EvidencePointer | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.failure_id, "failure_id", max_len=128)
        if not isinstance(self.category, FailureCategory):
            raw = str(self.category).strip().upper()
            if raw in _FORBIDDEN_SUCCESS_TOKENS:
                raise ContractValidationError(f"FailureRecord rejects success status: {self.category!r}")
            object.__setattr__(self, "category", FailureCategory(raw))
        require_non_empty_str(self.component, "component", max_len=128)
        require_non_empty_str(self.error_type, "error_type", max_len=128)
        require_non_empty_str(self.summary, "summary", max_len=2048)
        if self.error_type.strip().upper() in _FORBIDDEN_SUCCESS_TOKENS:
            raise ContractValidationError(f"FailureRecord rejects success error_type: {self.error_type!r}")
        object.__setattr__(self, "metadata", dict(self.metadata))
        # Validate canonical JSON serializability immediately.
        strict_canonical_json(self.metadata)

    def content_sha256(self) -> str:
        return sha256_canonical(self.to_dict())


class FailureAtlas:
    """SQLite WAL-backed registry preserving all negative evidence deterministically."""

    def __init__(self, db_path: str | Path, *, ledger: WalEventLedger | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at FailureAtlas path: {self.db_path}")
        for suf in ("-wal", "-shm"):
            sc = self.db_path.with_name(self.db_path.name + suf)
            if sc.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at FailureAtlas sidecar path: {sc}")
        self.ledger = ledger
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._closed = False
        self._init_db()

    def close(self) -> None:
        with self._conns_lock:
            self._closed = True
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    def __enter__(self) -> "FailureAtlas":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._conns_lock:
            if self._closed:
                raise RuntimeError("FailureAtlas is closed")
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.db_path.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at FailureAtlas path: {self.db_path}")
            for suf in ("-wal", "-shm", "-journal"):
                sc = self.db_path.with_name(self.db_path.name + suf)
                if sc.is_symlink():
                    raise TamperDetectedError(f"Symlink rejected at FailureAtlas sidecar path: {sc}")
            new_conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
            new_conn.execute("PRAGMA busy_timeout = 30000;")
            new_conn.execute("PRAGMA journal_mode = WAL;")
            new_conn.execute("PRAGMA synchronous = FULL;")
            with self._conns_lock:
                if self._closed:
                    new_conn.close()
                    raise RuntimeError("FailureAtlas is closed")
                self._conns.append(new_conn)
            self._local.conn = new_conn
            conn = new_conn
        yield conn

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS failures (
                        failure_id TEXT PRIMARY KEY,
                        category TEXT NOT NULL,
                        component TEXT NOT NULL,
                        task_family TEXT,
                        record_sha256 TEXT NOT NULL,
                        record_json TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        ledger_status TEXT NOT NULL DEFAULT 'NO_LEDGER',
                        ledger_event_id TEXT,
                        ledger_seq INTEGER
                    );
                    """
                )
                cols = {r[1] for r in conn.execute("PRAGMA table_info(failures);").fetchall()}
                if "ledger_status" not in cols:
                    conn.execute("ALTER TABLE failures ADD COLUMN ledger_status TEXT NOT NULL DEFAULT 'NO_LEDGER';")
                if "ledger_event_id" not in cols:
                    conn.execute("ALTER TABLE failures ADD COLUMN ledger_event_id TEXT;")
                if "ledger_seq" not in cols:
                    conn.execute("ALTER TABLE failures ADD COLUMN ledger_seq INTEGER;")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_failures_cat ON failures(category);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_failures_lstatus ON failures(ledger_status);")
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

    @staticmethod
    def _ledger_event_id(failure_id: str) -> str:
        raw = f"failure_atlas:{failure_id}"
        if len(raw) <= 128:
            return raw
        fid_hash = sha256_canonical({"failure_id": failure_id})[:16]
        return f"failure_atlas:{failure_id[:96]}:{fid_hash}"

    def _link_to_ledger(
        self,
        failure_id: str,
        category: str,
        component: str,
        task_family: str | None,
        record_sha: str,
        actor_role: AuthorityRole,
    ) -> int:
        assert self.ledger is not None
        event_id = self._ledger_event_id(failure_id)
        ev = self.ledger.append(
            "FAILURE_ATLAS_RECORDED",
            {
                "failure_id": failure_id,
                "category": category,
                "component": component,
                "task_family": task_family,
                "record_sha256": record_sha,
            },
            actor_role=actor_role,
            event_id=event_id,
        )
        lseq = int(ev["seq"])
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    "UPDATE failures SET ledger_status = 'LINKED', ledger_event_id = ?, ledger_seq = ? "
                    "WHERE failure_id = ?;",
                    (event_id, lseq, failure_id),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        return lseq

    def record(self, rec: FailureRecord, *, actor_role: AuthorityRole = AuthorityRole.VERIFIER) -> dict[str, Any]:
        """Persist a FailureRecord with durable outbox/reconciliation for WAL ledger linkage.

        - If Atlas write succeeds and WAL append fails, the row remains explicitly
          `PENDING_LEDGER` and the exception propagates (never hides split-commit).
        - Retrying an identical `failure_id` reconciles the missing WAL event using
          stable bounded idempotency key `self._ledger_event_id(rec.failure_id)`.
        """
        rec_json = strict_canonical_json(rec.to_dict())
        rec_sha = sha256_text(rec_json)
        event_id = self._ledger_event_id(rec.failure_id)
        initial_status = "PENDING_LEDGER" if self.ledger is not None else "NO_LEDGER"
        was_existing = False
        existing_status = initial_status
        existing_seq: int | None = None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT category, component, task_family, recorded_at, record_sha256, record_json, ledger_status, ledger_seq "
                    "FROM failures WHERE failure_id = ?;",
                    (rec.failure_id,),
                ).fetchone()
                if existing is not None:
                    was_existing = True
                    ex_cat, ex_comp, ex_tfam, ex_ts, ex_sha, ex_rjson, existing_status, existing_seq = existing
                    self._verify_row_integrity(
                        rec.failure_id, ex_cat, ex_comp, ex_tfam, ex_ts, str(ex_sha), str(ex_rjson)
                    )
                    if str(ex_sha) != rec_sha or str(ex_rjson) != rec_json:
                        raise ContractValidationError(
                            f"Conflicting duplicate failure_id {rec.failure_id!r}"
                        )
                    conn.execute("COMMIT;")
                else:
                    conn.execute(
                        "INSERT INTO failures "
                        "(failure_id, category, component, task_family, record_sha256, record_json, recorded_at, "
                        "ledger_status, ledger_event_id, ledger_seq) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                        (
                            rec.failure_id,
                            rec.category.value,
                            rec.component,
                            rec.task_family,
                            rec_sha,
                            rec_json,
                            rec.recorded_at,
                            initial_status,
                            (event_id if self.ledger is not None else None),
                            None,
                        ),
                    )
                    conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        if was_existing:
            if self.ledger is None or existing_status == "LINKED":
                return {
                    "status": "IDEMPOTENT_EXISTS",
                    "failure_id": rec.failure_id,
                    "record_sha256": rec_sha,
                    "ledger_status": existing_status,
                    "ledger_seq": existing_seq,
                }
            # Reconcile pending/unlinked record against WAL ledger!
            lseq = self._link_to_ledger(
                rec.failure_id, rec.category.value, rec.component, rec.task_family, rec_sha, actor_role
            )
            return {
                "status": "RECONCILED_LEDGER",
                "failure_id": rec.failure_id,
                "record_sha256": rec_sha,
                "ledger_status": "LINKED",
                "ledger_seq": lseq,
            }

        ledger_seq: int | None = None
        final_status = initial_status
        if self.ledger is not None:
            ledger_seq = self._link_to_ledger(
                rec.failure_id, rec.category.value, rec.component, rec.task_family, rec_sha, actor_role
            )
            final_status = "LINKED"
        return {
            "status": "RECORDED",
            "failure_id": rec.failure_id,
            "record_sha256": rec_sha,
            "ledger_status": final_status,
            "ledger_seq": ledger_seq,
        }

    @staticmethod
    def _verify_row_integrity(
        failure_id: str,
        col_category: Any,
        col_component: Any,
        col_task_family: Any,
        col_recorded_at: Any,
        stored_sha: str,
        rjson: str,
    ) -> dict[str, Any]:
        """Verify canonical digest AND denormalized SQL index columns match `record_json`."""
        try:
            parsed = strict_json_loads(rjson)
        except Exception as exc:
            raise TamperDetectedError(f"Corrupt FailureAtlas JSON for failure_id={failure_id!r}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise TamperDetectedError(f"FailureAtlas record not a JSON object for failure_id={failure_id!r}")
        recomputed = sha256_canonical(parsed)
        if recomputed != str(stored_sha):
            raise TamperDetectedError(
                f"FailureAtlas record tampered for failure_id={failure_id!r}: "
                f"stored={stored_sha} != recomputed={recomputed}"
            )
        checks = (
            ("failure_id", failure_id, parsed.get("failure_id")),
            ("category", col_category, parsed.get("category")),
            ("component", col_component, parsed.get("component")),
            ("task_family", col_task_family, parsed.get("task_family")),
            ("recorded_at", col_recorded_at, parsed.get("recorded_at")),
        )
        for col_name, col_val, json_val in checks:
            if col_val != json_val:
                raise TamperDetectedError(
                    f"FailureAtlas index column '{col_name}' mismatch for failure_id={failure_id!r}: "
                    f"column={col_val!r} != record_json={json_val!r}"
                )
        return parsed

    def reconcile_pending(self, *, actor_role: AuthorityRole = AuthorityRole.VERIFIER) -> dict[str, Any]:
        """Reconcile all `PENDING_LEDGER` records against the configured `WalEventLedger`."""
        if self.ledger is None:
            return {"reconciled": 0, "remaining_pending": len(self.query(ledger_status="PENDING_LEDGER"))}
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT failure_id, category, component, task_family, recorded_at, record_sha256, record_json "
                "FROM failures WHERE ledger_status = 'PENDING_LEDGER' ORDER BY recorded_at ASC, failure_id ASC;"
            ).fetchall()
        reconciled = 0
        for fid, cat, comp, tfam, rts, rsha, rjson in rows:
            self._verify_row_integrity(str(fid), cat, comp, tfam, rts, str(rsha), str(rjson))
            self._link_to_ledger(str(fid), str(cat), str(comp), tfam, str(rsha), actor_role)
            reconciled += 1
        with self._connection() as conn:
            rem = int(conn.execute("SELECT COUNT(*) FROM failures WHERE ledger_status = 'PENDING_LEDGER';").fetchone()[0])
        return {"reconciled": reconciled, "remaining_pending": rem}

    def query(
        self,
        *,
        category: FailureCategory | None = None,
        component: str | None = None,
        ledger_status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query records while recomputing and verifying `record_sha256` and index columns."""
        clauses: list[str] = []
        params: list[Any] = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if component is not None:
            clauses.append("component = ?")
            params.append(component)
        if ledger_status is not None:
            clauses.append("ledger_status = ?")
            params.append(ledger_status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT failure_id, category, component, task_family, recorded_at, "
                f"record_sha256, record_json, ledger_status, ledger_event_id, ledger_seq "
                f"FROM failures{where} ORDER BY recorded_at ASC, failure_id ASC;",
                tuple(params),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for fid, col_cat, col_comp, col_tfam, col_ts, stored_sha, rjson, lstatus, leid, lseq in rows:
            parsed = self._verify_row_integrity(
                str(fid), col_cat, col_comp, col_tfam, col_ts, str(stored_sha), str(rjson)
            )
            enriched = dict(parsed)
            enriched["_custody"] = {
                "record_sha256": str(stored_sha),
                "ledger_status": str(lstatus),
                "ledger_event_id": leid,
                "ledger_seq": lseq,
            }
            out.append(enriched)
        return out

    def summary(self) -> dict[str, Any]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT failure_id, category, component, task_family, recorded_at, record_sha256, record_json, ledger_status FROM failures;"
            ).fetchall()
        by_cat: Counter[str] = Counter()
        by_comp: Counter[str] = Counter()
        by_lstat: Counter[str] = Counter()
        for fid, cat, comp, tfam, rts, rsha, rjson, lstat in rows:
            self._verify_row_integrity(str(fid), cat, comp, tfam, rts, str(rsha), str(rjson))
            by_cat[cat] += 1
            by_comp[comp] += 1
            by_lstat[lstat] += 1
        return {
            "total": len(rows),
            "by_category": dict(sorted(by_cat.items())),
            "by_component": dict(sorted(by_comp.items())),
            "by_ledger_status": dict(sorted(by_lstat.items())),
        }
