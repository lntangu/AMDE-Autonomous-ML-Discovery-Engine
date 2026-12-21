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
        self.ledger = ledger
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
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
                    CREATE TABLE IF NOT EXISTS failures (
                        failure_id TEXT PRIMARY KEY,
                        category TEXT NOT NULL,
                        component TEXT NOT NULL,
                        task_family TEXT,
                        record_sha256 TEXT NOT NULL,
                        record_json TEXT NOT NULL,
                        recorded_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_failures_cat ON failures(category);")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def record(self, rec: FailureRecord, *, actor_role: AuthorityRole = AuthorityRole.VERIFIER) -> dict[str, Any]:
        """Persist a FailureRecord idempotently (conflicting reuse of failure_id raises)."""
        rec_json = strict_canonical_json(rec.to_dict())
        rec_sha = sha256_canonical(rec.to_dict())
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT record_sha256 FROM failures WHERE failure_id = ?;",
                    (rec.failure_id,),
                ).fetchone()
                if existing is not None:
                    if str(existing[0]) != rec_sha:
                        raise ContractValidationError(
                            f"Conflicting duplicate failure_id {rec.failure_id!r}"
                        )
                    conn.execute("COMMIT;")
                    return {"status": "IDEMPOTENT_EXISTS", "failure_id": rec.failure_id, "record_sha256": rec_sha}
                conn.execute(
                    "INSERT INTO failures (failure_id, category, component, task_family, record_sha256, record_json, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?);",
                    (
                        rec.failure_id,
                        rec.category.value,
                        rec.component,
                        rec.task_family,
                        rec_sha,
                        rec_json,
                        rec.recorded_at,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        ledger_seq = None
        if self.ledger is not None:
            ev = self.ledger.append(
                "FAILURE_ATLAS_RECORDED",
                {
                    "failure_id": rec.failure_id,
                    "category": rec.category.value,
                    "component": rec.component,
                    "task_family": rec.task_family,
                    "record_sha256": rec_sha,
                },
                actor_role=actor_role,
                event_id=f"failure_atlas:{rec.failure_id}",
            )
            ledger_seq = int(ev["seq"])
        return {
            "status": "RECORDED",
            "failure_id": rec.failure_id,
            "record_sha256": rec_sha,
            "ledger_seq": ledger_seq,
        }

    def query(self, *, category: FailureCategory | None = None, component: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if component is not None:
            clauses.append("component = ?")
            params.append(component)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT record_json FROM failures{where} ORDER BY recorded_at ASC, failure_id ASC;",
                tuple(params),
            ).fetchall()
        return [strict_json_loads(r[0]) for r in rows]

    def summary(self) -> dict[str, Any]:
        with self._connection() as conn:
            rows = conn.execute("SELECT category, component FROM failures;").fetchall()
        by_cat = Counter(r[0] for r in rows)
        by_comp = Counter(r[1] for r in rows)
        return {
            "total": len(rows),
            "by_category": dict(sorted(by_cat.items())),
            "by_component": dict(sorted(by_comp.items())),
        }
