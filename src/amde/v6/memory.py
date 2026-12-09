"""Persistent Epistemic Research Memory backed by EventLedger and SQLite WAL."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
import weakref
from pathlib import Path
from typing import Any, Mapping, Optional

from amde.ledger.event_ledger import EventLedger


EPISTEMIC_TIERS = frozenset(
    {
        "SPECULATIVE",
        "EXPERIMENTALLY_SUPPORTED",
        "VERIFIED",
        "REJECTED",
        "BLOCKED",
    }
)


class ResearchMemory:
    """Stores discoveries, failed hypotheses, learned motifs, and policy lineage cleanly."""

    def __init__(self, db_dir: Optional[Path] = None) -> None:
        if db_dir is None:
            self._temp_dir: Optional[tempfile.TemporaryDirectory] = tempfile.TemporaryDirectory(
                prefix="amde_v6_memory_"
            )
            self.base_dir = Path(self._temp_dir.name)
        else:
            self._temp_dir = None
            self.base_dir = Path(db_dir)
            self.base_dir.mkdir(parents=True, exist_ok=True)

        self.ledger = EventLedger(self.base_dir / "v6_events.db")
        self.store_path = self.base_dir / "v6_research_memory.sqlite"
        self._closed = False
        self._init_tables()
        self._finalizer = weakref.finalize(self, _cleanup_memory_resources, self.ledger, self._temp_dir)

    @contextlib.contextmanager
    def _conn(self) -> Any:
        c = sqlite3.connect(self.store_path, timeout=10.0)
        try:
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute("PRAGMA busy_timeout=5000;")
            yield c
        finally:
            c.close()

    def _init_tables(self) -> None:
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS discoveries (
                    program_hash TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    epistemic_status TEXT NOT NULL,
                    discovery_fitness REAL NOT NULL,
                    validation_fitness REAL,
                    ood_fitness REAL,
                    program_json TEXT NOT NULL,
                    lineage_json TEXT NOT NULL
                );
                """
            )
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS failures (
                    program_hash TEXT PRIMARY KEY,
                    failure_mode TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    policy_hash TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    meta_val_score REAL NOT NULL,
                    policy_json TEXT NOT NULL
                );
                """
            )
            c.commit()

    def record_discovery(
        self,
        *,
        program_hash: str,
        name: str,
        epistemic_status: str,
        discovery_fitness: float,
        program_dict: Mapping[str, Any],
        lineage: Mapping[str, Any],
        validation_fitness: Optional[float] = None,
        ood_fitness: Optional[float] = None,
        event_id: Optional[str] = None,
    ) -> None:
        if epistemic_status not in EPISTEMIC_TIERS:
            raise ValueError(f"Invalid epistemic_status: {epistemic_status!r}")
        with self._conn() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO discoveries
                (program_hash, name, epistemic_status, discovery_fitness, validation_fitness, ood_fitness, program_json, lineage_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    program_hash,
                    name,
                    epistemic_status,
                    float(discovery_fitness),
                    float(validation_fitness) if validation_fitness is not None else None,
                    float(ood_fitness) if ood_fitness is not None else None,
                    json.dumps(dict(program_dict), sort_keys=True),
                    json.dumps(dict(lineage), sort_keys=True),
                ),
            )
            c.commit()
        self.ledger.append_event(
            event_id=event_id or f"disc_{program_hash[:12]}_{epistemic_status}",
            experiment_id="amde_v6_memory",
            event_type="discovery_recorded",
            payload={
                "program_hash": program_hash,
                "epistemic_status": epistemic_status,
                "discovery_fitness": discovery_fitness,
                "validation_fitness": validation_fitness,
                "ood_fitness": ood_fitness,
            },
        )

    def record_failure(self, program_hash: str, failure_mode: str, details: Mapping[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO failures (program_hash, failure_mode, details_json) VALUES (?, ?, ?);",
                (program_hash, failure_mode, json.dumps(dict(details), sort_keys=True)),
            )
            c.commit()

    def record_policy(self, policy_hash: str, status: str, meta_val_score: float, policy_dict: Mapping[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO policy_versions (policy_hash, status, meta_val_score, policy_json) VALUES (?, ?, ?, ?);",
                (policy_hash, status, float(meta_val_score), json.dumps(dict(policy_dict), sort_keys=True)),
            )
            c.commit()

    def get_discoveries(self, *, status: Optional[str] = None) -> list[dict[str, Any]]:
        with self._conn() as c:
            if status is None:
                rows = c.execute(
                    "SELECT program_hash, name, epistemic_status, discovery_fitness, validation_fitness, ood_fitness, program_json, lineage_json FROM discoveries ORDER BY discovery_fitness DESC;"
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT program_hash, name, epistemic_status, discovery_fitness, validation_fitness, ood_fitness, program_json, lineage_json FROM discoveries WHERE epistemic_status = ? ORDER BY discovery_fitness DESC;",
                    (status,),
                ).fetchall()
        return [
            {
                "program_hash": r[0],
                "name": r[1],
                "epistemic_status": r[2],
                "discovery_fitness": r[3],
                "validation_fitness": r[4],
                "ood_fitness": r[5],
                "program": json.loads(r[6]),
                "lineage": json.loads(r[7]),
            }
            for r in rows
        ]

    def verify_integrity(self) -> tuple[bool, str]:
        return self.ledger.verify_chain()

    def __enter__(self) -> "ResearchMemory":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fin = getattr(self, "_finalizer", None)
        if fin is not None:
            fin.detach()
            self._finalizer = None
        _cleanup_memory_resources(self.ledger, self._temp_dir)
        self._temp_dir = None


def _cleanup_memory_resources(
    ledger: Optional[EventLedger],
    temp_dir: Optional[tempfile.TemporaryDirectory],
) -> None:
    if ledger is not None:
        ledger.close()
    if temp_dir is not None:
        temp_dir.cleanup()
