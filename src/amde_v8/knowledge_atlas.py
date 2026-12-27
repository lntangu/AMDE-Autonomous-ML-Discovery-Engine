"""V8 Knowledge Atlas — SQLite product knowledge graph connected read-only to AGKTI (`PR-001`, `PR-026`).

Links algorithms, operators, failure modes, prevention rules, hypotheses, experiments, evidence, and verified primitives.
Never modifies the upstream AGKTI workspace or database.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Mapping

from amde_v75.core import ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso
from amde_v75.knowledge import AgktiKnowledgeClient

VALID_NODE_KINDS = frozenset(
    {"algorithm", "operator", "failure_mode", "prevention_rule", "refuted_claim", "experiment", "evidence", "primitive", "hypothesis", "dataset"}
)
VALID_EDGE_KINDS = frozenset(
    {"MITIGATES", "DERIVED_FROM", "VERIFIED_BY", "REFUTED_BY", "USES_PRIMITIVE", "EVALUATED_ON", "APPLIES_RULE", "CHALLENGED_BY"}
)


class KnowledgeAtlas:
    """Persistent, provenance-tagged product knowledge graph with explicit close (`PR-001`)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _conn_or_raise(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("KnowledgeAtlas is closed")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._conn_or_raise()
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS atlas_nodes (
                    node_id TEXT PRIMARY KEY,
                    node_kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS atlas_edges (
                    src_id TEXT NOT NULL,
                    edge_kind TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (src_id, edge_kind, dst_id),
                    FOREIGN KEY (src_id) REFERENCES atlas_nodes(node_id) ON DELETE CASCADE,
                    FOREIGN KEY (dst_id) REFERENCES atlas_nodes(node_id) ON DELETE CASCADE
                );
                """
            )

    def upsert_node(
        self,
        node_id: str,
        node_kind: str,
        title: str,
        *,
        status: str = "OBSERVED",
        metadata: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if not node_id or node_kind not in VALID_NODE_KINDS:
            raise ValidationError(f"Invalid atlas node ({node_id!r}, {node_kind!r})")
        conn = self._conn_or_raise()
        with conn:
            conn.execute(
                """
                INSERT INTO atlas_nodes(node_id, node_kind, title, status, metadata_json, provenance_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    node_kind=excluded.node_kind,
                    title=excluded.title,
                    status=excluded.status,
                    metadata_json=excluded.metadata_json,
                    provenance_json=excluded.provenance_json,
                    updated_at=excluded.updated_at
                """,
                (
                    node_id,
                    node_kind,
                    title,
                    status,
                    strict_json_dumps(dict(metadata or {})),
                    strict_json_dumps(dict(provenance or {})),
                    utc_now_iso(),
                ),
            )

    def add_edge(
        self,
        src_id: str,
        edge_kind: str,
        dst_id: str,
        *,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        if edge_kind not in VALID_EDGE_KINDS:
            raise ValidationError(f"Invalid atlas edge_kind: {edge_kind!r}")
        conn = self._conn_or_raise()
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO atlas_edges(src_id, edge_kind, dst_id, evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (src_id, edge_kind, dst_id, strict_json_dumps(dict(evidence or {})), utc_now_iso()),
            )

    def ingest_agkti_package(self, client: AgktiKnowledgeClient) -> dict[str, int]:
        """Import verified AGKTI rules, refuted claims, and high-signal failure modes read-only."""
        pkg_sha = str(client.manifest.get("package_sha256", ""))
        pkg_ver = str(client.manifest.get("schema_version", ""))
        agkti_prov = {"source": "agkti", "schema_version": pkg_ver, "package_sha256": pkg_sha}
        counts = {"rules": 0, "refuted": 0, "failure_modes": 0}
        for rule in client.list_rules():
            rid = f"rule:{rule['id']}"
            self.upsert_node(
                rid,
                "prevention_rule",
                str(rule.get("title", rule["id"])),
                status=str(rule.get("status", "OBSERVED")),
                metadata={"rule_id": rule["id"], "category": rule.get("category", ""), "enforcement_kind": rule.get("enforcement_kind", "")},
                provenance=agkti_prov,
            )
            counts["rules"] += 1
        for ref in client.list_refuted_findings():
            fid = f"refuted:{ref['id']}"
            self.upsert_node(
                fid,
                "refuted_claim",
                str(ref.get("title", ref["id"])),
                status="REJECTED",
                metadata={"finding_id": ref["id"], "category": ref.get("category", "")},
                provenance=agkti_prov,
            )
            counts["refuted"] += 1
        seen_fm_ids: set[str] = set()
        for kw in ("float", "taskkill", "leakage", "cache", "fma"):
            for fm in client.query_failure_modes(kw):
                raw_id = str(fm["id"])
                if raw_id in seen_fm_ids:
                    continue
                seen_fm_ids.add(raw_id)
                fmid = f"fm:{raw_id}"
                self.upsert_node(
                    fmid,
                    "failure_mode",
                    str(fm.get("title", raw_id)),
                    status=str(fm.get("status", "OBSERVED")),
                    metadata={"defect_id": raw_id, "severity": fm.get("severity", ""), "category": fm.get("category", "")},
                    provenance=agkti_prov,
                )
                pr = fm.get("prevention_rule_id")
                if pr and self.get_node(f"rule:{pr}") is not None:
                    self.add_edge(f"rule:{pr}", "MITIGATES", fmid, evidence={"source_package": pkg_sha})
                counts["failure_modes"] += 1
        return counts

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        conn = self._conn_or_raise()
        row = conn.execute("SELECT * FROM atlas_nodes WHERE node_id = ?", (node_id,)).fetchone()
        if row is None:
            return None
        return {
            "node_id": row["node_id"],
            "node_kind": row["node_kind"],
            "title": row["title"],
            "status": row["status"],
            "metadata": strict_json_loads(row["metadata_json"]),
            "provenance": strict_json_loads(row["provenance_json"]),
            "updated_at": row["updated_at"],
        }

    def list_nodes(self, *, node_kind: str | None = None) -> list[dict[str, Any]]:
        conn = self._conn_or_raise()
        if node_kind:
            rows = conn.execute("SELECT * FROM atlas_nodes WHERE node_kind = ? ORDER BY node_id", (node_kind,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM atlas_nodes ORDER BY node_id").fetchall()
        return [
            {
                "node_id": r["node_id"],
                "node_kind": r["node_kind"],
                "title": r["title"],
                "status": r["status"],
                "metadata": strict_json_loads(r["metadata_json"]),
                "provenance": strict_json_loads(r["provenance_json"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def summary(self) -> dict[str, Any]:
        conn = self._conn_or_raise()
        by_kind = {
            r["node_kind"]: int(r["c"])
            for r in conn.execute("SELECT node_kind, COUNT(*) AS c FROM atlas_nodes GROUP BY node_kind ORDER BY node_kind")
        }
        edges = int(conn.execute("SELECT COUNT(*) AS c FROM atlas_edges").fetchone()["c"])
        return {"nodes_by_kind": by_kind, "total_nodes": sum(by_kind.values()), "total_edges": edges}

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "KnowledgeAtlas":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
