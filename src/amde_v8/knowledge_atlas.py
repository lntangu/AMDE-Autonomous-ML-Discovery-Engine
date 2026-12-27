"""V8 Knowledge Atlas — SQLite product knowledge graph connected read-only to AGKTI (`PR-001`, `PR-026`).

Links algorithms, operators, failure modes, prevention rules, hypotheses, experiments, evidence, and verified primitives.
Never modifies the upstream AGKTI workspace or database.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sqlite3
from typing import Any

from amde_v75.core import ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v8.replay_contract import canonical_digest_sha256

VALID_NODE_KINDS = frozenset(
    {"algorithm", "operator", "failure_mode", "prevention_rule", "refuted_claim", "experiment", "evidence", "primitive", "hypothesis", "dataset"}
)
VALID_EDGE_KINDS = frozenset(
    {
        "MITIGATES",
        "DERIVED_FROM",
        "VERIFIED_BY",
        "REFUTED_BY",
        "CONTRADICTED_BY",
        "USES_PRIMITIVE",
        "EVALUATED_ON",
        "APPLIES_RULE",
        "CHALLENGED_BY",
    }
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

    def list_edges(self, *, src_id: str | None = None, dst_id: str | None = None, edge_kind: str | None = None) -> list[dict[str, Any]]:
        """Query typed provenance edges filtered by optional source, destination, or kind."""
        conn = self._conn_or_raise()
        clauses: list[str] = []
        params: list[Any] = []
        if src_id is not None:
            clauses.append("src_id = ?")
            params.append(src_id)
        if dst_id is not None:
            clauses.append("dst_id = ?")
            params.append(dst_id)
        if edge_kind is not None:
            clauses.append("edge_kind = ?")
            params.append(edge_kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(f"SELECT * FROM atlas_edges {where} ORDER BY src_id, edge_kind, dst_id", tuple(params)).fetchall()
        return [
            {
                "src_id": r["src_id"],
                "edge_kind": r["edge_kind"],
                "dst_id": r["dst_id"],
                "evidence": strict_json_loads(r["evidence_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def neighbors(self, node_id: str, *, edge_kind: str | None = None) -> list[dict[str, Any]]:
        """Return outgoing neighbor nodes for `node_id` (optionally filtered by `edge_kind`)."""
        out: list[dict[str, Any]] = []
        for edge in self.list_edges(src_id=node_id, edge_kind=edge_kind):
            dst = self.get_node(edge["dst_id"])
            if dst is not None:
                out.append({"edge_kind": edge["edge_kind"], "node": dst, "evidence": edge["evidence"]})
        return out

    @staticmethod
    def compute_dataset_fingerprint(
        *,
        task: str,
        n_rows: int,
        n_feats: int,
        missing_rate: float = 0.0,
        n_classes: int | None = None,
        modality: str = "tabular",
    ) -> dict[str, Any]:
        """Compute a compact schema-level dataset fingerprint (zero labels or raw rows leaked)."""
        row_bucket = "small" if n_rows < 500 else ("medium" if n_rows < 5000 else "large")
        feat_bucket = "low" if n_feats <= 10 else ("mid" if n_feats <= 50 else "high")
        miss_bucket = "none" if missing_rate <= 0.0 else ("light" if missing_rate < 0.1 else "heavy")
        fp = {
            "task": str(task),
            "modality": str(modality),
            "row_bucket": row_bucket,
            "feat_bucket": feat_bucket,
            "missing_bucket": miss_bucket,
            "n_classes": int(n_classes) if n_classes is not None else None,
            "ratio_bucket": "wide" if (n_rows > 0 and n_feats / n_rows >= 0.25) else "tall",
        }
        fp["fingerprint_sha256"] = canonical_digest_sha256(fp)
        return fp

    def record_run_prior(
        self,
        *,
        run_id: str,
        dataset_id: str,
        dataset_sha256: str,
        fingerprint: Mapping[str, Any],
        selected_members: Mapping[str, float],
        verification_status: str,
        metric_name: str,
        metric_value: float,
        schema_version: str = "amde-transfer-prior/1.0",
        exp_node_id: str | None = None,
        member_role: str = "blend_weight",
    ) -> None:
        """Persist an advisory cross-domain prior ONLY from VERIFIED training runs (zero holdout labels)."""
        if verification_status != "VERIFIED":
            return
        ds_node = f"dataset:{dataset_id}:{dataset_sha256[:12]}"
        exp_node = exp_node_id or f"exp:{run_id}:{dataset_sha256[:12]}"
        if self.get_node(ds_node) is None:
            self.upsert_node(
                ds_node,
                "dataset",
                dataset_id,
                status="VERIFIED",
                metadata={"dataset_sha256": dataset_sha256, "fingerprint": dict(fingerprint)},
                provenance={"schema_version": schema_version},
            )
        else:
            existing = self.get_node(ds_node)
            meta = dict(existing["metadata"]) if existing else {}
            meta["dataset_sha256"] = dataset_sha256
            meta["fingerprint"] = dict(fingerprint)
            self.upsert_node(ds_node, "dataset", dataset_id, status="VERIFIED", metadata=meta, provenance={"schema_version": schema_version})
        for member in selected_members:
            alg_id = f"alg:{member}"
            if self.get_node(alg_id) is None:
                self.upsert_node(alg_id, "algorithm", member, status="VERIFIED", metadata={"source": "transfer_prior"}, provenance={"schema_version": schema_version})
            if self.get_node(exp_node) is not None:
                ev_doc: dict[str, Any] = {"metric": metric_name, "value": float(metric_value), "role": member_role}
                if member_role == "blend_weight":
                    ev_doc["weight"] = float(selected_members[member])
                self.add_edge(exp_node, "DERIVED_FROM", alg_id, evidence=ev_doc)

    def retrieve_transfer_priors(
        self,
        *,
        fingerprint: Mapping[str, Any],
        exclude_dataset_sha256: str,
        max_members: int = 4,
    ) -> dict[str, Any]:
        """Return advisory-only member priors from compatible VERIFIED datasets (strictly excluding self!)."""
        target_task = fingerprint.get("task")
        target_mod = fingerprint.get("modality", "tabular")
        target_n_classes = fingerprint.get("n_classes")
        counts: dict[str, int] = {}
        sources: list[str] = []
        for ds in self.list_nodes(node_kind="dataset"):
            meta = ds["metadata"]
            d_sha = str(meta.get("dataset_sha256", ""))
            # Never leak self-run priors (same dataset SHA-256).
            if not d_sha or d_sha == exclude_dataset_sha256:
                continue
            ds_fp = meta.get("fingerprint") or {}
            if ds_fp.get("task") != target_task or ds_fp.get("modality", "tabular") != target_mod:
                continue
            # Require compatible class cardinality for classification (prevent 2-class -> 20-class leakage).
            if target_task == "classification" and ds_fp.get("n_classes") != target_n_classes:
                continue
            # Require at least coarse dimensional compatibility (row or feat bucket match).
            if ds_fp.get("feat_bucket") != fingerprint.get("feat_bucket") and ds_fp.get("row_bucket") != fingerprint.get("row_bucket"):
                continue
            # Inspect only VERIFIED experiments evaluated on this compatible dataset.
            for edge in self.list_edges(dst_id=ds["node_id"], edge_kind="EVALUATED_ON"):
                exp = self.get_node(edge["src_id"])
                if exp is None or exp["status"] != "VERIFIED":
                    continue
                members = exp["metadata"].get("members") or {}
                if not isinstance(members, Mapping) or not members:
                    continue
                sources.append(exp["node_id"])
                for m_name in members:
                    counts[str(m_name)] = counts.get(str(m_name), 0) + 1
        ranked = [m for m, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_members]]
        return {
            "advisory_only": True,
            "excluded_dataset_sha256": exclude_dataset_sha256,
            "compatible_verified_sources": sorted(set(sources)),
            "suggested_members": ranked,
            "member_counts": dict(sorted(counts.items())),
        }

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
