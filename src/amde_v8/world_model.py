"""V8 Slice 4.1 — Temporal, Versioned, Replayable World Model backed by canonical `WalEventLedger`.

Strict boundary vs `KnowledgeAtlas`:
- `KnowledgeAtlas` stores curated knowledge, claims, prevention rules, and verified primitives.
- `WorldModelEngine` models operational discovery state, entity lifecycles, relations, observations,
  contradictions, snapshots, and deterministic event replay via V7.5's single `WalEventLedger`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping

from amde_v75.core import ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso
from amde_v75.ledger import WalEventLedger

SCHEMA_VERSION = "v8-world-model/1.0.0"

ENTITY_TYPES = frozenset(
    {
        "Dataset", "Algorithm", "Model", "Pipeline", "Experiment", "Hypothesis",
        "Execution", "Resource", "Backend", "Operator", "ResearchClaim", "Evidence",
        "FailureMode", "VerifiedPrimitive", "Domain", "Dependency",
    }
)

VALIDITY_STATES = frozenset({"PROPOSED", "ACTIVE", "OBSERVED", "SUPERSEDED", "CONTRADICTED", "REFUTED", "ARCHIVED"})

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "PROPOSED": frozenset({"ACTIVE", "OBSERVED", "CONTRADICTED", "REFUTED", "ARCHIVED"}),
    "ACTIVE": frozenset({"OBSERVED", "SUPERSEDED", "CONTRADICTED", "REFUTED", "ARCHIVED"}),
    "OBSERVED": frozenset({"ACTIVE", "SUPERSEDED", "CONTRADICTED", "REFUTED", "ARCHIVED"}),
    "CONTRADICTED": frozenset({"OBSERVED", "SUPERSEDED", "REFUTED", "ARCHIVED"}),
    "SUPERSEDED": frozenset({"ARCHIVED"}),
    "REFUTED": frozenset({"ARCHIVED"}),
    "ARCHIVED": frozenset(),
}


def _require_provenance(prov: Mapping[str, Any] | None, label: str) -> dict[str, Any]:
    if not prov or not isinstance(prov, Mapping):
        raise ValidationError(f"{label} requires non-empty provenance metadata")
    return dict(prov)


@dataclass
class WorldEntity:
    entity_id: str
    entity_type: str
    schema_version: str
    attributes: dict[str, Any]
    provenance: dict[str, Any]
    validity_state: str
    confidence_semantics: str
    version: int
    created_at: str
    updated_at: str
    evidence_refs: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldRelation:
    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    evidence_refs: list[str]
    validity_state: str
    provenance: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WorldModelEngine:
    """Implements `amde_v75.extensions.WorldModel` over an immutable `WalEventLedger` event stream."""

    name = "amde-v8-world-model"

    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger = WalEventLedger(ledger_path)
        self._entities: dict[str, WorldEntity] = {}
        self._relations: dict[str, WorldRelation] = {}
        self._snapshots: list[dict[str, Any]] = []
        self._event_counter = 0
        self._replay_into_memory()

    def _next_event_id(self, prefix: str) -> str:
        self._event_counter += 1
        return f"wm:{prefix}:{self._event_counter}:{utc_now_iso()}"

    def _apply_event_record(self, event_type: str, payload: Mapping[str, Any], ts: str) -> None:
        if event_type == "WM_ENTITY_CREATED":
            eid = str(payload["entity_id"])
            if eid in self._entities:
                raise ValidationError(f"Duplicate entity_id during replay: {eid!r}")
            self._entities[eid] = WorldEntity(
                entity_id=eid,
                entity_type=str(payload["entity_type"]),
                schema_version=str(payload["schema_version"]),
                attributes=dict(payload["attributes"]),
                provenance=dict(payload["provenance"]),
                validity_state=str(payload["validity_state"]),
                confidence_semantics=str(payload["confidence_semantics"]),
                version=1,
                created_at=ts,
                updated_at=ts,
                evidence_refs=list(payload.get("evidence_refs", [])),
            )
        elif event_type == "WM_ENTITY_TRANSITION":
            ent = self._entities[str(payload["entity_id"])]
            new_state = str(payload["new_state"])
            ent.validity_state = new_state
            ent.attributes.update(payload.get("attribute_updates", {}))
            for ref in payload.get("evidence_refs", []):
                if ref not in ent.evidence_refs:
                    ent.evidence_refs.append(ref)
            ent.version += 1
            ent.updated_at = ts
        elif event_type == "WM_OBSERVATION":
            ent = self._entities[str(payload["entity_id"])]
            ent.observations.append(dict(payload["observation"]))
            ent.version += 1
            ent.updated_at = ts
        elif event_type == "WM_CONTRADICTION":
            ent = self._entities[str(payload["entity_id"])]
            ent.contradictions.append(dict(payload["contradiction"]))
            if ent.validity_state not in ("SUPERSEDED", "REFUTED", "ARCHIVED"):
                ent.validity_state = "CONTRADICTED"
            ent.version += 1
            ent.updated_at = ts
        elif event_type == "WM_RELATION_ADDED":
            rid = str(payload["relation_id"])
            self._relations[rid] = WorldRelation(
                relation_id=rid,
                source_id=str(payload["source_id"]),
                target_id=str(payload["target_id"]),
                relation_type=str(payload["relation_type"]),
                evidence_refs=list(payload["evidence_refs"]),
                validity_state=str(payload["validity_state"]),
                provenance=dict(payload["provenance"]),
                created_at=ts,
            )
        elif event_type == "WM_SNAPSHOT":
            self._snapshots.append(dict(payload))

    def _replay_into_memory(self) -> int:
        self._entities.clear()
        self._relations.clear()
        self._snapshots.clear()
        conn = self.ledger._conn
        assert conn is not None
        rows = conn.execute(
            "SELECT seq, event_type, payload_json, created_at FROM events WHERE event_type LIKE 'WM_%' ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            self._apply_event_record(str(r["event_type"]), strict_json_loads(str(r["payload_json"])), str(r["created_at"]))
        self._event_counter = max(self._event_counter, len(rows))
        return len(rows)

    def replay_changes(self) -> dict[str, Any]:
        """Verify WAL hash chain then rebuild in-memory state purely from persisted events."""
        ok, cnt, msg = self.ledger.verify_chain_streaming()
        if not ok:
            raise RuntimeError(f"WorldModel WAL integrity failure: {msg}")
        replayed = self._replay_into_memory()
        return {"ledger_ok": True, "total_ledger_events": cnt, "world_events_replayed": replayed, "entities": len(self._entities), "relations": len(self._relations)}

    def create_entity(
        self,
        entity_id: str,
        entity_type: str,
        attributes: Mapping[str, Any],
        *,
        provenance: Mapping[str, Any],
        validity_state: str = "PROPOSED",
        confidence_semantics: str = "UNCALIBRATED",
        evidence_refs: list[str] | None = None,
    ) -> WorldEntity:
        if not entity_id or entity_type not in ENTITY_TYPES:
            raise ValidationError(f"Invalid entity ({entity_id!r}, {entity_type!r})")
        if entity_id in self._entities:
            raise ValidationError(f"Entity already exists: {entity_id!r}")
        if validity_state not in VALIDITY_STATES:
            raise ValidationError(f"Invalid validity_state: {validity_state!r}")
        prov = _require_provenance(provenance, f"entity:{entity_id}")
        payload = {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "schema_version": SCHEMA_VERSION,
            "attributes": dict(attributes),
            "provenance": prov,
            "validity_state": validity_state,
            "confidence_semantics": confidence_semantics,
            "evidence_refs": list(evidence_refs or []),
        }
        ev = self.ledger.append(self._next_event_id("ent"), "WM_ENTITY_CREATED", payload, actor=self.name)
        self._apply_event_record("WM_ENTITY_CREATED", payload, str(ev["created_at"]))
        return self._entities[entity_id]

    def get_entity(self, entity_id: str) -> WorldEntity | None:
        return self._entities.get(entity_id)

    def query_entities(
        self,
        *,
        entity_type: str | None = None,
        validity_state: str | None = None,
    ) -> list[WorldEntity]:
        out = []
        for ent in self._entities.values():
            if entity_type and ent.entity_type != entity_type:
                continue
            if validity_state and ent.validity_state != validity_state:
                continue
            out.append(ent)
        return sorted(out, key=lambda e: e.entity_id)

    def add_relation(
        self,
        source_id: str,
        relation_type: str,
        target_id: str,
        *,
        evidence_refs: list[str],
        provenance: Mapping[str, Any],
        validity_state: str = "ACTIVE",
    ) -> WorldRelation:
        if source_id not in self._entities or target_id not in self._entities:
            raise ValidationError(f"Referential integrity error: missing endpoint ({source_id!r} -> {target_id!r})")
        if not evidence_refs:
            raise ValidationError("Relation requires at least one evidence_ref")
        prov = _require_provenance(provenance, f"relation:{source_id}:{relation_type}:{target_id}")
        rid = f"{source_id}|{relation_type}|{target_id}"
        if rid in self._relations:
            raise ValidationError(f"Duplicate relation rejected: {rid!r}")
        payload = {
            "relation_id": rid,
            "source_id": source_id,
            "target_id": target_id,
            "relation_type": relation_type,
            "evidence_refs": list(evidence_refs),
            "validity_state": validity_state,
            "provenance": prov,
        }
        ev = self.ledger.append(self._next_event_id("rel"), "WM_RELATION_ADDED", payload, actor=self.name)
        self._apply_event_record("WM_RELATION_ADDED", payload, str(ev["created_at"]))
        return self._relations[rid]

    def query_relations(
        self,
        *,
        source_id: str | None = None,
        target_id: str | None = None,
        relation_type: str | None = None,
    ) -> list[WorldRelation]:
        out = []
        for rel in self._relations.values():
            if source_id and rel.source_id != source_id:
                continue
            if target_id and rel.target_id != target_id:
                continue
            if relation_type and rel.relation_type != relation_type:
                continue
            out.append(rel)
        return sorted(out, key=lambda r: r.relation_id)

    def apply_transition(
        self,
        entity_id: str,
        new_state: str,
        *,
        attribute_updates: Mapping[str, Any] | None = None,
        evidence_refs: list[str] | None = None,
        provenance: Mapping[str, Any],
    ) -> WorldEntity:
        if entity_id not in self._entities:
            raise ValidationError(f"Unknown entity_id: {entity_id!r}")
        ent = self._entities[entity_id]
        if new_state not in ALLOWED_TRANSITIONS[ent.validity_state]:
            raise ValidationError(f"Invalid state transition for {entity_id}: {ent.validity_state} -> {new_state}")
        prov = _require_provenance(provenance, f"transition:{entity_id}")
        payload = {
            "entity_id": entity_id,
            "old_state": ent.validity_state,
            "new_state": new_state,
            "attribute_updates": dict(attribute_updates or {}),
            "evidence_refs": list(evidence_refs or []),
            "provenance": prov,
        }
        ev = self.ledger.append(self._next_event_id("trn"), "WM_ENTITY_TRANSITION", payload, actor=self.name)
        self._apply_event_record("WM_ENTITY_TRANSITION", payload, str(ev["created_at"]))
        return ent

    def record_observation(
        self,
        entity_id: str,
        observation: Mapping[str, Any],
        *,
        provenance: Mapping[str, Any],
    ) -> WorldEntity:
        if entity_id not in self._entities:
            raise ValidationError(f"Unknown entity_id: {entity_id!r}")
        prov = _require_provenance(provenance, f"obs:{entity_id}")
        obs_rec = {**dict(observation), "provenance": prov, "recorded_at": utc_now_iso()}
        payload = {"entity_id": entity_id, "observation": obs_rec}
        ev = self.ledger.append(self._next_event_id("obs"), "WM_OBSERVATION", payload, actor=self.name)
        self._apply_event_record("WM_OBSERVATION", payload, str(ev["created_at"]))
        return self._entities[entity_id]

    def record_contradiction(
        self,
        entity_id: str,
        claim: str,
        *,
        evidence_refs: list[str],
        provenance: Mapping[str, Any],
    ) -> WorldEntity:
        if entity_id not in self._entities:
            raise ValidationError(f"Unknown entity_id: {entity_id!r}")
        if not evidence_refs:
            raise ValidationError("Contradiction requires evidence_refs")
        prov = _require_provenance(provenance, f"contra:{entity_id}")
        rec = {"claim": claim, "evidence_refs": list(evidence_refs), "provenance": prov, "recorded_at": utc_now_iso()}
        payload = {"entity_id": entity_id, "contradiction": rec}
        ev = self.ledger.append(self._next_event_id("con"), "WM_CONTRADICTION", payload, actor=self.name)
        self._apply_event_record("WM_CONTRADICTION", payload, str(ev["created_at"]))
        return self._entities[entity_id]

    def snapshot_state(self, label: str) -> dict[str, Any]:
        ok, head_seq, _ = self.ledger.verify_chain_streaming()
        if not ok:
            raise RuntimeError("Cannot snapshot corrupted WAL ledger")
        state_json = strict_json_dumps(
            {
                "entities": {k: v.to_dict() for k, v in sorted(self._entities.items())},
                "relations": {k: v.to_dict() for k, v in sorted(self._relations.items())},
            }
        )
        import hashlib

        snap = {
            "label": label,
            "schema_version": SCHEMA_VERSION,
            "wal_head_seq": head_seq,
            "entity_count": len(self._entities),
            "relation_count": len(self._relations),
            "state_sha256": hashlib.sha256(state_json.encode("utf-8")).hexdigest(),
            "created_at": utc_now_iso(),
        }
        self.ledger.append(self._next_event_id("snp"), "WM_SNAPSHOT", snap, actor=self.name)
        self._snapshots.append(snap)
        return snap

    def validate_consistency(self) -> dict[str, Any]:
        errors: list[str] = []
        for rel in self._relations.values():
            if rel.source_id not in self._entities:
                errors.append(f"dangling_source:{rel.relation_id}")
            if rel.target_id not in self._entities:
                errors.append(f"dangling_target:{rel.relation_id}")
            if not rel.evidence_refs or not rel.provenance:
                errors.append(f"missing_provenance:{rel.relation_id}")
        for ent in self._entities.values():
            if not ent.provenance:
                errors.append(f"missing_entity_provenance:{ent.entity_id}")
        return {"consistent": not errors, "errors": errors, "entities": len(self._entities), "relations": len(self._relations)}

    def trace_evidence(self, entity_id: str) -> dict[str, Any]:
        ent = self._entities.get(entity_id)
        if ent is None:
            raise ValidationError(f"Unknown entity_id: {entity_id!r}")
        rels = self.query_relations(source_id=entity_id) + self.query_relations(target_id=entity_id)
        return {
            "entity_id": entity_id,
            "validity_state": ent.validity_state,
            "version": ent.version,
            "evidence_refs": list(ent.evidence_refs),
            "contradictions": list(ent.contradictions),
            "provenance": ent.provenance,
            "relation_evidence": [{"relation_id": r.relation_id, "evidence_refs": r.evidence_refs} for r in rels],
        }

    def predict_outcome(self, candidate: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
        """Implements `amde_v75.extensions.WorldModel.predict_outcome` honestly (no fake confidence)."""
        alg_id = str(candidate.get("algorithm_id", ""))
        obs_scores: list[float] = []
        ent = self._entities.get(alg_id)
        if ent is not None:
            for obs in ent.observations:
                val = obs.get("score")
                if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                    obs_scores.append(float(val))
        if len(obs_scores) < 5:
            return {
                "algorithm_id": alg_id,
                "calibration_status": "UNCALIBRATED",
                "sample_count": len(obs_scores),
                "predicted_score": sum(obs_scores) / len(obs_scores) if obs_scores else None,
                "reason": "insufficient_historical_observations_lt_5",
            }
        mean = sum(obs_scores) / len(obs_scores)
        return {
            "algorithm_id": alg_id,
            "calibration_status": "EMPIRICAL_MEAN_ONLY",
            "sample_count": len(obs_scores),
            "predicted_score": round(mean, 6),
            "reason": "empirical_mean_from_world_model_observations",
        }

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> "WorldModelEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
