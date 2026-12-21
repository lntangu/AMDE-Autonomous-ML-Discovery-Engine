"""Continual knowledge store with ledger-verified ingest, contradiction/quarantine, PSI drift, and rollback."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataLeakageError,
    EvidencePointer,
    QuarantineBlockedError,
    SCHEMA_VERSION,
    SplitRole,
    TamperDetectedError,
    UNTRUSTED_ROLES,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    utc_now_iso,
)
from .evidence import AppendOnlyEventLedger, ArtifactStore

if TYPE_CHECKING:
    from .ledger_wal import WalEventLedger

_FORBIDDEN_TRAINING_SPLITS: frozenset[SplitRole] = frozenset(
    {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}
)


@dataclass(frozen=True)
class KnowledgeEntry(CanonicalRecord):
    """Versioned, provenance-linked record in continual research memory."""

    entry_id: str
    kind: str  # trajectory_success | trajectory_failure | verified_fact | training_example | hypothesis_outcome
    key: str
    value: Any
    source_role: AuthorityRole
    split_role: SplitRole
    generator_family: str
    verified: bool
    dataset_materialized_sha256: str | None = None
    evidence_pointer: EvidencePointer | None = None
    parent_entry_ids: tuple[str, ...] = ()
    staleness_decay: float = 1.0
    drift_tag: str = "nominal"
    version: int = 1
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def dedup_key(self) -> str:
        return sha256_canonical(
            {
                "kind": self.kind,
                "key": self.key,
                "value": self.value,
                "dataset_materialized_sha256": self.dataset_materialized_sha256,
                "split_role": self.split_role.value,
            }
        )


@dataclass(frozen=True)
class ContradictionRecord(CanonicalRecord):
    key: str
    dataset_materialized_sha256: str | None
    existing_entry_id: str
    existing_value: Any
    incoming_entry_id: str
    incoming_value: Any
    routed_to_quarantine: bool
    detected_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class MemorySnapshot(CanonicalRecord):
    snapshot_id: str
    version: int
    state_json: str
    state_sha256: str


def compute_psi(expected: Sequence[float], actual: Sequence[float], *, bins: int = 10) -> float:
    """Population Stability Index for distribution shift monitoring (rejects NaN/Inf)."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if exp.size < 2 or act.size < 2:
        raise ValueError("compute_psi requires at least 2 observations per sample")
    if not (np.all(np.isfinite(exp)) and np.all(np.isfinite(act))):
        raise ValueError("compute_psi received non-finite values")
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ec, _ = np.histogram(exp, bins=edges)
    ac, _ = np.histogram(act, bins=edges)
    ep = np.clip(ec / max(1.0, float(exp.size)), 1e-6, 1.0)
    ap = np.clip(ac / max(1.0, float(act.size)), 1e-6, 1.0)
    return float(np.sum((ap - ep) * np.log(ap / ep)))


_TRUSTED_LEDGER_ACTORS: frozenset[str] = frozenset(
    {
        AuthorityRole.VERIFIER.value,
        AuthorityRole.HOLDOUT_CUSTODIAN.value,
        AuthorityRole.PROMOTION_GATE.value,
    }
)


class ContinualKnowledgeStore:
    """Provenance-enforcing continual memory closing AIM V3 RR-10 and AUD-S4-002."""

    def __init__(
        self,
        *,
        ledger: AppendOnlyEventLedger | WalEventLedger | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.ledger = ledger
        self.artifact_store = artifact_store
        self._version: int = 0
        self._verified_entries: dict[str, KnowledgeEntry] = {}
        self._trajectories: dict[str, KnowledgeEntry] = {}
        self._quarantine: list[dict[str, Any]] = []
        self._dedup_keys: set[str] = set()
        self._contradictions: list[ContradictionRecord] = []
        self._anchors: dict[str, float] = {}
        self._holdout_families: set[str] = set()
        self._holdout_dataset_hashes: set[str] = set()
        self._snapshots: dict[str, MemorySnapshot] = {}

    @property
    def version(self) -> int:
        return self._version

    def _verify_evidence_backing(self, entry: KnowledgeEntry) -> None:
        ptr = entry.evidence_pointer
        if ptr is None:
            raise QuarantineBlockedError(f"Verified entry {entry.entry_id!r} missing evidence_pointer")
        if self.ledger is None or self.artifact_store is None:
            raise QuarantineBlockedError(
                f"ContinualKnowledgeStore requires attached ledger and artifact_store to ingest verified entry {entry.entry_id!r}"
            )
        if not self.artifact_store.has_blob(ptr.artifact_sha256):
            raise TamperDetectedError(f"Artifact blob {ptr.artifact_sha256} missing for entry {entry.entry_id!r}")
        if ptr.ledger_seq is None or ptr.ledger_event_sha256 is None:
            raise QuarantineBlockedError(f"Verified entry {entry.entry_id!r} missing ledger seq/event_sha256")
        ev = self.ledger.get_verified_event(ptr.ledger_seq, ptr.ledger_event_sha256)
        if ev is None:
            raise TamperDetectedError(
                f"Entry {entry.entry_id!r} failed ledger membership verification (seq={ptr.ledger_seq})"
            )
        if ev.get("actor_role") not in _TRUSTED_LEDGER_ACTORS:
            raise TamperDetectedError(
                f"Ledger event seq={ptr.ledger_seq} actor_role={ev.get('actor_role')!r} is untrusted"
            )
        payload = ev.get("payload", {})
        if not isinstance(payload, Mapping):
            raise TamperDetectedError(f"Ledger event seq={ptr.ledger_seq} payload invalid")
        bound_hashes = {
            payload.get("artifact_sha256"),
            payload.get("report_sha256"),
            payload.get("sha256"),
        }
        if ptr.artifact_sha256 not in bound_hashes:
            raise TamperDetectedError(
                f"Evidence pointer artifact_sha256={ptr.artifact_sha256} is NOT bound to ledger event seq={ptr.ledger_seq}"
            )

    def ingest(self, entry: KnowledgeEntry) -> dict[str, Any]:
        """Ingest trajectory or knowledge entry with strict verification, dedup, contradiction & quarantine gates."""
        require_non_empty_str(entry.entry_id, "entry_id")
        require_non_empty_str(entry.key, "key")
        if entry.dataset_materialized_sha256 is not None:
            require_sha256(entry.dataset_materialized_sha256, "dataset_materialized_sha256")

        safe_val = copy.deepcopy(entry.value)
        entry_copy = KnowledgeEntry(**{**entry.__dict__, "value": safe_val})

        # Anti-circular-learning: untrusted roles can NEVER enter verified memory directly (even with verified=True!).
        if entry_copy.source_role in UNTRUSTED_ROLES:
            q_rec = {
                "entry": entry_copy.to_dict(),
                "reason": f"untrusted_source_role:{entry_copy.source_role.value}",
                "quarantined_at": utc_now_iso(),
            }
            self._quarantine.append(q_rec)
            return {"status": "QUARANTINED", "reason": q_rec["reason"], "entry_id": entry_copy.entry_id}

        if not entry_copy.verified:
            q_rec = {
                "entry": entry_copy.to_dict(),
                "reason": "unverified_entry",
                "quarantined_at": utc_now_iso(),
            }
            self._quarantine.append(q_rec)
            return {"status": "QUARANTINED", "reason": q_rec["reason"], "entry_id": entry_copy.entry_id}

        # Verified entries MUST have valid ledger-bound backing.
        self._verify_evidence_backing(entry_copy)

        dk = entry_copy.dedup_key()
        if dk in self._dedup_keys:
            return {"status": "DUPLICATE_SKIPPED", "dedup_key": dk, "entry_id": entry_copy.entry_id}

        if entry_copy.entry_id in self._verified_entries:
            raise TamperDetectedError(f"Duplicate entry_id {entry_copy.entry_id!r} cannot overwrite existing verified record")

        # Contradiction detection on matching key (also detects None-vs-hash mismatch on same key).
        for existing in self._verified_entries.values():
            if existing.key == entry_copy.key and (
                existing.dataset_materialized_sha256 == entry_copy.dataset_materialized_sha256
                or existing.dataset_materialized_sha256 is None
                or entry_copy.dataset_materialized_sha256 is None
            ):
                if sha256_canonical(existing.value) != sha256_canonical(entry_copy.value):
                    crec = ContradictionRecord(
                        key=entry_copy.key,
                        dataset_materialized_sha256=entry_copy.dataset_materialized_sha256,
                        existing_entry_id=existing.entry_id,
                        existing_value=copy.deepcopy(existing.value),
                        incoming_entry_id=entry_copy.entry_id,
                        incoming_value=copy.deepcopy(entry_copy.value),
                        routed_to_quarantine=True,
                    )
                    self._contradictions.append(crec)
                    self._quarantine.append(
                        {
                            "entry": entry_copy.to_dict(),
                            "reason": f"contradiction_with:{existing.entry_id}",
                            "quarantined_at": utc_now_iso(),
                        }
                    )
                    return {
                        "status": "QUARANTINED_CONTRADICTION",
                        "contradicts": existing.entry_id,
                        "entry_id": entry_copy.entry_id,
                    }

        self._version += 1
        stored = KnowledgeEntry(**{**entry_copy.__dict__, "version": self._version})
        self._dedup_keys.add(dk)
        self._verified_entries[stored.entry_id] = stored
        if stored.split_role in _FORBIDDEN_TRAINING_SPLITS:
            self._holdout_families.add(stored.generator_family)
            if stored.dataset_materialized_sha256 is not None:
                self._holdout_dataset_hashes.add(stored.dataset_materialized_sha256)
        if stored.kind in ("trajectory_success", "trajectory_failure"):
            self._trajectories[stored.entry_id] = stored
        return {"status": "INGESTED", "version": self._version, "entry_id": stored.entry_id}

    def export_training_records(self, *, allow_dev_split: bool = False) -> list[KnowledgeEntry]:
        """Return strictly provenance-verified, non-holdout (by split, family, and data hash), non-quarantined records."""
        out: list[KnowledgeEntry] = []
        for entry in self._verified_entries.values():
            if not entry.verified or entry.source_role in UNTRUSTED_ROLES:
                continue
            if entry.split_role in _FORBIDDEN_TRAINING_SPLITS:
                continue
            if entry.generator_family in self._holdout_families:
                continue
            if entry.dataset_materialized_sha256 in self._holdout_dataset_hashes:
                continue
            if entry.split_role == SplitRole.DEVELOPMENT and not allow_dev_split:
                continue
            if entry.evidence_pointer is None:
                continue
            out.append(entry)
        return sorted(out, key=lambda e: e.version)

    def assert_no_holdout_in_training_batch(self, entries: Sequence[KnowledgeEntry]) -> None:
        for e in entries:
            if e.split_role in _FORBIDDEN_TRAINING_SPLITS or e.generator_family in self._holdout_families or e.dataset_materialized_sha256 in self._holdout_dataset_hashes:
                raise DataLeakageError(
                    f"Entry {e.entry_id!r} (split={e.split_role.value}, family={e.generator_family}) cannot be used for training"
                )
            if not e.verified or e.evidence_pointer is None or e.source_role in UNTRUSTED_ROLES:
                raise QuarantineBlockedError(
                    f"Unverified/untrusted entry {e.entry_id!r} cannot be used for training (anti-circular-learning)"
                )

    def quarantine_items(self) -> list[dict[str, Any]]:
        return list(self._quarantine)

    def contradictions(self) -> list[ContradictionRecord]:
        return list(self._contradictions)

    def verified_entries(self) -> list[KnowledgeEntry]:
        return sorted(self._verified_entries.values(), key=lambda e: e.version)

    def set_anchors(self, anchors: Mapping[str, float]) -> None:
        clean: dict[str, float] = {}
        for k, v in anchors.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite anchor score for {k!r}: {v!r}")
            clean[str(k)] = fv
        self._anchors = clean

    def check_forgetting(
        self,
        current_scores: Mapping[str, float],
        *,
        max_allowed_drop: float = 0.05,
        higher_is_better: bool = True,
    ) -> dict[str, Any]:
        drops: dict[str, float] = {}
        missing: list[str] = []
        for k, anchor in self._anchors.items():
            if k not in current_scores:
                missing.append(k)
                continue
            cur = float(current_scores[k])
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite current score for anchor {k!r}: {current_scores[k]!r}")
            drop = (anchor - cur) if higher_is_better else (cur - anchor)
            if drop > max_allowed_drop:
                drops[k] = round(drop, 6)
        return {
            "forgetting_detected": len(drops) > 0 or len(missing) > 0,
            "drops": drops,
            "missing_anchors": sorted(missing),
            "max_allowed_drop": max_allowed_drop,
        }

    def snapshot(self, snapshot_id: str) -> MemorySnapshot:
        require_non_empty_str(snapshot_id, "snapshot_id")
        from .contracts import strict_canonical_json

        state = {
            "version": self._version,
            "verified_entries": {k: v.to_dict() for k, v in sorted(self._verified_entries.items())},
            "trajectories": {k: v.to_dict() for k, v in sorted(self._trajectories.items())},
            "quarantine": copy.deepcopy(self._quarantine),
            "dedup_keys": sorted(self._dedup_keys),
            "contradictions": [c.to_dict() for c in self._contradictions],
            "anchors": dict(sorted(self._anchors.items())),
            "holdout_families": sorted(self._holdout_families),
            "holdout_dataset_hashes": sorted(self._holdout_dataset_hashes),
        }
        s_json = strict_canonical_json(state)
        snap = MemorySnapshot(
            snapshot_id=snapshot_id,
            version=self._version,
            state_json=s_json,
            state_sha256=sha256_canonical(state),
        )
        self._snapshots[snapshot_id] = snap
        return snap

    def rollback_to_snapshot(self, snapshot_id: str) -> None:
        """Atomically restore ALL store state including dedup keys, trajectories, quarantine, holdout sets, and anchors."""
        from .contracts import strict_json_loads

        snap = self._snapshots.get(snapshot_id)
        if snap is None:
            raise TamperDetectedError(f"Snapshot {snapshot_id!r} not found")
        state = strict_json_loads(snap.state_json)
        if sha256_canonical(state) != snap.state_sha256:
            raise TamperDetectedError(f"Snapshot {snapshot_id!r} integrity check failed")

        def _rehydrate_entry(raw: Mapping[str, Any]) -> KnowledgeEntry:
            ep = raw.get("evidence_pointer")
            ep_obj = None if ep is None else EvidencePointer(**ep)
            return KnowledgeEntry(
                entry_id=raw["entry_id"],
                kind=raw["kind"],
                key=raw["key"],
                value=copy.deepcopy(raw["value"]),
                source_role=AuthorityRole(raw["source_role"]),
                split_role=SplitRole(raw["split_role"]),
                generator_family=raw["generator_family"],
                verified=bool(raw["verified"]),
                dataset_materialized_sha256=raw.get("dataset_materialized_sha256"),
                evidence_pointer=ep_obj,
                parent_entry_ids=tuple(raw.get("parent_entry_ids", ())),
                staleness_decay=float(raw.get("staleness_decay", 1.0)),
                drift_tag=str(raw.get("drift_tag", "nominal")),
                version=int(raw.get("version", 1)),
                created_at=str(raw.get("created_at", utc_now_iso())),
            )

        self._version = int(state["version"])
        self._verified_entries = {k: _rehydrate_entry(v) for k, v in state["verified_entries"].items()}
        self._trajectories = {k: _rehydrate_entry(v) for k, v in state["trajectories"].items()}
        self._quarantine = copy.deepcopy(state["quarantine"])
        self._dedup_keys = set(state["dedup_keys"])
        self._contradictions = [ContradictionRecord(**c) for c in state["contradictions"]]
        self._anchors = {str(k): float(v) for k, v in state["anchors"].items()}
        self._holdout_families = set(state.get("holdout_families", ()))
        self._holdout_dataset_hashes = set(state.get("holdout_dataset_hashes", ()))
