"""Continual knowledge store with ledger-verified ingest, contradiction/quarantine, PSI drift, and rollback."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import inspect
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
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
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
from .artifacts import ArtifactStore

if TYPE_CHECKING:
    from .evidence import AppendOnlyEventLedger
    from .ledger_wal import WalEventLedger

_FORBIDDEN_TRAINING_SPLITS: frozenset[SplitRole] = frozenset(
    {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}
)

_WINDOWS_RESERVED = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _validate_snapshot_path(path: str | Path) -> Path:
    raw = str(path)
    if not raw.strip():
        raise TamperDetectedError("Snapshot path must be non-empty")
    if any(ord(ch) < 32 for ch in raw):
        raise TamperDetectedError(f"Control character rejected in snapshot path: {raw!r}")
    target = Path(path)
    parts = target.parts[1:] if target.is_absolute() and target.anchor else target.parts
    for part in parts:
        if part in ("", ".", ".."):
            raise TamperDetectedError(f"Traversal segment rejected in snapshot path: {raw!r}")
        if part.endswith(".") or part.endswith(" "):
            raise TamperDetectedError(f"Trailing dot/space rejected in snapshot path: {raw!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED:
            raise TamperDetectedError(f"Reserved Windows device name rejected in snapshot path: {raw!r}")
    # Check target and every existing ancestor for symlinks.
    cur = target
    while True:
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at snapshot path: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent
    for suf in ("-wal", "-shm", "-journal"):
        sc = target.with_name(target.name + suf)
        if sc.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at snapshot sidecar path: {sc}")
    return target


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_mem_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
        self._entries_by_key: dict[str, list[tuple[str, str | None, str]]] = {}
        self._lock = threading.RLock()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def holdout_families(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._holdout_families)

    @property
    def holdout_dataset_hashes(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._holdout_dataset_hashes)

    def _verify_evidence_backing(self, entry: KnowledgeEntry) -> None:
        ptr = entry.evidence_pointer
        if ptr is None:
            raise QuarantineBlockedError(f"Verified entry {entry.entry_id!r} missing evidence_pointer")
        if self.ledger is None or self.artifact_store is None:
            raise QuarantineBlockedError(
                f"ContinualKnowledgeStore requires attached ledger and artifact_store to ingest verified entry {entry.entry_id!r}"
            )
        if hasattr(self.artifact_store, "get_bytes"):
            try:
                _ = self.artifact_store.get_bytes(ptr.artifact_sha256)
            except (FileNotFoundError, KeyError) as exc:
                raise TamperDetectedError(f"Artifact blob {ptr.artifact_sha256} missing for entry {entry.entry_id!r}") from exc
        elif not self.artifact_store.has_blob(ptr.artifact_sha256):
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
        # Bind entry metadata when present on the verifying ledger event (prevents cross-entry/holdout relabeling, G-05).
        if "split_role" in payload and str(payload.get("split_role")) != entry.split_role.value:
            raise TamperDetectedError(
                f"Entry {entry.entry_id!r} split_role={entry.split_role.value!r} mismatches ledger event split_role={payload.get('split_role')!r}"
            )
        if "entry_id" in payload and str(payload.get("entry_id")) != entry.entry_id:
            raise TamperDetectedError(f"Entry {entry.entry_id!r} mismatches ledger event entry_id={payload.get('entry_id')!r}")
        if "key" in payload and str(payload.get("key")) != entry.key:
            raise TamperDetectedError(f"Entry {entry.entry_id!r} key mismatches ledger event key={payload.get('key')!r}")

    def ingest(self, entry: KnowledgeEntry) -> dict[str, Any]:
        """Ingest trajectory or knowledge entry with strict verification, dedup, contradiction & quarantine gates."""
        require_non_empty_str(entry.entry_id, "entry_id")
        require_non_empty_str(entry.key, "key")
        if entry.dataset_materialized_sha256 is not None:
            require_sha256(entry.dataset_materialized_sha256, "dataset_materialized_sha256")

        safe_val = copy.deepcopy(entry.value)
        entry_copy = KnowledgeEntry(**{**entry.__dict__, "value": safe_val})
        with self._lock:
            return self._ingest_locked(entry_copy)

    def _ingest_locked(self, entry_copy: KnowledgeEntry) -> dict[str, Any]:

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

        # O(1)-key contradiction detection using cached value SHA-256 (avoids O(N^2) scan, G-25).
        inc_val_sha = sha256_canonical(entry_copy.value)
        for ex_id, ex_ds_sha, ex_val_sha in self._entries_by_key.get(entry_copy.key, ()):
            if (
                ex_ds_sha == entry_copy.dataset_materialized_sha256
                or ex_ds_sha is None
                or entry_copy.dataset_materialized_sha256 is None
            ):
                if ex_val_sha != inc_val_sha:
                    existing = self._verified_entries[ex_id]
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
        self._entries_by_key.setdefault(stored.key, []).append(
            (stored.entry_id, stored.dataset_materialized_sha256, inc_val_sha)
        )
        if stored.split_role in _FORBIDDEN_TRAINING_SPLITS:
            self._holdout_families.add(stored.generator_family)
            if stored.dataset_materialized_sha256 is not None:
                self._holdout_dataset_hashes.add(stored.dataset_materialized_sha256)
        if stored.kind in ("trajectory_success", "trajectory_failure"):
            self._trajectories[stored.entry_id] = stored
        return {"status": "INGESTED", "version": self._version, "entry_id": stored.entry_id}

    def export_training_records(self, *, allow_dev_split: bool = False) -> list[KnowledgeEntry]:
        """Return strictly provenance-verified, non-holdout (by split, family, and data hash), non-quarantined records."""
        with self._lock:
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
        with self._lock:
            hf = set(self._holdout_families)
            hd = set(self._holdout_dataset_hashes)
        for e in entries:
            if e.split_role in _FORBIDDEN_TRAINING_SPLITS or e.generator_family in hf or e.dataset_materialized_sha256 in hd:
                raise DataLeakageError(
                    f"Entry {e.entry_id!r} (split={e.split_role.value}, family={e.generator_family}) cannot be used for training"
                )
            if not e.verified or e.evidence_pointer is None or e.source_role in UNTRUSTED_ROLES:
                raise QuarantineBlockedError(
                    f"Unverified/untrusted entry {e.entry_id!r} cannot be used for training (anti-circular-learning)"
                )

    def quarantine_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._quarantine)

    def contradictions(self) -> list[ContradictionRecord]:
        with self._lock:
            return list(self._contradictions)

    def verified_entries(self) -> list[KnowledgeEntry]:
        with self._lock:
            return sorted(self._verified_entries.values(), key=lambda e: e.version)

    def set_anchors(self, anchors: Mapping[str, float]) -> None:
        clean: dict[str, float] = {}
        for k, v in anchors.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite anchor score for {k!r}: {v!r}")
            clean[str(k)] = fv
        with self._lock:
            self._anchors = clean

    def check_forgetting(
        self,
        current_scores: Mapping[str, float],
        *,
        max_allowed_drop: float = 0.05,
        higher_is_better: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            anchors_snap = dict(self._anchors)
        drops: dict[str, float] = {}
        missing: list[str] = []
        for k, anchor in anchors_snap.items():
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

        with self._lock:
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

    @staticmethod
    def _rehydrate_entry(raw: Mapping[str, Any]) -> KnowledgeEntry:
        raw_verified = raw.get("verified")
        if not isinstance(raw_verified, bool):
            raise TamperDetectedError(
                f"KnowledgeEntry {raw.get('entry_id')!r} verified field must be bool, got {type(raw_verified).__name__}"
            )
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
            verified=raw_verified,
            dataset_materialized_sha256=raw.get("dataset_materialized_sha256"),
            evidence_pointer=ep_obj,
            parent_entry_ids=tuple(raw.get("parent_entry_ids", ())),
            staleness_decay=float(raw.get("staleness_decay", 1.0)),
            drift_tag=str(raw.get("drift_tag", "nominal")),
            version=int(raw.get("version", 1)),
            created_at=str(raw.get("created_at", utc_now_iso())),
            schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
        )

    def _rehydrate_from_snapshot(
        self,
        snap: MemorySnapshot,
        *,
        verify_evidence: bool | None = None,
    ) -> None:
        state = strict_json_loads(snap.state_json, max_bytes=32 * 1024 * 1024)
        if not isinstance(state, Mapping):
            raise TamperDetectedError(f"Snapshot {snap.snapshot_id!r} state_json is not an object")
        if sha256_canonical(state) != snap.state_sha256:
            raise TamperDetectedError(f"Snapshot {snap.snapshot_id!r} integrity check failed")
        if strict_canonical_json(state) != snap.state_json:
            raise TamperDetectedError(f"Snapshot {snap.snapshot_id!r} non-canonical JSON rejected")
        state_version = require_int_not_bool(state.get("version"), "version", min_value=0)
        if state_version != snap.version:
            raise TamperDetectedError(
                f"Snapshot {snap.snapshot_id!r} version mismatch: {state_version} != {snap.version}"
            )

        verified_entries = {str(k): self._rehydrate_entry(v) for k, v in state["verified_entries"].items()}
        trajectories = {str(k): self._rehydrate_entry(v) for k, v in state["trajectories"].items()}
        quarantine = copy.deepcopy(list(state["quarantine"]))
        dedup_keys = set(str(k) for k in state["dedup_keys"])
        contradictions = [ContradictionRecord(**c) for c in state["contradictions"]]
        anchors = {str(k): float(v) for k, v in state["anchors"].items()}
        holdout_families = set(str(x) for x in state.get("holdout_families", ()))
        holdout_dataset_hashes = set(str(x) for x in state.get("holdout_dataset_hashes", ()))

        # ALWAYS enforce verified & trusted-role invariants and rebuild holdout isolation sets,
        # even when ledger/artifact_store are not attached.
        for entry in verified_entries.values():
            if entry.verified is not True or entry.source_role in UNTRUSTED_ROLES:
                raise TamperDetectedError(
                    f"Snapshot {snap.snapshot_id!r} contains unverified/untrusted entry {entry.entry_id!r}"
                )
            if entry.split_role in _FORBIDDEN_TRAINING_SPLITS:
                holdout_families.add(entry.generator_family)
                if entry.dataset_materialized_sha256 is not None:
                    holdout_dataset_hashes.add(entry.dataset_materialized_sha256)

        should_verify = (
            (self.ledger is not None and self.artifact_store is not None)
            if verify_evidence is None
            else bool(verify_evidence)
        )
        if should_verify:
            for entry in verified_entries.values():
                self._verify_evidence_backing(entry)

        self._version = state_version
        self._verified_entries = verified_entries
        self._entries_by_key = {}
        for _eid, _ent in verified_entries.items():
            self._entries_by_key.setdefault(_ent.key, []).append(
                (_eid, _ent.dataset_materialized_sha256, sha256_canonical(_ent.value))
            )
        self._trajectories = trajectories
        self._quarantine = quarantine
        self._dedup_keys = dedup_keys
        self._contradictions = contradictions
        self._anchors = anchors
        self._holdout_families = holdout_families
        self._holdout_dataset_hashes = holdout_dataset_hashes
        self._snapshots[snap.snapshot_id] = snap

    def rollback_to_snapshot(self, snapshot_id: str) -> None:
        """Atomically restore ALL store state including dedup keys, trajectories, quarantine, holdout sets, and anchors."""
        with self._lock:
            snap = self._snapshots.get(snapshot_id)
            if snap is None:
                raise TamperDetectedError(f"Snapshot {snapshot_id!r} not found")
            self._rehydrate_from_snapshot(snap, verify_evidence=False)

    def save_snapshot_to_sqlite(self, db_path: str | Path, *, snapshot_id: str = "latest") -> MemorySnapshot:
        """Atomically persist a verified MemorySnapshot into a SQLite WAL database."""
        sid = require_non_empty_str(snapshot_id, "snapshot_id", max_len=128)
        target = _validate_snapshot_path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot(sid)
        conn = sqlite3.connect(str(target), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_snapshots (
                        snapshot_id TEXT PRIMARY KEY,
                        version INTEGER NOT NULL,
                        state_sha256 TEXT NOT NULL,
                        state_json TEXT NOT NULL,
                        saved_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO memory_snapshots "
                    "(snapshot_id, version, state_sha256, state_json, saved_at) "
                    "VALUES (?, ?, ?, ?, ?);",
                    (snap.snapshot_id, snap.version, snap.state_sha256, snap.state_json, utc_now_iso()),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return snap

    def load_snapshot_from_sqlite(
        self,
        db_path: str | Path,
        *,
        snapshot_id: str = "latest",
        verify_evidence: bool | None = None,
    ) -> MemorySnapshot:
        """Load, verify digest & optional ledger backing, and atomically rehydrate from SQLite."""
        sid = require_non_empty_str(snapshot_id, "snapshot_id", max_len=128)
        target = _validate_snapshot_path(db_path)
        if not target.exists() or not target.is_file():
            raise TamperDetectedError(f"Snapshot SQLite database not found: {target}")
        conn = sqlite3.connect(str(target), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN;")
            try:
                tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_snapshots';"
                ).fetchone()
                if tbl is None:
                    raise TamperDetectedError(f"Snapshot table missing in SQLite database: {target}")
                row = conn.execute(
                    "SELECT snapshot_id, version, state_sha256, state_json "
                    "FROM memory_snapshots WHERE snapshot_id = ?;",
                    (sid,),
                ).fetchone()
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

        if row is None:
            raise TamperDetectedError(f"Snapshot {sid!r} not found in SQLite database: {target}")
        row_sid, row_ver, row_sha, row_json = row
        if str(row_sid) != sid:
            raise TamperDetectedError(f"Snapshot id mismatch in SQLite: {row_sid!r} != {sid!r}")
        ver = require_int_not_bool(row_ver, "version", min_value=0)
        sha = require_sha256(row_sha, "state_sha256")
        if not isinstance(row_json, str):
            raise TamperDetectedError("Snapshot state_json must be str")
        snap = MemorySnapshot(snapshot_id=sid, version=ver, state_json=row_json, state_sha256=sha)
        with self._lock:
            self._rehydrate_from_snapshot(snap, verify_evidence=verify_evidence)
        return snap

    def save_snapshot_file(self, path: str | Path, *, snapshot_id: str = "latest") -> MemorySnapshot:
        """Atomically persist a verified MemorySnapshot JSON envelope to disk."""
        sid = require_non_empty_str(snapshot_id, "snapshot_id", max_len=128)
        target = _validate_snapshot_path(path)
        snap = self.snapshot(sid)
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snap.snapshot_id,
            "version": snap.version,
            "state_sha256": snap.state_sha256,
            "state_json": snap.state_json,
        }
        _atomic_write_text(target, strict_canonical_json(envelope) + "\n")
        return snap

    def load_snapshot_file(
        self,
        path: str | Path,
        *,
        verify_evidence: bool | None = None,
    ) -> MemorySnapshot:
        """Load, verify digest & optional ledger backing, and atomically rehydrate from JSON file."""
        target = _validate_snapshot_path(path)
        if not target.exists() or not target.is_file():
            raise TamperDetectedError(f"Snapshot file not found: {target}")
        if target.stat().st_size > 32 * 1024 * 1024:
            raise TamperDetectedError(f"Snapshot file exceeds 32 MiB cap: {target}")
        raw_text = target.read_text(encoding="utf-8")
        envelope = strict_json_loads(raw_text, max_bytes=32 * 1024 * 1024)
        if not isinstance(envelope, Mapping):
            raise TamperDetectedError(f"Snapshot file is not a JSON object: {target}")
        sid = require_non_empty_str(envelope.get("snapshot_id"), "snapshot_id", max_len=128)
        ver = require_int_not_bool(envelope.get("version"), "version", min_value=0)
        sha = require_sha256(envelope.get("state_sha256"), "state_sha256")
        s_json = envelope.get("state_json")
        if not isinstance(s_json, str):
            raise TamperDetectedError("Snapshot file missing state_json str")
        snap = MemorySnapshot(snapshot_id=sid, version=ver, state_json=s_json, state_sha256=sha)
        with self._lock:
            self._rehydrate_from_snapshot(snap, verify_evidence=verify_evidence)
        return snap

    def persist_entry_to_ledger(
        self,
        entry: KnowledgeEntry,
        *,
        actor_role: AuthorityRole = AuthorityRole.VERIFIER,
    ) -> dict[str, Any]:
        """Persist a verified KnowledgeEntry snapshot into the attached event ledger."""
        if self.ledger is None:
            raise QuarantineBlockedError("ContinualKnowledgeStore has no attached ledger")
        with self._lock:
            stored = self._verified_entries.get(entry.entry_id)
        if stored is None:
            raise QuarantineBlockedError(f"Entry {entry.entry_id!r} must be ingested into verified store before persisting")
        payload = {"entry": stored.to_dict(), "dedup_key": stored.dedup_key()}
        event_id = f"mem_entry:{sha256_canonical({'entry_id': stored.entry_id, 'dk': payload['dedup_key']})[:32]}"
        try:
            params = inspect.signature(self.ledger.append).parameters
            accepts_event_id = (
                "event_id" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_event_id = False
        if accepts_event_id:
            return self.ledger.append("KNOWLEDGE_ENTRY_PERSISTED", payload, actor_role=actor_role, event_id=event_id)
        return self.ledger.append("KNOWLEDGE_ENTRY_PERSISTED", payload, actor_role=actor_role)

    def recover_verified_entries_from_ledger(self) -> int:
        """Recover and re-verify persisted KnowledgeEntry records from the attached ledger."""
        if self.ledger is None:
            raise QuarantineBlockedError("ContinualKnowledgeStore has no attached ledger")
        if hasattr(self.ledger, "verify_chain"):
            try:
                params = inspect.signature(self.ledger.verify_chain).parameters
                if "require_anchor" in params:
                    has_anc = bool(
                        hasattr(self.ledger, "anchor_path")
                        and (self.ledger.anchor_path.exists() or self.ledger.anchor_path.is_symlink())
                    )
                    self.ledger.verify_chain(require_anchor=has_anc)
                else:
                    self.ledger.verify_chain()
            except (TypeError, ValueError):
                self.ledger.verify_chain()
        if hasattr(self.ledger, "iter_events"):
            events = self.ledger.iter_events(event_type="KNOWLEDGE_ENTRY_PERSISTED")
        elif hasattr(self.ledger, "read_all"):
            events = [e for e in self.ledger.read_all() if e.get("event_type") == "KNOWLEDGE_ENTRY_PERSISTED"]
        else:
            raise QuarantineBlockedError("Attached ledger does not support iter_events() or read_all()")

        recovered = 0
        for ev in events:
            if str(ev.get("actor_role") or "") not in _TRUSTED_LEDGER_ACTORS:
                raise TamperDetectedError(f"Untrusted actor_role={ev.get('actor_role')!r} in KNOWLEDGE_ENTRY_PERSISTED")
            payload = ev.get("payload")
            if not isinstance(payload, Mapping) or not isinstance(payload.get("entry"), Mapping):
                raise TamperDetectedError("Corrupt KNOWLEDGE_ENTRY_PERSISTED payload in ledger")
            entry = self._rehydrate_entry(payload["entry"])
            if "dedup_key" in payload and str(payload.get("dedup_key")) != entry.dedup_key():
                raise TamperDetectedError(f"KNOWLEDGE_ENTRY_PERSISTED dedup_key mismatch for {entry.entry_id!r}")
            res = self.ingest(entry)
            if res.get("status") == "INGESTED":
                recovered += 1
        return recovered
