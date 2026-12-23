"""C7: Unified QD/Pareto Archive implementation & adapters over ContinualKnowledgeStore.

Provides one canonical V7.5 -> V8 archive contract (`ArchiveContract` from `interfaces.py`)
with:
- Holdout isolation (rejects `SEALED_HOLDOUT` and `OOD_GENERATOR_HOLDOUT` entries).
- Deterministic tie-breaking (`fitness` DESC, `complexity` ASC, `entry_id` ASC).
- Bounded capacity eviction preserving the best global elite.
- Verified-only bridge into `ContinualKnowledgeStore` (never grants self-certification).
- Zero-breaking-change `CeOceArchiveAdapter` over existing `CeOceArchiveTrack`.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from .contracts import (
    AuthorityRole,
    HoldoutAccessError,
    SplitRole,
    UNTRUSTED_ROLES,
    require_int_not_bool,
    require_non_empty_str,
)
from .interfaces import ArchiveContract, ArchiveEntry
from .memory import ContinualKnowledgeStore, KnowledgeEntry

_FORBIDDEN_ARCHIVE_SPLITS: frozenset[str] = frozenset(
    {
        SplitRole.SEALED_HOLDOUT.value,
        SplitRole.OOD_GENERATOR_HOLDOUT.value,
    }
)


def _dominates(a: ArchiveEntry, b: ArchiveEntry, *, tol: float = 1e-12) -> bool:
    """Return True if entry `a` Pareto-dominates `b` (maximize fitness, minimize complexity)."""
    better_or_eq_fit = a.fitness >= b.fitness - tol
    better_or_eq_cplx = a.complexity <= b.complexity + tol
    strictly_better = (a.fitness > b.fitness + tol) or (a.complexity < b.complexity - tol)
    return better_or_eq_fit and better_or_eq_cplx and strictly_better


def _clone_entry(entry: ArchiveEntry) -> ArchiveEntry:
    """Return an isolated copy so callers mutating `entry.payload` cannot corrupt archive state."""
    return ArchiveEntry(**{**entry.__dict__, "payload": copy.deepcopy(dict(entry.payload))})


def _beats(incoming: ArchiveEntry, existing: ArchiveEntry) -> bool:
    """Strict total-order dominance aligned with `_entry_rank_key` (no tolerance asymmetry)."""
    return _entry_rank_key(incoming) < _entry_rank_key(existing)


def _entry_rank_key(entry: ArchiveEntry) -> tuple[float, float, str]:
    return (-entry.fitness, entry.complexity, entry.entry_id)


class QdParetoArchive:
    """Bounded, deterministic QD/Pareto archive implementing `ArchiveContract`."""

    def __init__(self, archive_id: str = "default_qd_pareto", *, max_entries: int = 256) -> None:
        self.archive_id = require_non_empty_str(archive_id, "archive_id", max_len=128)
        self.max_entries = require_int_not_bool(max_entries, "max_entries", min_value=1, max_value=100_000)
        self._niches: dict[tuple[int, ...], ArchiveEntry] = {}
        self.total_insertions = 0
        self.total_replacements = 0
        self.total_evictions = 0

    def insert(self, entry: ArchiveEntry) -> tuple[bool, bool]:
        if entry.split_role in _FORBIDDEN_ARCHIVE_SPLITS:
            raise HoldoutAccessError(
                f"Archive {self.archive_id!r} refuses holdout split entry {entry.entry_id!r} ({entry.split_role})"
            )
        safe_entry = _clone_entry(entry)
        prev_best = self._best_ref()
        existing = self._niches.get(safe_entry.niche_key)
        inserted = False
        if existing is None:
            if len(self._niches) >= self.max_entries:
                worst_niche, worst_entry = max(self._niches.items(), key=lambda kv: _entry_rank_key(kv[1]))
                # Do not admit & self-evict an incoming niche worse than every retained elite.
                if not _beats(safe_entry, worst_entry):
                    return False, False
                del self._niches[worst_niche]
                self.total_evictions += 1
            self._niches[safe_entry.niche_key] = safe_entry
            self.total_insertions += 1
            inserted = True
        elif _beats(safe_entry, existing):
            self._niches[safe_entry.niche_key] = safe_entry
            self.total_replacements += 1
            inserted = True

        new_best = self._best_ref()
        improved_best = (
            new_best is not None
            and (prev_best is None or _beats(new_best, prev_best))
        )
        return inserted, improved_best

    def _best_ref(self) -> ArchiveEntry | None:
        if not self._niches:
            return None
        return min(self._niches.values(), key=_entry_rank_key)

    def sample_elites(self, k: int) -> tuple[ArchiveEntry, ...]:
        count = require_int_not_bool(k, "k", min_value=0, max_value=100_000)
        if count == 0 or not self._niches:
            return ()
        ranked = sorted(self._niches.values(), key=_entry_rank_key)
        return tuple(_clone_entry(e) for e in ranked[:count])

    def best(self) -> ArchiveEntry | None:
        top = self._best_ref()
        return _clone_entry(top) if top is not None else None

    def pareto_frontier(self) -> tuple[ArchiveEntry, ...]:
        entries = list(self._niches.values())
        frontier = [e for e in entries if not any(_dominates(other, e) for other in entries if other is not e)]
        return tuple(_clone_entry(e) for e in sorted(frontier, key=_entry_rank_key))

    def stats(self) -> dict[str, Any]:
        best_entry = self.best()
        return {
            "archive_id": self.archive_id,
            "size": len(self._niches),
            "max_entries": self.max_entries,
            "total_insertions": self.total_insertions,
            "total_replacements": self.total_replacements,
            "total_evictions": self.total_evictions,
            "pareto_frontier_size": len(self.pareto_frontier()),
            "best_entry_id": best_entry.entry_id if best_entry is not None else None,
            "best_fitness": best_entry.fitness if best_entry is not None else None,
        }

    def export_verified_to_knowledge_store(
        self,
        store: ContinualKnowledgeStore,
        *,
        kind: str = "verified_fact",
        max_entries: int = 16,
    ) -> dict[str, Any]:
        """Bridge verified, trusted, non-holdout archive elites into `ContinualKnowledgeStore`."""
        exported: list[str] = []
        skipped: list[dict[str, str]] = []
        for entry in self.sample_elites(max_entries):
            if not entry.verified:
                skipped.append({"entry_id": entry.entry_id, "reason": "not_verified"})
                continue
            if entry.source_role in UNTRUSTED_ROLES or entry.source_role != AuthorityRole.VERIFIER:
                skipped.append({"entry_id": entry.entry_id, "reason": f"untrusted_role:{entry.source_role.value}"})
                continue
            if entry.evidence_pointer is None:
                skipped.append({"entry_id": entry.entry_id, "reason": "missing_evidence_pointer"})
                continue
            split_enum = SplitRole(entry.split_role)
            if split_enum in {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}:
                skipped.append({"entry_id": entry.entry_id, "reason": f"forbidden_split:{entry.split_role}"})
                continue
            k_entry = KnowledgeEntry(
                entry_id=f"arch:{self.archive_id}:{entry.entry_id}",
                kind=kind,
                key=f"archive_elite:{self.archive_id}:{entry.entry_id}",
                value={
                    "fitness": entry.fitness,
                    "complexity": entry.complexity,
                    "niche_key": list(entry.niche_key),
                    "payload": copy.deepcopy(dict(entry.payload)),
                },
                source_role=entry.source_role,
                split_role=split_enum,
                generator_family=entry.generator_family,
                verified=True,
                dataset_materialized_sha256=entry.dataset_materialized_sha256,
                evidence_pointer=entry.evidence_pointer,
            )
            res = store.ingest(k_entry)
            if res.get("status") == "INGESTED":
                exported.append(k_entry.entry_id)
            else:
                skipped.append({"entry_id": entry.entry_id, "reason": str(res.get("status", "skipped"))})
        return {"exported_ids": exported, "skipped": skipped, "exported_count": len(exported)}


class CeOceArchiveAdapter:
    """Zero-breaking-change `ArchiveContract` adapter wrapping `CeOceArchiveTrack`."""

    def __init__(self, track: Any) -> None:
        self._track = track

    def _to_entry(self, item: Any) -> ArchiveEntry:
        return ArchiveEntry(
            entry_id=str(item.program_hash),
            niche_key=tuple(int(x) for x in item.niche),
            descriptor=tuple(float(x) for x in item.descriptor),
            fitness=float(item.fitness),
            complexity=float(item.program.total_nodes()),
            payload=item.program.to_dict(include_metadata=False),
            generator_family="ce_oce",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.PROPOSER,
            verified=False,
            parent_entry_id=str(item.parent_hash) if item.parent_hash else None,
            generation=int(item.generation),
        )

    def insert(self, entry: ArchiveEntry) -> tuple[bool, bool]:
        """Insert candidate program; intentionally recomputes canonical hash/descriptor/niche from `prog` (anti-spoofing)."""
        if entry.split_role in _FORBIDDEN_ARCHIVE_SPLITS:
            raise HoldoutAccessError(f"CeOceArchiveAdapter refuses holdout entry {entry.entry_id!r}")
        from .ir import AlgIRProgram

        prog = AlgIRProgram.from_dict(dict(entry.payload))
        return self._track.observe_elite(
            prog,
            entry.fitness,
            generation=entry.generation,
            operator="archive_adapter",
            parent_hash=entry.parent_entry_id,
        )

    def sample_elites(self, k: int) -> tuple[ArchiveEntry, ...]:
        count = require_int_not_bool(k, "k", min_value=0, max_value=100_000)
        items = sorted(
            self._track.niches.values(),
            key=lambda it: (-float(it.fitness), int(it.program.total_nodes()), str(it.program_hash)),
        )
        return tuple(self._to_entry(it) for it in items[:count])

    def best(self) -> ArchiveEntry | None:
        if self._track.best_item is None:
            return None
        return self._to_entry(self._track.best_item)

    def stats(self) -> dict[str, Any]:
        best_e = self.best()
        return {
            "archive_id": "ce_oce_adapter",
            "size": len(self._track.niches),
            "shape": list(self._track.shape),
            "total_insertions": int(self._track.total_insertions),
            "total_improvements": int(self._track.total_improvements),
            "best_entry_id": best_e.entry_id if best_e is not None else None,
            "best_fitness": best_e.fitness if best_e is not None else None,
        }


def assert_archive_contract(obj: Any) -> ArchiveContract:
    for method in ("insert", "sample_elites", "best", "stats"):
        if not callable(getattr(obj, method, None)):
            raise TypeError(f"{type(obj).__name__} does not implement ArchiveContract.{method}")
    return obj  # type: ignore[return-value]


__all__ = [
    "ArchiveContract",
    "ArchiveEntry",
    "CeOceArchiveAdapter",
    "QdParetoArchive",
    "assert_archive_contract",
]
