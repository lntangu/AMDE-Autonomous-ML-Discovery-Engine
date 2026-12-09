"""Behavioral MAP-Elites Quality-Diversity Archive and Wake-Sleep Motif Library."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .egraph import BehavioralProbe, canonicalize_ir_node
from .ir import MAX_DEPTH, MAX_NODES_PER_EXPR, AlgIRProgram, IRNode


@dataclass
class ArchiveEntry:
    """Single elite occupant in a Behavioral MAP-Elites niche or scalar archive."""

    program: AlgIRProgram
    egraph_hash: str
    behavioral_hash: str
    fitness: float
    val_fitness: Optional[float]
    descriptor: tuple[float, float, float, float]
    niche: tuple[int, int, int, int]
    generation: int
    operator: str
    parent_hashes: tuple[str, ...] = ()
    curiosity: float = 1.0
    selected_count: int = 0
    best_lr: float = 0.03


class BehavioralMAPElites:
    """4D Quality-Diversity Archive over behavioral optimizer descriptors."""

    def __init__(self, shape: tuple[int, int, int, int] = (4, 4, 3, 3)) -> None:
        self.shape = shape
        self.niches: dict[tuple[int, int, int, int], ArchiveEntry] = {}
        self.total_insertions: int = 0
        self.total_improvements: int = 0
        self.best_entry: Optional[ArchiveEntry] = None

    def descriptor_to_niche(self, desc: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        coords = []
        for val, bins in zip(desc, self.shape):
            clamped = min(0.999999, max(0.0, float(val)))
            coords.append(int(clamped * bins))
        return (coords[0], coords[1], coords[2], coords[3])

    def add(
        self,
        program: AlgIRProgram,
        *,
        egraph_hash: str,
        behavioral_hash: str,
        fitness: float,
        descriptor: tuple[float, float, float, float],
        generation: int,
        operator: str,
        parent_hashes: tuple[str, ...] = (),
        val_fitness: Optional[float] = None,
        best_lr: float = 0.03,
    ) -> tuple[bool, bool]:
        """Inserts candidate into its niche if empty or superior.

        Returns (inserted_or_replaced, improved_global_best).
        """
        niche = self.descriptor_to_niche(descriptor)
        entry = ArchiveEntry(
            program=program,
            egraph_hash=egraph_hash,
            behavioral_hash=behavioral_hash,
            fitness=float(fitness),
            val_fitness=val_fitness,
            descriptor=descriptor,
            niche=niche,
            generation=generation,
            operator=operator,
            parent_hashes=parent_hashes,
            curiosity=1.0,
            best_lr=best_lr,
        )

        existing = self.niches.get(niche)
        inserted = False
        if existing is None:
            self.niches[niche] = entry
            self.total_insertions += 1
            inserted = True
        elif entry.fitness > existing.fitness + 1e-12 or (
            abs(entry.fitness - existing.fitness) <= 1e-12
            and entry.program.total_nodes() < existing.program.total_nodes()
        ):
            self.niches[niche] = entry
            self.total_improvements += 1
            inserted = True

        improved_global = False
        if self.best_entry is None or entry.fitness > self.best_entry.fitness + 1e-12:
            self.best_entry = entry
            improved_global = True

        return inserted, improved_global

    def update_curiosity(self, parent_hash: str, delta: float) -> None:
        for entry in self.niches.values():
            if entry.egraph_hash == parent_hash:
                entry.curiosity = max(0.05, min(5.0, entry.curiosity + delta))
                break

    @property
    def capacity(self) -> int:
        c = 1
        for b in self.shape:
            c *= b
        return c

    @property
    def coverage(self) -> float:
        return len(self.niches) / float(self.capacity)

    @property
    def qd_score(self) -> float:
        return sum(max(0.0, e.fitness) for e in self.niches.values())

    def entries(self) -> list[ArchiveEntry]:
        return list(self.niches.values())

    def top_k(self, k: int = 16) -> list[ArchiveEntry]:
        return sorted(self.niches.values(), key=lambda e: e.fitness, reverse=True)[:k]

    def sample_parent(
        self,
        rng: random.Random,
        *,
        curiosity_weight: float = 0.35,
        fitness_weight: float = 0.45,
        uniform_weight: float = 0.20,
    ) -> Optional[ArchiveEntry]:
        entries = list(self.niches.values())
        if not entries:
            return None
        total = max(1e-9, curiosity_weight + fitness_weight + uniform_weight)
        u = rng.random() * total
        if u < curiosity_weight:
            weights = [max(0.05, e.curiosity) for e in entries]
            chosen = rng.choices(entries, weights=weights, k=1)[0]
        elif u < curiosity_weight + fitness_weight:
            pool_size = min(len(entries), max(2, len(entries) // 3))
            ranked = sorted(entries, key=lambda e: e.fitness, reverse=True)[:pool_size]
            chosen = rng.choice(ranked)
        else:
            chosen = rng.choice(entries)
        chosen.selected_count += 1
        return chosen


class ScalarEliteArchive:
    """Scalar Top-K archive baseline used for ablation (`SEQDM_NoQD`)."""

    def __init__(self, capacity: int = 24) -> None:
        self.capacity = capacity
        self.items: list[ArchiveEntry] = []
        self.best_entry: Optional[ArchiveEntry] = None
        self.total_insertions: int = 0
        self.total_improvements: int = 0

    def add(
        self,
        program: AlgIRProgram,
        *,
        egraph_hash: str,
        behavioral_hash: str,
        fitness: float,
        descriptor: tuple[float, float, float, float],
        generation: int,
        operator: str,
        parent_hashes: tuple[str, ...] = (),
        val_fitness: Optional[float] = None,
        best_lr: float = 0.03,
    ) -> tuple[bool, bool]:
        entry = ArchiveEntry(
            program=program,
            egraph_hash=egraph_hash,
            behavioral_hash=behavioral_hash,
            fitness=float(fitness),
            val_fitness=val_fitness,
            descriptor=descriptor,
            niche=(0, 0, 0, 0),
            generation=generation,
            operator=operator,
            parent_hashes=parent_hashes,
            best_lr=best_lr,
        )
        for idx, ex in enumerate(self.items):
            if ex.egraph_hash == egraph_hash:
                if entry.fitness > ex.fitness + 1e-12:
                    self.items[idx] = entry
                    self.total_improvements += 1
                    self.items.sort(key=lambda e: e.fitness, reverse=True)
                    break
                return False, False
        else:
            self.items.append(entry)
            self.items.sort(key=lambda e: e.fitness, reverse=True)
            if len(self.items) > self.capacity:
                self.items = self.items[: self.capacity]
            self.total_insertions += 1

        improved = False
        if self.best_entry is None or entry.fitness > self.best_entry.fitness + 1e-12:
            self.best_entry = entry
            improved = True
        return True, improved

    def update_curiosity(self, parent_hash: str, delta: float) -> None:
        return

    @property
    def coverage(self) -> float:
        return min(1.0, len(self.items) / 144.0)

    @property
    def qd_score(self) -> float:
        return sum(max(0.0, e.fitness) for e in self.items)

    def entries(self) -> list[ArchiveEntry]:
        return list(self.items)

    def top_k(self, k: int = 16) -> list[ArchiveEntry]:
        return list(self.items[:k])

    def sample_parent(self, rng: random.Random, **_: float) -> Optional[ArchiveEntry]:
        if not self.items:
            return None
        pool = rng.sample(self.items, min(3, len(self.items)))
        pool.sort(key=lambda e: e.fitness, reverse=True)
        return pool[0]


@dataclass(frozen=True)
class MotifRecord:
    motif_hash: str
    node: IRNode
    niche_count: int
    mean_fitness: float
    score: float
    source_hashes: tuple[str, ...] = ()


def _iter_subtrees(node: IRNode, min_nodes: int = 3, max_nodes: int = 10) -> list[IRNode]:
    subtrees: list[IRNode] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        cnt = cur.node_count()
        if min_nodes <= cnt <= max_nodes and cur.depth() <= MAX_DEPTH:
            subtrees.append(cur)
        stack.extend(cur.args)
    return subtrees


class MotifLibrary:
    """Wake-Sleep sub-DAG compression extracting recurring cross-niche motifs."""

    def __init__(self, max_motifs: int = 24) -> None:
        self.max_motifs = max_motifs
        self.motifs: list[MotifRecord] = []
        self.extractions_run: int = 0
        self.uses_count: int = 0

    def sleep_extract(
        self,
        archive_entries: list[ArchiveEntry],
        *,
        top_k: int = 24,
        min_distinct_niches: int = 2,
    ) -> int:
        """Extracts canonicalized reusable sub-DAGs recurring across distinct QD niches."""
        self.extractions_run += 1
        if len(archive_entries) < 2:
            return 0
        ranked = sorted(archive_entries, key=lambda e: e.fitness, reverse=True)[:top_k]

        buckets: dict[str, dict[str, object]] = {}
        for entry in ranked:
            for expr in (entry.program.m_expr, entry.program.v_expr, entry.program.delta_expr):
                for sub in _iter_subtrees(expr, min_nodes=3, max_nodes=10):
                    try:
                        canon = canonicalize_ir_node(sub, max_iters=2, max_eclasses=128)
                    except Exception:
                        continue
                    if canon.node_count() < 3 or canon.node_count() > 10 or canon.depth() > MAX_DEPTH:
                        continue
                    c_json = canon.canonical_json()
                    slot = buckets.setdefault(
                        c_json,
                        {
                            "node": canon,
                            "niches": set(),
                            "fitnesses": [],
                            "sources": set(),
                        },
                    )
                    slot["niches"].add(entry.niche)  # type: ignore[attr-defined]
                    slot["fitnesses"].append(entry.fitness)  # type: ignore[attr-defined]
                    slot["sources"].add(entry.egraph_hash)  # type: ignore[attr-defined]

        candidates: list[MotifRecord] = []
        for c_json, slot in buckets.items():
            niches = slot["niches"]  # type: ignore[assignment]
            sources = slot["sources"]  # type: ignore[assignment]
            fitnesses = slot["fitnesses"]  # type: ignore[assignment]
            if len(niches) < min_distinct_niches and len(sources) < 2:  # type: ignore[arg-type]
                continue
            mean_fit = sum(fitnesses) / max(1, len(fitnesses))  # type: ignore[arg-type]
            score = (len(niches) + 0.5 * len(sources)) * max(0.01, mean_fit)  # type: ignore[arg-type]
            candidates.append(
                MotifRecord(
                    motif_hash=c_json[:16],
                    node=slot["node"],  # type: ignore[arg-type]
                    niche_count=len(niches),  # type: ignore[arg-type]
                    mean_fitness=mean_fit,
                    score=score,
                    source_hashes=tuple(sorted(sources)[:4]),  # type: ignore[arg-type]
                )
            )

        candidates.sort(key=lambda m: (m.score, m.mean_fitness), reverse=True)
        self.motifs = candidates[: self.max_motifs]
        return len(self.motifs)

    def sample_motif(self, rng: random.Random, *, required_type: Optional[object] = None) -> Optional[MotifRecord]:
        pool = self.motifs
        if required_type is not None:
            pool = [m for m in self.motifs if m.node.ir_type == required_type]
        if not pool:
            return None
        weights = [max(0.01, m.score) for m in pool]
        chosen = rng.choices(pool, weights=weights, k=1)[0]
        self.uses_count += 1
        return chosen
