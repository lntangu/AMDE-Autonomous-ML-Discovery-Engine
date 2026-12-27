"""V8-MEM-SEMANTIC: Holdout-safe hybrid lexical + vector + procedural memory index.

Extends `MEM-001` (`ContinualKnowledgeStore`) and `ArchiveContract` with zero external
ML/API dependencies (stdlib + NumPy only; zero eager `torch` import):
- Strictly excludes `SEALED_HOLDOUT`, `OOD_GENERATOR_HOLDOUT`, and `VALIDATION` records,
  plus any generator family or dataset SHA-256 ever associated with a holdout (with
  retroactive purge when a new holdout taint is registered).
- Strictly refuses unverified records and untrusted `AuthorityRole` sources.
- Combines identifier-aware BM25-like lexical scoring with deterministic SHA-256
  feature-hashed n-gram cosine similarity (honestly tagged as
  `deterministic_ngram_hash_v1`, with an optional `embed_fn` hook for future neural
  embeddings after `QUAL-001`).
- Extracts procedural AlgIR-style `op` tokens from structured payloads for structural
  filtering (`required_ops`, `min_fitness`, `max_complexity`).
- Atomic SQLite WAL persistence with SHA-256 integrity checks reusing
  `memory._validate_snapshot_path`.
"""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataLeakageError,
    SCHEMA_VERSION,
    SplitRole,
    TamperDetectedError,
    UNTRUSTED_ROLES,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
from .interfaces import ArchiveContract
from .memory import ContinualKnowledgeStore, _validate_snapshot_path

EMBEDDING_BACKEND_DEFAULT = "deterministic_ngram_hash_v1"

_FORBIDDEN_INDEX_SPLITS: frozenset[str] = frozenset(
    {
        SplitRole.SEALED_HOLDOUT.value,
        SplitRole.OOD_GENERATOR_HOLDOUT.value,
        SplitRole.VALIDATION.value,
    }
)

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_identifier_aware(text: str) -> list[str]:
    """Split prose, snake_case, and camelCase identifiers into lowercase tokens."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    split_camel = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text)
    return _TOKEN_RE.findall(split_camel.lower())


def extract_procedural_ops(obj: Any, *, max_depth: int = 16) -> tuple[str, ...]:
    """Extract sorted unique procedural AST `op` names from nested AlgIR-style mappings."""
    ops: set[str] = set()

    def _walk(node: Any, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(node, Mapping):
            op_val = node.get("op")
            if isinstance(op_val, str) and op_val.strip():
                ops.add(op_val.strip().lower())
            for k, v in node.items():
                if k != "op":
                    _walk(v, depth + 1)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item, depth + 1)

    _walk(obj, 0)
    return tuple(sorted(ops))


def deterministic_ngram_hash_vector(text: str, *, dim: int = 256) -> np.ndarray:
    """Deterministic L2-normalized signed SHA-256 feature-hashing vector (zero RNG/PYTHONHASHSEED)."""
    d = require_int_not_bool(dim, "dim", min_value=8, max_value=4096)
    tokens = tokenize_identifier_aware(text)
    vec = np.zeros(d, dtype=np.float32)
    if not tokens:
        return vec

    features: list[str] = []
    for tok in tokens:
        features.append(f"u:{tok}")
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(f"c:{tok[i : i + 3]}")
    for i in range(len(tokens) - 1):
        features.append(f"b:{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % d
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0.0 and math.isfinite(norm):
        vec /= np.float32(norm)
    return vec


@dataclass(frozen=True)
class IndexedRecord(CanonicalRecord):
    """Immutable indexed representation of a verified knowledge or procedural archive item."""

    record_id: str
    source_kind: str  # knowledge_entry | archive_elite
    kind: str
    text: str
    generator_family: str
    split_role: str
    source_role: AuthorityRole
    verified: bool
    dataset_materialized_sha256: str | None = None
    fitness: float | None = None
    complexity: float | None = None
    ops: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.record_id, "record_id", max_len=256)
        if self.source_kind not in ("knowledge_entry", "archive_elite"):
            raise ValueError(f"Unsupported source_kind: {self.source_kind!r}")
        require_non_empty_str(self.kind, "kind", max_len=128)
        if not isinstance(self.text, str):
            raise TypeError(f"text must be str, got {type(self.text).__name__}")
        require_non_empty_str(self.generator_family, "generator_family", max_len=128)
        split_val = (
            self.split_role.value
            if isinstance(self.split_role, SplitRole)
            else require_non_empty_str(self.split_role, "split_role", max_len=64)
        )
        SplitRole(split_val)
        object.__setattr__(self, "split_role", split_val)
        if not isinstance(self.source_role, AuthorityRole):
            object.__setattr__(self, "source_role", AuthorityRole(self.source_role))
        if not isinstance(self.verified, bool):
            raise TypeError(f"verified must be bool, got {type(self.verified).__name__}")
        if self.dataset_materialized_sha256 is not None:
            require_sha256(self.dataset_materialized_sha256, "dataset_materialized_sha256")
        if self.fitness is not None:
            object.__setattr__(self, "fitness", require_finite_float(self.fitness, "fitness"))
        if self.complexity is not None:
            object.__setattr__(self, "complexity", require_finite_float(self.complexity, "complexity", min_value=0.0))
        if not isinstance(self.ops, tuple) or any(not isinstance(op, str) or not op.strip() for op in self.ops):
            raise ValueError("ops must be a tuple of non-empty strings")
        object.__setattr__(self, "ops", tuple(sorted({op.strip().lower() for op in self.ops})))
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"metadata must be Mapping, got {type(self.metadata).__name__}")
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))


def _clone_indexed_record(rec: IndexedRecord) -> IndexedRecord:
    return IndexedRecord(**{**rec.__dict__, "metadata": copy.deepcopy(dict(rec.metadata))})


class HybridSemanticMemoryIndex:
    """Holdout-isolated hybrid lexical + vector + procedural index over AIM ULTRA memory."""

    def __init__(
        self,
        index_id: str = "default_semantic_index",
        *,
        embedding_dim: int = 256,
        embed_fn: Callable[[str], Sequence[float] | np.ndarray] | None = None,
        embedding_backend: str = EMBEDDING_BACKEND_DEFAULT,
    ) -> None:
        self.index_id = require_non_empty_str(index_id, "index_id", max_len=128)
        self.embedding_dim = require_int_not_bool(embedding_dim, "embedding_dim", min_value=8, max_value=4096)
        self.embedding_backend = require_non_empty_str(embedding_backend, "embedding_backend", max_len=128)
        self._raw_embed_fn = embed_fn
        self._embed_fn: Callable[[str], np.ndarray] = (
            (lambda text: deterministic_ngram_hash_vector(text, dim=self.embedding_dim))
            if embed_fn is None
            else self._wrap_embed_fn(embed_fn)
        )
        self._records: dict[str, IndexedRecord] = {}
        self._tokens: dict[str, list[str]] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._doc_freq: Counter[str] = Counter()
        self._total_token_count: int = 0
        self._vec_matrix_dirty: bool = True
        self._vec_ids: list[str] = []
        self._vec_row_by_id: dict[str, int] = {}
        self._vec_matrix: np.ndarray | None = None
        self._holdout_families: set[str] = set()
        self._holdout_dataset_hashes: set[str] = set()
        self._lock = threading.RLock()

    def _wrap_embed_fn(self, fn: Callable[[str], Sequence[float] | np.ndarray]) -> Callable[[str], np.ndarray]:
        def _wrapped(text: str) -> np.ndarray:
            arr = np.asarray(fn(text), dtype=np.float32)
            if arr.shape != (self.embedding_dim,):
                raise ValueError(f"embed_fn returned shape {arr.shape}, expected ({self.embedding_dim},)")
            if not np.all(np.isfinite(arr)):
                raise ValueError("embed_fn returned non-finite values")
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / np.float32(norm)
            return arr

        return _wrapped

    def _purge_tainted(self) -> int:
        to_remove = [
            rid
            for rid, rec in self._records.items()
            if rec.split_role in _FORBIDDEN_INDEX_SPLITS
            or rec.generator_family in self._holdout_families
            or (rec.dataset_materialized_sha256 is not None and rec.dataset_materialized_sha256 in self._holdout_dataset_hashes)
        ]
        for rid in to_remove:
            self._remove_record(rid)
        return len(to_remove)

    def _remove_record(self, record_id: str) -> None:
        if record_id not in self._records:
            return
        tf = self._term_freqs.pop(record_id, Counter())
        for tok in tf:
            self._doc_freq[tok] -= 1
            if self._doc_freq[tok] <= 0:
                del self._doc_freq[tok]
        self._records.pop(record_id, None)
        removed_tokens = self._tokens.pop(record_id, ())
        self._total_token_count = max(0, self._total_token_count - len(removed_tokens))
        self._vectors.pop(record_id, None)
        self._vec_matrix_dirty = True

    def register_holdout_family(self, family: str) -> int:
        fam = require_non_empty_str(family, "family", max_len=128)
        with self._lock:
            self._holdout_families.add(fam)
            return self._purge_tainted()

    def register_holdout_dataset_hash(self, digest: str) -> int:
        sha = require_sha256(digest, "dataset_materialized_sha256")
        with self._lock:
            self._holdout_dataset_hashes.add(sha)
            return self._purge_tainted()

    def index_record(self, record: IndexedRecord) -> dict[str, Any]:
        with self._lock:
            if record.source_role in UNTRUSTED_ROLES:
                return {"status": "REJECTED_UNTRUSTED", "record_id": record.record_id}
            if not record.verified:
                return {"status": "REJECTED_UNVERIFIED", "record_id": record.record_id}
            if record.split_role in _FORBIDDEN_INDEX_SPLITS:
                self._holdout_families.add(record.generator_family)
                if record.dataset_materialized_sha256 is not None:
                    self._holdout_dataset_hashes.add(record.dataset_materialized_sha256)
                self._purge_tainted()
                raise DataLeakageError(
                    f"Index {self.index_id!r} refuses forbidden split {record.split_role!r} for {record.record_id!r}"
                )
            if record.generator_family in self._holdout_families:
                raise DataLeakageError(
                    f"Index {self.index_id!r} refuses holdout generator_family {record.generator_family!r}"
                )
            if (
                record.dataset_materialized_sha256 is not None
                and record.dataset_materialized_sha256 in self._holdout_dataset_hashes
            ):
                raise DataLeakageError(
                    f"Index {self.index_id!r} refuses holdout dataset hash {record.dataset_materialized_sha256!r}"
                )

            safe_rec = _clone_indexed_record(record)
            tokens = tokenize_identifier_aware(safe_rec.text + " " + " ".join(safe_rec.ops))
            vec = self._embed_fn(safe_rec.text + " " + " ".join(safe_rec.ops))
            if safe_rec.record_id in self._records:
                self._remove_record(safe_rec.record_id)
            tf = Counter(tokens)
            for tok in tf:
                self._doc_freq[tok] += 1
            self._records[safe_rec.record_id] = safe_rec
            self._tokens[safe_rec.record_id] = tokens
            self._total_token_count += len(tokens)
            self._term_freqs[safe_rec.record_id] = tf
            self._vectors[safe_rec.record_id] = vec
            self._vec_matrix_dirty = True
            return {"status": "INDEXED", "record_id": safe_rec.record_id}

    def sync_from_knowledge_store(self, store: ContinualKnowledgeStore) -> dict[str, Any]:
        """Sync holdout barriers first (purging any taint), then index verified non-holdout entries."""
        with self._lock:
            purged = 0
            for fam in store.holdout_families:
                purged += self.register_holdout_family(fam)
            for sha in store.holdout_dataset_hashes:
                purged += self.register_holdout_dataset_hash(sha)

            indexed = 0
            for entry in store.export_training_records():
                text = f"{entry.kind} {entry.key} {strict_canonical_json(entry.value)}"
                ops = extract_procedural_ops(entry.value)
                rec = IndexedRecord(
                    record_id=f"ks:{entry.entry_id}",
                    source_kind="knowledge_entry",
                    kind=entry.kind,
                    text=text,
                    generator_family=entry.generator_family,
                    split_role=entry.split_role.value,
                    source_role=entry.source_role,
                    verified=entry.verified,
                    dataset_materialized_sha256=entry.dataset_materialized_sha256,
                    ops=ops,
                    metadata={"entry_id": entry.entry_id, "key": entry.key, "version": entry.version},
                )
                res = self.index_record(rec)
                if res["status"] == "INDEXED":
                    indexed += 1
            return {"indexed": indexed, "purged": purged, "total_size": len(self._records)}

    def sync_from_archive(self, archive: ArchiveContract, *, max_entries: int = 256) -> dict[str, Any]:
        """Index strictly verified, VERIFIER-backed, non-holdout elites from an `ArchiveContract`."""
        limit = require_int_not_bool(max_entries, "max_entries", min_value=0, max_value=100_000)
        with self._lock:
            indexed = 0
            skipped = 0
            for elite in archive.sample_elites(limit):
                if (
                    not elite.verified
                    or elite.source_role != AuthorityRole.VERIFIER
                    or elite.evidence_pointer is None
                    or elite.split_role in _FORBIDDEN_INDEX_SPLITS
                    or elite.generator_family in self._holdout_families
                    or (
                        elite.dataset_materialized_sha256 is not None
                        and elite.dataset_materialized_sha256 in self._holdout_dataset_hashes
                    )
                ):
                    skipped += 1
                    continue
                ops = extract_procedural_ops(elite.payload)
                text = f"archive_elite {elite.generator_family} {elite.entry_id} {strict_canonical_json(dict(elite.payload))}"
                rec = IndexedRecord(
                    record_id=f"arch:{elite.entry_id}",
                    source_kind="archive_elite",
                    kind="archive_elite",
                    text=text,
                    generator_family=elite.generator_family,
                    split_role=elite.split_role,
                    source_role=elite.source_role,
                    verified=True,
                    dataset_materialized_sha256=elite.dataset_materialized_sha256,
                    fitness=elite.fitness,
                    complexity=elite.complexity,
                    ops=ops,
                    metadata={"entry_id": elite.entry_id, "niche_key": list(elite.niche_key)},
                )
                res = self.index_record(rec)
                if res["status"] == "INDEXED":
                    indexed += 1
                else:
                    skipped += 1
            return {"indexed": indexed, "skipped": skipped, "total_size": len(self._records)}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        lexical_weight: float = 0.45,
        vector_weight: float = 0.55,
        kind: str | None = None,
        generator_family: str | None = None,
        min_fitness: float | None = None,
        max_complexity: float | None = None,
        required_ops: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        k = require_int_not_bool(top_k, "top_k", min_value=1, max_value=1000)
        lw = require_finite_float(lexical_weight, "lexical_weight", min_value=0.0)
        vw = require_finite_float(vector_weight, "vector_weight", min_value=0.0)
        if lw + vw <= 0.0:
            raise ValueError("lexical_weight + vector_weight must be > 0")
        if min_fitness is not None:
            min_fitness = require_finite_float(min_fitness, "min_fitness")
        if max_complexity is not None:
            max_complexity = require_finite_float(max_complexity, "max_complexity", min_value=0.0)
        req_ops = {op.strip().lower() for op in required_ops if op.strip()}

        with self._lock:
            if not self._records:
                return []

            q_tokens = tokenize_identifier_aware(query)
            q_vec = self._embed_fn(query)
            q_norm = float(np.linalg.norm(q_vec))
            n_docs = len(self._records)
            avgdl = self._total_token_count / max(1, n_docs)
            k1 = 1.2
            b = 0.75

            if self._vec_matrix_dirty:
                ids = list(self._vectors.keys())
                self._vec_ids = ids
                self._vec_row_by_id = {rid: idx for idx, rid in enumerate(ids)}
                if ids:
                    mat = np.stack([self._vectors[rid] for rid in ids], axis=0).astype(np.float32, copy=False)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    safe_norms = np.where(norms > 0.0, norms, np.float32(1.0))
                    self._vec_matrix = np.where(norms > 0.0, mat / safe_norms, np.float32(0.0))
                else:
                    self._vec_matrix = None
                self._vec_matrix_dirty = False

            if self._vec_matrix is not None and q_norm > 0.0:
                q_unit = (q_vec / np.float32(q_norm)).astype(np.float32, copy=False)
                cos_all = self._vec_matrix @ q_unit
            else:
                cos_all = None

            scored: list[tuple[float, str, IndexedRecord, float, float]] = []
            raw_lex: dict[str, float] = {}
            raw_vec: dict[str, float] = {}
            unique_q_tokens = set(q_tokens)

            candidates: list[IndexedRecord] = []
            for rid, rec in self._records.items():
                # Defense-in-depth holdout/trust re-check on every query.
                if (
                    not rec.verified
                    or rec.source_role in UNTRUSTED_ROLES
                    or rec.split_role in _FORBIDDEN_INDEX_SPLITS
                    or rec.generator_family in self._holdout_families
                    or (
                        rec.dataset_materialized_sha256 is not None
                        and rec.dataset_materialized_sha256 in self._holdout_dataset_hashes
                    )
                ):
                    continue
                if kind is not None and rec.kind != kind:
                    continue
                if generator_family is not None and rec.generator_family != generator_family:
                    continue
                if min_fitness is not None and (rec.fitness is None or rec.fitness < min_fitness):
                    continue
                if max_complexity is not None and (rec.complexity is None or rec.complexity > max_complexity):
                    continue
                if req_ops and not req_ops.issubset(rec.ops):
                    continue
                candidates.append(rec)

                # BM25-like lexical score
                tf = self._term_freqs[rid]
                dl = max(1, len(self._tokens[rid]))
                bm25 = 0.0
                for qt in unique_q_tokens:
                    f = tf.get(qt, 0)
                    if f <= 0:
                        continue
                    df = self._doc_freq.get(qt, 0)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1e-9, avgdl)))
                raw_lex[rid] = bm25

                if cos_all is not None:
                    row_idx = self._vec_row_by_id[rid]
                    raw_vec[rid] = max(0.0, float(cos_all[row_idx]))
                else:
                    raw_vec[rid] = 0.0

            max_lex = max(raw_lex.values(), default=0.0)
            w_sum = lw + vw
            for rec in candidates:
                rid = rec.record_id
                lex_norm = (raw_lex[rid] / max_lex) if max_lex > 0.0 else 0.0
                vec_score = raw_vec[rid]
                combined = (lw * lex_norm + vw * vec_score) / w_sum
                scored.append((combined, rid, rec, lex_norm, vec_score))
            scored.sort(key=lambda item: (-item[0], item[1]))
            return [
                {
                    "record": _clone_indexed_record(rec).to_dict(),
                    "combined_score": round(combined, 6),
                    "lexical_score": round(lex_norm, 6),
                    "vector_score": round(vec_score, 6),
                    "embedding_backend": self.embedding_backend,
                }
                for combined, _, rec, lex_norm, vec_score in scored[:k]
            ]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "index_id": self.index_id,
                "size": len(self._records),
                "embedding_dim": self.embedding_dim,
                "embedding_backend": self.embedding_backend,
                "vocab_size": len(self._doc_freq),
                "holdout_families_count": len(self._holdout_families),
                "holdout_dataset_hashes_count": len(self._holdout_dataset_hashes),
            }

    def save_to_sqlite(self, db_path: str | Path, *, snapshot_id: str = "latest") -> dict[str, Any]:
        sid = require_non_empty_str(snapshot_id, "snapshot_id", max_len=128)
        target = _validate_snapshot_path(db_path)
        for suffix in ("-wal", "-shm", "-journal"):
            sc = target.parent / f"{target.name}{suffix}"
            if sc.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at semantic index sidecar path: {sc}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            state = {
                "index_id": self.index_id,
                "embedding_dim": self.embedding_dim,
                "embedding_backend": self.embedding_backend,
                "holdout_families": sorted(self._holdout_families),
                "holdout_dataset_hashes": sorted(self._holdout_dataset_hashes),
                "records": [self._records[rid].to_dict() for rid in sorted(self._records)],
            }
            record_count = len(self._records)
        state_json = strict_canonical_json(state)
        state_sha = sha256_canonical(state)
        conn = sqlite3.connect(str(target), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS semantic_index_snapshots (
                        snapshot_id TEXT PRIMARY KEY,
                        state_sha256 TEXT NOT NULL,
                        state_json TEXT NOT NULL,
                        saved_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO semantic_index_snapshots "
                    "(snapshot_id, state_sha256, state_json, saved_at) VALUES (?, ?, ?, ?);",
                    (sid, state_sha, state_json, utc_now_iso()),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return {"snapshot_id": sid, "state_sha256": state_sha, "record_count": record_count}

    def load_from_sqlite(self, db_path: str | Path, *, snapshot_id: str = "latest") -> dict[str, Any]:
        sid = require_non_empty_str(snapshot_id, "snapshot_id", max_len=128)
        target = _validate_snapshot_path(db_path)
        for suffix in ("-wal", "-shm", "-journal"):
            sc = target.parent / f"{target.name}{suffix}"
            if sc.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at semantic index sidecar path: {sc}")
        if not target.exists() or not target.is_file():
            raise TamperDetectedError(f"Semantic index SQLite database not found: {target}")
        ro_uri = f"{target.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("BEGIN;")
            try:
                tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='semantic_index_snapshots';"
                ).fetchone()
                if tbl is None:
                    raise TamperDetectedError(f"Semantic index table missing in {target}")
                row = conn.execute(
                    "SELECT state_sha256, state_json FROM semantic_index_snapshots WHERE snapshot_id = ?;",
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
            raise TamperDetectedError(f"Semantic index snapshot {sid!r} not found in {target}")
        expected_sha = require_sha256(row[0], "state_sha256")
        if not isinstance(row[1], str):
            raise TamperDetectedError("Semantic index state_json must be str")
        state = strict_json_loads(row[1], max_bytes=32 * 1024 * 1024)
        if not isinstance(state, Mapping) or sha256_canonical(state) != expected_sha:
            raise TamperDetectedError(f"Semantic index snapshot {sid!r} failed SHA-256 verification")
        if strict_canonical_json(state) != row[1]:
            raise TamperDetectedError(f"Semantic index snapshot {sid!r} failed canonical byte-exact verification")
        raw_dim = state.get("embedding_dim")
        if isinstance(raw_dim, bool) or not isinstance(raw_dim, int) or raw_dim != self.embedding_dim:
            raise TamperDetectedError("Semantic index snapshot embedding_dim mismatch")
        if str(state.get("embedding_backend", "")) != self.embedding_backend:
            raise TamperDetectedError("Semantic index snapshot embedding_backend mismatch")

        staged = HybridSemanticMemoryIndex(
            index_id=str(state["index_id"]),
            embedding_dim=self.embedding_dim,
            embed_fn=self._raw_embed_fn,
            embedding_backend=self.embedding_backend,
        )
        for fam in state.get("holdout_families", ()):
            staged.register_holdout_family(str(fam))
        for dsha in state.get("holdout_dataset_hashes", ()):
            staged.register_holdout_dataset_hash(str(dsha))
        for raw_rec in state.get("records", ()):
            rec = IndexedRecord(
                record_id=raw_rec["record_id"],
                source_kind=raw_rec["source_kind"],
                kind=raw_rec["kind"],
                text=raw_rec["text"],
                generator_family=raw_rec["generator_family"],
                split_role=raw_rec["split_role"],
                source_role=AuthorityRole(raw_rec["source_role"]),
                verified=raw_rec["verified"],
                dataset_materialized_sha256=raw_rec.get("dataset_materialized_sha256"),
                fitness=raw_rec.get("fitness"),
                complexity=raw_rec.get("complexity"),
                ops=tuple(raw_rec.get("ops", ())),
                metadata=raw_rec.get("metadata", {}),
                created_at=str(raw_rec.get("created_at", utc_now_iso())),
                schema_version=str(raw_rec.get("schema_version", SCHEMA_VERSION)),
            )
            res = staged.index_record(rec)
            if res["status"] != "INDEXED":
                raise TamperDetectedError(f"Snapshot contains rejected record {rec.record_id!r}: {res['status']}")

        # Atomic state swap under lock after full verification.
        with self._lock:
            self.index_id = staged.index_id
            self._records = staged._records
            self._tokens = staged._tokens
            self._term_freqs = staged._term_freqs
            self._vectors = staged._vectors
            self._doc_freq = staged._doc_freq
            self._total_token_count = staged._total_token_count
            self._vec_matrix_dirty = True
            self._vec_ids = []
            self._vec_row_by_id = {}
            self._vec_matrix = None
            self._holdout_families = staged._holdout_families
            self._holdout_dataset_hashes = staged._holdout_dataset_hashes
            rec_count = len(self._records)
        return {"snapshot_id": sid, "state_sha256": expected_sha, "record_count": rec_count}


__all__ = [
    "EMBEDDING_BACKEND_DEFAULT",
    "HybridSemanticMemoryIndex",
    "IndexedRecord",
    "deterministic_ngram_hash_vector",
    "extract_procedural_ops",
    "tokenize_identifier_aware",
]
