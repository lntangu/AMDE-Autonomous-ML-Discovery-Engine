"""Ephemeral per-run bounded `ANMCContextBus` with strict embedding-space isolation.

Privacy & safety invariants:
- Strictly in-memory per run (zero disk persistence of raw rows, column names, or hashes).
- Versioned composite cache keys prevent stale reuse across model/processor/tokenizer changes.
- Every modality embedding carries an explicit `embedding_space_id` so unaligned cosine
  similarity comparisons are rejected loudly.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import sys
from typing import Any

from amde_v75.core import ValidationError
from amde_v8.anmc.contracts import (
    DatasetEmbedding,
    ResourceForecast,
    assert_compatible_embedding_spaces,
    require_int_not_bool,
    require_non_empty_str,
)


@dataclass(frozen=True)
class CachedEmbeddingEntry:
    value: Any
    embedding_space_id: str
    approx_bytes: int


def _estimate_bytes(value: Any) -> int:
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return 64
        if isinstance(value[0], (list, tuple)):
            return 64 + len(value) * (64 + len(value[0]) * 16)
        return 64 + len(value) * 16
    return max(64, sys.getsizeof(value))


class ANMCContextBus:
    """Per-run bounded LRU store for train-only descriptors and version-keyed embeddings."""

    def __init__(self, *, max_bytes: int = 128 * 1024 * 1024) -> None:
        require_int_not_bool(max_bytes, "max_bytes", min_value=1024)
        self.max_bytes = max_bytes
        self.dataset_embedding: DatasetEmbedding | None = None
        self.hardware_signature: dict[str, Any] | None = None
        self.resource_forecasts: dict[str, ResourceForecast] = {}
        self._embeddings: OrderedDict[tuple[str, ...], CachedEmbeddingEntry] = OrderedDict()
        self._used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def make_key(
        *,
        object_id: str,
        shape_dtype_tag: str,
        preprocessing_version: str,
        tokenizer_sha256: str,
        model_id: str,
        model_version: str,
        weight_sha256: str,
    ) -> tuple[str, ...]:
        return (
            require_non_empty_str(object_id, "object_id", max_len=256),
            require_non_empty_str(shape_dtype_tag, "shape_dtype_tag", max_len=128),
            require_non_empty_str(preprocessing_version, "preprocessing_version", max_len=64),
            tokenizer_sha256 or "none",
            require_non_empty_str(model_id, "model_id", max_len=128),
            require_non_empty_str(model_version, "model_version", max_len=64),
            require_non_empty_str(weight_sha256, "weight_sha256", max_len=64),
        )

    def put_embedding(
        self,
        key: tuple[str, ...],
        value: Any,
        *,
        embedding_space_id: str,
        approx_bytes: int | None = None,
    ) -> None:
        require_non_empty_str(embedding_space_id, "embedding_space_id", max_len=256)
        nbytes = _estimate_bytes(value) if approx_bytes is None else require_int_not_bool(approx_bytes, "approx_bytes", min_value=1)
        if nbytes > self.max_bytes:
            return
        old = self._embeddings.pop(key, None)
        if old is not None:
            self._used_bytes -= old.approx_bytes
        while self._used_bytes + nbytes > self.max_bytes and self._embeddings:
            _, evicted = self._embeddings.popitem(last=False)
            self._used_bytes -= evicted.approx_bytes
            self.evictions += 1
        self._embeddings[key] = CachedEmbeddingEntry(value=value, embedding_space_id=embedding_space_id, approx_bytes=nbytes)
        self._used_bytes += nbytes

    def get_embedding(self, key: tuple[str, ...], *, expected_space_id: str | None = None) -> Any | None:
        entry = self._embeddings.get(key)
        if entry is None:
            self.misses += 1
            return None
        if expected_space_id is not None:
            assert_compatible_embedding_spaces(entry.embedding_space_id, expected_space_id)
        self._embeddings.move_to_end(key)
        self.hits += 1
        return entry.value

    def verify_pair_spaces(self, key_a: tuple[str, ...], key_b: tuple[str, ...]) -> str:
        ea = self._embeddings.get(key_a)
        eb = self._embeddings.get(key_b)
        if ea is None or eb is None:
            raise ValidationError("Cannot verify embedding spaces for missing cache entry")
        assert_compatible_embedding_spaces(ea.embedding_space_id, eb.embedding_space_id)
        return ea.embedding_space_id

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._embeddings),
            "used_bytes": self._used_bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }

    def clear(self) -> None:
        self._embeddings.clear()
        self.resource_forecasts.clear()
        self.dataset_embedding = None
        self.hardware_signature = None
        self._used_bytes = 0
