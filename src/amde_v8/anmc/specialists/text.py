"""SPEC-D4: Text Embedding Specialist (`all-MiniLM-L6-v2` official ONNX Runtime path + stdlib WordPiece).

Zero `transformers` dependency at runtime! Loads SHA-256-verified official
`onnx/model_quint8_avx2.onnx` (or `onnx/model.onnx` FP32) and `vocab.txt` from
an explicit local directory with `allow_auto_download=False`.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from amde_v8.anmc import is_anmc_disabled
from amde_v8.anmc.runtime import check_onnxruntime_safe_version, validate_onnx_artifact_safe

EMBEDDING_SPACE_ID_MINILM = "sentence-transformers/all-MiniLM-L6-v2:mean_l2_v1"


@dataclass(frozen=True)
class TextEmbeddingResult:
    embeddings: tuple[tuple[float, ...], ...]
    embedding_dim: int
    embedding_space_id: str
    backend: str
    model_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_texts": len(self.embeddings),
            "embedding_dim": self.embedding_dim,
            "embedding_space_id": self.embedding_space_id,
            "backend": self.backend,
            "model_sha256": self.model_sha256,
        }


def _load_vocab(vocab_path: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for idx, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
        vocab[line.strip()] = idx
    return vocab


def _wordpiece_encode(
    texts: Sequence[str],
    vocab: dict[str, int],
    *,
    max_len: int = 128,
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)
    pad_id = vocab.get("[PAD]", 0)
    ids_b, mask_b, type_b = [], [], []
    for text in texts:
        toks = [cls_id]
        for word in re.findall(r"[a-z0-9]+|[^a-z0-9\s]", str(text).lower()):
            if word in vocab:
                toks.append(vocab[word])
            else:
                cur = 0
                ok = True
                sub: list[int] = []
                while cur < len(word):
                    end = len(word)
                    hit = None
                    while cur < end:
                        piece = word[cur:end] if cur == 0 else "##" + word[cur:end]
                        if piece in vocab:
                            hit = vocab[piece]
                            break
                        end -= 1
                    if hit is None:
                        ok = False
                        break
                    sub.append(hit)
                    cur = end
                toks.extend(sub if ok else [unk_id])
            if len(toks) >= max_len - 1:
                break
        toks = toks[: max_len - 1] + [sep_id]
        mask = [1] * len(toks)
        pad = max_len - len(toks)
        toks.extend([pad_id] * pad)
        mask.extend([0] * pad)
        ids_b.append(toks)
        mask_b.append(mask)
        type_b.append([0] * max_len)
    return ids_b, mask_b, type_b


def _hashed_bow_fallback(texts: Sequence[str], dim: int = 64) -> TextEmbeddingResult:
    rows: list[tuple[float, ...]] = []
    for t in texts:
        vec = [0.0] * dim
        for tok in re.findall(r"[a-z0-9]+", str(t).lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            vec[h % dim] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        rows.append(tuple(vec))
    return TextEmbeddingResult(tuple(rows), dim, "amde:hashed_bow_64d_v1", "fallback_hashed_bow")


class TextEmbeddingSpecialist:
    """SPEC-D4 offline ONNX Runtime MiniLM specialist with zero-dep fallback."""

    model_id = "SPEC-D4"

    def __init__(
        self,
        *,
        onnx_path: Path | None = None,
        vocab_path: Path | None = None,
        expected_sha256: str | None = None,
        max_len: int = 128,
        intra_op_threads: int = 2,
    ) -> None:
        self.onnx_path = onnx_path
        self.vocab_path = vocab_path
        self.expected_sha256 = expected_sha256
        self.max_len = max(8, min(512, int(max_len)))
        self.intra_op_threads = max(1, int(intra_op_threads))
        self._sess: Any = None
        self._vocab: dict[str, int] | None = None
        self._verified_sha: str | None = None

    def embed(self, texts: Sequence[str], *, allow_fallback: bool = True) -> TextEmbeddingResult:
        if isinstance(texts, (str, bytes)):
            raise ValueError("texts must be a sequence of strings, not a bare str/bytes")
        items = [str(t) for t in texts]
        if not items:
            raise ValueError("texts must be non-empty")
        if is_anmc_disabled() or self.onnx_path is None or self.vocab_path is None or not self.onnx_path.exists() or not self.vocab_path.exists():
            if not allow_fallback:
                raise RuntimeError("SPEC-D4 local ONNX/vocab unavailable and fallback disabled")
            return _hashed_bow_fallback(items)
        try:
            import numpy as np
            import onnxruntime as ort

            if self._sess is None:
                ok_ort, ort_info = check_onnxruntime_safe_version()
                if not ok_ort:
                    raise RuntimeError(f"Unsafe or missing onnxruntime: {ort_info}")
                vinfo = validate_onnx_artifact_safe(self.onnx_path)
                if self.expected_sha256 is not None and vinfo["sha256"] != self.expected_sha256:
                    raise RuntimeError(
                        f"ONNX SHA-256 mismatch: expected={self.expected_sha256} actual={vinfo['sha256']}"
                    )
                self._verified_sha = vinfo["sha256"]
                self._vocab = _load_vocab(self.vocab_path)
                so = ort.SessionOptions()
                so.intra_op_num_threads = self.intra_op_threads
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            ids, mask, ttype = _wordpiece_encode(items, self._vocab or {}, max_len=self.max_len)
            feed_all = {
                "input_ids": np.asarray(ids, dtype=np.int64),
                "attention_mask": np.asarray(mask, dtype=np.int64),
                "token_type_ids": np.asarray(ttype, dtype=np.int64),
            }
            valid_inputs = {i.name for i in self._sess.get_inputs()}
            feed = {k: v for k, v in feed_all.items() if k in valid_inputs}
            out = self._sess.run(None, feed)[0]
            m = np.asarray(mask, dtype=np.float32)[:, :, None]
            pooled = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            emb = pooled / np.clip(norms, 1e-12, None)
            rows = tuple(tuple(float(v) for v in row) for row in emb.tolist())
            return TextEmbeddingResult(
                embeddings=rows,
                embedding_dim=int(emb.shape[1]),
                embedding_space_id=EMBEDDING_SPACE_ID_MINILM,
                backend="onnxruntime_cpu",
                model_sha256=self._verified_sha,
            )
        except Exception:
            if not allow_fallback:
                raise
            return _hashed_bow_fallback(items)


__all__ = ["EMBEDDING_SPACE_ID_MINILM", "TextEmbeddingResult", "TextEmbeddingSpecialist"]
