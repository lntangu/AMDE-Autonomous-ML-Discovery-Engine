"""Phase AH: Real Out-of-Core N-D Storage, Sparse COO Tensor & Lazy Interop Adapters.

Extends `amde_v8.nd_data.NDTensorContract` & `StreamingMeanVariance` with:
- `ChunkedNDArrayStore`: disk-backed float64 chunk store with per-chunk SHA-256 integrity,
  checkpoint/resume streaming reductions, online min/max/mean/variance/missingness/histogram,
  and strictly bounded in-memory chunk windows.
- `SparseCOO`: typed sparse tensor with validation, density, L2 norm, matvec, and chunked iteration.
- Lazy optional interop adapters (`numpy`, `pyarrow`, `parquet`, `zarr` status probe) that never
  import heavy dependencies at module load time (`PR-010`).
"""

from __future__ import annotations

import array
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
from typing import Any, Iterator, Sequence

from amde_v75.core import ValidationError
from amde_v8.nd_data import NDTensorContract, StreamingMeanVariance


class OptionalDependencyMissingError(RuntimeError):
    """Raised when an optional interop provider (e.g., pyarrow, zarr) is unavailable."""


def available_nd_backends() -> dict[str, bool]:
    """Probe optional N-D backends without importing them."""
    return {
        name: importlib.util.find_spec(name) is not None
        for name in ("numpy", "scipy", "pyarrow", "zarr", "torch")
    }


def _pack_f64(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}d", *values)


def _unpack_f64(raw: bytes) -> list[float]:
    count = len(raw) // 8
    return list(struct.unpack(f"<{count}d", raw))


class ChunkedNDArrayStore:
    """Disk-backed, SHA-256-verified chunked float64 N-D store for out-of-core execution."""

    def __init__(
        self,
        root_dir: str | Path,
        contract: NDTensorContract,
        *,
        chunk_elements: int = 4096,
    ) -> None:
        if chunk_elements < 1:
            raise ValidationError("chunk_elements must be >= 1")
        contract.validate()
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.contract = contract
        self.chunk_elements = int(chunk_elements)
        self._manifest_path = self.root_dir / "manifest.json"
        self._chunks_dir = self.root_dir / "chunks"
        self._chunks_dir.mkdir(exist_ok=True)
        self._chunks: list[dict[str, Any]] = []
        self._total_written = 0
        if self._manifest_path.is_file():
            self._load_manifest()

    def _load_manifest(self) -> None:
        data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        self._chunks = list(data["chunks"])
        self._total_written = int(data["total_elements"])
        self.chunk_elements = int(data["chunk_elements"])

    def _save_manifest(self) -> None:
        payload = {
            "schema": "amde-nd-chunk-store/1.0.0",
            "contract": asdict(self.contract),
            "chunk_elements": self.chunk_elements,
            "total_elements": self._total_written,
            "max_chunk_bytes": self.chunk_elements * 8,
            "chunks": self._chunks,
        }
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self._manifest_path)

    def append_chunk(self, values: Sequence[float]) -> dict[str, Any]:
        if not values:
            raise ValidationError("Cannot append empty chunk")
        if len(values) > self.chunk_elements:
            raise ValidationError(
                f"Chunk size {len(values)} exceeds bounded chunk_elements {self.chunk_elements}"
            )
        if self._total_written + len(values) > self.contract.numel():
            raise ValidationError("Appending chunk exceeds NDTensorContract.numel()")
        raw = _pack_f64([float(v) for v in values])
        digest = hashlib.sha256(raw).hexdigest()
        idx = len(self._chunks)
        cpath = self._chunks_dir / f"chunk_{idx:06d}.bin"
        cpath.write_bytes(raw)
        meta = {
            "index": idx,
            "offset": self._total_written,
            "count": len(values),
            "nbytes": len(raw),
            "sha256": digest,
            "path": f"chunks/{cpath.name}",
        }
        self._chunks.append(meta)
        self._total_written += len(values)
        self._save_manifest()
        return meta

    def write_stream(self, values_iter: Sequence[float] | Iterator[float]) -> int:
        buf: list[float] = []
        written = 0
        for v in values_iter:
            buf.append(float(v))
            if len(buf) == self.chunk_elements:
                self.append_chunk(buf)
                written += len(buf)
                buf.clear()
        if buf:
            self.append_chunk(buf)
            written += len(buf)
        return written

    def read_chunk(self, index: int, *, verify_sha256: bool = True) -> list[float]:
        meta = self._chunks[index]
        raw = (self.root_dir / meta["path"]).read_bytes()
        if verify_sha256 and hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValidationError(f"Chunk {index} SHA-256 mismatch")
        return _unpack_f64(raw)

    def iter_chunks(self, *, start_chunk: int = 0, verify_sha256: bool = True) -> Iterator[tuple[int, int, list[float]]]:
        for meta in self._chunks[start_chunk:]:
            vals = self.read_chunk(meta["index"], verify_sha256=verify_sha256)
            yield meta["index"], meta["offset"], vals

    def compute_streaming_stats(
        self,
        *,
        checkpoint_path: Path | None = None,
        n_hist_bins: int = 8,
        hist_range: tuple[float, float] = (0.0, 1.0),
        stop_after_chunks: int | None = None,
    ) -> dict[str, Any]:
        """Bounded-RAM streaming reduction with optional checkpoint/resume."""
        smv = StreamingMeanVariance()
        start_chunk = 0
        v_min = math.inf
        v_max = -math.inf
        nonfinite = 0
        bins = [0] * n_hist_bins
        lo, hi = hist_range
        span = hi - lo if hi > lo else 1.0

        if checkpoint_path and checkpoint_path.is_file():
            ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            smv = StreamingMeanVariance.from_checkpoint(ck["smv"])
            start_chunk = int(ck["next_chunk"])
            v_min = float(ck["min"]) if ck["min"] is not None else math.inf
            v_max = float(ck["max"]) if ck["max"] is not None else -math.inf
            nonfinite = int(ck["nonfinite"])
            bins = list(ck["bins"])

        processed = 0
        last_idx = start_chunk - 1
        for idx, offset, vals in self.iter_chunks(start_chunk=start_chunk):
            finite_vals: list[float] = []
            for v in vals:
                if not math.isfinite(v):
                    nonfinite += 1
                    continue
                finite_vals.append(v)
                if v < v_min:
                    v_min = v
                if v > v_max:
                    v_max = v
                pos = int((v - lo) / span * n_hist_bins)
                pos = 0 if pos < 0 else (n_hist_bins - 1 if pos >= n_hist_bins else pos)
                bins[pos] += 1
            if finite_vals:
                smv.update_chunk(offset, finite_vals)
            last_idx = idx
            processed += 1
            if checkpoint_path:
                ck_out = {
                    "smv": smv.checkpoint(),
                    "next_chunk": last_idx + 1,
                    "min": None if math.isinf(v_min) else v_min,
                    "max": None if math.isinf(v_max) else v_max,
                    "nonfinite": nonfinite,
                    "bins": bins,
                }
                checkpoint_path.write_text(json.dumps(ck_out, sort_keys=True), encoding="utf-8")
            if stop_after_chunks is not None and processed >= stop_after_chunks:
                break

        complete = (last_idx + 1) >= len(self._chunks)
        fin = smv.finalize()
        return {
            "complete": complete,
            "chunks_total": len(self._chunks),
            "next_chunk": last_idx + 1,
            "max_chunk_bytes": self.chunk_elements * 8,
            "total_elements_written": self._total_written,
            "finite_count": fin["count"],
            "nonfinite_count": nonfinite,
            "mean": fin["mean"],
            "variance": fin["variance"],
            "std": math.sqrt(max(0.0, fin["variance"])),
            "min": None if math.isinf(v_min) else v_min,
            "max": None if math.isinf(v_max) else v_max,
            "hist_bins": bins,
        }


@dataclass(frozen=True)
class SparseCOO:
    """Typed pure-Python sparse COO tensor with semantic contract metadata."""

    shape: tuple[int, ...]
    indices: tuple[tuple[int, ...], ...]
    values: tuple[float, ...]
    units: str = "dimensionless"

    def __post_init__(self) -> None:
        if not self.shape or any(d <= 0 for d in self.shape):
            raise ValidationError(f"Invalid sparse shape: {self.shape!r}")
        if len(self.indices) != len(self.values):
            raise ValidationError("SparseCOO indices and values length mismatch")
        rank = len(self.shape)
        for idx, val in zip(self.indices, self.values, strict=True):
            if len(idx) != rank or any(c < 0 or c >= d for c, d in zip(idx, self.shape, strict=True)):
                raise ValidationError(f"SparseCOO index out of bounds: {idx!r} for {self.shape!r}")
            if not math.isfinite(val):
                raise ValidationError("SparseCOO rejects non-finite values")

    def nnz(self) -> int:
        return len(self.values)

    def density(self) -> float:
        total = 1
        for d in self.shape:
            total *= d
        return self.nnz() / total

    def norm_l2(self) -> float:
        acc = 0.0
        for v in self.values:
            acc += v * v
        return math.sqrt(acc)

    def matvec(self, x: Sequence[float]) -> list[float]:
        if len(self.shape) != 2:
            raise ValidationError("matvec requires rank-2 SparseCOO")
        rows, cols = self.shape
        if len(x) != cols:
            raise ValidationError(f"Vector length {len(x)} != cols {cols}")
        out = [0.0] * rows
        for (r, c), v in zip(self.indices, self.values, strict=True):
            out[r] += v * float(x[c])
        return out

    def to_array_buffer(self) -> array.array:
        return array.array("d", self.values)


def to_numpy_optional(values: Sequence[float], shape: tuple[int, ...]) -> Any:
    """Lazy NumPy conversion adapter."""
    if importlib.util.find_spec("numpy") is None:
        raise OptionalDependencyMissingError("numpy is not installed")
    import numpy as np

    return np.asarray(values, dtype=np.float64).reshape(shape)


def to_pyarrow_table_optional(columns: dict[str, Sequence[Any]]) -> Any:
    """Lazy PyArrow Table adapter."""
    if importlib.util.find_spec("pyarrow") is None:
        raise OptionalDependencyMissingError("pyarrow is not installed")
    import pyarrow as pa

    return pa.table(columns)


def write_parquet_optional(path: Path, columns: dict[str, Sequence[Any]]) -> dict[str, Any]:
    """Lazy Parquet writer using PyArrow."""
    if importlib.util.find_spec("pyarrow") is None:
        raise OptionalDependencyMissingError("pyarrow is not installed")
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pa.table(columns)
    pq.write_table(tbl, str(path))
    return {"path": str(path), "rows": tbl.num_rows, "cols": tbl.num_columns}


def read_parquet_optional(path: Path) -> dict[str, list[Any]]:
    """Lazy Parquet reader using PyArrow."""
    if importlib.util.find_spec("pyarrow") is None:
        raise OptionalDependencyMissingError("pyarrow is not installed")
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pydict()


__all__ = [
    "ChunkedNDArrayStore",
    "OptionalDependencyMissingError",
    "SparseCOO",
    "available_nd_backends",
    "read_parquet_optional",
    "to_numpy_optional",
    "to_pyarrow_table_optional",
    "write_parquet_optional",
]
