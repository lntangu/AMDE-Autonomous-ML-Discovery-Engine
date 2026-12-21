"""Materialized-data fingerprinting, generator lineage, split/leakage checks, and sealed holdout vault."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import struct
import tempfile
import textwrap
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataFingerprintSummary,
    DataLeakageError,
    HoldoutAccessError,
    ProvenanceError,
    SCHEMA_VERSION,
    SplitRole,
    TamperDetectedError,
    assert_authority,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)


# ---------------------------------------------------------------------------
# Materialized-data fingerprinting (never metadata-ID-only!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArrayFingerprint(CanonicalRecord):
    """Exact content fingerprint of a materialized NumPy array."""

    name: str
    dtype_str: str
    shape: tuple[int, ...]
    nbytes: int
    order: str
    content_sha256: str
    ordering_sha256: str
    finite_count: int
    nan_count: int
    inf_count: int
    min_value: float | None
    max_value: float | None
    schema_version: str = SCHEMA_VERSION


def _canonical_array_bytes(arr: np.ndarray) -> tuple[np.ndarray, bytes]:
    a = np.asarray(arr)
    if a.dtype.kind in ("f", "i", "u", "b"):
        # Standardize endianness to little-endian contiguous bytes for cross-host stability.
        if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and struct.pack("<I", 1) != struct.pack("=I", 1)):
            a = a.astype(a.dtype.newbyteorder("<"), copy=True)
        c_arr = np.ascontiguousarray(a)
        return c_arr, c_arr.tobytes(order="C")
    # For object/string arrays, serialize row-by-row deterministically as JSON UTF-8.
    c_arr = np.ascontiguousarray(a)
    encoded = strict_canonical_json(c_arr.tolist()).encode("utf-8")
    return c_arr, encoded


def fingerprint_array(arr: Any, *, name: str = "array") -> ArrayFingerprint:
    """Hash exact dtype, shape, endianness, ordering, and materialized element bytes."""
    require_non_empty_str(name, "name")
    c_arr, raw = _canonical_array_bytes(np.asarray(arr))
    h = hashlib.sha256()
    h.update(f"dtype:{c_arr.dtype.str}|shape:{tuple(int(s) for s in c_arr.shape)}|order:C|".encode("utf-8"))
    h.update(raw)
    content_sha = h.hexdigest()

    row_hashes = compute_row_hashes(c_arr)
    ordering_sha = sha256_canonical(row_hashes)

    finite_count = int(c_arr.size)
    nan_count = 0
    inf_count = 0
    min_val: float | None = None
    max_val: float | None = None
    if c_arr.dtype.kind in ("f", "i", "u"):
        flat = c_arr.astype(np.float64, copy=False).ravel()
        if flat.size > 0:
            nan_mask = np.isnan(flat)
            inf_mask = np.isinf(flat)
            nan_count = int(np.sum(nan_mask))
            inf_count = int(np.sum(inf_mask))
            finite = flat[~(nan_mask | inf_mask)]
            finite_count = int(finite.size)
            if finite.size > 0:
                min_val = float(np.min(finite))
                max_val = float(np.max(finite))
    elif c_arr.dtype.kind == "b":
        if c_arr.size > 0:
            min_val = float(np.min(c_arr))
            max_val = float(np.max(c_arr))

    return ArrayFingerprint(
        name=name,
        dtype_str=c_arr.dtype.str,
        shape=tuple(int(s) for s in c_arr.shape),
        nbytes=len(raw),
        order="C",
        content_sha256=content_sha,
        ordering_sha256=ordering_sha,
        finite_count=finite_count,
        nan_count=nan_count,
        inf_count=inf_count,
        min_value=min_val,
        max_value=max_val,
    )


def compute_row_hashes(arr: np.ndarray) -> list[str]:
    """Deterministic per-row SHA-256 digests over little-endian materialized bytes (order-sensitive)."""
    a = np.asarray(arr)
    if a.ndim == 0:
        return [sha256_canonical(a.item())]
    if a.shape[0] == 0:
        return []
    hashes: list[str] = []
    if a.dtype.kind in ("f", "i", "u", "b"):
        if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and struct.pack("<I", 1) != struct.pack("=I", 1)):
            a = a.astype(a.dtype.newbyteorder("<"), copy=True)
        c_arr = np.ascontiguousarray(a)
        for i in range(c_arr.shape[0]):
            row = c_arr[i]
            # Normalize -0.0 to +0.0 for floating duplicate detection without losing value identity.
            if row.dtype.kind == "f":
                row = np.where(row == 0.0, 0.0, row)
            hashes.append(sha256_bytes(row.dtype.str.encode("utf-8") + b":" + row.tobytes(order="C")))
    else:
        for i in range(a.shape[0]):
            hashes.append(sha256_canonical(a[i].tolist()))
    return hashes


@dataclass(frozen=True)
class PreprocessingStepRecord(CanonicalRecord):
    step_id: str
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        require_non_empty_str(self.step_id, "step_id")
        if self.seed is not None:
            require_int_not_bool(self.seed, "seed", min_value=0)
        object.__setattr__(self, "params", dict(self.params))


@dataclass(frozen=True)
class GeneratorFingerprint(CanonicalRecord):
    """Fingerprint of a task generator mechanism (code AST + params + seed)."""

    family_id: str
    version: str
    seed: int | None
    params: dict[str, Any]
    implementation_sha256: str
    source_kind: str  # ast_source | bytecode_fallback | explicit_spec
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.family_id, "family_id")
        require_non_empty_str(self.version, "version")
        if self.seed is not None:
            require_int_not_bool(self.seed, "seed", min_value=0)
        require_sha256(self.implementation_sha256, "implementation_sha256")
        object.__setattr__(self, "params", dict(self.params))


def fingerprint_generator(
    fn: Callable[..., Any] | None,
    *,
    family_id: str,
    version: str = "1.0.0",
    seed: int | None = None,
    params: Mapping[str, Any] | None = None,
) -> GeneratorFingerprint:
    """Hash generator implementation via normalized AST (fallback: bytecode), never name alone."""
    p_dict = dict(params or {})
    if fn is not None:
        try:
            src = textwrap.dedent(inspect.getsource(fn))
            tree = ast.parse(src)
            impl_sha = sha256_bytes(ast.dump(tree, annotate_fields=True, include_attributes=False).encode("utf-8"))
            kind = "ast_source"
        except (OSError, TypeError, SyntaxError):
            code = getattr(fn, "__code__", None)
            if code is None:
                raise ProvenanceError(f"Cannot fingerprint generator callable for family {family_id!r}")
            raw = code.co_code + repr(code.co_consts).encode("utf-8") + repr(code.co_names).encode("utf-8")
            impl_sha = sha256_bytes(raw)
            kind = "bytecode_fallback"
    else:
        impl_sha = sha256_canonical({"family_id": family_id, "version": version, "params": p_dict})
        kind = "explicit_spec"
    return GeneratorFingerprint(
        family_id=family_id,
        version=version,
        seed=seed,
        params=p_dict,
        implementation_sha256=impl_sha,
        source_kind=kind,
    )


@dataclass(frozen=True)
class DatasetFingerprint(CanonicalRecord):
    """Complete materialized dataset fingerprint linking schema, bytes, order, preprocessing, and generator."""

    dataset_id: str
    generator_family: str
    split_role: SplitRole
    x_fp: ArrayFingerprint
    y_fp: ArrayFingerprint | None
    schema_columns: tuple[str, ...]
    schema_sha256: str
    ordering_sha256: str
    materialized_sha256: str
    preprocessing: tuple[PreprocessingStepRecord, ...] = ()
    preprocessing_sha256: str = ""
    seed: int | None = None
    generator_fp: GeneratorFingerprint | None = None
    schema_version: str = SCHEMA_VERSION

    def summary(self) -> DataFingerprintSummary:
        return DataFingerprintSummary(
            dataset_id=self.dataset_id,
            generator_family=self.generator_family,
            split_role=self.split_role,
            materialized_sha256=self.materialized_sha256,
            schema_sha256=self.schema_sha256,
            ordering_sha256=self.ordering_sha256,
            n_rows=self.x_fp.shape[0] if self.x_fp.shape else 0,
        )

    def same_materialized_data(self, other: "DatasetFingerprint") -> bool:
        """Compare actual underlying data contents, NEVER dataset_id/name."""
        return (
            self.materialized_sha256 == other.materialized_sha256
            and self.schema_sha256 == other.schema_sha256
            and self.ordering_sha256 == other.ordering_sha256
        )


def fingerprint_dataset(
    X: Any,
    y: Any | None = None,
    *,
    dataset_id: str,
    generator_family: str,
    split_role: SplitRole = SplitRole.DEVELOPMENT,
    schema_columns: Sequence[str] | None = None,
    preprocessing: Sequence[PreprocessingStepRecord] = (),
    seed: int | None = None,
    generator_fp: GeneratorFingerprint | None = None,
) -> DatasetFingerprint:
    require_non_empty_str(dataset_id, "dataset_id")
    require_non_empty_str(generator_family, "generator_family")
    if seed is not None:
        require_int_not_bool(seed, "seed", min_value=0)
    x_arr = np.asarray(X)
    x_fp = fingerprint_array(x_arr, name="X")
    y_fp: ArrayFingerprint | None = None
    if y is not None:
        y_arr = np.asarray(y)
        if x_arr.ndim >= 1 and y_arr.ndim >= 1 and x_arr.shape[0] != y_arr.shape[0]:
            raise ProvenanceError(f"X rows ({x_arr.shape[0]}) != y rows ({y_arr.shape[0]})")
        y_fp = fingerprint_array(y_arr, name="y")

    if schema_columns is not None:
        cols = tuple(require_non_empty_str(c, "schema_column") for c in schema_columns)
        if x_arr.ndim == 2 and len(cols) != x_arr.shape[1]:
            raise ProvenanceError(f"schema_columns length {len(cols)} != X width {x_arr.shape[1]}")
    else:
        width = x_arr.shape[1] if x_arr.ndim == 2 else 1
        cols = tuple(f"col_{i}" for i in range(width))

    schema_sha = sha256_canonical(
        {
            "columns": list(cols),
            "x_dtype": x_fp.dtype_str,
            "x_shape": list(x_fp.shape),
            "y_dtype": None if y_fp is None else y_fp.dtype_str,
            "y_shape": None if y_fp is None else list(y_fp.shape),
        }
    )
    ordering_sha = sha256_canonical(
        {
            "x_order": x_fp.ordering_sha256,
            "y_order": None if y_fp is None else y_fp.ordering_sha256,
        }
    )
    # Materialized identity excludes dataset_id & column names so renames cannot disguise identical array data.
    materialized_sha = sha256_canonical(
        {
            "x_content": x_fp.content_sha256,
            "y_content": None if y_fp is None else y_fp.content_sha256,
            "x_dtype": x_fp.dtype_str,
            "x_shape": list(x_fp.shape),
            "y_dtype": None if y_fp is None else y_fp.dtype_str,
            "y_shape": None if y_fp is None else list(y_fp.shape),
            "ordering_sha256": ordering_sha,
        }
    )
    prep_tuple = tuple(preprocessing)
    prep_sha = sha256_canonical([p.to_dict() for p in prep_tuple])
    return DatasetFingerprint(
        dataset_id=dataset_id,
        generator_family=generator_family,
        split_role=split_role,
        x_fp=x_fp,
        y_fp=y_fp,
        schema_columns=cols,
        schema_sha256=schema_sha,
        ordering_sha256=ordering_sha,
        materialized_sha256=materialized_sha,
        preprocessing=prep_tuple,
        preprocessing_sha256=prep_sha,
        seed=seed,
        generator_fp=generator_fp,
    )


# ---------------------------------------------------------------------------
# Split integrity, generator-family separation & leakage detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSpec(CanonicalRecord):
    split_id: str
    train_idx: tuple[int, ...]
    val_idx: tuple[int, ...]
    holdout_idx: tuple[int, ...]
    seed: int
    groups: tuple[str, ...] | None = None
    generator_families: tuple[str, ...] | None = None
    timestamps: tuple[float, ...] | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.split_id, "split_id")
        require_int_not_bool(self.seed, "seed", min_value=0)
        for name in ("train_idx", "val_idx", "holdout_idx"):
            vals = getattr(self, name)
            for idx in vals:
                require_int_not_bool(idx, name, min_value=0)

    def split_sha256(self) -> str:
        return self.content_hash()


@dataclass(frozen=True)
class LeakageReport(CanonicalRecord):
    passed: bool
    split_sha256: str
    violations: tuple[str, ...]
    checks_run: tuple[str, ...]
    metrics: dict[str, Any]
    schema_version: str = SCHEMA_VERSION


def verify_split_integrity(
    X: Any,
    split: SplitSpec,
    *,
    near_dup_l2_tol: float | None = 1e-12,
    max_near_dup_pairs: int = 200_000,
    allow_skipped_near_dup: bool = False,
    allow_equal_timestamps: bool = False,
    raise_on_leakage: bool = False,
) -> LeakageReport:
    """Detect index overlap, exact row duplicates, near-duplicates, group crossover, family leakage, and time reversal."""
    arr = np.asarray(X)
    n_rows = int(arr.shape[0])
    violations: list[str] = []
    checks: list[str] = ["index_bounds", "index_disjointness", "exact_row_duplicates"]

    tr = list(split.train_idx)
    va = list(split.val_idx)
    ho = list(split.holdout_idx)
    for label, idxs in (("train", tr), ("val", va), ("holdout", ho)):
        if any(i < 0 or i >= n_rows for i in idxs):
            violations.append(f"{label} contains out-of-range index for n_rows={n_rows}")
        if len(idxs) != len(set(idxs)):
            violations.append(f"{label} contains duplicate row indices")

    s_tr, s_va, s_ho = set(tr), set(va), set(ho)
    if s_tr & s_va:
        violations.append(f"train/val index overlap: {len(s_tr & s_va)}")
    if s_tr & s_ho:
        violations.append(f"train/holdout index overlap: {len(s_tr & s_ho)}")
    if s_va & s_ho:
        violations.append(f"val/holdout index overlap: {len(s_va & s_ho)}")

    if not violations:
        row_hashes = compute_row_hashes(arr)
        h_tr = {row_hashes[i] for i in tr}
        h_va = {row_hashes[i] for i in va}
        h_ho = {row_hashes[i] for i in ho}
        if h_tr & h_va:
            violations.append(f"exact duplicate rows across train/val: {len(h_tr & h_va)}")
        if h_tr & h_ho:
            violations.append(f"exact duplicate rows across train/holdout: {len(h_tr & h_ho)}")
        if h_va & h_ho:
            violations.append(f"exact duplicate rows across val/holdout: {len(h_va & h_ho)}")

    near_dup_status = "SKIPPED"
    if not violations and near_dup_l2_tol is not None and arr.dtype.kind in ("f", "i", "u"):
        flat = arr.reshape(n_rows, -1).astype(np.float64, copy=False)
        pairs = len(tr) * len(ho) + len(va) * len(ho) + len(tr) * len(va)
        if pairs <= max_near_dup_pairs and pairs > 0:
            checks.append("near_duplicate_l2")
            near_dup_status = "CHECKED"
            # Exact tiled squared L2 (16x16 blocks): avoids both 3D OOM and Gram catastrophic cancellation!
            tile = 16
            tol2 = near_dup_l2_tol * near_dup_l2_tol
            for la, ia, lb, ib in (("train", tr, "holdout", ho), ("val", va, "holdout", ho), ("train", tr, "val", va)):
                if not ia or not ib:
                    continue
                xa_all = flat[ia]
                xb_all = flat[ib]
                if not np.all(np.isfinite(xa_all)):
                    violations.append(f"non-finite values in {la} partition during near-duplicate check")
                    continue
                if not np.all(np.isfinite(xb_all)):
                    violations.append(f"non-finite values in {lb} partition during near-duplicate check")
                    continue
                n_hits = 0
                for sa in range(0, xa_all.shape[0], tile):
                    ba = xa_all[sa : sa + tile]
                    for sb in range(0, xb_all.shape[0], tile):
                        bb = xb_all[sb : sb + tile]
                        diff = ba[:, None, :] - bb[None, :, :]
                        d2 = np.sum(diff * diff, axis=2)
                        n_hits += int(np.sum(d2 <= tol2))
                if n_hits > 0:
                    violations.append(f"near-duplicate rows ({la}/{lb}, l2<={near_dup_l2_tol}): {n_hits} pairs")
        else:
            near_dup_status = f"SKIPPED_PAIR_CAP({pairs}>{max_near_dup_pairs})"
            if not allow_skipped_near_dup and pairs > 0:
                violations.append(
                    f"near-duplicate check exceeded max_near_dup_pairs ({pairs}>{max_near_dup_pairs}); "
                    "pass allow_skipped_near_dup=True explicitly to bypass"
                )

    if split.groups is not None:
        checks.append("group_disjointness")
        if len(split.groups) != n_rows:
            violations.append(f"groups length {len(split.groups)} != n_rows {n_rows}")
        else:
            g_tr = {split.groups[i] for i in tr}
            g_va = {split.groups[i] for i in va}
            g_ho = {split.groups[i] for i in ho}
            if g_tr & g_va:
                violations.append(f"group crossover train/val: {sorted(g_tr & g_va)[:5]}")
            if g_tr & g_ho:
                violations.append(f"group crossover train/holdout: {sorted(g_tr & g_ho)[:5]}")
            if g_va & g_ho:
                violations.append(f"group crossover val/holdout: {sorted(g_va & g_ho)[:5]}")

    if split.generator_families is not None:
        checks.append("generator_family_separation")
        if len(split.generator_families) != n_rows:
            violations.append(f"generator_families length {len(split.generator_families)} != n_rows {n_rows}")
        else:
            f_tr = {split.generator_families[i] for i in tr}
            f_va = {split.generator_families[i] for i in va}
            f_ho = {split.generator_families[i] for i in ho}
            if f_tr & f_ho:
                violations.append(f"generator_family leaked train->holdout: {sorted(f_tr & f_ho)[:5]}")
            if f_va & f_ho:
                violations.append(f"generator_family leaked val->holdout: {sorted(f_va & f_ho)[:5]}")

    if split.timestamps is not None:
        checks.append("temporal_order")
        if len(split.timestamps) != n_rows:
            violations.append(f"timestamps length {len(split.timestamps)} != n_rows {n_rows}")
        else:
            ts = list(split.timestamps)
            if not all(np.isfinite(ts)):
                violations.append("temporal leakage check failed: non-finite timestamp")
            elif allow_equal_timestamps:
                if tr and va and max(ts[i] for i in tr) > min(ts[i] for i in va):
                    violations.append("temporal leakage: max(train timestamp) > min(val timestamp)")
                if va and ho and max(ts[i] for i in va) > min(ts[i] for i in ho):
                    violations.append("temporal leakage: max(val timestamp) > min(holdout timestamp)")
                if tr and ho and max(ts[i] for i in tr) > min(ts[i] for i in ho):
                    violations.append("temporal leakage: max(train timestamp) > min(holdout timestamp)")
            else:
                if tr and va and max(ts[i] for i in tr) >= min(ts[i] for i in va):
                    violations.append("temporal leakage: max(train timestamp) >= min(val timestamp)")
                if va and ho and max(ts[i] for i in va) >= min(ts[i] for i in ho):
                    violations.append("temporal leakage: max(val timestamp) >= min(holdout timestamp)")
                if tr and ho and max(ts[i] for i in tr) >= min(ts[i] for i in ho):
                    violations.append("temporal leakage: max(train timestamp) >= min(holdout timestamp)")

    report = LeakageReport(
        passed=len(violations) == 0,
        split_sha256=split.split_sha256(),
        violations=tuple(violations),
        checks_run=tuple(checks),
        metrics={
            "n_rows": n_rows,
            "n_train": len(tr),
            "n_val": len(va),
            "n_holdout": len(ho),
            "near_dup_status": near_dup_status,
        },
    )
    if raise_on_leakage and not report.passed:
        raise DataLeakageError("; ".join(violations))
    return report


def check_family_separation(
    train_families: Sequence[str],
    holdout_families: Sequence[str],
    *,
    raise_on_leakage: bool = True,
) -> tuple[bool, tuple[str, ...]]:
    """Verify whole generator-family separation between training/dev and held-out suites."""
    overlap = tuple(sorted(set(train_families) & set(holdout_families)))
    if overlap and raise_on_leakage:
        raise DataLeakageError(f"Generator-family overlap between train and holdout: {list(overlap)}")
    return (len(overlap) == 0, overlap)


# ---------------------------------------------------------------------------
# Optimization tasks with real materialized probe data & generator fingerprints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizationTaskSpec:
    task_id: str
    generator_family: str
    split_role: SplitRole
    x0: np.ndarray
    loss_fn: Callable[[np.ndarray], float]
    grad_fn: Callable[[np.ndarray], np.ndarray]
    seed: int
    params: dict[str, Any]
    generator_fp: GeneratorFingerprint
    probe_fingerprint: DatasetFingerprint
    optimal_loss: float = 0.0

    def task_fingerprint_sha256(self) -> str:
        return sha256_canonical(
            {
                "task_id": self.task_id,
                "generator_family": self.generator_family,
                "split_role": self.split_role.value,
                "generator_fp": self.generator_fp.content_hash(),
                "probe_materialized_sha256": self.probe_fingerprint.materialized_sha256,
                "seed": self.seed,
                "params": self.params,
                "optimal_loss": self.optimal_loss,
            }
        )


def _quad_loss(x: np.ndarray, weights: np.ndarray, target: np.ndarray) -> float:
    diff = x - target
    return float(0.5 * np.sum(weights * diff * diff))


def _quad_grad(x: np.ndarray, weights: np.ndarray, target: np.ndarray) -> np.ndarray:
    return weights * (x - target)


def _quartic_loss(x: np.ndarray, weights: np.ndarray) -> float:
    return float(0.25 * np.sum(weights * (x**4)))


def _quartic_grad(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return weights * (x**3)


def _huber_loss(x: np.ndarray, target: np.ndarray, delta: float) -> float:
    r = x - target
    a = np.abs(r)
    quad = 0.5 * r * r
    lin = delta * (a - 0.5 * delta)
    return float(np.sum(np.where(a <= delta, quad, lin)))


def _huber_grad(x: np.ndarray, target: np.ndarray, delta: float) -> np.ndarray:
    r = x - target
    return np.clip(r, -delta, delta)


def _rosenbrock_loss(x: np.ndarray, b: float) -> float:
    a = x[:-1]
    c = x[1:]
    return float(np.sum((1.0 - a) ** 2 + b * (c - a * a) ** 2))


def _rosenbrock_grad(x: np.ndarray, b: float) -> np.ndarray:
    g = np.zeros_like(x)
    g[:-1] += -2.0 * (1.0 - x[:-1]) - 4.0 * b * x[:-1] * (x[1:] - x[:-1] ** 2)
    g[1:] += 2.0 * b * (x[1:] - x[:-1] ** 2)
    return g


def _build_probe_fingerprint(
    task_id: str,
    family: str,
    role: SplitRole,
    x0: np.ndarray,
    loss_fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    seed: int,
    gen_fp: GeneratorFingerprint,
) -> DatasetFingerprint:
    """Materialize deterministic probe points (x, grad, loss) so changing generator logic ALWAYS changes the hash."""
    rng = np.random.default_rng(seed)
    probes = np.vstack([x0[None, :], rng.normal(0.0, 1.0, size=(7, x0.size))])
    grads = np.vstack([grad_fn(p) for p in probes])
    losses = np.array([float(loss_fn(p)) for p in probes], dtype=np.float64)
    return fingerprint_dataset(
        np.hstack([probes, grads]),
        losses,
        dataset_id=task_id,
        generator_family=family,
        split_role=role,
        seed=seed,
        generator_fp=gen_fp,
    )


def build_foundation_task_suite() -> tuple[list[OptimizationTaskSpec], list[OptimizationTaskSpec], list[OptimizationTaskSpec]]:
    """Return disjoint (train_tasks, val_tasks, sealed_ood_tasks) separated by generator_family."""

    def make_quad(tid: str, seed: int, dim: int, cond: float, role: SplitRole) -> OptimizationTaskSpec:
        rng = np.random.default_rng(seed)
        weights = np.geomspace(1.0, cond, dim)
        target = rng.normal(0.0, 0.5, size=dim)
        x0 = rng.normal(1.5, 0.5, size=dim)
        params = {"dim": dim, "cond": cond}
        gfp = fingerprint_generator(_quad_loss, family_id="ill_cond_quadratic", seed=seed, params=params)
        lf = lambda x, w=weights, t=target: _quad_loss(x, w, t)
        gf = lambda x, w=weights, t=target: _quad_grad(x, w, t)
        pfp = _build_probe_fingerprint(tid, "ill_cond_quadratic", role, x0, lf, gf, seed, gfp)
        return OptimizationTaskSpec(tid, "ill_cond_quadratic", role, x0, lf, gf, seed, params, gfp, pfp, 0.0)

    def make_huber(tid: str, seed: int, dim: int, delta: float, role: SplitRole) -> OptimizationTaskSpec:
        rng = np.random.default_rng(seed)
        target = rng.normal(0.0, 0.3, size=dim)
        x0 = rng.normal(1.2, 0.6, size=dim)
        params = {"dim": dim, "delta": delta}
        gfp = fingerprint_generator(_huber_loss, family_id="huber_robust", seed=seed, params=params)
        lf = lambda x, t=target, d=delta: _huber_loss(x, t, d)
        gf = lambda x, t=target, d=delta: _huber_grad(x, t, d)
        pfp = _build_probe_fingerprint(tid, "huber_robust", role, x0, lf, gf, seed, gfp)
        return OptimizationTaskSpec(tid, "huber_robust", role, x0, lf, gf, seed, params, gfp, pfp, 0.0)

    def make_quartic(tid: str, seed: int, dim: int, scale: float, role: SplitRole) -> OptimizationTaskSpec:
        rng = np.random.default_rng(seed)
        weights = np.geomspace(0.5, scale, dim)
        x0 = rng.normal(1.0, 0.3, size=dim)
        params = {"dim": dim, "scale": scale}
        gfp = fingerprint_generator(_quartic_loss, family_id="anisotropic_quartic", seed=seed, params=params)
        lf = lambda x, w=weights: _quartic_loss(x, w)
        gf = lambda x, w=weights: _quartic_grad(x, w)
        pfp = _build_probe_fingerprint(tid, "anisotropic_quartic", role, x0, lf, gf, seed, gfp)
        return OptimizationTaskSpec(tid, "anisotropic_quartic", role, x0, lf, gf, seed, params, gfp, pfp, 0.0)

    def make_rosen(tid: str, seed: int, dim: int, b: float, role: SplitRole) -> OptimizationTaskSpec:
        rng = np.random.default_rng(seed)
        x0 = np.clip(rng.normal(-0.5, 0.25, size=dim), -1.5, 1.5)
        params = {"dim": dim, "b": b}
        gfp = fingerprint_generator(_rosenbrock_loss, family_id="rosenbrock_banana", seed=seed, params=params)
        lf = lambda x, bv=b: _rosenbrock_loss(x, bv)
        gf = lambda x, bv=b: _rosenbrock_grad(x, bv)
        pfp = _build_probe_fingerprint(tid, "rosenbrock_banana", role, x0, lf, gf, seed, gfp)
        return OptimizationTaskSpec(tid, "rosenbrock_banana", role, x0, lf, gf, seed, params, gfp, pfp, 0.0)

    train_tasks = [
        make_quad("T_quad_10", 101, 8, 10.0, SplitRole.TRAIN),
        make_quad("T_quad_25", 102, 8, 25.0, SplitRole.TRAIN),
    ]
    val_tasks = [
        make_huber("V_huber_01", 201, 8, 0.5, SplitRole.VALIDATION),
    ]
    sealed_ood_tasks = [
        make_quartic("S_quartic_01", 301, 8, 8.0, SplitRole.OOD_GENERATOR_HOLDOUT),
        make_rosen("S_rosen_01", 302, 6, 10.0, SplitRole.OOD_GENERATOR_HOLDOUT),
    ]
    check_family_separation(
        [t.generator_family for t in train_tasks + val_tasks],
        [t.generator_family for t in sealed_ood_tasks],
        raise_on_leakage=True,
    )
    return train_tasks, val_tasks, sealed_ood_tasks


# ---------------------------------------------------------------------------
# Trusted, persistently logged Sealed Holdout Vault
# ---------------------------------------------------------------------------


def _acquire_lock(lock_path: Path, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}:{utc_now_iso()}".encode("utf-8"))
            except Exception:
                os.close(fd)
                lock_path.unlink(missing_ok=True)
                raise
            return fd
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise HoldoutAccessError(f"Timed out acquiring sealed holdout lock (possible stale lock): {lock_path}")
            time.sleep(0.02)


def _release_lock(lock_path: Path, fd: int) -> None:
    try:
        os.close(fd)
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = strict_canonical_json(payload) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_bytes(text.encode("utf-8"))


_MAX_VAULT_PAYLOAD_BYTES = 4 * 1024 * 1024
_MAX_VAULT_LOG_ENTRIES = 512
_WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class SealedHoldoutVault:
    """Trusted holdout custodian with role enforcement, persistent locked quota, hash-checked state & audit log."""

    def __init__(self, vault_dir: str | Path, *, max_access_per_key: int = 1) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.max_access_per_key = require_int_not_bool(max_access_per_key, "max_access_per_key", min_value=1, max_value=100)
        self._lock_path = self.vault_dir / ".sealed_vault.lock"
        self._state_path = self.vault_dir / ".sealed_access.json"

    def _safe_key(self, key: str) -> str:
        k = require_non_empty_str(key, "holdout_key", max_len=128)
        if (
            any(ord(ch) < 32 for ch in k)
            or not all(ch.isalnum() or ch in ("_", "-", ".") for ch in k)
            or ".." in k
            or k.startswith(".")
            or k.endswith(".")
            or k.endswith(" ")
        ):
            raise HoldoutAccessError(f"Unsafe holdout key: {k!r}")
        stem = k.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise HoldoutAccessError(f"Unsafe holdout key (reserved Windows device name): {k!r}")
        # Case-fold key on case-insensitive filesystems (Windows) to prevent alias collisions.
        return k.lower()

    @staticmethod
    def _state_digest(state_without_sig: Mapping[str, Any]) -> str:
        return sha256_canonical(dict(state_without_sig))

    def _load_state(self) -> dict[str, Any]:
        if self._state_path.is_symlink():
            raise TamperDetectedError("Symlink detected at sealed vault state file")
        if not self._state_path.exists():
            return {"persisted_max_access": self.max_access_per_key, "counts": {}, "log": [], "denied_dropped": 0, "items": {}}
        raw = strict_json_loads(self._state_path.read_text(encoding="utf-8"), max_bytes=_MAX_VAULT_PAYLOAD_BYTES)
        if not isinstance(raw, dict):
            raise TamperDetectedError("Corrupted sealed holdout state file")
        recorded_sha = raw.get("state_sha256")
        body = {k: v for k, v in raw.items() if k != "state_sha256"}
        if recorded_sha != self._state_digest(body):
            raise TamperDetectedError("Sealed holdout state file integrity mismatch")
        persisted_max = body.get("persisted_max_access", self.max_access_per_key)
        if self.max_access_per_key > int(persisted_max):
            raise HoldoutAccessError(
                f"Cannot widen persisted holdout quota from {persisted_max} to {self.max_access_per_key}"
            )
        return body

    def _save_state(self, body: dict[str, Any]) -> None:
        # Cap retained denied-access log entries so repeated denials cannot DoS the 4 MiB JSON limit.
        log = body.get("log", [])
        if len(log) > _MAX_VAULT_LOG_ENTRIES:
            important = [e for e in log if e.get("action") in ("SEAL", "ACCESS_GRANTED")]
            denied = [e for e in log if e.get("action") not in ("SEAL", "ACCESS_GRANTED")]
            keep_denied = max(16, _MAX_VAULT_LOG_ENTRIES - len(important))
            dropped = max(0, len(denied) - keep_denied)
            body["denied_dropped"] = int(body.get("denied_dropped", 0)) + dropped
            body["log"] = important + denied[-keep_denied:]
        to_write = dict(body)
        to_write["state_sha256"] = self._state_digest(body)
        _atomic_write_json(self._state_path, to_write)

    def seal(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        role: AuthorityRole,
        fingerprint: DatasetFingerprint | None = None,
        materialized_sha256: str | None = None,
        generator_family: str | None = None,
        require_custody_metadata: bool = False,
    ) -> str:
        assert_authority(role, (AuthorityRole.HOLDOUT_CUSTODIAN, AuthorityRole.VERIFIER), "seal_holdout")
        k = self._safe_key(key)
        mat_sha = materialized_sha256 if materialized_sha256 is not None else (
            None if fingerprint is None else fingerprint.materialized_sha256
        )
        gen_fam = generator_family if generator_family is not None else (
            None if fingerprint is None else fingerprint.generator_family
        )
        if fingerprint is not None:
            if not isinstance(fingerprint, DatasetFingerprint):
                raise HoldoutAccessError(f"fingerprint must be DatasetFingerprint, got {type(fingerprint).__name__}")
            expected_ordering = sha256_canonical(
                {
                    "x_order": fingerprint.x_fp.ordering_sha256,
                    "y_order": None if fingerprint.y_fp is None else fingerprint.y_fp.ordering_sha256,
                }
            )
            expected_mat = sha256_canonical(
                {
                    "x_content": fingerprint.x_fp.content_sha256,
                    "y_content": None if fingerprint.y_fp is None else fingerprint.y_fp.content_sha256,
                    "x_dtype": fingerprint.x_fp.dtype_str,
                    "x_shape": list(fingerprint.x_fp.shape),
                    "y_dtype": None if fingerprint.y_fp is None else fingerprint.y_fp.dtype_str,
                    "y_shape": None if fingerprint.y_fp is None else list(fingerprint.y_fp.shape),
                    "ordering_sha256": expected_ordering,
                }
            )
            if fingerprint.ordering_sha256 != expected_ordering or fingerprint.materialized_sha256 != expected_mat:
                raise HoldoutAccessError(
                    "DatasetFingerprint self-consistency verification failed (forged or corrupted digest)"
                )
            if materialized_sha256 is not None and materialized_sha256 != fingerprint.materialized_sha256:
                raise HoldoutAccessError(
                    "Conflicting materialized_sha256 vs DatasetFingerprint.materialized_sha256"
                )
            if generator_family is not None and generator_family != fingerprint.generator_family:
                raise HoldoutAccessError(
                    "Conflicting generator_family vs DatasetFingerprint.generator_family"
                )
        if require_custody_metadata:
            if not isinstance(fingerprint, DatasetFingerprint):
                raise HoldoutAccessError(
                    "require_custody_metadata=True requires a verified DatasetFingerprint provenance object "
                    "(raw caller-asserted metadata strings are rejected)"
                )
            mat_sha, gen_fam = validate_custody_metadata(
                fingerprint.materialized_sha256,
                fingerprint.generator_family,
            )
            provenance_source: str | None = "verified_dataset_fingerprint"
        elif fingerprint is not None:
            mat_sha, gen_fam = validate_custody_metadata(
                fingerprint.materialized_sha256,
                fingerprint.generator_family,
            )
            provenance_source = "verified_dataset_fingerprint"
        elif mat_sha is not None or gen_fam is not None:
            # Validate whichever field is explicitly supplied; mark strictly unverified!
            if mat_sha is not None:
                require_sha256(mat_sha, "materialized_sha256")
            if gen_fam is not None:
                require_non_empty_str(gen_fam, "generator_family", max_len=256)
            provenance_source = "caller_asserted_unverified"
        else:
            provenance_source = None
        encoded = (strict_canonical_json(dict(payload)) + "\n").encode("utf-8")
        if len(encoded) > _MAX_VAULT_PAYLOAD_BYTES:
            raise HoldoutAccessError(f"Holdout payload size {len(encoded)} exceeds limit {_MAX_VAULT_PAYLOAD_BYTES}")
        fd = _acquire_lock(self._lock_path)
        try:
            state = self._load_state()
            blob_path = self.vault_dir / f"{k}.sealed.json"
            if blob_path.is_symlink():
                raise TamperDetectedError(f"Symlink detected at sealed blob: {k!r}")
            if blob_path.exists() or k in state["items"]:
                raise HoldoutAccessError(f"Sealed holdout {k!r} already exists (immutable)")
            digest = _atomic_write_json(blob_path, payload)
            state["items"][k] = {
                "blob_sha256": digest,
                "sealed_at": utc_now_iso(),
                "max_access": min(self.max_access_per_key, int(state["persisted_max_access"])),
                "materialized_sha256": mat_sha,
                "generator_family": gen_fam,
                "provenance_source": provenance_source,
            }
            state["log"].append(
                {
                    "action": "SEAL",
                    "key": k,
                    "role": role.value,
                    "allowed": True,
                    "ts": utc_now_iso(),
                    "sha256": digest,
                    "materialized_sha256": mat_sha,
                    "generator_family": gen_fam,
                    "provenance_source": provenance_source,
                }
            )
            self._save_state(state)
            return digest
        finally:
            _release_lock(self._lock_path, fd)

    def access(
        self,
        key: str,
        *,
        role: AuthorityRole,
        purpose: str,
    ) -> dict[str, Any]:
        k = self._safe_key(key)
        purpose_s = require_non_empty_str(purpose, "purpose", max_len=256)
        fd = _acquire_lock(self._lock_path)
        try:
            state = self._load_state()
            if role not in (AuthorityRole.HOLDOUT_CUSTODIAN, AuthorityRole.VERIFIER):
                state["log"].append(
                    {"action": "ACCESS_DENIED_ROLE", "key": k, "role": role.value, "purpose": purpose_s, "allowed": False, "ts": utc_now_iso()}
                )
                self._save_state(state)
                raise HoldoutAccessError(f"Role {role.value} denied access to sealed holdout {k!r}")
            meta = state["items"].get(k)
            if meta is None:
                raise HoldoutAccessError(f"Sealed holdout {k!r} not found")
            effective_max = min(self.max_access_per_key, int(meta.get("max_access", state["persisted_max_access"])))
            used = int(state["counts"].get(k, 0))
            if used >= effective_max:
                state["log"].append(
                    {"action": "ACCESS_DENIED_QUOTA", "key": k, "role": role.value, "purpose": purpose_s, "allowed": False, "ts": utc_now_iso()}
                )
                self._save_state(state)
                raise HoldoutAccessError(f"Sealed holdout {k!r} access quota exhausted ({used}/{effective_max})")
            blob_path = self.vault_dir / f"{k}.sealed.json"
            if blob_path.is_symlink():
                raise TamperDetectedError(f"Symlink detected at sealed blob: {k!r}")
            if not blob_path.exists():
                raise TamperDetectedError(f"Sealed holdout file missing: {k!r}")
            raw_text = blob_path.read_text(encoding="utf-8")
            actual_sha = sha256_bytes(raw_text.encode("utf-8"))
            if actual_sha != meta["blob_sha256"]:
                raise TamperDetectedError(f"Sealed holdout {k!r} SHA-256 mismatch")
            parsed = strict_json_loads(raw_text, max_bytes=_MAX_VAULT_PAYLOAD_BYTES)
            state["counts"][k] = used + 1
            state["log"].append(
                {
                    "action": "ACCESS_GRANTED",
                    "key": k,
                    "role": role.value,
                    "purpose": purpose_s,
                    "allowed": True,
                    "access_number": used + 1,
                    "ts": utc_now_iso(),
                }
            )
            self._save_state(state)
            return parsed
        finally:
            _release_lock(self._lock_path, fd)

    def audit_log(self) -> list[dict[str, Any]]:
        fd = _acquire_lock(self._lock_path)
        try:
            return list(self._load_state()["log"])
        finally:
            _release_lock(self._lock_path, fd)

    def remaining_quota(self, key: str) -> int:
        k = self._safe_key(key)
        fd = _acquire_lock(self._lock_path)
        try:
            state = self._load_state()
            meta = state["items"].get(k)
            cap = (
                min(self.max_access_per_key, int(meta.get("max_access", state["persisted_max_access"])))
                if meta is not None
                else min(self.max_access_per_key, int(state["persisted_max_access"]))
            )
            return max(0, cap - int(state["counts"].get(k, 0)))
        finally:
            _release_lock(self._lock_path, fd)


def validate_custody_metadata(
    materialized_sha256: str | None,
    generator_family: str | None,
) -> tuple[str, str]:
    """Validate mandatory dataset custody metadata for new sealed holdout receipts (M1)."""
    if materialized_sha256 is None:
        raise HoldoutAccessError("New custody receipt requires non-null materialized_sha256")
    if generator_family is None:
        raise HoldoutAccessError("New custody receipt requires non-null generator_family")
    mat = require_sha256(materialized_sha256, "materialized_sha256")
    fam = require_non_empty_str(generator_family, "generator_family", max_len=256)
    return mat, fam


def verify_custody_receipt(
    receipt: Mapping[str, Any],
    *,
    require_binding: bool = True,
    expected_materialized_sha256: str | None = None,
    expected_generator_family: str | None = None,
) -> dict[str, Any]:
    """Verify a SealedHoldoutVault receipt state dict without ever fabricating missing historical metadata.

    Classifies each item honestly as:
      - `COMPLETE_BINDING` (both materialized_sha256 and generator_family valid)
      - `HISTORICAL_NULL_METADATA` (both or one null; permitted only when require_binding=False)
      - `INVALID_METADATA` (malformed or mismatch against expected provenance)
    """
    if not isinstance(receipt, Mapping):
        raise TamperDetectedError("Custody receipt must be a mapping")
    recorded_sha = receipt.get("state_sha256")
    body = {k: v for k, v in receipt.items() if k != "state_sha256"}
    if recorded_sha != SealedHoldoutVault._state_digest(body):
        raise TamperDetectedError("Custody receipt state_sha256 integrity mismatch")
    items = body.get("items")
    if not isinstance(items, Mapping) or not items:
        raise HoldoutAccessError("Custody receipt contains no sealed items")

    classifications: dict[str, str] = {}
    errors: list[str] = []
    for key, meta in items.items():
        if not isinstance(meta, Mapping):
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(f"{key}: item metadata is not a mapping")
            continue
        mat = meta.get("materialized_sha256")
        fam = meta.get("generator_family")
        prov_src = meta.get("provenance_source")
        if mat is None or fam is None:
            if require_binding:
                classifications[str(key)] = "INVALID_METADATA"
                errors.append(f"{key}: missing mandatory materialized_sha256 or generator_family")
            else:
                classifications[str(key)] = "HISTORICAL_NULL_METADATA"
            continue
        if require_binding and prov_src != "verified_dataset_fingerprint":
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(
                f"{key}: unverified provenance_source={prov_src!r} "
                "(strict mode requires 'verified_dataset_fingerprint')"
            )
            continue
        if not isinstance(mat, str) or not isinstance(fam, str):
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(f"{key}: materialized_sha256 and generator_family must be strings")
            continue
        try:
            mat_v, fam_v = validate_custody_metadata(mat, fam)
        except Exception as exc:
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(f"{key}: invalid custody metadata ({exc})")
            continue
        if expected_materialized_sha256 is not None and mat_v != expected_materialized_sha256:
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(f"{key}: materialized_sha256 mismatch")
            continue
        if expected_generator_family is not None and fam_v != expected_generator_family:
            classifications[str(key)] = "INVALID_METADATA"
            errors.append(f"{key}: generator_family mismatch")
            continue
        classifications[str(key)] = "COMPLETE_BINDING"

    return {
        "valid": len(errors) == 0,
        "state_sha256": str(recorded_sha),
        "item_classifications": classifications,
        "errors": errors,
    }
