"""Deterministic Duplicate-Aware Validation Splitting for AMDE AutoML.

Provides:
- compute_duplicate_groups: Group identity constructor based strictly on canonicalized feature rows (independent of target labels).
- duplicate_aware_train_val_split: Group-preserving stratified train/validation splitter guaranteeing zero duplicate feature crossover.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any, Mapping, Optional, Sequence, Union
import unicodedata
import numpy as np
import pandas as pd

from amde._native_runtime import preload_lightgbm_runtime

preload_lightgbm_runtime()

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

logger = logging.getLogger(__name__)

_SPLIT_NATIVE_LOCK = threading.Lock()
_SPLIT_NATIVE_TELEMETRY: dict[str, int] = {
    "rust_f64_calls": 0,
    "rust_u64_calls": 0,
    "python_fallback_calls": 0,
}


def get_split_native_telemetry() -> dict[str, int]:
    """Returns thread-safe cumulative counts of Rust vs Python grouping calls."""
    with _SPLIT_NATIVE_LOCK:
        return dict(_SPLIT_NATIVE_TELEMETRY)


def _inc_split_telemetry(key: str) -> None:
    with _SPLIT_NATIVE_LOCK:
        _SPLIT_NATIVE_TELEMETRY[key] = _SPLIT_NATIVE_TELEMETRY.get(key, 0) + 1


def _get_split_native_mod() -> Optional[Any]:
    try:
        import _amde_v7_native  # type: ignore[import-not-found]
        return _amde_v7_native
    except ImportError:
        try:
            from amde.v7.native import get_native_module
            return get_native_module()
        except Exception:
            return None


def _canonicalize_element(v: Any) -> bytes:
    """Deterministically canonicalizes an individual feature element to bytes.

    Guarantees:
    - Canonical Unicode NFC normalization for all string values.
    - Lossless IEEE-754 exact representation for floating-point values via float.hex().
    - Signed zero normalization (-0.0 -> +0.0).
    - Deterministic NaN and infinity canonicalization.
    - Explicit type-prefixing (s:, i:, b:, f:, o:) to preserve type distinctions.
    """
    if v is None or pd.isna(v) or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return b"__AMDE_NAN__"
    elif isinstance(v, (bool, np.bool_)):
        return b"b:1" if v else b"b:0"
    elif isinstance(v, (int, np.integer)):
        return f"i:{int(v)}".encode("utf-8")
    elif isinstance(v, (float, np.floating)):
        vf = float(v)
        # Normalize signed zero (-0.0 -> +0.0)
        if vf == 0.0:
            vf = 0.0
        return f"f:{float.hex(vf)}".encode("utf-8")
    elif isinstance(v, str):
        normalized = unicodedata.normalize("NFC", v)
        return f"s:{normalized}".encode("utf-8")
    else:
        normalized = unicodedata.normalize("NFC", str(v))
        return f"o:{normalized}".encode("utf-8")


def _reject_sparse_matrix(X: Any) -> None:
    """Rejects SciPy sparse matrices explicitly with a clear TypeError."""
    if hasattr(X, "tocsr") or (hasattr(X, "__class__") and "sparse" in getattr(X.__class__, "__module__", "")):
        raise TypeError(
            "AMDE duplicate-aware validation requires dense numpy arrays or pandas DataFrames; "
            "SciPy sparse matrices are not supported."
        )
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            raise TypeError(
                "AMDE duplicate-aware validation requires dense numpy arrays or pandas DataFrames; "
                "SciPy sparse matrices are not supported."
            )
    except ImportError:
        pass


def compute_duplicate_groups(X: Any) -> np.ndarray:
    """Computes deterministic integer group IDs based strictly on feature values.

    Identical feature rows are assigned the exact same group ID.
    Group identity depends ONLY on X and never inspects or uses target labels.

    Parameters
    ----------
    X : array-like or pd.DataFrame of shape (n_samples, n_features)
        Input feature matrix.

    Returns
    -------
    groups : np.ndarray of shape (n_samples,), dtype=np.int64
        Integer group identifiers from 0 to n_groups - 1.
    """
    _reject_sparse_matrix(X)

    if not isinstance(X, pd.DataFrame):
        X = np.asarray(X)

    n_samples = len(X)
    if n_samples == 0:
        return np.empty(0, dtype=np.int64)

    def _compute_numeric_groups(X_mat: np.ndarray) -> np.ndarray:
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(n_samples, 1)
        X_clean = np.where(X_mat == 0.0, 0.0, X_mat)
        contig = np.ascontiguousarray(X_clean, dtype=np.float64)
        if contig.shape[1] > 0:
            native_mod = _get_split_native_mod()
            try:
                fn_f64 = getattr(native_mod, "compute_duplicate_groups_f64", None) if native_mod is not None else None
                if fn_f64 is not None:
                    groups_nat = np.asarray(fn_f64(contig), dtype=np.int64)
                    if groups_nat.shape == (n_samples,):
                        _inc_split_telemetry("rust_f64_calls")
                        return groups_nat
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
                logger.debug("Rust compute_duplicate_groups_f64 fallback: %s", exc)
        raw_bits = contig.view(np.uint64)
        canon_bits = np.where(np.isnan(contig), np.uint64(0x7FF8000000000000), raw_bits)
        canon_bits = np.where(contig == 0.0, np.uint64(0), canon_bits)
        canon_bits = np.ascontiguousarray(canon_bits, dtype=np.uint64)
        row_bytes = canon_bits.shape[1] * canon_bits.itemsize
        flat_mv = memoryview(canon_bits.view(np.uint8).ravel())
        row_hashes = [hashlib.sha256(flat_mv[i * row_bytes : (i + 1) * row_bytes]).digest() for i in range(n_samples)]
        _inc_split_telemetry("python_fallback_calls")
        return _hashes_to_groups(row_hashes)

    def _hashes_to_groups(row_hashes: list[bytes]) -> np.ndarray:
        key_to_group: dict[bytes, int] = {}
        groups_out = np.empty(n_samples, dtype=np.int64)
        for i, h in enumerate(row_hashes):
            gid = key_to_group.get(h)
            if gid is None:
                gid = len(key_to_group)
                key_to_group[h] = gid
            groups_out[i] = gid
        return groups_out

    # 1. High-speed path for contiguous numerical numpy arrays
    if isinstance(X, np.ndarray) and np.issubdtype(X.dtype, np.number):
        return _compute_numeric_groups(np.asarray(X, dtype=np.float64))

    # 2. Path for pandas DataFrames (vectorized per column for both numeric and mixed/categorical DataFrames)
    elif isinstance(X, pd.DataFrame):
        is_all_numeric = all(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) for dtype in X.dtypes)
        if is_all_numeric:
            return _compute_numeric_groups(X.to_numpy(dtype=np.float64, na_value=np.nan))
        else:
            # Vectorized column-wise canonical digest matrix: O(sum(unique_per_col) + N * D)
            n_cols = X.shape[1]
            col_matrix = np.empty((n_samples, n_cols), dtype=np.uint64)
            for j, col_name in enumerate(X.columns):
                ser = X[col_name]
                if pd.api.types.is_numeric_dtype(ser.dtype) and not pd.api.types.is_bool_dtype(ser.dtype):
                    arr = np.ascontiguousarray(ser.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
                    bits = np.where(arr == 0.0, np.uint64(0), arr.view(np.uint64))
                    bits = np.where(np.isnan(arr), np.uint64(0x7FF8000000000000), bits)
                    col_matrix[:, j] = bits
                else:
                    codes, uniques = pd.factorize(ser, sort=False, use_na_sentinel=False)
                    # Canonicalize each unique element only once instead of N times
                    u_hashes = np.empty(len(uniques), dtype=np.uint64)
                    for u_idx, val in enumerate(uniques):
                        d_bytes = hashlib.blake2b(_canonicalize_element(val), digest_size=8).digest()
                        u_hashes[u_idx] = int.from_bytes(d_bytes, "little")
                    col_matrix[:, j] = u_hashes[codes]
            contig_u64 = np.ascontiguousarray(col_matrix, dtype=np.uint64)
            if contig_u64.shape[1] > 0:
                native_mod = _get_split_native_mod()
                try:
                    fn_u64 = getattr(native_mod, "compute_duplicate_groups_u64", None) if native_mod is not None else None
                    if fn_u64 is not None:
                        groups_nat = np.asarray(fn_u64(contig_u64), dtype=np.int64)
                        if groups_nat.shape == (n_samples,):
                            _inc_split_telemetry("rust_u64_calls")
                            return groups_nat
                except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
                    logger.debug("Rust compute_duplicate_groups_u64 fallback: %s", exc)
            row_bytes = contig_u64.shape[1] * contig_u64.itemsize
            flat_mv = memoryview(contig_u64.view(np.uint8).ravel())
            row_hashes = [hashlib.blake2b(flat_mv[i * row_bytes : (i + 1) * row_bytes], digest_size=16).digest() for i in range(n_samples)]
            _inc_split_telemetry("python_fallback_calls")
            return _hashes_to_groups(row_hashes)

    # 3. Fallback path for general sequence / object arrays
    else:
        X_arr = np.asarray(X)
        if np.issubdtype(X_arr.dtype, np.number):
            return _compute_numeric_groups(np.asarray(X_arr, dtype=np.float64))
        else:
            row_hashes = []
            for row in X_arr:
                parts = [_canonicalize_element(v) for v in row]
                row_hashes.append(hashlib.sha256(b"\x00".join(parts)).digest())
            _inc_split_telemetry("python_fallback_calls")
            return _hashes_to_groups(row_hashes)


def duplicate_aware_train_val_split(
    X: Any,
    y: Any,
    val_size: float = 0.20,
    random_state: Optional[int] = 42,
    *,
    stratify: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Partitions X and y into train and validation sets while strictly isolating duplicate groups.

    Guarantees:
    - Zero duplicate feature crossover: train_groups intersect val_groups == empty.
    - Deterministic grouping independent of target labels.
    - Automatic detection and reporting of conflicting-label duplicate groups.
    - Class representation preservation via StratifiedGroupKFold with documented fallback.
    - Explicit failure if all rows are identical or if valid split is impossible.

    Parameters
    ----------
    X : array-like or pd.DataFrame of shape (n_samples, n_features)
        Input features.
    y : array-like of shape (n_samples,)
        Target labels.
    val_size : float, default=0.20
        Target fraction of samples for validation.
    random_state : int, default=42
        Deterministic random seed.

    Returns
    -------
    train_indices : np.ndarray
        Indices allocated to internal training.
    val_indices : np.ndarray
        Indices allocated to internal validation.
    split_info : dict[str, Any]
        Comprehensive audit metadata regarding duplicate groups and split isolation.
    """
    _reject_sparse_matrix(X)

    if not isinstance(X, pd.DataFrame):
        X = np.asarray(X)

    n_samples = len(X)
    if n_samples < 2:
        raise ValueError(f"Cannot perform validation split on dataset with only {n_samples} samples.")

    y_arr = np.asarray(y)
    if len(y_arr) != n_samples:
        raise ValueError(f"Feature count ({n_samples}) does not match label count ({len(y_arr)}).")

    # 1. Compute duplicate groups from features ONLY
    groups = compute_duplicate_groups(X)
    counts = np.bincount(groups)
    n_groups = int(np.count_nonzero(counts))
    unique_groups = np.flatnonzero(counts > 0)

    if n_groups < 2:
        raise ValueError(
            f"Cannot perform duplicate-aware validation split: all {n_samples} samples belong to a single "
            f"identical feature group. Internal validation requires at least 2 distinct feature groups."
        )

    # 2. Detect conflicting-label groups in O(N log N)
    dup_gids = np.flatnonzero(counts > 1)
    group_sizes: dict[int, int] = {}
    conflicting_groups: list[dict[str, Any]] = []
    if len(dup_gids) > 0:
        order = np.argsort(groups, kind="mergesort")
        sorted_groups = groups[order]
        sorted_y = y_arr[order]
        starts = np.searchsorted(sorted_groups, dup_gids, side="left")
        ends = np.searchsorted(sorted_groups, dup_gids, side="right")
        for g, s, e in zip(dup_gids.tolist(), starts.tolist(), ends.tolist()):
            sz = e - s
            group_sizes[g] = sz
            labels_in_group = np.unique(sorted_y[s:e])
            if len(labels_in_group) > 1:
                conflicting_groups.append({
                    "group_id": g,
                    "size": sz,
                    "distinct_labels": labels_in_group.tolist(),
                    "sample_indices": sorted(order[s:e].tolist()),
                })

    effective_seed = int(random_state) if random_state is not None else 42
    n_splits = max(2, int(round(1.0 / max(0.05, min(0.50, val_size)))))

    all_classes = set(np.unique(y_arr)) if stratify else set()
    selected_train: Optional[np.ndarray] = None
    selected_val: Optional[np.ndarray] = None
    strategy_used: str = "none"

    if not stratify:
        try:
            gss = GroupShuffleSplit(n_splits=5, test_size=val_size, random_state=effective_seed)
            for tr_idx, va_idx in gss.split(X, y_arr, groups):
                if len(tr_idx) > 0 and len(va_idx) > 0:
                    selected_train = tr_idx
                    selected_val = va_idx
                    strategy_used = "GroupShuffleSplit"
                    break
        except Exception as exc:
            logger.debug("GroupShuffleSplit non-stratified fallback: %s", exc)
    else:
        # Fast exact path for large singleton-group datasets (> 20k samples with zero duplicates)
        if len(dup_gids) == 0 and n_samples > 20000:
            from sklearn.model_selection import StratifiedShuffleSplit
            try:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=effective_seed)
                for tr_idx, va_idx in sss.split(np.zeros(n_samples), y_arr):
                    if len(tr_idx) > 0 and len(va_idx) > 0 and set(np.unique(y_arr[tr_idx])) == all_classes:
                        selected_train = tr_idx
                        selected_val = va_idx
                        strategy_used = "StratifiedSingletonFastPath"
                        break
            except Exception as exc:
                logger.debug("StratifiedSingletonFastPath fallback: %s", exc)

        # Strategy 1: StratifiedGroupKFold (cap splits at minority class count & unique groups)
        _, class_counts = np.unique(y_arr, return_counts=True)
        min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0
        effective_splits = min(int(n_splits), min_class_count, int(n_groups))
        if selected_train is None and effective_splits >= 2:
            try:
                sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=effective_seed)
                for tr_idx, va_idx in sgkf.split(X, y_arr, groups):
                    if len(tr_idx) > 0 and len(va_idx) > 0:
                        tr_classes = set(np.unique(y_arr[tr_idx]))
                        if tr_classes == all_classes:
                            selected_train = tr_idx
                            selected_val = va_idx
                            strategy_used = "StratifiedGroupKFold"
                            break
            except Exception as exc:
                logger.debug("StratifiedGroupKFold fallback: %s", exc)

        # Strategy 2: GroupShuffleSplit fallback if SGKF failed or could not satisfy class coverage
        if selected_train is None:
            try:
                gss = GroupShuffleSplit(n_splits=10, test_size=val_size, random_state=effective_seed)
                for tr_idx, va_idx in gss.split(X, y_arr, groups):
                    if len(tr_idx) > 0 and len(va_idx) > 0:
                        tr_classes = set(np.unique(y_arr[tr_idx]))
                        if tr_classes == all_classes:
                            selected_train = tr_idx
                            selected_val = va_idx
                            strategy_used = "GroupShuffleSplit"
                            break
            except Exception as exc:
                logger.debug("GroupShuffleSplit fallback: %s", exc)

    # Strategy 3: O(N log N) Greedy group allocation fallback
    if selected_train is None:
        rng = np.random.default_rng(effective_seed)
        shuffled_groups = rng.permutation(unique_groups)
        target_val_samples = int(round(n_samples * val_size))
        sorted_groups = shuffled_groups[np.argsort(-counts[shuffled_groups], kind="stable")]

        val_group_set: set[int] = set()
        val_count = 0
        for g in sorted_groups.tolist():
            g_sz = int(counts[g])
            if val_count + g_sz <= target_val_samples or val_count == 0:
                val_group_set.add(g)
                val_count += g_sz
                if val_count >= target_val_samples and len(val_group_set) < n_groups:
                    break

        if val_group_set:
            val_mask = np.isin(groups, list(val_group_set))
            tr_cand = np.flatnonzero(~val_mask)
            va_cand = np.flatnonzero(val_mask)
            if len(tr_cand) > 0 and len(va_cand) > 0:
                if (not stratify) or (set(np.unique(y_arr[tr_cand])) == all_classes):
                    selected_train = tr_cand
                    selected_val = va_cand
                    strategy_used = "GreedyGroupBalance"

    if selected_train is None or selected_val is None:
        raise ValueError(
            f"Failed to generate valid duplicate-aware partition for {n_samples} samples across {n_groups} groups. "
            f"Unable to allocate training split containing all target classes {all_classes} without splitting duplicate groups."
        )

    # 3. Verify zero group crossover
    train_groups = set(groups[selected_train])
    val_groups = set(groups[selected_val])
    crossover = train_groups & val_groups
    if len(crossover) > 0:
        raise RuntimeError(
            f"CRITICAL DEFECT: Duplicate group crossover detected! {len(crossover)} duplicate groups "
            f"cross the internal train/validation boundary."
        )

    split_info = {
        "n_samples": n_samples,
        "n_groups": n_groups,
        "duplicate_group_count": len(group_sizes),
        "duplicate_samples_count": int(sum(group_sizes.values())),
        "conflicting_label_groups_count": len(conflicting_groups),
        "conflicting_label_groups": conflicting_groups,
        "train_samples_count": len(selected_train),
        "val_samples_count": len(selected_val),
        "train_groups_count": len(train_groups),
        "val_groups_count": len(val_groups),
        "cross_partition_overlap_count": 0,
        "strategy_used": strategy_used,
        "minority_class_count": int(np.unique(y_arr, return_counts=True)[1].min()) if stratify and len(y_arr) > 0 else None,
        "stratification_degraded": bool(stratify and len(y_arr) > 0 and min(int(n_splits), int(np.unique(y_arr, return_counts=True)[1].min()), int(n_groups)) < int(n_splits)),
        "class_distribution_train": {str(c): int(np.sum(y_arr[selected_train] == c)) for c in all_classes} if stratify else {},
        "class_distribution_val": {str(c): int(np.sum(y_arr[selected_val] == c)) for c in all_classes} if stratify else {},
    }

    return selected_train, selected_val, split_info
