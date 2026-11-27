"""Deterministic Duplicate-Aware Validation Splitting for AMDE AutoML.

Provides:
- compute_duplicate_groups: Group identity constructor based strictly on canonicalized feature rows (independent of target labels).
- duplicate_aware_train_val_split: Group-preserving stratified train/validation splitter guaranteeing zero duplicate feature crossover.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional, Sequence, Union
import unicodedata
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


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
    # Explicit rejection of SciPy sparse matrices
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

    # Explicit rejection of SciPy sparse matrices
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

    n_samples = len(X)
    if n_samples == 0:
        return np.empty(0, dtype=np.int64)

    # 1. High-speed path for contiguous numerical numpy arrays
    if isinstance(X, np.ndarray) and np.issubdtype(X.dtype, np.number):
        X_mat = np.asarray(X, dtype=np.float64)
        # Normalize signed zeros (-0.0 -> +0.0)
        X_clean = np.where(X_mat == 0.0, 0.0, X_mat)
        nan_mask = np.isnan(X_clean)
        if nan_mask.any():
            # Replace all NaNs with a deterministic bitwise float sentinel
            X_clean = np.where(nan_mask, 1.23456789012345e300, X_clean)
        row_hashes = [hashlib.sha256(np.ascontiguousarray(r).tobytes()).digest() for r in X_clean]

    # 2. Path for pandas DataFrames
    elif isinstance(X, pd.DataFrame):
        is_all_numeric = all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes)
        if is_all_numeric:
            X_mat = X.to_numpy(dtype=np.float64)
            X_clean = np.where(X_mat == 0.0, 0.0, X_mat)
            nan_mask = np.isnan(X_clean)
            if nan_mask.any():
                X_clean = np.where(nan_mask, 1.23456789012345e300, X_clean)
            row_hashes = [hashlib.sha256(np.ascontiguousarray(r).tobytes()).digest() for r in X_clean]
        else:
            row_hashes = []
            for row in X.itertuples(index=False, name=None):
                parts = [_canonicalize_element(v) for v in row]
                row_hashes.append(hashlib.sha256(b"\x00".join(parts)).digest())

    # 3. Fallback path for general sequence / object arrays
    else:
        X_arr = np.asarray(X)
        if np.issubdtype(X_arr.dtype, np.number):
            X_mat = np.asarray(X_arr, dtype=np.float64)
            X_clean = np.where(X_mat == 0.0, 0.0, X_mat)
            nan_mask = np.isnan(X_clean)
            if nan_mask.any():
                X_clean = np.where(nan_mask, 1.23456789012345e300, X_clean)
            row_hashes = [hashlib.sha256(np.ascontiguousarray(r).tobytes()).digest() for r in X_clean]
        else:
            row_hashes = []
            for row in X_arr:
                parts = [_canonicalize_element(v) for v in row]
                row_hashes.append(hashlib.sha256(b"\x00".join(parts)).digest())

    key_to_group: dict[bytes, int] = {}
    groups = np.empty(n_samples, dtype=np.int64)
    for i, h in enumerate(row_hashes):
        if h not in key_to_group:
            key_to_group[h] = len(key_to_group)
        groups[i] = key_to_group[h]

    return groups


def duplicate_aware_train_val_split(
    X: Any,
    y: Any,
    val_size: float = 0.20,
    random_state: Optional[int] = 42,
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
    # Explicit rejection of SciPy sparse matrices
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

    n_samples = len(X)
    if n_samples < 2:
        raise ValueError(f"Cannot perform validation split on dataset with only {n_samples} samples.")

    y_arr = np.asarray(y)
    if len(y_arr) != n_samples:
        raise ValueError(f"Feature count ({n_samples}) does not match label count ({len(y_arr)}).")

    # 1. Compute duplicate groups from features ONLY
    groups = compute_duplicate_groups(X)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    if n_groups < 2:
        raise ValueError(
            f"Cannot perform duplicate-aware validation split: all {n_samples} samples belong to a single "
            f"identical feature group. Internal validation requires at least 2 distinct feature groups."
        )

    # 2. Detect conflicting-label groups
    group_sizes: dict[int, int] = {}
    conflicting_groups: list[dict[str, Any]] = []
    for g in unique_groups:
        mask = (groups == g)
        sz = int(np.sum(mask))
        if sz > 1:
            group_sizes[int(g)] = sz
            labels_in_group = np.unique(y_arr[mask])
            if len(labels_in_group) > 1:
                conflicting_groups.append({
                    "group_id": int(g),
                    "size": sz,
                    "distinct_labels": labels_in_group.tolist(),
                    "sample_indices": np.where(mask)[0].tolist(),
                })

    effective_seed = int(random_state) if random_state is not None else 42
    n_splits = max(2, int(round(1.0 / max(0.05, min(0.50, val_size)))))

    all_classes = set(np.unique(y_arr))
    selected_train: Optional[np.ndarray] = None
    selected_val: Optional[np.ndarray] = None
    strategy_used: str = "none"

    # Strategy 1: StratifiedGroupKFold
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
        for tr_idx, va_idx in sgkf.split(X, y_arr, groups):
            if len(tr_idx) > 0 and len(va_idx) > 0:
                tr_classes = set(np.unique(y_arr[tr_idx]))
                if tr_classes == all_classes:
                    selected_train = tr_idx
                    selected_val = va_idx
                    strategy_used = "StratifiedGroupKFold"
                    break
    except Exception:
        pass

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
        except Exception:
            pass

    # Strategy 3: Greedy class-balanced group allocation fallback
    if selected_train is None:
        rng = np.random.default_rng(effective_seed)
        shuffled_groups = rng.permutation(unique_groups)
        
        target_val_samples = int(round(n_samples * val_size))
        val_group_set = set()
        val_count = 0
        
        # Sort groups by size descending for smoother bin-packing
        group_to_indices = {g: np.where(groups == g)[0] for g in shuffled_groups}
        sorted_groups = sorted(shuffled_groups, key=lambda g: len(group_to_indices[g]), reverse=True)
        
        for g in sorted_groups:
            g_indices = group_to_indices[g]
            if val_count + len(g_indices) <= target_val_samples or val_count == 0:
                val_group_set.add(g)
                val_count += len(g_indices)
                if val_count >= target_val_samples and len(val_group_set) < n_groups:
                    break
                    
        train_indices_list = [i for i in range(n_samples) if groups[i] not in val_group_set]
        val_indices_list = [i for i in range(n_samples) if groups[i] in val_group_set]
        
        if len(train_indices_list) > 0 and len(val_indices_list) > 0:
            tr_classes = set(np.unique(y_arr[train_indices_list]))
            if tr_classes == all_classes:
                selected_train = np.array(train_indices_list, dtype=np.int64)
                selected_val = np.array(val_indices_list, dtype=np.int64)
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
        "class_distribution_train": {str(c): int(np.sum(y_arr[selected_train] == c)) for c in all_classes},
        "class_distribution_val": {str(c): int(np.sum(y_arr[selected_val] == c)) for c in all_classes},
    }

    return selected_train, selected_val, split_info
