"""Leak-free IID, grouped, temporal, and nested validation splits for Arena datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split

from amde.validation.split import compute_duplicate_groups


@dataclass(frozen=True)
class ArenaSplit:
    """Disjoint train / validation / test index partitions with split provenance."""

    split_kind: str
    seed: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    groups: Optional[np.ndarray] = None
    timestamps: Optional[np.ndarray] = None


def build_disjoint_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    task_type: str,
    split_kind: str = "iid",
    seed: int = 11,
    groups: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> ArenaSplit:
    """Create strict disjoint train/val/test partitions without duplicate or temporal leakage."""
    n = len(X)
    if n < 12:
        raise ValueError(f"Dataset too small ({n} rows) for 3-way train/val/test split.")
    all_idx = np.arange(n, dtype=np.int64)

    if split_kind == "temporal":
        order = np.argsort(timestamps, kind="mergesort") if timestamps is not None else all_idx
        n_test = max(2, int(round(n * test_fraction)))
        n_val = max(2, int(round(n * val_fraction)))
        n_train = n - n_val - n_test
        if n_train < 4:
            raise ValueError("Insufficient samples for forward-time temporal split.")
        return ArenaSplit(
            split_kind="temporal",
            seed=seed,
            train_idx=order[:n_train],
            val_idx=order[n_train : n_train + n_val],
            test_idx=order[n_train + n_val :],
            groups=groups,
            timestamps=timestamps,
        )

    eff_groups = groups if groups is not None else compute_duplicate_groups(X)
    unique_g = np.unique(eff_groups)
    if split_kind == "grouped" or len(unique_g) < n:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        trval_pos, test_pos = next(gss_test.split(X, y, groups=eff_groups))
        gss_val = GroupShuffleSplit(
            n_splits=1,
            test_size=val_fraction / max(0.05, 1.0 - test_fraction),
            random_state=seed + 1,
        )
        tr_rel, val_rel = next(gss_val.split(X[trval_pos], y[trval_pos], groups=eff_groups[trval_pos]))
        return ArenaSplit(
            split_kind="grouped" if groups is not None else f"{split_kind}_dedup",
            seed=seed,
            train_idx=trval_pos[tr_rel],
            val_idx=trval_pos[val_rel],
            test_idx=test_pos,
            groups=eff_groups,
            timestamps=timestamps,
        )

    is_clf = task_type in ("binary", "multiclass")
    if is_clf:
        sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        trval_idx, test_idx = next(sss_test.split(X, y))
        sss_val = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_fraction / max(0.05, 1.0 - test_fraction),
            random_state=seed + 1,
        )
        tr_rel, val_rel = next(sss_val.split(X[trval_idx], y[trval_idx]))
        train_idx = trval_idx[tr_rel]
        val_idx = trval_idx[val_rel]
    else:
        trval_idx, test_idx = train_test_split(all_idx, test_size=test_fraction, random_state=seed)
        train_idx, val_idx = train_test_split(
            trval_idx,
            test_size=val_fraction / max(0.05, 1.0 - test_fraction),
            random_state=seed + 1,
        )
    return ArenaSplit(
        split_kind=split_kind,
        seed=seed,
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        groups=eff_groups,
        timestamps=timestamps,
    )
