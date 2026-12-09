"""Zero-leakage audit checks over train/val/test partitions and feature hashes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from amde.validation.split import compute_duplicate_groups
from .splits import ArenaSplit


@dataclass
class LeakageAuditResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "metrics": dict(self.metrics),
        }


def audit_split_leakage(X: np.ndarray, split: ArenaSplit) -> LeakageAuditResult:
    """Detect index overlap, duplicate feature leakage, group crossover, or temporal reversal."""
    violations: list[str] = []

    tr_set = set(int(i) for i in split.train_idx)
    va_set = set(int(i) for i in split.val_idx)
    te_set = set(int(i) for i in split.test_idx)

    tv_overlap = tr_set & va_set
    tt_overlap = tr_set & te_set
    vt_overlap = va_set & te_set
    if tv_overlap:
        violations.append(f"Train/validation index overlap: {len(tv_overlap)} rows")
    if tt_overlap:
        violations.append(f"Train/test index overlap: {len(tt_overlap)} rows")
    if vt_overlap:
        violations.append(f"Validation/test index overlap: {len(vt_overlap)} rows")

    dup_groups = compute_duplicate_groups(X)
    tr_dups = set(int(dup_groups[i]) for i in split.train_idx)
    va_dups = set(int(dup_groups[i]) for i in split.val_idx)
    te_dups = set(int(dup_groups[i]) for i in split.test_idx)

    if tr_dups & te_dups:
        violations.append(f"Duplicate feature leakage between train and test: {len(tr_dups & te_dups)} groups")
    if va_dups & te_dups:
        violations.append(f"Duplicate feature leakage between val and test: {len(va_dups & te_dups)} groups")

    if split.groups is not None:
        g_tr = set(int(split.groups[i]) for i in split.train_idx)
        g_va = set(int(split.groups[i]) for i in split.val_idx)
        g_te = set(int(split.groups[i]) for i in split.test_idx)
        if g_tr & g_te or g_va & g_te:
            violations.append("Explicit grouping key crossed into test partition.")

    if split.split_kind == "temporal" and split.timestamps is not None:
        max_tr_t = float(np.max(split.timestamps[split.train_idx]))
        min_va_t = float(np.min(split.timestamps[split.val_idx]))
        max_va_t = float(np.max(split.timestamps[split.val_idx]))
        min_te_t = float(np.min(split.timestamps[split.test_idx]))
        if max_tr_t > min_va_t or max_va_t > min_te_t:
            violations.append(
                f"Temporal ordering violated: max_train={max_tr_t}, min_val={min_va_t}, max_val={max_va_t}, min_test={min_te_t}"
            )

    return LeakageAuditResult(
        passed=len(violations) == 0,
        violations=violations,
        metrics={
            "n_train": len(split.train_idx),
            "n_val": len(split.val_idx),
            "n_test": len(split.test_idx),
            "split_kind": split.split_kind,
        },
    )
