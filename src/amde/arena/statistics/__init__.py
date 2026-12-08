"""Statistical rigor primitives for AMDE Championship Arena."""

from __future__ import annotations

from .bootstrap import clustered_bootstrap_mean_ci
from .multiple_comparisons import adjust_holm
from .paired_tests import paired_cluster_comparison
from .report import build_statistical_audit

__all__ = [
    "adjust_holm",
    "build_statistical_audit",
    "clustered_bootstrap_mean_ci",
    "paired_cluster_comparison",
]
