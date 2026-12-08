"""Dataset registry, provenance, splitting, and leakage auditing for AMDE Championship Arena."""

from __future__ import annotations

from .leakage_audit import LeakageAuditResult, audit_split_leakage
from .provenance import DatasetProvenance, build_dataset_provenance, compute_array_sha256
from .registry import ArenaDataset, build_pinned_external_suite_specs, build_smoke_automl_suite, load_openml_task_dataset
from .splits import ArenaSplit, build_disjoint_split
from .staging import OFFICIAL_AUTOML_QUAL_SUITE, StagedTaskSpec, load_staged_datasets, stage_qualification_datasets

__all__ = [
    "ArenaDataset",
    "ArenaSplit",
    "DatasetProvenance",
    "LeakageAuditResult",
    "OFFICIAL_AUTOML_QUAL_SUITE",
    "StagedTaskSpec",
    "audit_split_leakage",
    "build_dataset_provenance",
    "build_disjoint_split",
    "build_pinned_external_suite_specs",
    "build_smoke_automl_suite",
    "compute_array_sha256",
    "load_openml_task_dataset",
    "load_staged_datasets",
    "stage_qualification_datasets",
]
