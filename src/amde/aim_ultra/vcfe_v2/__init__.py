"""VCFE v2 — Subset Bayesian GDE + Adaptive Greedy EIG + Proper Scoring + Offline Replay."""

from __future__ import annotations

from .benchmark import (
    BlindCaseHandleV2,
    DEV_FAMILIES_V2,
    HOLDOUT_FAMILIES_V2,
    HiddenCaseSpecV2,
    MULTI_CAUSE_ROTATION_V2,
    UNIFORM_BUDGET_V2,
    build_vcfe_suite_v2,
    suite_manifest_sha256_v2,
)
from .engine import (
    ALL_METHODS_V2,
    HOLDOUT_METHODS_V2,
    HYPOTHESIS_KEYS,
    VcfeV2Certificate,
    replay_vcfe_v2_from_store,
    replay_vcfe_v2_live,
    run_vcfe_v2_method,
)
from .eval import evaluate_vcfe_v2_benchmark
from .oracle import OracleValidationResultV2, validate_case_v2, validate_suite_v2

__all__ = [
    "ALL_METHODS_V2",
    "HOLDOUT_METHODS_V2",
    "BlindCaseHandleV2",
    "DEV_FAMILIES_V2",
    "HOLDOUT_FAMILIES_V2",
    "HYPOTHESIS_KEYS",
    "HiddenCaseSpecV2",
    "MULTI_CAUSE_ROTATION_V2",
    "OracleValidationResultV2",
    "UNIFORM_BUDGET_V2",
    "VcfeV2Certificate",
    "build_vcfe_suite_v2",
    "evaluate_vcfe_v2_benchmark",
    "replay_vcfe_v2_from_store",
    "replay_vcfe_v2_live",
    "run_vcfe_v2_method",
    "suite_manifest_sha256_v2",
    "validate_case_v2",
    "validate_suite_v2",
]
