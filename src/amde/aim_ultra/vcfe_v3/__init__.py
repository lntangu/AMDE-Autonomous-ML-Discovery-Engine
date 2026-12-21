"""VCFE v3 research spike (Phase D — dev-only exploratory slice; holdout hard-blocked pre-freeze)."""

from .benchmark import (
    BlindCaseHandleV3,
    DEV_MECHANISMS_V3,
    HiddenCaseSpecV3,
    UNIFORM_BUDGET_V3,
    build_vcfe_suite_v3,
    validate_suite_v3_dev,
)
from .engine import (
    ALL_METHODS_V3,
    VcfeV3Certificate,
    run_vcfe_v3_method,
)
from .eval import evaluate_vcfe_v3_dev

__all__ = [
    "ALL_METHODS_V3",
    "BlindCaseHandleV3",
    "DEV_MECHANISMS_V3",
    "HiddenCaseSpecV3",
    "UNIFORM_BUDGET_V3",
    "VcfeV3Certificate",
    "build_vcfe_suite_v3",
    "evaluate_vcfe_v3_dev",
    "run_vcfe_v3_method",
    "validate_suite_v3_dev",
]
