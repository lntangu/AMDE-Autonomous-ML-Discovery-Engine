"""VCFE v3 research spike (Phase D Iteration #2 — dev-only; holdout hard-blocked pre-freeze)."""

from .benchmark import (
    BlindCaseHandleV3,
    DEV_MECHANISMS_V3,
    GENERATOR_VERSION_V3,
    HiddenCaseSpecV3,
    NI_TWIN_PAIRS_V3,
    PUBLIC_BASELINE_FIELDS_V3,
    PUBLIC_INTERVENTION_FIELDS_V3,
    UNIFORM_BUDGET_V3,
    build_vcfe_suite_v3,
    compute_blocked_set_mutual_info,
    validate_suite_v3_dev,
    verify_twin_observational_equivalence,
)
from .calibration import (
    BASELINE_FEATURES_V3,
    CALIBRATION_SEEDS_V3,
    CALIBRATION_VERSION_V3,
    EVALUATION_SEEDS_V3,
    CalibratedModelV3,
    fit_calibrated_model_v3,
)
from .engine import (
    ALL_METHODS_V3,
    CALIBRATED_METHODS_V3,
    VcfeV3Certificate,
    run_vcfe_v3_method,
)
from .eval import (
    evaluate_vcfe_v3_dev,
    evaluate_vcfe_v3_lomo,
    summarize_certificate_outcomes,
)

__all__ = [
    "ALL_METHODS_V3",
    "BASELINE_FEATURES_V3",
    "BlindCaseHandleV3",
    "CALIBRATED_METHODS_V3",
    "CALIBRATION_SEEDS_V3",
    "CALIBRATION_VERSION_V3",
    "CalibratedModelV3",
    "DEV_MECHANISMS_V3",
    "EVALUATION_SEEDS_V3",
    "GENERATOR_VERSION_V3",
    "HiddenCaseSpecV3",
    "NI_TWIN_PAIRS_V3",
    "PUBLIC_BASELINE_FIELDS_V3",
    "PUBLIC_INTERVENTION_FIELDS_V3",
    "UNIFORM_BUDGET_V3",
    "VcfeV3Certificate",
    "build_vcfe_suite_v3",
    "compute_blocked_set_mutual_info",
    "evaluate_vcfe_v3_dev",
    "evaluate_vcfe_v3_lomo",
    "fit_calibrated_model_v3",
    "run_vcfe_v3_method",
    "summarize_certificate_outcomes",
    "validate_suite_v3_dev",
    "verify_twin_observational_equivalence",
]
