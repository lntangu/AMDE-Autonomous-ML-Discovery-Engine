"""VCFE (Verified Capability Frontier Engine) — minimal real causal-diagnosis MVI."""

from __future__ import annotations

from .benchmark import (
    ALL_INTERVENTIONS,
    BlindCaseHandle,
    CANONICAL_CAUSES,
    DEV_FAMILIES,
    HOLDOUT_FAMILIES,
    INTERVENTION_COSTS,
    build_vcfe_suite,
)
from .engine import (
    ALL_METHODS,
    VcfeDiagnosticCertificate,
    replay_vcfe_certificate,
    run_vcfe_method,
)
from .eval import evaluate_vcfe_benchmark
from .oracle import OracleValidationResult, validate_case_independently, validate_suite_independently

__all__ = [
    "ALL_INTERVENTIONS",
    "ALL_METHODS",
    "BlindCaseHandle",
    "CANONICAL_CAUSES",
    "DEV_FAMILIES",
    "HOLDOUT_FAMILIES",
    "INTERVENTION_COSTS",
    "OracleValidationResult",
    "VcfeDiagnosticCertificate",
    "build_vcfe_suite",
    "evaluate_vcfe_benchmark",
    "replay_vcfe_certificate",
    "run_vcfe_method",
    "validate_case_independently",
    "validate_suite_independently",
]
