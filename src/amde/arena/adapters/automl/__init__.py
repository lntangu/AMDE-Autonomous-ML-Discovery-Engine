"""AutoML Championship adapters."""

from __future__ import annotations

from .base import AutoMLAdapter, AutoMLFitResult
from .builtin import (
    AMDEv5ClassifierAdapter,
    AutoGluonTabularAdapter,
    FLAMLAutoMLAdapter,
    H2OAutoMLAdapter,
    ModelOnlyAdapter,
    OptionalExternalAutoMLAdapter,
    TPOTAutoMLAdapter,
    TabPFNAdapter,
    build_automl_adapter,
)

__all__ = [
    "AMDEv5ClassifierAdapter",
    "AutoGluonTabularAdapter",
    "AutoMLAdapter",
    "AutoMLFitResult",
    "FLAMLAutoMLAdapter",
    "H2OAutoMLAdapter",
    "ModelOnlyAdapter",
    "OptionalExternalAutoMLAdapter",
    "TPOTAutoMLAdapter",
    "TabPFNAdapter",
    "build_automl_adapter",
]
