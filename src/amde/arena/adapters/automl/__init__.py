"""AutoML Championship adapters."""

from __future__ import annotations

from .base import AutoMLAdapter, AutoMLFitResult
from .builtin import (
    AMDEv5ClassifierAdapter,
    FLAMLAutoMLAdapter,
    ModelOnlyAdapter,
    OptionalExternalAutoMLAdapter,
    build_automl_adapter,
)

__all__ = [
    "AMDEv5ClassifierAdapter",
    "AutoMLAdapter",
    "AutoMLFitResult",
    "FLAMLAutoMLAdapter",
    "ModelOnlyAdapter",
    "OptionalExternalAutoMLAdapter",
    "build_automl_adapter",
]
