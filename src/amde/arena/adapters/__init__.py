"""Adapters bridging AMDE v5, AMDE v6, external frameworks, and algorithm artifacts."""

from __future__ import annotations

from .artifacts import CandidateArtifact
from .automl import AutoMLFitResult, build_automl_adapter
from .discovery import DiscoveryRunResult, DiscoveryTask, LLMCostRecord, build_discovery_adapter

__all__ = [
    "AutoMLFitResult",
    "CandidateArtifact",
    "DiscoveryRunResult",
    "DiscoveryTask",
    "LLMCostRecord",
    "build_automl_adapter",
    "build_discovery_adapter",
]
