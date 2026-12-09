"""Discovery Championship adapters."""

from __future__ import annotations

from .base import DiscoveryRunResult, DiscoverySystemAdapter, DiscoveryTask, LLMCostRecord
from .builtin import (
    AMDEV6EngineAdapter,
    BuiltinBaselineDiscoveryAdapter,
    ExternalDiscoveryStubAdapter,
    OptunaTPEDiscoveryAdapter,
    build_discovery_adapter,
)

__all__ = [
    "AMDEV6EngineAdapter",
    "BuiltinBaselineDiscoveryAdapter",
    "DiscoveryRunResult",
    "DiscoverySystemAdapter",
    "DiscoveryTask",
    "ExternalDiscoveryStubAdapter",
    "LLMCostRecord",
    "OptunaTPEDiscoveryAdapter",
    "build_discovery_adapter",
]
