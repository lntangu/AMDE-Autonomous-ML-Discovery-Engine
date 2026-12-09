"""AMDE 7.0 Experimental Hardware-Adaptive Native Runtime & Discovery Package.

Strictly CUDA-free. Uses PEP 562 lazy attribute loading so `import amde.v7`
avoids importing heavyweight scientific/sklearn packages until requested.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "7.0.0.dev0"

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "AMDEComputeRuntime": ("amde.v7.runtime", "AMDEComputeRuntime"),
    "AcrDecision": ("amde.v7.runtime", "AcrDecision"),
    "AcrDevice": ("amde.v7.runtime", "AcrDevice"),
    "AcrWorkload": ("amde.v7.runtime", "AcrWorkload"),
    "AMDEV7DiscoveryEngine": ("amde.v7.discovery", "AMDEV7DiscoveryEngine"),
    "V7DiscoveryConfig": ("amde.v7.discovery", "V7DiscoveryConfig"),
    "NATIVE_AVAILABLE": ("amde.v7.native", "NATIVE_AVAILABLE"),
    "get_native_runtime_info": ("amde.v7.native", "get_native_runtime_info"),
    "native_algir_step": ("amde.v7.native", "native_algir_step"),
    "native_behavioral_probe": ("amde.v7.native", "native_behavioral_probe"),
    "native_egraph_canonicalize": ("amde.v7.native", "native_egraph_canonicalize"),
    "native_eval_task_suite": ("amde.v7.native", "native_eval_task_suite"),
    "native_eval_batch": ("amde.v7.native", "native_eval_batch"),
}

__all__ = sorted(_LAZY_ATTRS.keys()) + ["__version__"]


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module 'amde.v7' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
