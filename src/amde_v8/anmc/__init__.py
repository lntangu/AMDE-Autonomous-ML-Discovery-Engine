"""AMDE V8 Native Model Core (ANMC) — stdlib-first lazy facade.

Hard import invariants:
- Zero eager heavy-ML imports (`numpy`, `sklearn`, `scipy`, `torch`, `lightgbm`,
  `onnxruntime`, `transformers`).
- Zero direct `amde.aim_ultra.*` imports in core or `CLASSIC` contexts. The
  optional `amde_v8.anmc.amf_bridge` module loads AMF lazily only when an
  explicit `aim` or `full` edition requests it.
- `AMDE_ANMC_DISABLE=1` disables all specialist routing cleanly, reverting to
  deterministic native AMDE V8 execution.
"""

from __future__ import annotations

import os
from typing import Any

ANMC_VERSION = "1.0.0"
ANMC_DISABLE_ENV = "AMDE_ANMC_DISABLE"


def is_anmc_disabled() -> bool:
    """Return True when the owner/operator kill switch `AMDE_ANMC_DISABLE` is active."""
    return os.environ.get(ANMC_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def __getattr__(name: str) -> Any:
    if name in ("ANMCRegistry", "safe_extract_zip"):
        from amde_v8.anmc import registry

        return getattr(registry, name)
    if name == "ANMCContextBus":
        from amde_v8.anmc.context_bus import ANMCContextBus

        return ANMCContextBus
    if name == "ANMCSessionPool":
        from amde_v8.anmc.runtime import ANMCSessionPool

        return ANMCSessionPool
    if name in ("IntelligenceRouter", "RouterPolicy", "SpecialistRouteDecision"):
        from amde_v8.anmc import router

        return getattr(router, name)
    if name in ("ANMCMetaController", "ANMCRunTrace"):
        from amde_v8.anmc import controller

        return getattr(controller, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ANMCContextBus",
    "ANMCMetaController",
    "ANMCRegistry",
    "ANMCRunTrace",
    "ANMCSessionPool",
    "ANMC_DISABLE_ENV",
    "ANMC_VERSION",
    "IntelligenceRouter",
    "RouterPolicy",
    "SpecialistRouteDecision",
    "is_anmc_disabled",
    "safe_extract_zip",
]
