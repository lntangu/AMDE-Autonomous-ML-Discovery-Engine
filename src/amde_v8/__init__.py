"""AMDE V8 — Autonomous ML Discovery Engine built atop frozen V7.5 Foundation (`v7.5.0-foundation-freeze`).

Zero eager heavy-ML (`numpy`/`sklearn`/`torch`), LLM, or GPU imports at package import time (`PR-010`).
"""

from __future__ import annotations

__version__ = "8.0.2.dev0"
V7_COMPAT_VERSION = "7.1.1"
V75_BASE_TAG = "v7.5.0-foundation-freeze"
V8_SLICE_STATUS: dict[str, str] = {
    "slice1_discovery_pipeline": "QUALIFIED",
    "slice2_algorithm_discovery": "QUALIFIED",
    "slice3_scientific_research": "QUALIFIED",
    "slice4_advanced_intelligence": "QUALIFIED",
}
