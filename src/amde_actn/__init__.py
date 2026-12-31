"""AMDE Community Testing Network (ACTN) — Lightweight local-first testing runner.

ACTN is strictly optional and decoupled from AMDE Core. Importing `amde_actn`
loads zero heavy ML libraries (`numpy`, `scipy`, `sklearn`, `torch`, `lightgbm`),
performs zero network calls, and writes zero files.
"""

from __future__ import annotations

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0.0"
BENCHMARK_SUITE_VERSION = "1.0.0"

__all__ = [
    "BENCHMARK_SUITE_VERSION",
    "SCHEMA_VERSION",
    "__version__",
]
