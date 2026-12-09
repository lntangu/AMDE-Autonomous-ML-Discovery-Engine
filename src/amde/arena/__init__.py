"""AMDE Championship Arena — Reproducible competition platform for AutoML, Discovery, and Novelty."""

from .config import ArenaConfigError, ArenaRunConfig, load_structured_file
from .manifests import build_doctor_report
from .protocol import (
    ARENA_PROTOCOL_VERSION,
    CHAMPIONSHIP_SPECS,
    BudgetProtocol,
    ChampionshipType,
    DiscoveryCategory,
    EntrantCategory,
    EntrantStatus,
    HardwareTrack,
    NoveltyClass,
    RunOfficiality,
    TrackScope,
)
from .registry import AUDIT_DATE, EntrantRegistry, EntrantSpec

__all__ = [
    "ARENA_PROTOCOL_VERSION",
    "AUDIT_DATE",
    "CHAMPIONSHIP_SPECS",
    "ArenaConfigError",
    "ArenaRunConfig",
    "BudgetProtocol",
    "ChampionshipType",
    "DiscoveryCategory",
    "EntrantCategory",
    "EntrantRegistry",
    "EntrantSpec",
    "EntrantStatus",
    "HardwareTrack",
    "NoveltyClass",
    "RunOfficiality",
    "TrackScope",
    "build_doctor_report",
    "load_structured_file",
]
