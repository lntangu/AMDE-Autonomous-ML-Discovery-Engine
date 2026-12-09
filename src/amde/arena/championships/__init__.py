"""Championship execution engines (AutoML, Discovery, and Novelty & Generalization)."""

from .automl import AutoMLChampionshipConfig, run_automl_championship
from .discovery import DiscoveryChampionshipConfig, run_discovery_championship
from .novelty import (
    NoveltyChampionshipConfig,
    reproduce_candidate_artifact,
    run_novelty_championship,
)

__all__ = [
    "AutoMLChampionshipConfig",
    "DiscoveryChampionshipConfig",
    "NoveltyChampionshipConfig",
    "reproduce_candidate_artifact",
    "run_automl_championship",
    "run_discovery_championship",
    "run_novelty_championship",
]
