"""AMDE 7.0.0a1: Reproducible Tabular AutoML & Autonomous Method Discovery Engine.

Author: LNTA <dutubelnta@gmail.com>
Role: Architect & Lead Maintainer
Principal ML Systems Architecture for Evidence-Guided Discovery.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "7.0.0a1"
__author__ = "LNTA"
__email__ = "dutubelnta@gmail.com"
__role__ = "Architect & Lead Maintainer"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EvaluationCache": ("amde.archive.cache", "EvaluationCache"),
    "CandidateDeduplicator": ("amde.archive.dedup", "CandidateDeduplicator"),
    "EliteArchive": ("amde.archive.elite", "EliteArchive"),
    "ParetoArchive": ("amde.archive.pareto", "ParetoArchive"),
    "RandomController": ("amde.controller.baselines", "RandomController"),
    "UniformController": ("amde.controller.baselines", "UniformController"),
    "EGADAController": ("amde.controller.egada", "EGADAController"),
    "Candidate": ("amde.core.contracts", "Candidate"),
    "ControllerDecision": ("amde.core.contracts", "ControllerDecision"),
    "EvaluationCacheKey": ("amde.core.contracts", "EvaluationCacheKey"),
    "EvaluationRequest": ("amde.core.contracts", "EvaluationRequest"),
    "EvaluationResult": ("amde.core.contracts", "EvaluationResult"),
    "ExperimentEvent": ("amde.core.contracts", "ExperimentEvent"),
    "ExperimentSpec": ("amde.core.contracts", "ExperimentSpec"),
    "FidelityLevel": ("amde.core.contracts", "FidelityLevel"),
    "ResourceBudget": ("amde.core.contracts", "ResourceBudget"),
    "RunManifest": ("amde.core.contracts", "RunManifest"),
    "AMDEError": ("amde.core.errors", "AMDEError"),
    "EvaluationError": ("amde.core.errors", "EvaluationError"),
    "EvaluationTimeoutError": ("amde.core.errors", "EvaluationTimeoutError"),
    "IncompatibleCacheError": ("amde.core.errors", "IncompatibleCacheError"),
    "LedgerError": ("amde.core.errors", "LedgerError"),
    "ResourceExhaustedError": ("amde.core.errors", "ResourceExhaustedError"),
    "SearchSpaceError": ("amde.core.errors", "SearchSpaceError"),
    "ValidationError": ("amde.core.errors", "ValidationError"),
    "canonical_json": ("amde.core.identity", "canonical_json"),
    "compute_candidate_hash": ("amde.core.identity", "compute_candidate_hash"),
    "compute_data_split_hash": ("amde.core.identity", "compute_data_split_hash"),
    "make_evaluation_cache_key": ("amde.core.identity", "make_evaluation_cache_key"),
    "AMDE4Engine": ("amde.engine", "AMDE4Engine"),
    "StandardEvaluationPipeline": ("amde.evaluation.pipeline", "StandardEvaluationPipeline"),
    "SealedHoldoutTest": ("amde.evaluation.sealed", "SealedHoldoutTest"),
    "create_sealed_holdout": ("amde.evaluation.sealed", "create_sealed_holdout"),
    "DelayedPruningPolicy": ("amde.fidelity.policy", "DelayedPruningPolicy"),
    "FidelityPolicy": ("amde.fidelity.policy", "FidelityPolicy"),
    "FullFidelityPolicy": ("amde.fidelity.policy", "FullFidelityPolicy"),
    "HardwareProfile": ("amde.hardware.profile", "HardwareProfile"),
    "EventLedger": ("amde.ledger.event_ledger", "EventLedger"),
    "BooleanParameter": ("amde.space.parameter", "BooleanParameter"),
    "CategoricalParameter": ("amde.space.parameter", "CategoricalParameter"),
    "ContinuousParameter": ("amde.space.parameter", "ContinuousParameter"),
    "IntegerParameter": ("amde.space.parameter", "IntegerParameter"),
    "Parameter": ("amde.space.parameter", "Parameter"),
    "SearchSpace": ("amde.space.search_space", "SearchSpace"),
    "EvolutionaryStrategy": ("amde.strategy.evolutionary", "EvolutionaryStrategy"),
    "LocalRefinementStrategy": ("amde.strategy.local_refinement", "LocalRefinementStrategy"),
    "StrategyPortfolio": ("amde.strategy.portfolio", "StrategyPortfolio"),
    "RandomSearchStrategy": ("amde.strategy.random_search", "RandomSearchStrategy"),
    "TPEStrategy": ("amde.strategy.tpe", "TPEStrategy"),
    "AMDEClassifier": ("amde.wrapper", "AMDEClassifier"),
    "AMDERegressor": ("amde.wrapper", "AMDERegressor"),
    "DynamicStackingEnsemble": ("amde.wrapper", "DynamicStackingEnsemble"),
    "DynamicStackingRegressor": ("amde.wrapper", "DynamicStackingRegressor"),
}

if TYPE_CHECKING:
    from amde.archive.cache import EvaluationCache
    from amde.archive.dedup import CandidateDeduplicator
    from amde.archive.elite import EliteArchive
    from amde.archive.pareto import ParetoArchive
    from amde.controller.baselines import RandomController, UniformController
    from amde.controller.egada import EGADAController
    from amde.core.contracts import (
        Candidate,
        ControllerDecision,
        EvaluationCacheKey,
        EvaluationRequest,
        EvaluationResult,
        ExperimentEvent,
        ExperimentSpec,
        FidelityLevel,
        ResourceBudget,
        RunManifest,
    )
    from amde.core.errors import (
        AMDEError,
        EvaluationError,
        EvaluationTimeoutError,
        IncompatibleCacheError,
        LedgerError,
        ResourceExhaustedError,
        SearchSpaceError,
        ValidationError,
    )
    from amde.core.identity import (
        canonical_json,
        compute_candidate_hash,
        compute_data_split_hash,
        make_evaluation_cache_key,
    )
    from amde.engine import AMDE4Engine
    from amde.evaluation.pipeline import StandardEvaluationPipeline
    from amde.evaluation.sealed import SealedHoldoutTest, create_sealed_holdout
    from amde.fidelity.policy import DelayedPruningPolicy, FidelityPolicy, FullFidelityPolicy
    from amde.hardware.profile import HardwareProfile
    from amde.ledger.event_ledger import EventLedger
    from amde.space.parameter import (
        BooleanParameter,
        CategoricalParameter,
        ContinuousParameter,
        IntegerParameter,
        Parameter,
    )
    from amde.space.search_space import SearchSpace
    from amde.strategy.evolutionary import EvolutionaryStrategy
    from amde.strategy.local_refinement import LocalRefinementStrategy
    from amde.strategy.portfolio import StrategyPortfolio
    from amde.strategy.random_search import RandomSearchStrategy
    from amde.strategy.tpe import TPEStrategy
    from amde.wrapper import AMDEClassifier, AMDERegressor, DynamicStackingEnsemble, DynamicStackingRegressor

__all__ = [
    "AMDE4Engine",
    "AMDEClassifier",
    "AMDERegressor",
    "DynamicStackingEnsemble",
    "DynamicStackingRegressor",
    "Candidate",
    "ExperimentSpec",
    "ResourceBudget",
    "FidelityLevel",
    "EvaluationRequest",
    "EvaluationResult",
    "RunManifest",
    "SearchSpace",
    "HardwareProfile",
    "SealedHoldoutTest",
    "create_sealed_holdout",
    "EventLedger",
    "CandidateDeduplicator",
    "EliteArchive",
    "ParetoArchive",
    "EvaluationCache",
    "StrategyPortfolio",
    "RandomSearchStrategy",
    "EvolutionaryStrategy",
    "LocalRefinementStrategy",
    "TPEStrategy",
    "EGADAController",
    "UniformController",
    "RandomController",
    "StandardEvaluationPipeline",
    "FidelityPolicy",
    "FullFidelityPolicy",
    "DelayedPruningPolicy",
    "AMDEError",
    "ValidationError",
    "SearchSpaceError",
    "EvaluationError",
    "EvaluationTimeoutError",
    "ResourceExhaustedError",
    "LedgerError",
    "IncompatibleCacheError",
    "canonical_json",
    "compute_candidate_hash",
    "compute_data_split_hash",
    "make_evaluation_cache_key",
    "__version__",
    "__author__",
    "__email__",
    "__role__",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module 'amde' has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
