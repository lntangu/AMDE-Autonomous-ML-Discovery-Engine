"""Protocol constants, enums, and track rules for AMDE Championship Arena."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


ARENA_PROTOCOL_VERSION = "1.0.0"
ARENA_SCHEMA_VERSION = "1.0.0"


class ChampionshipType(str, Enum):
    AUTOML = "automl"
    DISCOVERY = "discovery"
    NOVELTY = "novelty"


class BudgetProtocol(str, Enum):
    EVALUATION_BUDGET = "evaluation_budget"
    COMPUTE_BUDGET = "compute_budget"
    SAMPLE_EFFICIENCY = "sample_efficiency"
    COMPUTE_EFFICIENCY = "compute_efficiency"


class EntrantStatus(str, Enum):
    VERIFIED_LOCAL = "VERIFIED_LOCAL"
    VERIFIED_REFERENCE = "VERIFIED_REFERENCE"
    VERIFIED_CI = "VERIFIED_CI"
    VERIFIED_CONTAINER = "VERIFIED_CONTAINER"
    VERIFIED_OFFICIAL_RUN = "VERIFIED_OFFICIAL_RUN"
    NOT_INSTALLED = "NOT_INSTALLED"
    INCOMPATIBLE = "INCOMPATIBLE"
    DISABLED_BY_LICENSE = "DISABLED_BY_LICENSE"
    UNAVAILABLE_EXTERNAL_ACCESS = "UNAVAILABLE_EXTERNAL_ACCESS"
    FAILED = "FAILED"
    PAPER_REFERENCE_ONLY = "PAPER_REFERENCE_ONLY"
    NOT_YET_EVALUATED = "NOT_YET_EVALUATED"


class ChampionshipVerdict(str, Enum):
    VERIFIED_WINNER = "VERIFIED_WINNER"
    VERIFIED_TIE = "VERIFIED_TIE"
    INCONCLUSIVE = "INCONCLUSIVE"
    INCOMPLETE = "INCOMPLETE"
    NO_OFFICIAL_RESULTS = "NO_OFFICIAL_RESULTS"


class ReplicationStatus(str, Enum):
    DETERMINISTIC_REPEAT_VERIFIED = "DETERMINISTIC_REPEAT_VERIFIED"
    MULTI_SEED_REPRODUCED = "MULTI_SEED_REPRODUCED"
    INDEPENDENT_PROCESS_REPRODUCED = "INDEPENDENT_PROCESS_REPRODUCED"
    INDEPENDENT_RUNNER_REPRODUCED = "INDEPENDENT_RUNNER_REPRODUCED"
    INDEPENDENTLY_VALIDATED_NOVEL = "INDEPENDENTLY_VALIDATED_NOVEL"


class EntrantCategory(str, Enum):
    AUTOML_SYSTEM = "complete_automl_system"
    MODEL_ONLY = "model_only"
    FOUNDATION_MODEL = "tabular_foundation_model"
    DISCOVERY_SYSTEM = "discovery_system"
    ALGORITHM_ARTIFACT = "algorithm_artifact"


class DiscoveryCategory(str, Enum):
    MODEL_FREE = "model_free_non_llm"
    LLM_STANDARDIZED = "llm_assisted_standardized"
    LLM_BYOM = "llm_assisted_byom"


class NoveltyClass(str, Enum):
    REDISCOVERY = "REDISCOVERY"
    PARAMETER_VARIANT = "PARAMETER_VARIANT"
    STRUCTURAL_VARIANT = "STRUCTURAL_VARIANT"
    FUNCTIONAL_VARIANT = "FUNCTIONAL_VARIANT"
    CANDIDATE_NOVEL = "CANDIDATE_NOVEL"
    INDEPENDENTLY_VALIDATED_NOVEL = "INDEPENDENTLY_VALIDATED_NOVEL"


class TrackScope(str, Enum):
    IID = "iid"
    BEYOND_IID = "beyond_iid"
    OPTIMIZER_SYNTHETIC_AND_ML = "optimizer_synthetic_and_ml"
    GENERALIZATION_AUDIT = "generalization_audit"


class HardwareTrack(str, Enum):
    CPU_ONLY = "cpu_only"
    GPU_SUPPORTED = "gpu_supported"


class RunOfficiality(str, Enum):
    SMOKE_NON_OFFICIAL = "SMOKE_NON_OFFICIAL"
    UNSANDBOXED_LOCAL_NON_OFFICIAL = "UNSANDBOXED_LOCAL_NON_OFFICIAL"
    OFFICIAL_SANDBOXED = "OFFICIAL_SANDBOXED"


@dataclass(frozen=True)
class ChampionshipSpec:
    """Protocol definition for one of the three independent championships."""

    championship: ChampionshipType
    title: str
    protocol_version: str
    primary_object: str
    allowed_budgets: tuple[BudgetProtocol, ...]
    min_seeds_research: int
    min_seeds_final: int
    tracks: tuple[str, ...]
    separation_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "championship": self.championship.value,
            "title": self.title,
            "protocol_version": self.protocol_version,
            "primary_object": self.primary_object,
            "allowed_budgets": [b.value for b in self.allowed_budgets],
            "min_seeds_research": self.min_seeds_research,
            "min_seeds_final": self.min_seeds_final,
            "tracks": list(self.tracks),
            "separation_rules": list(self.separation_rules),
        }


CHAMPIONSHIP_SPECS: dict[ChampionshipType, ChampionshipSpec] = {
    ChampionshipType.AUTOML: ChampionshipSpec(
        championship=ChampionshipType.AUTOML,
        title="Championship 01: AutoML Championship",
        protocol_version=ARENA_PROTOCOL_VERSION,
        primary_object="Tabular models, foundation models, and complete AutoML systems",
        allowed_budgets=(BudgetProtocol.EVALUATION_BUDGET, BudgetProtocol.COMPUTE_BUDGET),
        min_seeds_research=5,
        min_seeds_final=10,
        tracks=(
            "model_only__cpu_only__iid",
            "model_only__cpu_only__beyond_iid",
            "complete_automl_system__cpu_only__iid",
            "complete_automl_system__cpu_only__beyond_iid",
            "tabular_foundation_model__cpu_or_gpu__iid",
            "tabular_foundation_model__cpu_or_gpu__beyond_iid",
        ),
        separation_rules=(
            "Model-only entrants, complete AutoML systems, and tabular foundation models are never ranked in the same table.",
            "CPU-only runs and GPU-supported runs are never combined into a single hardware-agnostic ranking.",
            "IID evaluations and Beyond-IID (temporal, grouped, covariate shift) evaluations remain strictly separate.",
            "Evaluation-budget and compute-budget protocols produce separate rankings.",
        ),
    ),
    ChampionshipType.DISCOVERY: ChampionshipSpec(
        championship=ChampionshipType.DISCOVERY,
        title="Championship 02: Discovery Championship",
        protocol_version=ARENA_PROTOCOL_VERSION,
        primary_object="Autonomous algorithm-discovery systems (search engines)",
        allowed_budgets=(BudgetProtocol.SAMPLE_EFFICIENCY, BudgetProtocol.COMPUTE_EFFICIENCY),
        min_seeds_research=5,
        min_seeds_final=10,
        tracks=(
            "model_free_non_llm__sample_efficiency",
            "model_free_non_llm__compute_efficiency",
            "llm_assisted_standardized__sample_efficiency",
            "llm_assisted_standardized__compute_efficiency",
            "llm_assisted_byom__disclosed",
        ),
        separation_rules=(
            "Discovery systems are ranked separately from individual discovered algorithm artifacts.",
            "Model-free non-LLM systems, standardized-LLM systems, and BYOM LLM systems occupy strictly separate tracks.",
            "Discovery tasks, validation/LR selection tasks, and sealed OOD referee tasks are disjoint.",
        ),
    ),
    ChampionshipType.NOVELTY: ChampionshipSpec(
        championship=ChampionshipType.NOVELTY,
        title="Championship 03: Novelty & Generalization Championship",
        protocol_version=ARENA_PROTOCOL_VERSION,
        primary_object="Individual discovered algorithm artifacts",
        allowed_budgets=(BudgetProtocol.EVALUATION_BUDGET, BudgetProtocol.COMPUTE_BUDGET),
        min_seeds_research=5,
        min_seeds_final=10,
        tracks=("algir_artifacts", "extensible_algorithm_artifacts"),
        separation_rules=(
            "Every candidate receives 4-layer novelty screening (structural, behavioral, prior-art, human review).",
            "LLM or automated heuristics alone never assign INDEPENDENTLY_VALIDATED_NOVEL.",
            "Multi-dimensional vectors (novelty class, prior-art similarity, OOD generalization, stability, replication) are never collapsed into one score.",
        ),
    ),
}
