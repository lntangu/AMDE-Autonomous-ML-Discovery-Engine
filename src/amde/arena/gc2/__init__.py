"""AMDE Global Championship II (Protocol 2.0.0) package."""

from __future__ import annotations

from .adaptive import AdaptiveBenchmarkController, ScheduledJob
from .budget import (
    BudgetExceededError,
    BudgetValidationError,
    CampaignBudgetEnforcer,
    compute_fair_budget_allocation,
    validate_campaign_budget_spec,
)
from .protocol import (
    ALLOWED_CONTINGENCY_FAILURE_CLASSES,
    CampaignStage,
    CompetitorTrack,
    DataOfficiality,
    FailureClass,
    GC2_MISSION_ID,
    GC2_PROTOCOL_VERSION,
    GC2Verdict,
    MAX_CAMPAIGN_EXECUTIONS,
    RunLifecycleState,
    TrustTier,
    validate_protocol_spec,
    validate_state_transition,
)
from .registry import AMDEv71AutoMLAdapter, evaluate_entrant_eligibility, validate_competitor_registry
from .statistics import compute_bradley_terry_mle, compute_gc2_leaderboards_and_verdict, evaluate_gc2_predictions
from .store import ObservatoryStore, scrub_secrets, seed_demo_vertical_slice

__all__ = [
    "ALLOWED_CONTINGENCY_FAILURE_CLASSES",
    "AMDEv71AutoMLAdapter",
    "AdaptiveBenchmarkController",
    "BudgetExceededError",
    "BudgetValidationError",
    "CampaignBudgetEnforcer",
    "CampaignStage",
    "CompetitorTrack",
    "ContextualDatasetScheduler",
    "DEFAULT_CONTAINER_SPAWN_OVERHEAD_S",
    "DEFAULT_STARTUP_OVERHEADS_S",
    "DataOfficiality",
    "ExecutionMode",
    "FIDELITY_LEVELS",
    "FailureClass",
    "FidelityCalibrationResult",
    "FidelityLevel",
    "GC2Verdict",
    "GC2_MISSION_ID",
    "GC2_ONE_DAY_MISSION_ID",
    "GC2_ONE_DAY_PROTOCOL_VERSION",
    "GC2_PROTOCOL_VERSION",
    "LeakageViolationError",
    "MAX_CAMPAIGN_EXECUTIONS",
    "MIN_LOW_FIDELITY_GRACE_S",
    "MultiFidelityRacer",
    "ONE_DAY_ALPHA_CONF",
    "ONE_DAY_ALPHA_ELIM",
    "ONE_DAY_ALPHA_ELIM_RELIABILITY",
    "ONE_DAY_ALPHA_ELIM_SKILL",
    "ONE_DAY_COMPOSITE_WEIGHTS",
    "ONE_DAY_FIDELITY_BUDGETS_S",
    "ONE_DAY_FWER_ALPHA",
    "ONE_DAY_MAX_COMPLETION_DEFICIT",
    "ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS",
    "ONE_DAY_MAX_WALL_CLOCK_S",
    "ONE_DAY_MIN_COMPLETION_RATE",
    "ONE_DAY_MIN_CONFIRMATION_DATASETS",
    "ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM",
    "ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S",
    "ONE_DAY_MIN_PAIRED_COVERAGE",
    "ONE_DAY_RESOURCE_POLICY_BY_FIDELITY",
    "ONE_DAY_ROPE_DELTA",
    "ONE_DAY_STAGE_C_CONDITIONS_COUNT",
    "ObservatoryStore",
    "OneDayAttemptAuthorization",
    "OneDayBudgetEnforcer",
    "OneDayCampaignRunner",
    "OneDayValidationError",
    "OneDayVerdict",
    "RunLifecycleState",
    "RuntimeStats",
    "SLOW_WARMUP_ENTRANTS_S",
    "ScheduledJob",
    "SequentialBAIEngine",
    "TrustTier",
    "bernoulli_reliability_ucb",
    "betting_confidence_sequence",
    "calibrate_fidelity_transfer",
    "compute_bradley_terry_mle",
    "compute_fair_budget_allocation",
    "compute_gc2_leaderboards_and_verdict",
    "create_observatory_app",
    "evaluate_entrant_eligibility",
    "evaluate_gc2_predictions",
    "evaluate_one_day_confirmation",
    "evaluate_one_day_preflight",
    "extract_training_context",
    "get_one_day_fidelity_budget_s",
    "get_one_day_tier_resource_policy",
    "load_one_day_spec_file",
    "model_24h_feasibility",
    "probe_local_hardware",
    "scrub_secrets",
    "seed_demo_vertical_slice",
    "validate_campaign_budget_spec",
    "validate_competitor_registry",
    "validate_one_day_campaign_spec",
    "validate_one_day_protocol_spec",
    "validate_protocol_spec",
    "validate_state_transition",
]


_ONE_DAY_LAZY_EXPORTS: dict[str, str] = {
    "FidelityLevel": "one_day_protocol",
    "GC2_ONE_DAY_MISSION_ID": "one_day_protocol",
    "GC2_ONE_DAY_PROTOCOL_VERSION": "one_day_protocol",
    "ONE_DAY_ALPHA_CONF": "one_day_protocol",
    "ONE_DAY_ALPHA_ELIM": "one_day_protocol",
    "ONE_DAY_ALPHA_ELIM_RELIABILITY": "one_day_protocol",
    "ONE_DAY_ALPHA_ELIM_SKILL": "one_day_protocol",
    "ONE_DAY_COMPOSITE_WEIGHTS": "one_day_protocol",
    "ONE_DAY_FIDELITY_BUDGETS_S": "one_day_protocol",
    "ONE_DAY_FWER_ALPHA": "one_day_protocol",
    "ONE_DAY_MAX_COMPLETION_DEFICIT": "one_day_protocol",
    "ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS": "one_day_protocol",
    "ONE_DAY_MAX_WALL_CLOCK_S": "one_day_protocol",
    "ONE_DAY_MIN_COMPLETION_RATE": "one_day_protocol",
    "ONE_DAY_MIN_CONFIRMATION_DATASETS": "one_day_protocol",
    "ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM": "one_day_protocol",
    "ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S": "one_day_protocol",
    "ONE_DAY_MIN_PAIRED_COVERAGE": "one_day_protocol",
    "ONE_DAY_RESOURCE_POLICY_BY_FIDELITY": "one_day_protocol",
    "ONE_DAY_ROPE_DELTA": "one_day_protocol",
    "ONE_DAY_STAGE_C_CONDITIONS_COUNT": "one_day_protocol",
    "OneDayValidationError": "one_day_protocol",
    "OneDayVerdict": "one_day_protocol",
    "get_one_day_fidelity_budget_s": "one_day_protocol",
    "get_one_day_tier_resource_policy": "one_day_protocol",
    "load_one_day_spec_file": "one_day_protocol",
    "validate_one_day_campaign_spec": "one_day_protocol",
    "validate_one_day_protocol_spec": "one_day_protocol",
    "ContextualDatasetScheduler": "contextual",
    "LeakageViolationError": "contextual",
    "RuntimeStats": "contextual",
    "extract_training_context": "contextual",
    "FIDELITY_LEVELS": "multifidelity",
    "FidelityCalibrationResult": "multifidelity",
    "MIN_LOW_FIDELITY_GRACE_S": "multifidelity",
    "MultiFidelityRacer": "multifidelity",
    "SLOW_WARMUP_ENTRANTS_S": "multifidelity",
    "calibrate_fidelity_transfer": "multifidelity",
    "SequentialBAIEngine": "sequential_bai",
    "bernoulli_reliability_ucb": "sequential_bai",
    "betting_confidence_sequence": "sequential_bai",
    "evaluate_one_day_confirmation": "confirmation",
    "DEFAULT_CONTAINER_SPAWN_OVERHEAD_S": "feasibility",
    "DEFAULT_STARTUP_OVERHEADS_S": "feasibility",
    "model_24h_feasibility": "feasibility",
    "probe_local_hardware": "feasibility",
    "ExecutionMode": "one_day_runner",
    "OneDayAttemptAuthorization": "one_day_runner",
    "OneDayBudgetEnforcer": "one_day_runner",
    "OneDayCampaignRunner": "one_day_runner",
    "evaluate_one_day_preflight": "one_day_runner",
}


def __getattr__(name: str) -> object:
    """Lazily import optional web-server and One-Day Championship bindings so core GC2 stays lightweight."""
    if name == "create_observatory_app":
        try:
            from .api import create_observatory_app
        except ImportError as exc:
            raise ImportError(
                "Observatory API requires optional dependencies: pip install 'amde-automl[observatory]'"
            ) from exc
        return create_observatory_app

    mod_name = _ONE_DAY_LAZY_EXPORTS.get(name)
    if mod_name is not None:
        from importlib import import_module

        mod = import_module(f".{mod_name}", __name__)
        return getattr(mod, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
