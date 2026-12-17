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
    "DataOfficiality",
    "FailureClass",
    "GC2Verdict",
    "GC2_MISSION_ID",
    "GC2_PROTOCOL_VERSION",
    "MAX_CAMPAIGN_EXECUTIONS",
    "ObservatoryStore",
    "RunLifecycleState",
    "ScheduledJob",
    "TrustTier",
    "compute_bradley_terry_mle",
    "compute_fair_budget_allocation",
    "compute_gc2_leaderboards_and_verdict",
    "create_observatory_app",
    "evaluate_entrant_eligibility",
    "evaluate_gc2_predictions",
    "scrub_secrets",
    "seed_demo_vertical_slice",
    "validate_campaign_budget_spec",
    "validate_competitor_registry",
    "validate_protocol_spec",
    "validate_state_transition",
]


def __getattr__(name: str) -> object:
    """Lazily import optional web-server bindings so core GC2 stays lightweight."""
    if name == "create_observatory_app":
        try:
            from .api import create_observatory_app
        except ImportError as exc:
            raise ImportError(
                "Observatory API requires optional dependencies: pip install 'amde-automl[observatory]'"
            ) from exc
        return create_observatory_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
