"""AMDE Global Championship II (Protocol 2.0.0) package."""

from __future__ import annotations

from .adaptive import AdaptiveBenchmarkController, ScheduledJob
from .api import create_observatory_app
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
