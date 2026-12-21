"""AMDE Global Championship II (Protocol 2.0.0) core enums, state machine, and validators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping
import hashlib
import json
import re


GC2_PROTOCOL_VERSION = "2.0.0"
GC2_MISSION_ID = "AMDE-GC2-ULTIMATE-001"
MAX_CAMPAIGN_EXECUTIONS = 1367

_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")

APPROVED_STAGE_C_CONDITION_IDS: frozenset[str] = frozenset(
    {
        "missing_values_mcar_mar_30pct",
        "class_imbalance_10_to_1",
        "label_noise_10pct_train_only",
        "outliers_5pct_8iqr_train_only",
        "high_dimensional_plus500_noise",
        "high_cardinality_1000_levels",
        "near_duplicate_15pct_jitter",
        "distribution_shift_covariate",
    }
)

# Explicit implementation registry status for the 8 Protocol 2.1.0 Stage C conditions.
# Production transforms MUST NOT be claimed as implemented until registered and verified.
STAGE_C_CONDITION_IMPLEMENTATION_STATUS: Mapping[str, str] = MappingProxyType(
    {cid: "SPECIFIED_NOT_IMPLEMENTED" for cid in sorted(APPROVED_STAGE_C_CONDITION_IDS)}
)

APPROVED_STAGE_D_REPLAY_CASES: frozenset[str] = frozenset(
    {
        "clean_worker_replay_iid_classification",
        "clean_worker_replay_iid_regression",
        "clean_worker_replay_beyond_iid_temporal",
    }
)

REQUIRED_STAGE_C_PROVENANCE_FIELDS: tuple[str, ...] = (
    "condition_id",
    "perturbation_id",
    "perturbation_version",
    "perturbation_seed",
    "source_dataset_sha256",
    "perturbed_content_sha256",
    "transformation_scope",
    "transformation_config_digest",
)


def compute_transformation_config_digest(config: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a Stage C perturbation configuration mapping."""
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_split_content_sha256(splits: Mapping[str, Any]) -> str:
    """Compute deterministic canonical SHA-256 over transformed split arrays/frames (X/y train/val/test)."""
    h = hashlib.sha256()
    for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
        h.update(f"||{key}||".encode("utf-8"))
        val = splits.get(key)
        if val is None:
            h.update(b"<NONE>")
            continue
        if hasattr(val, "to_csv"):
            h.update(str(list(val.columns)).encode("utf-8"))
            h.update(val.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        elif hasattr(val, "tolist"):
            h.update(
                json.dumps(val.tolist(), separators=(",", ":"), sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
            )
        else:
            h.update(
                json.dumps(val, separators=(",", ":"), sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
            )
    return h.hexdigest()


@dataclass(frozen=True)
class StageCConditionContract:
    """Immutable Stage C perturbation provenance contract separating source and transformed data."""

    condition_id: str
    perturbation_id: str
    perturbation_version: str
    perturbation_seed: int
    source_dataset_sha256: str
    perturbed_content_sha256: str
    transformation_scope: str
    transformation_config_digest: str

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.condition_id or self.condition_id not in APPROVED_STAGE_C_CONDITION_IDS:
            errors.append(
                f"Unrecognized or missing Stage C condition_id {self.condition_id!r}; "
                f"expected one of {sorted(APPROVED_STAGE_C_CONDITION_IDS)}."
            )
        for fname in ("perturbation_id", "perturbation_version", "transformation_scope"):
            val = getattr(self, fname)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Missing or empty Stage C provenance field {fname!r}.")
        if isinstance(self.perturbation_seed, bool) or not isinstance(self.perturbation_seed, int):
            errors.append(f"Invalid perturbation_seed {self.perturbation_seed!r}; must be an integer.")
        for dfld in ("source_dataset_sha256", "perturbed_content_sha256", "transformation_config_digest"):
            val = str(getattr(self, dfld) or "").lower()
            if not _HEX64_RE.match(val):
                errors.append(f"Invalid SHA-256 digest for {dfld!r}: {val!r}.")
        src = str(self.source_dataset_sha256 or "").lower()
        pert = str(self.perturbed_content_sha256 or "").lower()
        if _HEX64_RE.match(src) and _HEX64_RE.match(pert) and src == pert:
            errors.append(
                "Stage C perturbed_content_sha256 must differ from source_dataset_sha256; "
                "unchanged source data cannot qualify as a robustness perturbation."
            )
        return errors


@dataclass(frozen=True)
class StageDReplayContract:
    """Immutable Stage D independent replay provenance contract."""

    replay_case_id: str
    source_dataset_sha256: str
    seed: int
    clean_worker_verified: bool

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.replay_case_id or self.replay_case_id not in APPROVED_STAGE_D_REPLAY_CASES:
            errors.append(
                f"Unrecognized or missing Stage D replay_case_id {self.replay_case_id!r}; "
                f"expected one of {sorted(APPROVED_STAGE_D_REPLAY_CASES)}."
            )
        src = str(self.source_dataset_sha256 or "").lower()
        if not _HEX64_RE.match(src):
            errors.append(f"Invalid Stage D source_dataset_sha256: {src!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            errors.append(f"Invalid Stage D seed: {self.seed!r}.")
        if self.clean_worker_verified is not True:
            errors.append("Stage D replay requires clean_worker_verified=True.")
        return errors


FROZEN_TIER_RESOURCE_POLICY: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "small": MappingProxyType(
            {
                "time_budget_s": 60.0,
                "hard_wall_grace_s": 60.0,
                "cpus": 4,
                "threads": 4,
                "memory": "4g",
                "memory_swap": "4g",
                "pids_limit": 256,
                "tmpfs": "/tmp:rw,noexec,nosuid,size=1g",
            }
        ),
        "medium": MappingProxyType(
            {
                "time_budget_s": 180.0,
                "hard_wall_grace_s": 60.0,
                "cpus": 4,
                "threads": 4,
                "memory": "8g",
                "memory_swap": "8g",
                "pids_limit": 256,
                "tmpfs": "/tmp:rw,noexec,nosuid,size=2g",
            }
        ),
        "large": MappingProxyType(
            {
                "time_budget_s": 300.0,
                "hard_wall_grace_s": 60.0,
                "cpus": 4,
                "threads": 4,
                "memory": "8g",
                "memory_swap": "8g",
                "pids_limit": 256,
                "tmpfs": "/tmp:rw,noexec,nosuid,size=2g",
            }
        ),
    }
)


def get_tier_resource_policy(tier: str) -> dict[str, Any]:
    """Return a copy of the immutable frozen resource parity policy for a task tier."""
    key = str(tier or "").strip().lower()
    if key not in FROZEN_TIER_RESOURCE_POLICY:
        raise ValueError(f"Unknown GC2 compute budget tier: {tier!r}. Expected one of {sorted(FROZEN_TIER_RESOURCE_POLICY)}.")
    return dict(FROZEN_TIER_RESOURCE_POLICY[key])


def build_hardened_docker_resource_flags(tier: str) -> list[str]:
    """Build identical security and resource Docker CLI flags for every competitor in a tier."""
    pol = get_tier_resource_policy(tier)
    threads = str(int(pol["threads"]))
    return [
        "--network=none",
        "--read-only",
        "--tmpfs",
        str(pol["tmpfs"]),
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={int(pol['pids_limit'])}",
        f"--cpus={int(pol['cpus'])}",
        f"--memory={pol['memory']}",
        f"--memory-swap={pol['memory_swap']}",
        "--user",
        "10001:10001",
        "-e",
        f"OMP_NUM_THREADS={threads}",
        "-e",
        f"OPENBLAS_NUM_THREADS={threads}",
        "-e",
        f"MKL_NUM_THREADS={threads}",
        "-e",
        f"NUMEXPR_NUM_THREADS={threads}",
    ]


class GC2Verdict(str, Enum):
    VERIFIED_WINNER = "VERIFIED_WINNER"
    VERIFIED_TIE = "VERIFIED_TIE"
    INCONCLUSIVE = "INCONCLUSIVE"
    INCOMPLETE = "INCOMPLETE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    INVALIDATED = "INVALIDATED"


class RunLifecycleState(str, Enum):
    QUEUED = "QUEUED"
    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_RUN_STATES: frozenset[RunLifecycleState] = frozenset(
    {RunLifecycleState.COMPLETED, RunLifecycleState.FAILED, RunLifecycleState.CANCELLED}
)

VALID_STATE_TRANSITIONS: dict[RunLifecycleState, frozenset[RunLifecycleState]] = {
    RunLifecycleState.QUEUED: frozenset({RunLifecycleState.INITIALIZING, RunLifecycleState.CANCELLED, RunLifecycleState.FAILED}),
    RunLifecycleState.INITIALIZING: frozenset({RunLifecycleState.RUNNING, RunLifecycleState.FAILED, RunLifecycleState.CANCELLED}),
    RunLifecycleState.RUNNING: frozenset({RunLifecycleState.EVALUATING, RunLifecycleState.FAILED, RunLifecycleState.CANCELLED}),
    RunLifecycleState.EVALUATING: frozenset({RunLifecycleState.COMPLETED, RunLifecycleState.FAILED, RunLifecycleState.CANCELLED}),
    RunLifecycleState.COMPLETED: frozenset(),
    RunLifecycleState.FAILED: frozenset(),
    RunLifecycleState.CANCELLED: frozenset(),
}


class CampaignStage(str, Enum):
    SCREENING = "stage_a_screening"
    CONFIRMATORY = "stage_b_confirmatory"
    ROBUSTNESS = "stage_c_robustness"
    INDEPENDENT_REPLAY = "stage_d_independent_replay"


class FailureClass(str, Enum):
    NONE = "NONE"
    MODEL_FAILURE = "MODEL_FAILURE"
    TIMEOUT = "TIMEOUT"
    BUDGET_OVERRUN = "BUDGET_OVERRUN"
    MISSING_PROBABILITIES = "MISSING_PROBABILITIES"
    UNSUPPORTED_TASK = "UNSUPPORTED_TASK"
    INSTALL_FAILURE = "INSTALL_FAILURE"
    ENTRANT_OOM = "ENTRANT_OOM"
    INVALID_ARTIFACT = "INVALID_ARTIFACT"
    CANCELLED = "CANCELLED"
    WORKER_OOM_HOST = "WORKER_OOM_HOST"
    INFRA_CORRUPTION = "INFRA_CORRUPTION"
    ARTIFACT_TRANSFER_FAILURE = "ARTIFACT_TRANSFER_FAILURE"
    HARDWARE_INTERRUPT = "HARDWARE_INTERRUPT"
    LEAKAGE_VIOLATION = "LEAKAGE_VIOLATION"


class RecordOutcomeKind(str, Enum):
    VALID = "VALID"
    ENTRANT_FAILURE = "ENTRANT_FAILURE"
    INFRA_INVALID = "INFRA_INVALID"


ALLOWED_CONTINGENCY_FAILURE_CLASSES: frozenset[FailureClass] = frozenset(
    {
        FailureClass.WORKER_OOM_HOST,
        FailureClass.INFRA_CORRUPTION,
        FailureClass.ARTIFACT_TRANSFER_FAILURE,
        FailureClass.HARDWARE_INTERRUPT,
    }
)


class DataOfficiality(str, Enum):
    OFFICIAL_SANDBOXED = "OFFICIAL_SANDBOXED"
    DEMO_NON_OFFICIAL = "DEMO_NON_OFFICIAL"


class CompetitorTrack(str, Enum):
    MAIN_COMPLETE_AUTOML = "main_complete_automl"
    TABULAR_FOUNDATION_MODELS = "track_b_tabular_foundation_models"
    MODEL_ONLY_BASELINES = "track_c_model_only_baselines"
    DISCOVERY_SYSTEMS = "track_d_discovery_systems"
    HISTORICAL_OR_EXCLUDED = "historical_or_excluded"


class TrustTier(str, Enum):
    TIER_1_OPEN_SOURCE_CURATED = "tier_1_open_source_curated"
    TIER_2_JVM_OR_COPYLEFT = "tier_2_jvm_or_copyleft_isolated"
    TIER_3_UNTRUSTED_MICROVM = "tier_3_untrusted_microvm_required"


def validate_state_transition(current: RunLifecycleState | str, target: RunLifecycleState | str) -> None:
    """Enforce legal run state transitions; terminal states permit zero outgoing edges."""
    cur_state = RunLifecycleState(current)
    tgt_state = RunLifecycleState(target)
    if tgt_state not in VALID_STATE_TRANSITIONS[cur_state]:
        raise ValueError(f"Illegal run lifecycle transition: {cur_state.value} -> {tgt_state.value}")


def validate_protocol_spec(raw: Mapping[str, Any]) -> list[str]:
    """Validate a GC2 protocol definition mapping and return a list of errors (empty if valid)."""
    errors: list[str] = []
    if str(raw.get("protocol_version")) != GC2_PROTOCOL_VERSION:
        errors.append(f"protocol_version must be {GC2_PROTOCOL_VERSION!r}, got {raw.get('protocol_version')!r}")

    verdicts = set(raw.get("verdicts") or [])
    expected_verdicts = {v.value for v in GC2Verdict}
    if verdicts != expected_verdicts:
        errors.append(f"verdicts mismatch: missing={sorted(expected_verdicts - verdicts)} extra={sorted(verdicts - expected_verdicts)}")

    states = set(raw.get("run_lifecycle_states") or [])
    expected_states = {s.value for s in RunLifecycleState}
    if states != expected_states:
        errors.append(f"run_lifecycle_states mismatch: missing={sorted(expected_states - states)}")

    weights = raw.get("composite_weights")
    if not isinstance(weights, Mapping) or not weights:
        errors.append("composite_weights must be a non-empty mapping")
    else:
        total_w = 0.0
        for k, v in weights.items():
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                errors.append(f"Invalid weight for {k!r}: {v!r}")
            else:
                total_w += float(v)
        if abs(total_w - 1.0) > 1e-6:
            errors.append(f"composite_weights must sum to 1.0, got {total_w}")

    thresholds = raw.get("statistical_thresholds") or {}
    alpha = thresholds.get("alpha")
    if not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 0.5):
        errors.append(f"statistical_thresholds.alpha must be in (0, 0.5), got {alpha!r}")
    for key in ("rope_norm_score_delta", "min_rank_gap"):
        val = thresholds.get(key)
        if not isinstance(val, (int, float)) or float(val) < 0.0:
            errors.append(f"statistical_thresholds.{key} must be >= 0, got {val!r}")

    tiers = raw.get("compute_budget_tiers_s") or {}
    for tier_name in ("small", "medium", "large"):
        val = tiers.get(tier_name)
        if not isinstance(val, (int, float)) or float(val) <= 0.0:
            errors.append(f"compute_budget_tiers_s.{tier_name} must be > 0, got {val!r}")

    budget = raw.get("campaign_budget") or {}
    max_exec = budget.get("max_total_executions")
    sched = budget.get("scheduled_executions")
    cont = budget.get("contingency_reserve")
    if max_exec != MAX_CAMPAIGN_EXECUTIONS:
        errors.append(f"max_total_executions must be {MAX_CAMPAIGN_EXECUTIONS}, got {max_exec!r}")
    if isinstance(sched, int) and isinstance(cont, int) and isinstance(max_exec, int):
        if sched + cont != max_exec:
            errors.append(f"scheduled ({sched}) + contingency ({cont}) != max_total_executions ({max_exec})")
    else:
        errors.append("campaign_budget must contain integer scheduled_executions and contingency_reserve")

    return errors
