"""Phase AF: Universal Task Contract & Shared Execution Lifecycle.

Stdlib-only, zero eager heavy-ML imports (`PR-010`). Reuses `amde_v75.resources.ResourceProfile`
and `amde_v8.nd_data.NDTensorContract` without duplicating resource or tensor authorities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any

from amde_v75.core import ValidationError
from amde_v75.resources import ResourceProfile
from amde_v8.nd_data import MODALITY_SPECS, NDTensorContract


class TaskFamily(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    FORECASTING = "forecasting"
    CLUSTERING = "clustering"
    ANOMALY_DETECTION = "anomaly_detection"
    RANKING = "ranking"
    OPTIMIZATION = "optimization"
    SCIENTIFIC_DISCOVERY = "scientific_discovery"
    SYMBOLIC_DISCOVERY = "symbolic_discovery"
    TEXT = "text"
    IMAGE_2D = "image_2d"
    AUDIO = "audio"
    VIDEO = "video"
    GRAPH = "graph"
    SPATIAL_3D = "spatial_3d"
    SPATIOTEMPORAL_4D = "spatiotemporal_4d"
    MULTIMODAL = "multimodal"


class VerificationLevel(str, Enum):
    SMOKE = "SMOKE"
    STANDARD = "STANDARD"
    INDEPENDENT_SYSTEM3 = "INDEPENDENT_SYSTEM3"
    CONFIRMATORY = "CONFIRMATORY"


class ExecutionStage(str, Enum):
    TASK_SPEC = "TaskSpec"
    VALIDATION = "Validation"
    PLANNING = "Planning"
    CANDIDATE_GENERATION = "CandidateGeneration"
    EXECUTION = "Execution"
    EVALUATION = "Evaluation"
    INDEPENDENT_VERIFICATION = "IndependentVerification"
    EVIDENCE_RECORDING = "EvidenceRecording"


EXECUTION_STAGE_ORDER: tuple[ExecutionStage, ...] = (
    ExecutionStage.TASK_SPEC,
    ExecutionStage.VALIDATION,
    ExecutionStage.PLANNING,
    ExecutionStage.CANDIDATE_GENERATION,
    ExecutionStage.EXECUTION,
    ExecutionStage.EVALUATION,
    ExecutionStage.INDEPENDENT_VERIFICATION,
    ExecutionStage.EVIDENCE_RECORDING,
)

# Tasks that require an explicit supervised target definition.
_TARGET_REQUIRED_FAMILIES = frozenset({
    TaskFamily.CLASSIFICATION,
    TaskFamily.REGRESSION,
    TaskFamily.FORECASTING,
    TaskFamily.RANKING,
})


@dataclass(frozen=True)
class ObjectiveSpec:
    metric_name: str
    direction: str = "maximize"
    secondary_metrics: tuple[str, ...] = ()
    calibration_required: bool = False

    def validate(self) -> None:
        if not self.metric_name or not self.metric_name.strip():
            raise ValidationError("ObjectiveSpec.metric_name must be non-empty")
        if self.direction not in ("maximize", "minimize"):
            raise ValidationError(f"Invalid objective direction: {self.direction!r}")


@dataclass(frozen=True)
class ConstraintSpec:
    max_latency_ms: float | None = None
    max_memory_mb: float | None = None
    require_hard_memory_limit: bool = False
    allow_optional_gpu: bool = False
    allow_network: bool = False
    allow_external_llm: bool = False
    privacy_mode: str = "local_only"
    allowed_profiles: tuple[str, ...] = ("classic", "aim", "full")

    def validate(self) -> None:
        import math

        if self.max_latency_ms is not None and (isinstance(self.max_latency_ms, bool) or not math.isfinite(float(self.max_latency_ms)) or self.max_latency_ms <= 0):
            raise ValidationError("max_latency_ms must be finite and > 0")
        if self.max_memory_mb is not None and (isinstance(self.max_memory_mb, bool) or not math.isfinite(float(self.max_memory_mb)) or self.max_memory_mb <= 0):
            raise ValidationError("max_memory_mb must be finite and > 0")
        if self.privacy_mode not in ("local_only", "deidentified", "authorized_external"):
            raise ValidationError(f"Invalid privacy_mode: {self.privacy_mode!r}")
        valid_profiles = {"classic", "aim", "full"}
        if not self.allowed_profiles or not set(self.allowed_profiles).issubset(valid_profiles):
            raise ValidationError(f"Invalid allowed_profiles: {self.allowed_profiles!r}")


@dataclass(frozen=True)
class BudgetSpec:
    time_budget_s: float = 60.0
    max_evaluations: int = 16
    resource_profile: ResourceProfile = field(default_factory=ResourceProfile)

    def validate(self) -> None:
        import math

        if isinstance(self.time_budget_s, bool) or not math.isfinite(float(self.time_budget_s)) or self.time_budget_s <= 0:
            raise ValidationError("time_budget_s must be finite and > 0")
        if isinstance(self.max_evaluations, bool) or not isinstance(self.max_evaluations, int) or self.max_evaluations < 1:
            raise ValidationError("max_evaluations must be an integer >= 1")


@dataclass(frozen=True)
class UniversalTaskSpec:
    """Typed, modality-aware task contract shared across Classic, AIM, and FULL."""

    task_id: str
    task_family: TaskFamily
    modality: str
    objective: ObjectiveSpec
    input_schema: dict[str, Any] = field(default_factory=dict)
    nd_contracts: tuple[NDTensorContract, ...] = ()
    target_name: str | None = None
    expected_output: str = "predictions"
    constraints: ConstraintSpec = field(default_factory=ConstraintSpec)
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    seed: int = 42
    deterministic: bool = True
    verification_level: VerificationLevel = VerificationLevel.INDEPENDENT_SYSTEM3
    provenance_tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> dict[str, Any]:
        if not self.task_id or not self.task_id.strip():
            raise ValidationError("task_id must be non-empty")
        if self.modality not in MODALITY_SPECS and self.modality != "multimodal":
            raise ValidationError(f"Unsupported task modality: {self.modality!r}")
        self.objective.validate()
        self.constraints.validate()
        self.budget.validate()
        if self.task_family in _TARGET_REQUIRED_FAMILIES and not (self.target_name and self.target_name.strip()):
            raise ValidationError(
                f"TaskFamily {self.task_family.value!r} requires a non-empty target_name"
            )
        if self.task_family == TaskFamily.MULTIMODAL:
            raw_mods = self.input_schema.get("modalities", ())
            if isinstance(raw_mods, (str, bytes)) or not isinstance(raw_mods, (list, tuple, set)):
                raise ValidationError("MULTIMODAL input_schema['modalities'] must be a sequence/set of distinct modality names")
            distinct_mods = {str(m) for m in raw_mods if str(m).strip()}
            if len(self.nd_contracts) < 2 and len(distinct_mods) < 2:
                raise ValidationError("MULTIMODAL task requires at least 2 modalities (distinct) in nd_contracts or input_schema['modalities']")
        nd_validations = [c.validate() for c in self.nd_contracts]
        digest = self.spec_sha256()
        return {
            "valid": True,
            "task_id": self.task_id,
            "task_family": self.task_family.value,
            "modality": self.modality,
            "nd_contracts_validated": len(nd_validations),
            "spec_sha256": digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_family": self.task_family.value,
            "modality": self.modality,
            "objective": asdict(self.objective),
            "input_schema": dict(self.input_schema),
            "nd_contracts": [asdict(c) for c in self.nd_contracts],
            "target_name": self.target_name,
            "expected_output": self.expected_output,
            "constraints": asdict(self.constraints),
            "budget": {
                "time_budget_s": self.budget.time_budget_s,
                "max_evaluations": self.budget.max_evaluations,
                "resource_profile": asdict(self.budget.resource_profile),
            },
            "seed": self.seed,
            "deterministic": self.deterministic,
            "verification_level": self.verification_level.value,
            "provenance_tags": list(self.provenance_tags),
            "metadata": dict(self.metadata),
        }

    def spec_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class StageReceipt:
    stage: ExecutionStage
    status: str
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionLifecycleRecord:
    """Tracks ordered execution through the canonical 8-stage AMDE lifecycle."""

    task_id: str
    spec_sha256: str
    receipts: list[StageReceipt] = field(default_factory=list)

    def record(self, stage: ExecutionStage, status: str, summary: dict[str, Any] | None = None) -> None:
        if status not in ("PASS", "FAIL", "SKIPPED", "ABSTAINED", "BLOCKED"):
            raise ValidationError(f"Invalid lifecycle stage status: {status!r}")
        expected_idx = len(self.receipts)
        if expected_idx >= len(EXECUTION_STAGE_ORDER):
            raise ValidationError("Execution lifecycle already completed all 8 stages")
        expected_stage = EXECUTION_STAGE_ORDER[expected_idx]
        if stage != expected_stage:
            raise ValidationError(
                f"Out-of-order lifecycle stage {stage.value!r}; expected {expected_stage.value!r}"
            )
        self.receipts.append(StageReceipt(stage=stage, status=status, summary=dict(summary or {})))

    def is_complete(self) -> bool:
        return len(self.receipts) == len(EXECUTION_STAGE_ORDER)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "spec_sha256": self.spec_sha256,
            "complete": self.is_complete(),
            "stages": [
                {"stage": r.stage.value, "status": r.status, "summary": r.summary}
                for r in self.receipts
            ],
        }


__all__ = [
    "BudgetSpec",
    "ConstraintSpec",
    "EXECUTION_STAGE_ORDER",
    "ExecutionLifecycleRecord",
    "ExecutionStage",
    "ObjectiveSpec",
    "StageReceipt",
    "TaskFamily",
    "UniversalTaskSpec",
    "VerificationLevel",
]
