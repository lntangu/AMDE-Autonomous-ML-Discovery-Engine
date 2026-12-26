"""Phase AG: Universal Task Intelligence & Auditable Execution Planner.

Inspects raw schema/data/hints, identifies modality & task family, flags data-quality
and leakage risks, queries `CapabilityRegistry` + `FailureFrontierStore` +
`RegimeAwareOptimizerRouter` + `ResourceControllerV2`, and safely abstains on ambiguous
tasks (`AMBIGUOUS_TASK_REQUIRES_CLARIFICATION`). Stdlib-only (`PR-010`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

from amde_v75.core import ValidationError
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.capability_registry import CapabilityRegistry, build_default_capability_registry
from amde_v8.failure_frontier import FailureFrontierStore, seed_default_v8_frontier
from amde_v8.nd_data import NDTensorContract
from amde_v8.optimizer_router import RegimeAwareOptimizerRouter, WorkloadProfile
from amde_v8.task_contract import (
    BudgetSpec,
    ConstraintSpec,
    ExecutionLifecycleRecord,
    ExecutionStage,
    ObjectiveSpec,
    TaskFamily,
    UniversalTaskSpec,
)

_DEFAULT_METRICS: dict[TaskFamily, tuple[str, str, tuple[str, ...]]] = {
    TaskFamily.CLASSIFICATION: ("f1_macro", "maximize", ("accuracy", "log_loss", "brier")),
    TaskFamily.REGRESSION: ("rmse", "minimize", ("mae", "r2")),
    TaskFamily.FORECASTING: ("mase", "minimize", ("mae", "rmse", "smape")),
    TaskFamily.CLUSTERING: ("silhouette", "maximize", ("davies_bouldin", "calinski_harabasz")),
    TaskFamily.ANOMALY_DETECTION: ("roc_auc", "maximize", ("pr_auc", "f1")),
    TaskFamily.RANKING: ("ndcg", "maximize", ("map",)),
    TaskFamily.OPTIMIZATION: ("objective_value", "minimize", ("regret", "wall_ms")),
    TaskFamily.SCIENTIFIC_DISCOVERY: ("evidence_score", "maximize", ("brier", "ece")),
    TaskFamily.SYMBOLIC_DISCOVERY: ("r2_complexity_adjusted", "maximize", ("rmse",)),
    TaskFamily.TEXT: ("f1_macro", "maximize", ("accuracy",)),
    TaskFamily.IMAGE_2D: ("accuracy", "maximize", ("f1_macro",)),
    TaskFamily.AUDIO: ("f1_macro", "maximize", ("accuracy",)),
    TaskFamily.VIDEO: ("f1_macro", "maximize", ("accuracy",)),
    TaskFamily.GRAPH: ("roc_auc", "maximize", ("f1_macro", "modularity")),
    TaskFamily.SPATIAL_3D: ("f1_macro", "maximize", ("accuracy",)),
    TaskFamily.SPATIOTEMPORAL_4D: ("f1_macro", "maximize", ("mae",)),
    TaskFamily.MULTIMODAL: ("f1_macro", "maximize", ("roc_auc", "accuracy")),
}


@dataclass(frozen=True)
class DataQualityReport:
    n_rows: int
    n_cols: int
    missing_cells: int
    nonfinite_cells: int
    duplicate_rows: int
    constant_columns: tuple[str, ...]
    high_cardinality_id_suspects: tuple[str, ...]
    temporal_column_suspects: tuple[str, ...]
    target_kind: str
    class_imbalance_ratio: float | None
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_nonfinite(v: Any) -> bool:
    return isinstance(v, float) and not math.isfinite(v)


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def analyze_tabular_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str | None = None,
) -> DataQualityReport:
    """Compute leak-free schema & quality diagnostics over mapping rows."""
    if not rows:
        raise ValidationError("Cannot analyze empty dataset rows")
    cols = sorted({k for r in rows for k in r})
    n_rows = len(rows)
    missing = 0
    nonfinite = 0
    seen_rows: set[tuple[Any, ...]] = set()
    dups = 0
    constants: list[str] = []
    id_suspects: list[str] = []
    temporal_suspects: list[str] = []
    warnings: list[str] = []

    for r in rows:
        sig = tuple(r.get(c) for c in cols)
        if sig in seen_rows:
            dups += 1
        else:
            seen_rows.add(sig)

    for c in cols:
        vals = [r.get(c) for r in rows]
        non_miss = [v for v in vals if not _is_missing(v)]
        missing += n_rows - len(non_miss)
        nonfinite += sum(1 for v in non_miss if _is_nonfinite(v))
        distinct = {v for v in non_miss if not _is_nonfinite(v)}
        if len(distinct) <= 1:
            constants.append(c)
        lc = c.lower()
        tokens = set(lc.replace("-", "_").split("_"))
        if any(tok in lc for tok in ("time", "date", "timestamp", "epoch", "step")) or lc in ("ts", "t") or "ts" in tokens:
            temporal_suspects.append(c)
        unique_rows = max(1, n_rows - dups)
        if c != target and unique_rows >= 10 and len(distinct) >= unique_rows and (
            "id" in lc or "uuid" in lc or all(isinstance(v, str) for v in non_miss)
        ):
            id_suspects.append(c)

    target_kind = "absent"
    imbalance: float | None = None
    if target is not None:
        if target not in cols:
            raise ValidationError(f"Target column {target!r} not found in schema {cols}")
        tvals = [r.get(target) for r in rows if not _is_missing(r.get(target)) and not _is_nonfinite(r.get(target))]
        distinct_t = set(tvals)
        if not tvals:
            target_kind = "empty"
            warnings.append("target_all_missing")
        elif all(isinstance(v, (bool, str)) for v in tvals) or (
            all(isinstance(v, int) and not isinstance(v, bool) for v in tvals)
            and len(distinct_t) <= max(20, int(0.05 * n_rows))
        ):
            target_kind = "discrete_binary" if len(distinct_t) == 2 else "discrete_multiclass"
            counts = Counter(tvals)
            if counts and min(counts.values()) > 0:
                imbalance = round(max(counts.values()) / min(counts.values()), 3)
                if imbalance >= 5.0:
                    warnings.append(f"severe_class_imbalance:{imbalance}")
        else:
            target_kind = "continuous"

    if dups > 0:
        warnings.append(f"duplicate_rows:{dups}")
    if nonfinite > 0:
        warnings.append(f"nonfinite_values:{nonfinite}")
    if constants:
        warnings.append(f"constant_columns:{constants}")
    if id_suspects:
        warnings.append(f"potential_id_leakage_columns:{id_suspects}")
    if temporal_suspects and target_kind != "absent":
        warnings.append(f"temporal_ordering_detected_require_time_cv:{temporal_suspects}")

    return DataQualityReport(
        n_rows=n_rows,
        n_cols=len(cols),
        missing_cells=missing,
        nonfinite_cells=nonfinite,
        duplicate_rows=dups,
        constant_columns=tuple(constants),
        high_cardinality_id_suspects=tuple(id_suspects),
        temporal_column_suspects=tuple(temporal_suspects),
        target_kind=target_kind,
        class_imbalance_ratio=imbalance,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class TaskIntelligencePlan:
    status: str  # PLANNED | AMBIGUOUS_TASK_REQUIRES_CLARIFICATION | BLOCKED_RESOURCE
    detected_task_family: str | None
    detected_modality: str
    clarification_questions: tuple[str, ...]
    task_spec: dict[str, Any] | None
    data_quality: dict[str, Any] | None
    recommended_metrics: dict[str, Any]
    compatible_capabilities: tuple[dict[str, Any], ...]
    excluded_capabilities: tuple[dict[str, str], ...]
    optimizer_route: dict[str, Any] | None
    failure_frontier_alerts: tuple[dict[str, Any], ...]
    resource_assessment: dict[str, Any]
    estimated_memory_mb: float
    lifecycle: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_task_family(
    *,
    modality: str,
    task_hint: str | None,
    quality: DataQualityReport | None,
    has_target: bool,
    has_geometry: bool,
) -> tuple[TaskFamily | None, list[str]]:
    if task_hint:
        try:
            return TaskFamily(task_hint), []
        except ValueError:
            return None, [f"Unrecognized task_hint {task_hint!r}; choose a valid TaskFamily value."]
    if has_geometry and not has_target:
        return TaskFamily.OPTIMIZATION, []
    if modality == "multimodal":
        return TaskFamily.MULTIMODAL, []
    if modality in ("text", "image_2d", "audio", "video", "graph", "spatial_3d", "spatiotemporal_4d"):
        return TaskFamily(modality), []
    if modality == "time_series":
        return (TaskFamily.FORECASTING, []) if has_target else (TaskFamily.ANOMALY_DETECTION, [])
    if modality == "scientific_array":
        return TaskFamily.SCIENTIFIC_DISCOVERY, []
    if quality is not None:
        if quality.target_kind.startswith("discrete"):
            return TaskFamily.CLASSIFICATION, []
        if quality.target_kind == "continuous":
            return TaskFamily.REGRESSION, []
        if quality.target_kind == "absent":
            return None, [
                "No target column provided for tabular data: clarify whether task is 'clustering', 'anomaly_detection', or specify target column for supervised learning."
            ]
    return None, ["Insufficient schema/target information to determine task family without guessing."]


def inspect_and_plan_task(
    *,
    task_id: str,
    rows: Sequence[Mapping[str, Any]] | None = None,
    target: str | None = None,
    modality: str = "tabular",
    task_hint: str | None = None,
    nd_contracts: Sequence[NDTensorContract] = (),
    geometry: Mapping[str, Any] | None = None,
    budget: BudgetSpec | None = None,
    constraints: ConstraintSpec | None = None,
    registry: CapabilityRegistry | None = None,
    frontier: FailureFrontierStore | None = None,
    statement_for_cycle_check: str | None = None,
) -> TaskIntelligencePlan:
    """Inspect problem/data/constraints and emit an auditable execution plan or safe abstention."""
    reg = registry or build_default_capability_registry()
    if frontier is None:
        ff = FailureFrontierStore()
        ff.entries = seed_default_v8_frontier()
    else:
        ff = frontier
    eff_budget = budget or BudgetSpec()
    eff_constraints = constraints or ConstraintSpec()

    quality = analyze_tabular_rows(rows, target=target) if rows is not None else None
    est_mb = 64.0
    if quality is not None:
        est_mb = max(32.0, round((quality.n_rows * max(1, quality.n_cols) * 64.0) / (1024.0 * 1024.0) * 4.0, 2))
    elif nd_contracts:
        est_mb = max(32.0, round(sum(c.numel() * 8.0 for c in nd_contracts) / (1024.0 * 1024.0) * 2.0, 2))

    # Resource truth via canonical ResourceControllerV2 (never fabricate enforcement).
    rc = ResourceControllerV2(
        ResourceProfile(
            max_threads=eff_budget.resource_profile.max_threads,
            requested_memory_mb=est_mb,
            configured_limit_mb=eff_budget.resource_profile.configured_limit_mb,
            require_hard_limit=eff_constraints.require_hard_memory_limit,
        )
    )
    mem_rep = rc.verify_enforcement(require_hard_limit=False).to_dict()

    fam, questions = _infer_task_family(
        modality=modality,
        task_hint=task_hint,
        quality=quality,
        has_target=target is not None or bool(nd_contracts and modality == "time_series" and task_hint == "forecasting"),
        has_geometry=geometry is not None,
    )

    ff_alerts: list[dict[str, Any]] = []
    if statement_for_cycle_check:
        chk = ff.check_repeat_risk(statement_for_cycle_check)
        if chk.get("cycle_risk_detected"):
            ff_alerts.append(chk)

    opt_route: dict[str, Any] | None = None
    if geometry is not None:
        prof = WorkloadProfile(
            is_full_batch=True,
            is_deterministic=True,
            dim=int(geometry.get("dim", 10)),
            n_samples=int(geometry.get("n_samples", 100)),
            remaining_budget_ms=eff_budget.time_budget_s * 1000.0,
        )
        opt_route = RegimeAwareOptimizerRouter().route(dict(geometry), prof).to_dict()

    if fam is None:
        lc = ExecutionLifecycleRecord(task_id=task_id, spec_sha256="abstained")
        lc.record(ExecutionStage.TASK_SPEC, "ABSTAINED", {"reason": "ambiguous_task"})
        lc.record(ExecutionStage.VALIDATION, "ABSTAINED", {"questions": questions})
        return TaskIntelligencePlan(
            status="AMBIGUOUS_TASK_REQUIRES_CLARIFICATION",
            detected_task_family=None,
            detected_modality=modality,
            clarification_questions=tuple(questions),
            task_spec=None,
            data_quality=quality.to_dict() if quality else None,
            recommended_metrics={},
            compatible_capabilities=(),
            excluded_capabilities=(),
            optimizer_route=opt_route,
            failure_frontier_alerts=tuple(ff_alerts),
            resource_assessment=mem_rep,
            estimated_memory_mb=est_mb,
            lifecycle=lc.to_dict(),
        )

    primary_m, direction, sec_m = _DEFAULT_METRICS[fam]
    effective_target = target
    if effective_target is None and fam in (TaskFamily.CLASSIFICATION, TaskFamily.REGRESSION, TaskFamily.FORECASTING, TaskFamily.RANKING):
        effective_target = "target"
    spec = UniversalTaskSpec(
        task_id=task_id,
        task_family=fam,
        modality=modality,
        objective=ObjectiveSpec(primary_m, direction, sec_m),
        target_name=effective_target,
        nd_contracts=tuple(nd_contracts),
        input_schema={"modalities": [c.modality for c in nd_contracts]} if modality == "multimodal" else {"n_cols": quality.n_cols if quality else None},
        constraints=eff_constraints,
        budget=eff_budget,
    )
    val = spec.validate()
    matched = reg.match_task(spec)
    lc = ExecutionLifecycleRecord(task_id=task_id, spec_sha256=val["spec_sha256"])
    lc.record(ExecutionStage.TASK_SPEC, "PASS", {"task_family": fam.value, "modality": modality})
    lc.record(ExecutionStage.VALIDATION, "PASS", {"warnings": list(quality.warnings) if quality else []})
    lc.record(ExecutionStage.PLANNING, "PASS", {"compatible_count": len(matched["compatible"])})

    status = "PLANNED"
    if eff_constraints.require_hard_memory_limit and not mem_rep["memory_limit_enforced"]:
        status = "BLOCKED_RESOURCE"
    if eff_constraints.max_memory_mb is not None and est_mb > float(eff_constraints.max_memory_mb):
        status = "BLOCKED_RESOURCE"

    return TaskIntelligencePlan(
        status=status,
        detected_task_family=fam.value,
        detected_modality=modality,
        clarification_questions=(),
        task_spec=spec.to_dict(),
        data_quality=quality.to_dict() if quality else None,
        recommended_metrics={"primary": primary_m, "direction": direction, "secondary": list(sec_m)},
        compatible_capabilities=tuple(matched["compatible"]),
        excluded_capabilities=tuple(matched["excluded"]),
        optimizer_route=opt_route,
        failure_frontier_alerts=tuple(ff_alerts),
        resource_assessment=mem_rep,
        estimated_memory_mb=est_mb,
        lifecycle=lc.to_dict(),
    )


__all__ = [
    "DataQualityReport",
    "TaskIntelligencePlan",
    "analyze_tabular_rows",
    "inspect_and_plan_task",
]
