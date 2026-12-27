"""AMF Model Portfolio & Router — multi-model routing, uncertainty fallback, constraints, and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from ..contracts import (
    CanonicalRecord,
    ModelLifecycleState,
    ProvenanceError,
    SCHEMA_VERSION,
    require_finite_float,
    require_non_empty_str,
    require_optional_finite_float,
    utc_now_iso,
)
from .registry import ModelRegistry


class ModelHealthStatus(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNHEALTHY = "UNHEALTHY"


@dataclass(frozen=True)
class RoutingConstraints(CanonicalRecord):
    max_latency_ms: float | None = None
    max_cost_per_1k_tokens_usd: float = 0.0
    max_ram_mib: float | None = 2048.0
    max_uncertainty: float = 0.35
    require_hardware: str = "cpu"


@dataclass(frozen=True)
class RoutingDecision(CanonicalRecord):
    task_category: str
    selected_model_id: str | None
    selected_version: str | None
    used_fallback: bool
    fallback_reason: str | None
    candidates_considered: tuple[str, ...]
    constraints_hash: str
    decided_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


class ModelPortfolio:
    """Task-to-model router supporting single/multi-model portfolios, health checks, and rollback."""

    def __init__(self, registry: ModelRegistry, *, lifecycle_controller: Any | None = None) -> None:
        self.registry = registry
        self.lifecycle_controller = lifecycle_controller
        self._routes: dict[str, list[str]] = {}
        self._history: dict[str, list[tuple[list[str], dict[str, float]]]] = {}
        self._health: dict[str, ModelHealthStatus] = {}
        self._pinned_versions: dict[str, str] = {}
        self._expected_latency_ms: dict[str, dict[str, float]] = {}

    def register_route(
        self,
        task_category: str,
        model_ids: Sequence[str],
        *,
        expected_latency_ms: Mapping[str, float] | None = None,
    ) -> None:
        require_non_empty_str(task_category, "task_category")
        if not model_ids:
            raise ValueError("model_ids must be non-empty")
        for mid in model_ids:
            card = self.registry.get(mid)
            if self.lifecycle_controller is not None:
                st = self.lifecycle_controller.state_of(mid)
                if st not in (ModelLifecycleState.QUALIFIED, ModelLifecycleState.ACTIVE):
                    raise ProvenanceError(f"Model {mid!r} state {st.value} cannot be routed (requires QUALIFIED/ACTIVE)")
            self._pinned_versions.setdefault(mid, card.version)
            self._health.setdefault(mid, ModelHealthStatus.HEALTHY)
        if task_category in self._routes:
            self._history.setdefault(task_category, []).append(
                (list(self._routes[task_category]), dict(self._expected_latency_ms.get(task_category, {})))
            )
        self._routes[task_category] = list(model_ids)
        cat_lat = self._expected_latency_ms.setdefault(task_category, {})
        if expected_latency_ms:
            for k, v in expected_latency_ms.items():
                cat_lat[k] = require_finite_float(v, "expected_latency_ms", min_value=0.0)

    def set_health(self, model_id: str, status: ModelHealthStatus) -> None:
        self.registry.get(model_id)
        self._health[model_id] = status

    def health(self, model_id: str) -> ModelHealthStatus:
        return self._health.get(model_id, ModelHealthStatus.HEALTHY)

    def route(
        self,
        task_category: str,
        *,
        constraints: RoutingConstraints | None = None,
        primary_uncertainty: float | None = None,
    ) -> RoutingDecision:
        require_optional_finite_float(primary_uncertainty, "primary_uncertainty", min_value=0.0, max_value=1.0)
        con = constraints or RoutingConstraints()
        chain = self._routes.get(task_category, [])
        if not chain:
            return RoutingDecision(
                task_category=task_category,
                selected_model_id=None,
                selected_version=None,
                used_fallback=False,
                fallback_reason=f"no_route_registered:{task_category}",
                candidates_considered=(),
                constraints_hash=con.content_hash(),
            )

        skip_reason: str | None = None
        cat_lat = self._expected_latency_ms.get(task_category, {})
        for idx, mid in enumerate(chain):
            card = self.registry.get(mid)
            if self.lifecycle_controller is not None:
                st = self.lifecycle_controller.state_of(mid)
                if st not in (ModelLifecycleState.QUALIFIED, ModelLifecycleState.ACTIVE):
                    skip_reason = skip_reason or f"{mid}:lifecycle_{st.value}"
                    continue
            h_status = self._health.get(mid, ModelHealthStatus.HEALTHY)
            if h_status == ModelHealthStatus.UNHEALTHY:
                skip_reason = skip_reason or f"{mid}:unhealthy"
                continue
            if idx == 0 and primary_uncertainty is not None and primary_uncertainty > con.max_uncertainty:
                skip_reason = f"{mid}:uncertainty_{primary_uncertainty:.3f}>{con.max_uncertainty:.3f}"
                continue
            if con.require_hardware not in card.supported_hardware:
                skip_reason = skip_reason or f"{mid}:missing_hw_{con.require_hardware}"
                continue
            if card.estimated_cost_per_1k_tokens_usd > con.max_cost_per_1k_tokens_usd + 1e-12:
                skip_reason = skip_reason or f"{mid}:cost_exceeded"
                continue
            if con.max_ram_mib is not None:
                if card.estimated_ram_mib is None:
                    skip_reason = skip_reason or f"{mid}:ram_unknown"
                    continue
                if card.estimated_ram_mib > con.max_ram_mib:
                    skip_reason = skip_reason or f"{mid}:ram_exceeded"
                    continue
            if con.max_latency_ms is not None:
                est_lat = cat_lat.get(mid)
                if est_lat is None:
                    skip_reason = skip_reason or f"{mid}:latency_unknown"
                    continue
                if est_lat > con.max_latency_ms:
                    skip_reason = skip_reason or f"{mid}:latency_exceeded"
                    continue
            return RoutingDecision(
                task_category=task_category,
                selected_model_id=mid,
                selected_version=self._pinned_versions.get(mid, card.version),
                used_fallback=(idx > 0),
                fallback_reason=(skip_reason if idx > 0 else None),
                candidates_considered=tuple(chain),
                constraints_hash=con.content_hash(),
            )

        return RoutingDecision(
            task_category=task_category,
            selected_model_id=None,
            selected_version=None,
            used_fallback=True,
            fallback_reason=f"all_candidates_rejected:{skip_reason}",
            candidates_considered=tuple(chain),
            constraints_hash=con.content_hash(),
        )

    def rollback_route(self, task_category: str) -> list[str]:
        hist = self._history.get(task_category, [])
        if not hist:
            raise ProvenanceError(f"No prior route snapshot to roll back for {task_category!r}")
        prev_route, prev_lat = hist.pop()
        self._routes[task_category] = prev_route
        self._expected_latency_ms[task_category] = prev_lat
        return list(prev_route)
