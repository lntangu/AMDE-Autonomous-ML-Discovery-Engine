"""Guarded ANMC Meta-Controller orchestrating specialists with fail-closed receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from amde_v8.anmc.context_bus import ANMCContextBus
from amde_v8.anmc.contracts import ResourceForecast, SpecialistRequest, SpecialistResponse
from amde_v8.anmc.router import IntelligenceRouter, SpecialistRouteDecision
from amde_v8.anmc.runtime import ANMCSessionPool


@dataclass
class ANMCRunTrace:
    anmc_mode: str
    active_profile: str
    decisions: list[dict[str, Any]] = field(default_factory=list)
    responses: list[dict[str, Any]] = field(default_factory=list)
    anmc_fallbacks: list[str] = field(default_factory=list)
    params_calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "anmc_mode": self.anmc_mode,
            "active_profile": self.active_profile,
            "params_calibrated": self.params_calibrated,
            "decisions": list(self.decisions),
            "responses": list(self.responses),
            "anmc_fallbacks": list(self.anmc_fallbacks),
        }


class ANMCMetaController:
    """Routes and invokes ANMC specialists strictly as advisory proposals."""

    def __init__(
        self,
        router: IntelligenceRouter,
        pool: ANMCSessionPool,
        *,
        ledger: Any | None = None,
    ) -> None:
        self.router = router
        self.pool = pool
        self.ledger = ledger

    def execute_specialist(
        self,
        request: SpecialistRequest,
        runner: Callable[[Any, SpecialistRequest], Mapping[str, Any]],
        *,
        active_profile: str,
        anmc_mode: str = "off",
        bus: ANMCContextBus | None = None,
        n_rows: int = 0,
        available_ram_mib: float = 2048.0,
        expected_gain: float | None = None,
        ood_mahalanobis: float | None = None,
        forecast: ResourceForecast | None = None,
        fallback_fn: Callable[[SpecialistRequest], Mapping[str, Any]] | None = None,
        trace: ANMCRunTrace | None = None,
        allow_pickle_override: bool = False,
    ) -> tuple[SpecialistRouteDecision, SpecialistResponse]:
        eff_ood = ood_mahalanobis
        if eff_ood is None and bus is not None and bus.dataset_embedding is not None:
            eff_ood = bus.dataset_embedding.ood_mahalanobis
        eff_fc = forecast
        if eff_fc is None and bus is not None:
            eff_fc = bus.resource_forecasts.get(request.model_id)

        decision = self.router.decide(
            request.model_id,
            active_profile=active_profile,
            anmc_mode=anmc_mode,
            n_rows=n_rows,
            remaining_budget_ms=request.budget_ms,
            available_ram_mib=available_ram_mib,
            expected_gain=expected_gain,
            ood_mahalanobis=eff_ood,
            forecast=eff_fc,
        )
        if not decision.invoke:
            fb_out = dict(fallback_fn(request)) if fallback_fn is not None else {}
            resp = SpecialistResponse(
                request_id=request.request_id,
                model_id=request.model_id,
                model_version="fallback",
                status="FALLBACK" if fallback_fn is not None else "ABSTAINED",
                outputs=fb_out,
                elapsed_ms=0.0,
                used_fallback=fallback_fn is not None,
                fallback_reason=decision.reason,
            )
        else:
            resp = self.pool.invoke(
                request,
                runner,
                allow_pickle_override=allow_pickle_override,
                fallback_fn=fallback_fn,
            )

        if trace is not None:
            trace.decisions.append(decision.to_dict())
            trace.responses.append(
                {
                    "model_id": resp.model_id,
                    "model_version": resp.model_version,
                    "status": resp.status,
                    "elapsed_ms": round(resp.elapsed_ms, 3),
                    "used_fallback": resp.used_fallback,
                    "fallback_reason": resp.fallback_reason,
                    "blocked_authority_keys": list(resp.blocked_authority_keys),
                }
            )
            if resp.used_fallback or resp.status in ("TIMEOUT", "ERROR"):
                trace.anmc_fallbacks.append(f"{resp.model_id}:{resp.fallback_reason}")

        if self.ledger is not None and hasattr(self.ledger, "append"):
            self.ledger.append(
                event_id=f"anmc-{request.request_id}-{resp.model_id}",
                event_type="ANMC_SPECIALIST_DECISION",
                payload={
                    "request_id": request.request_id,
                    "model_id": resp.model_id,
                    "anmc_mode": anmc_mode,
                    "decision_invoke": decision.invoke,
                    "decision_reason": decision.reason,
                    "status": resp.status,
                    "used_fallback": resp.used_fallback,
                    "advisory_only": True,
                    "can_certify": False,
                },
                actor="amde-v8-anmc",
            )
        return decision, resp
