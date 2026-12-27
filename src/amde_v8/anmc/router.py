"""Two-Tier Cost-Aware ANMC Intelligence Router.

Tier-0 (deterministic, zero ML, cannot be overridden):
- `AMDE_ANMC_DISABLE=1` / `anmc_mode="off"` kill switch.
- Strict profile isolation (`classic` blocks `aim`/`full` specialists).
- Trivial-workload bypass (`n_rows < min_rows` or `remaining_budget_ms < min_budget_ms`).
- Local verified artifact existence check (no network fetch).

Tier-1 (provisional utility gate, `params_calibrated=False` until `P-DEV-CAL` tuning):
- Checks calibrated expected gain vs `tau_gain`, OOD distance vs `tau_ood`,
  `p90` latency vs `alpha_t * remaining_budget_ms`, and `p95` RSS vs available headroom.
- Enforces sequential Tier-2 execution when free RAM `< sequential_ram_threshold_mib`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from amde_v8.anmc import is_anmc_disabled
from amde_v8.anmc.contracts import ResourceForecast, SpecialistCard
from amde_v8.anmc.registry import ANMCRegistry


@dataclass(frozen=True)
class RouterPolicy:
    """Provisional router thresholds (explicitly marked uncalibrated until WP-013)."""

    alpha_t: float = 0.35
    memory_margin_mib: float = 384.0
    sequential_ram_threshold_mib: float = 2560.0
    tau_gain: float = 0.005
    tau_ood: float = 4.0
    min_rows_for_anmc: int = 50
    min_budget_ms_for_anmc: float = 1000.0
    params_calibrated: bool = False


@dataclass(frozen=True)
class SpecialistRouteDecision:
    model_id: str
    invoke: bool
    tier: str  # "TIER0_GATE" | "TIER1_UTILITY"
    reason: str
    diversify_fallback: bool = False
    sequential_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "invoke": self.invoke,
            "tier": self.tier,
            "reason": self.reason,
            "diversify_fallback": self.diversify_fallback,
            "sequential_only": self.sequential_only,
        }


def _profile_allows(spec: SpecialistCard, active_profile: str) -> bool:
    if active_profile == "full":
        return True
    if active_profile == "aim":
        return spec.required_profile in ("classic", "aim")
    return spec.required_profile == "classic"


class IntelligenceRouter:
    """Fail-closed two-tier router preserving deterministic AMDE V8 fallback."""

    def __init__(self, registry: ANMCRegistry, *, policy: RouterPolicy | None = None) -> None:
        self.registry = registry
        self.policy = policy or RouterPolicy()

    def decide(
        self,
        model_id: str,
        *,
        active_profile: str,
        anmc_mode: str = "off",
        n_rows: int = 0,
        remaining_budget_ms: float = 0.0,
        available_ram_mib: float = 2048.0,
        expected_gain: float | None = None,
        ood_mahalanobis: float | None = None,
        forecast: ResourceForecast | None = None,
    ) -> SpecialistRouteDecision:
        if is_anmc_disabled() or anmc_mode == "off":
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", "anmc_disabled_or_off")
        if anmc_mode not in ("shadow", "active"):
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", f"invalid_anmc_mode:{anmc_mode}")
        try:
            spec = self.registry.get(model_id)
        except KeyError:
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", "unknown_model")
        if not _profile_allows(spec, active_profile):
            return SpecialistRouteDecision(
                model_id,
                False,
                "TIER0_GATE",
                f"profile_isolated:{active_profile}_denies_{spec.required_profile}",
            )
        if 0 < n_rows < self.policy.min_rows_for_anmc:
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", "trivial_workload_rows")
        if remaining_budget_ms < self.policy.min_budget_ms_for_anmc:
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", "tight_budget_bypass")
        acq = self.registry.get_acquisition(model_id)
        if acq is None or not acq.acquired:
            return SpecialistRouteDecision(model_id, False, "TIER0_GATE", "artifact_not_verified_local")

        # Tier-1 OOD and utility checks
        seq_only = available_ram_mib < self.policy.sequential_ram_threshold_mib
        if ood_mahalanobis is not None and ood_mahalanobis > self.policy.tau_ood:
            return SpecialistRouteDecision(
                model_id,
                False,
                "TIER1_UTILITY",
                f"ood_abstain:{ood_mahalanobis:.3f}>{self.policy.tau_ood:.3f}",
                diversify_fallback=True,
                sequential_only=seq_only,
            )
        if expected_gain is not None and expected_gain <= self.policy.tau_gain:
            return SpecialistRouteDecision(
                model_id,
                False,
                "TIER1_UTILITY",
                f"expected_gain_below_tau:{expected_gain:.5f}<={self.policy.tau_gain:.5f}",
                sequential_only=seq_only,
            )
        if forecast is not None:
            max_time = self.policy.alpha_t * remaining_budget_ms
            if forecast.wall_ms_p90 > max_time:
                return SpecialistRouteDecision(
                    model_id,
                    False,
                    "TIER1_UTILITY",
                    f"predicted_p90_time_exceeds_share:{forecast.wall_ms_p90:.1f}>{max_time:.1f}",
                    sequential_only=seq_only,
                )
            max_ram = max(0.0, available_ram_mib - self.policy.memory_margin_mib)
            if forecast.rss_mib_p95 > max_ram:
                return SpecialistRouteDecision(
                    model_id,
                    False,
                    "TIER1_UTILITY",
                    f"predicted_p95_rss_exceeds_headroom:{forecast.rss_mib_p95:.1f}>{max_ram:.1f}",
                    sequential_only=seq_only,
                )
        return SpecialistRouteDecision(
            model_id,
            True,
            "TIER1_UTILITY",
            "eligible_shadow" if anmc_mode == "shadow" else "eligible_active",
            sequential_only=seq_only,
        )
