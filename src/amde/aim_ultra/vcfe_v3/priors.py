"""FIX-005 — Explicit hierarchical single/multi hypothesis prior.

Mathematical form:
    P(S) = P(category(S)) * P(S | category(S))
where:
    - p_single + p_multi = 1.0 (for faulty baseline states; NO_FAULT gets 0.0)
    - sum_{len(S) == 1} P(S | single) = 1.0
    - sum_{len(S) == 2} P(S | multi)  = 1.0
Multiplicity (36 pairs vs 9 singles) can NEVER silently invert aggregate class mass!

Distinction preserved explicitly:
- `benchmark_prevalence` (p_single=0.75, p_multi=0.25) matches the identifiable benchmark
  distribution (54/72 single, 18/72 multi) — it is NOT a claimed real-world deployment prior!
- `equal_category` (0.50 / 0.50) is the neutral reference control.
- `conservative_multi` (0.85 / 0.15) favors parsimonious single-fault explanations.
- `legacy_v2_unnormalized` reproduces V2's implicit (w_single=1.0, w_multi=0.55) => 0.3125/0.6875
  strictly as a historical comparison control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..contracts import CanonicalRecord, ContractValidationError, SCHEMA_VERSION, require_finite_float
from ..vcfe_v2.engine import ALL_HYPS, HYPOTHESIS_KEYS, PAIR_HYPS, SINGLE_HYPS, hyp_key

PRIOR_VERSION_V3 = "vcfe-v3-hier-prior-1.0.0"


@dataclass(frozen=True)
class HierarchicalPriorV3(CanonicalRecord):
    prior_id: str
    interpretation: str  # benchmark_prevalence | neutral_control | parsimonious | legacy_comparison | sensitivity
    p_single: float
    p_multi: float
    within_single: dict[str, float]
    within_multi: dict[str, float]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_finite_float(self.p_single, "p_single", min_value=0.0, max_value=1.0)
        require_finite_float(self.p_multi, "p_multi", min_value=0.0, max_value=1.0)
        if abs((self.p_single + self.p_multi) - 1.0) > 1e-9:
            raise ContractValidationError(
                f"Hierarchical prior requires p_single + p_multi == 1.0, got {self.p_single} + {self.p_multi}"
            )
        if len(self.within_single) != len(SINGLE_HYPS):
            raise ContractValidationError(f"Expected {len(SINGLE_HYPS)} single hypotheses")
        if len(self.within_multi) != len(PAIR_HYPS):
            raise ContractValidationError(f"Expected {len(PAIR_HYPS)} pair hypotheses")
        if abs(sum(self.within_single.values()) - 1.0) > 1e-9:
            raise ContractValidationError("within_single must sum to 1.0")
        if abs(sum(self.within_multi.values()) - 1.0) > 1e-9:
            raise ContractValidationError("within_multi must sum to 1.0")
        if any(v < 0.0 for v in self.within_single.values()) or any(v < 0.0 for v in self.within_multi.values()):
            raise ContractValidationError("Prior probabilities must be non-negative")

    def full_hypothesis_prior(self, *, allow_multi: bool = True) -> dict[str, float]:
        """Return exact normalized 46-hypothesis distribution over `HYPOTHESIS_KEYS`."""
        out = {k: 0.0 for k in HYPOTHESIS_KEYS}
        if not allow_multi:
            for k, p in self.within_single.items():
                out[k] = float(p)
            return out
        for k, p in self.within_single.items():
            out[k] = self.p_single * float(p)
        for k, p in self.within_multi.items():
            out[k] = self.p_multi * float(p)
        return out

    def aggregate_class_mass(self, *, allow_multi: bool = True) -> dict[str, float]:
        full = self.full_hypothesis_prior(allow_multi=allow_multi)
        s_mass = sum(full[hyp_key(h)] for h in SINGLE_HYPS)
        m_mass = sum(full[hyp_key(h)] for h in PAIR_HYPS)
        return {"p_single_actual": round(s_mass, 12), "p_multi_actual": round(m_mass, 12)}


def make_hierarchical_prior(
    prior_id: str,
    *,
    p_single: float,
    interpretation: str,
    single_weights: Mapping[str, float] | None = None,
    pair_compatibility: Mapping[str, float] | None = None,
) -> HierarchicalPriorV3:
    """Construct a normalized hierarchical prior from category mass + optional within-category weights."""
    require_finite_float(p_single, "p_single", min_value=0.0, max_value=1.0)
    p_multi = round(1.0 - float(p_single), 12)
    p_single_c = round(1.0 - p_multi, 12)

    s_raw = {hyp_key(h): (float(single_weights.get(hyp_key(h), 1.0)) if single_weights else 1.0) for h in SINGLE_HYPS}
    s_tot = sum(s_raw.values())
    if s_tot <= 0.0 or any(v < 0.0 for v in s_raw.values()):
        raise ContractValidationError("within-single weights must be non-negative with positive sum")
    w_single = {k: v / s_tot for k, v in sorted(s_raw.items())}

    m_raw = {hyp_key(h): (float(pair_compatibility.get(hyp_key(h), 1.0)) if pair_compatibility else 1.0) for h in PAIR_HYPS}
    m_tot = sum(m_raw.values())
    if m_tot <= 0.0 or any(v < 0.0 for v in m_raw.values()):
        raise ContractValidationError("within-multi weights must be non-negative with positive sum")
    w_multi = {k: v / m_tot for k, v in sorted(m_raw.items())}

    return HierarchicalPriorV3(
        prior_id=prior_id,
        interpretation=interpretation,
        p_single=p_single_c,
        p_multi=p_multi,
        within_single=w_single,
        within_multi=w_multi,
    )


def get_prior_presets_v3() -> dict[str, HierarchicalPriorV3]:
    """Return all prespecified Iteration #3 hierarchical priors (zero eval-label tuning)."""
    # Legacy V2 effective mass: (9 * 1.0) / (9 * 1.0 + 36 * 0.55) = 9 / 28.8 = 0.3125
    legacy_p_single = (len(SINGLE_HYPS) * 1.0) / (len(SINGLE_HYPS) * 1.0 + len(PAIR_HYPS) * 0.55)
    return {
        "benchmark_prevalence": make_hierarchical_prior(
            "benchmark_prevalence",
            p_single=0.75,
            interpretation="benchmark_prevalence_only_not_deployment_claim",
        ),
        "equal_category": make_hierarchical_prior(
            "equal_category",
            p_single=0.50,
            interpretation="neutral_reference_control",
        ),
        "conservative_multi": make_hierarchical_prior(
            "conservative_multi",
            p_single=0.85,
            interpretation="parsimonious_single_fault_preference",
        ),
        "legacy_v2_unnormalized": make_hierarchical_prior(
            "legacy_v2_unnormalized",
            p_single=legacy_p_single,
            interpretation="legacy_comparison_control_only",
        ),
    }


def make_prior_sensitivity_grid_v3(
    p_multi_values: Sequence[float] = (0.10, 0.25, 0.50, 0.6875),
) -> list[HierarchicalPriorV3]:
    return [
        make_hierarchical_prior(
            f"sens_pmulti_{pm:.4f}",
            p_single=1.0 - float(pm),
            interpretation="sensitivity_grid",
        )
        for pm in p_multi_values
    ]


def compute_posterior_tv_distance(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    return round(0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in HYPOTHESIS_KEYS), 6)
