"""Statistical audit report builder for Arena tracks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from ..protocol import ChampionshipVerdict
from .bootstrap import clustered_bootstrap_mean_ci
from .multiple_comparisons import adjust_holm
from .paired_tests import paired_cluster_comparison


def build_statistical_audit(
    records: Sequence[Mapping[str, Any]],
    *,
    reference_entrant: str,
    n_seeds: int,
    unit_key: str = "task_id",
    score_key: str = "score",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Produce clustered CIs and Holm-adjusted paired tests against a reference entrant."""
    by_ent_unit: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.get("status") != "ok":
            continue
        val = rec.get(score_key)
        if isinstance(val, (int, float)):
            by_ent_unit[str(rec["entrant_id"])][str(rec[unit_key])].append(float(val))

    unit_means: dict[str, dict[str, float]] = {
        ent: {u: sum(vs) / len(vs) for u, vs in ump.items()}
        for ent, ump in by_ent_unit.items()
    }

    cis: dict[str, Any] = {}
    for ent, ump in sorted(by_ent_unit.items()):
        cis[ent] = clustered_bootstrap_mean_ci(ump)

    comparisons: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    ref_units = unit_means.get(reference_entrant, {})
    for ent in sorted(unit_means.keys()):
        if ent == reference_entrant:
            continue
        comp = paired_cluster_comparison(unit_means[ent], ref_units, n_seeds=n_seeds)
        comparisons[ent] = comp
        if comp["significance_valid"]:
            raw_p[ent] = float(comp["p_value"])

    holm = adjust_holm(raw_p, alpha=alpha)
    for ent, adj in holm.items():
        comparisons[ent].update(adj)

    return {
        "reference_entrant": reference_entrant,
        "alpha": alpha,
        "n_seeds": int(n_seeds),
        "significance_valid": int(n_seeds) >= 2 and len(ref_units) >= 2,
        "clustered_bootstrap_cis": cis,
        "pairwise_vs_reference": comparisons,
    }


def determine_championship_verdict(
    records: Sequence[Mapping[str, Any]],
    ranking: Sequence[Mapping[str, Any]],
    *,
    n_seeds: int,
    unit_key: str = "task_id",
    score_key: str = "score",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute a statistically grounded ChampionshipVerdict without hype."""
    completed = [r for r in ranking if float(r.get("completion_rate", 0.0)) > 0.0]
    if len(completed) < 2:
        return {
            "verdict": ChampionshipVerdict.INCOMPLETE.value,
            "leader": completed[0]["entrant_id"] if completed else None,
            "runner_up": None,
            "top_vs_second": None,
            "reason": f"Need at least 2 completed entrants for a valid verdict (got {len(completed)}).",
        }

    top = completed[0]
    second = completed[1]
    top_id = str(top["entrant_id"])
    second_id = str(second["entrant_id"])

    by_ent_unit: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.get("status") != "ok":
            continue
        ent = str(rec.get("entrant_id"))
        if ent not in (top_id, second_id):
            continue
        val = rec.get(score_key)
        if isinstance(val, (int, float)):
            by_ent_unit[ent][str(rec[unit_key])].append(float(val))

    top_units = {u: sum(vs) / len(vs) for u, vs in by_ent_unit.get(top_id, {}).items()}
    sec_units = {u: sum(vs) / len(vs) for u, vs in by_ent_unit.get(second_id, {}).items()}
    comp = paired_cluster_comparison(top_units, sec_units, n_seeds=int(n_seeds))

    if not comp.get("significance_valid"):
        return {
            "verdict": ChampionshipVerdict.INCOMPLETE.value,
            "leader": top_id,
            "runner_up": second_id,
            "top_vs_second": comp,
            "reason": str(comp.get("reason") or "Insufficient seeds or independent units for statistical verdict."),
        }

    p_val = float(comp.get("p_value", 1.0))
    mean_diff = float(comp.get("mean_diff", 0.0))
    rank_gap = abs(float(top.get("mean_rank") or 0.0) - float(second.get("mean_rank") or 0.0))

    if p_val <= alpha and mean_diff > 0.0 and rank_gap > 1e-6:
        verdict = ChampionshipVerdict.VERIFIED_WINNER.value
        reason = (
            f"{top_id} leads {second_id} with mean paired diff={mean_diff:+.4f} "
            f"across {comp['n_units']} units (paired sign-flip p={p_val:.4f} <= {alpha})."
        )
    elif rank_gap <= 1e-6 or abs(mean_diff) <= 1e-4:
        verdict = ChampionshipVerdict.VERIFIED_TIE.value
        reason = (
            f"{top_id} and {second_id} are statistically tied (rank_gap={rank_gap:.4f}, "
            f"mean_diff={mean_diff:+.4f}, p={p_val:.4f})."
        )
    else:
        verdict = ChampionshipVerdict.INCONCLUSIVE.value
        reason = (
            f"{top_id} has lower mean rank than {second_id}, but difference is not statistically "
            f"significant at alpha={alpha} (mean_diff={mean_diff:+.4f}, p={p_val:.4f}, n_units={comp['n_units']})."
        )

    return {
        "verdict": verdict,
        "leader": top_id,
        "runner_up": second_id,
        "top_vs_second": comp,
        "reason": reason,
    }
