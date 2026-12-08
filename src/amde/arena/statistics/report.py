"""Statistical audit report builder for Arena tracks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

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
