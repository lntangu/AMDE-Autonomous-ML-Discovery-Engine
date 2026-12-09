"""Paired hypothesis tests over independent datasets/task families."""

from __future__ import annotations

from typing import Any

from amde.research.statistics import paired_sign_flip


def paired_cluster_comparison(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    *,
    n_seeds: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare entrant A minus entrant B over shared independent clusters with seed guard."""
    shared = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if len(shared) < 2 or int(n_seeds) < 2:
        diffs = [scores_a[u] - scores_b[u] for u in shared]
        return {
            "significance_valid": False,
            "reason": (
                f"Statistical significance requires >= 2 seeds and >= 2 independent units "
                f"(got n_seeds={n_seeds}, n_units={len(shared)})."
            ),
            "n_units": len(shared),
            "n_seeds": int(n_seeds),
            "mean_diff": round(sum(diffs) / max(1, len(diffs)), 6) if diffs else 0.0,
            "p_value": 1.0,
        }
    diffs = [float(scores_a[u] - scores_b[u]) for u in shared]
    res = paired_sign_flip(diffs, seed=seed)
    return {
        "significance_valid": True,
        "method": res["method"],
        "n_units": len(shared),
        "n_seeds": int(n_seeds),
        "mean_diff": round(float(res["mean_difference"]), 6),
        "p_value": round(float(res["p_value"]), 6),
    }
