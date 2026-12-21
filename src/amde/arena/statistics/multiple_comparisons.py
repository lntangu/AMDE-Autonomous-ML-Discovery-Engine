"""Multiple-comparison Holm-Bonferroni correction wrapper."""

from __future__ import annotations

from amde.research.statistics import holm_bonferroni


def adjust_holm(p_values: dict[str, float], *, alpha: float = 0.05) -> dict[str, dict[str, float | bool]]:
    """Apply Holm step-down adjustment across confirmatory pairwise comparisons."""
    if not p_values:
        return {}
    adjusted = holm_bonferroni(p_values)
    out: dict[str, dict[str, float | bool]] = {}
    for k, item in adjusted.items():
        p_adj = float(item["p_adjusted"])
        out[k] = {
            "p_value": round(float(item["p_value"]), 6),
            "p_adjusted": round(p_adj, 6),
            "significant": p_adj <= alpha,
        }
    return out
