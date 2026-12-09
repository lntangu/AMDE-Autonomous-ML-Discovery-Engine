"""Mean/median task ranking, pairwise W/L/T, and secondary Elo computation."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, median
from typing import Any, Mapping, Sequence


def compute_task_ranks_and_elo(
    records: Sequence[Mapping[str, Any]],
    *,
    entrant_key: str = "entrant_id",
    unit_key: str = "task_id",
    score_key: str = "score",
    tie_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compute per-unit average scores across seeds, dense competition ranks, pairwise W/L/T, and Elo."""
    by_unit_entrant: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    all_entrants: set[str] = set()
    fail_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)

    for rec in records:
        ent = str(rec[entrant_key])
        unit = str(rec[unit_key])
        all_entrants.add(ent)
        total_counts[ent] += 1
        if rec.get("status") == "ok" and isinstance(rec.get(score_key), (int, float)) and math.isfinite(float(rec[score_key])):
            by_unit_entrant[unit][ent].append(float(rec[score_key]))
        else:
            fail_counts[ent] += 1

    ranks_per_entrant: dict[str, list[float]] = defaultdict(list)
    unit_scores: dict[str, dict[str, float]] = defaultdict(dict)
    elo: dict[str, float] = {e: 1500.0 for e in sorted(all_entrants)}
    pairwise_wlt: dict[str, dict[str, list[int]]] = {
        a: {b: [0, 0, 0] for b in sorted(all_entrants) if b != a}
        for a in sorted(all_entrants)
    }

    units = sorted(by_unit_entrant.keys())
    for unit in units:
        unit_means: list[tuple[str, float]] = []
        for ent in sorted(all_entrants):
            vals = by_unit_entrant[unit].get(ent)
            if vals:
                m = sum(vals) / len(vals)
                unit_scores[ent][unit] = m
                unit_means.append((ent, m))
            else:
                # Failed/timed-out entrant receives worst possible effective value (-inf) without silent exclusion
                unit_means.append((ent, float("-inf")))

        # Higher score -> rank 1, tie-averaged
        ordered = sorted(unit_means, key=lambda kv: kv[1], reverse=True)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered):
                if ordered[i][1] == float("-inf") and ordered[j][1] == float("-inf"):
                    j += 1
                elif abs(ordered[i][1] - ordered[j][1]) <= tie_tol:
                    j += 1
                else:
                    break
            avg_rank = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_per_entrant[ordered[k][0]].append(avg_rank)
            i = j

        # Pairwise W/L/T & secondary Elo update over unit
        ent_list = sorted(all_entrants)
        for idx_a, a in enumerate(ent_list):
            sa = unit_scores[a].get(unit, float("-inf"))
            for b in ent_list[idx_a + 1 :]:
                sb = unit_scores[b].get(unit, float("-inf"))
                if sa == float("-inf") and sb == float("-inf"):
                    outcome_a = 0.5
                    pairwise_wlt[a][b][2] += 1
                    pairwise_wlt[b][a][2] += 1
                elif sa > sb + tie_tol:
                    outcome_a = 1.0
                    pairwise_wlt[a][b][0] += 1
                    pairwise_wlt[b][a][1] += 1
                elif sb > sa + tie_tol:
                    outcome_a = 0.0
                    pairwise_wlt[a][b][1] += 1
                    pairwise_wlt[b][a][0] += 1
                else:
                    outcome_a = 0.5
                    pairwise_wlt[a][b][2] += 1
                    pairwise_wlt[b][a][2] += 1

                ea = 1.0 / (1.0 + 10.0 ** ((elo[b] - elo[a]) / 400.0))
                k_factor = 16.0
                elo[a] += k_factor * (outcome_a - ea)
                elo[b] += k_factor * ((1.0 - outcome_a) - (1.0 - ea))

    summary: list[dict[str, Any]] = []
    for ent in sorted(all_entrants):
        r_list = ranks_per_entrant.get(ent, [])
        w_tot = sum(wlt[0] for wlt in pairwise_wlt[ent].values())
        l_tot = sum(wlt[1] for wlt in pairwise_wlt[ent].values())
        t_tot = sum(wlt[2] for wlt in pairwise_wlt[ent].values())
        matches = max(1, w_tot + l_tot + t_tot)
        tot_runs = max(1, total_counts[ent])
        fails = fail_counts[ent]
        summary.append(
            {
                "entrant_id": ent,
                "mean_rank": round(mean(r_list), 4) if r_list else None,
                "median_rank": round(median(r_list), 4) if r_list else None,
                "elo_secondary": round(elo[ent], 1),
                "pairwise_wlt": [w_tot, l_tot, t_tot],
                "pairwise_win_rate": round((w_tot + 0.5 * t_tot) / matches, 4),
                "completion_rate": round((tot_runs - fails) / tot_runs, 4),
                "failures": fails,
                "total_runs": tot_runs,
                "n_units": len(units),
            }
        )

    summary.sort(key=lambda row: (row["mean_rank"] if row["mean_rank"] is not None else 1e9, -row["pairwise_win_rate"]))
    return {
        "ranking": summary,
        "pairwise_matrix": pairwise_wlt,
        "unit_scores": {ent: {u: round(v, 6) for u, v in mp.items()} for ent, mp in unit_scores.items()},
    }
