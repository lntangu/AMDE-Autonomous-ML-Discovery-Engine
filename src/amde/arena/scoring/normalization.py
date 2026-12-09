"""Per-task score normalization and normalized regret calculation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


def normalize_task_scores(
    records: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "score",
    unit_key: str = "task_id",
    entrant_key: str = "entrant_id",
) -> list[dict[str, Any]]:
    """Compute per-unit [0, 1] normalized score and normalized regret (1 - normalized)."""
    by_unit: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec.get("status") != "ok":
            continue
        val = rec.get(score_key)
        if isinstance(val, (int, float)):
            by_unit[str(rec[unit_key])].append(float(val))

    unit_bounds: dict[str, tuple[float, float]] = {}
    for unit_id, vals in by_unit.items():
        unit_bounds[unit_id] = (min(vals), max(vals))

    enriched: list[dict[str, Any]] = []
    for rec in records:
        copy_rec = dict(rec)
        unit_id = str(rec[unit_key])
        if rec.get("status") == "ok" and isinstance(rec.get(score_key), (int, float)) and unit_id in unit_bounds:
            lo, hi = unit_bounds[unit_id]
            val = float(rec[score_key])
            if abs(hi - lo) <= 1e-12:
                norm = 1.0
                regret = 0.0
            else:
                norm = (val - lo) / (hi - lo)
                regret = 1.0 - norm
            copy_rec["normalized_score"] = round(norm, 6)
            copy_rec["normalized_regret"] = round(regret, 6)
        else:
            copy_rec["normalized_score"] = 0.0
            copy_rec["normalized_regret"] = 1.0
        enriched.append(copy_rec)
    return enriched
