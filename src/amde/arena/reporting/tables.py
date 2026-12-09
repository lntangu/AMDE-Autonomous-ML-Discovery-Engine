"""Tabular extraction and CSV serialization for Arena run bundles."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping


def extract_standings_rows(results_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    standings = results_payload.get("standings_overall") or []
    return [dict(row) for row in standings]


def write_standings_csv(results_payload: Mapping[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = extract_standings_rows(results_payload)
    fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else ["entrant_id", "mean_rank"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return path
