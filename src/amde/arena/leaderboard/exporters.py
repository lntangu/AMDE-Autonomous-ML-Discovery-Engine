"""JSON and CSV exporters for built AMDE Championship Arena leaderboards."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from ..artifacts.hashing import write_rfc8259_json


def export_leaderboard_bundle(
    leaderboard_payload: Mapping[str, Any],
    *,
    json_path: str | Path,
    csv_path: str | Path | None = None,
) -> dict[str, str]:
    """Export leaderboard payload to strict RFC 8259 JSON and optional flattened CSV."""
    jp = Path(json_path)
    write_rfc8259_json(jp, dict(leaderboard_payload))
    out: dict[str, str] = {"json_path": str(jp)}

    if csv_path is not None:
        cp = Path(csv_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for cval, sec in (leaderboard_payload.get("official_championships") or {}).items():
            for st in sec.get("standings") or []:
                rows.append({"championship": cval, "tier": "official", **st})
        for cval, runs in (leaderboard_payload.get("unofficial_community_runs") or {}).items():
            for run in runs:
                for st in run.get("standings_overall") or []:
                    rows.append(
                        {
                            "championship": cval,
                            "tier": run.get("officiality", "SMOKE_NON_OFFICIAL"),
                            "run_id": run.get("run_id", ""),
                            **st,
                        }
                    )
        fieldnames = (
            sorted({k for r in rows for k in r.keys()})
            if rows
            else ["championship", "tier", "status"]
        )
        with cp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            if rows:
                for r in rows:
                    writer.writerow({k: r.get(k, "") for k in fieldnames})
            else:
                writer.writerow({"championship": "all", "tier": "official", "status": "NO OFFICIAL CHAMPIONSHIP RESULTS YET"})
        out["csv_path"] = str(cp)

    return out
