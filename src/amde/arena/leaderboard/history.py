"""Append-only leaderboard snapshot history log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..artifacts.hashing import canonical_json_sha256, safe_json_dumps


def append_leaderboard_history(
    history_path: str | Path,
    leaderboard_payload: Mapping[str, Any],
) -> Path:
    """Append an immutable JSONL snapshot record containing timestamp and canonical SHA-256."""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "generated_utc": leaderboard_payload.get("generated_utc", ""),
        "protocol_version": leaderboard_payload.get("protocol_version", ""),
        "official_counts": {
            k: int(v.get("official_run_count", 0))
            for k, v in (leaderboard_payload.get("official_championships") or {}).items()
        },
        "payload_sha256": canonical_json_sha256(leaderboard_payload),
    }
    line = safe_json_dumps(record, indent=None)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return path
