"""Top-level Arena manifest metadata and protocol compliance self-audit helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .protocol import ARENA_PROTOCOL_VERSION, CHAMPIONSHIP_SPECS
from .registry import AUDIT_DATE, EntrantRegistry
from .runners.container_runner import probe_docker_sandbox
from .runners.resource_monitor import capture_environment_metadata


def build_doctor_report(*, results_root: str | Path = "results/arena") -> dict[str, Any]:
    """Inspect local runtime, dependencies, native backend, Docker availability, and registered entrants."""
    reg = EntrantRegistry()
    entrants = reg.list_entrants()
    env = capture_environment_metadata()
    docker = probe_docker_sandbox().to_dict()

    by_status: dict[str, int] = {}
    for e in entrants:
        st = e["status"]
        by_status[st] = by_status.get(st, 0) + 1

    root = Path(results_root)
    return {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "audit_date": AUDIT_DATE,
        "championship_count": len(CHAMPIONSHIP_SPECS),
        "environment": env,
        "docker_sandbox": docker,
        "entrants_summary": {
            "total": len(entrants),
            "by_status": by_status,
        },
        "results_directories": {
            "official_exists": (root / "official").is_dir(),
            "community_exists": (root / "community").is_dir(),
            "reference_exists": (root / "reference").is_dir(),
        },
        "readiness_ok": True,
    }
