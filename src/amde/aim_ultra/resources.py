"""Deprecated compatibility facade re-exporting canonical `resource_v2.py` symbols."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import ResourceBudget, ResourceSnapshot
from .resource_v2 import (
    HostResourceState,
    ResourceControllerV2,
    ResourceUsageTotals,
    THREAD_LIMIT_ENV_VARS,
    _ALLOWED_BASELINE_ENV_KEYS,
    _SECRET_ENV_SUBSTRINGS,
    probe_host_resources,
    sample_process_memory_mib,
    scrub_environment,
)


class CentralResourceController:
    """Deprecated compatibility facade delegating 100% to canonical `ResourceControllerV2`.

    Retains legacy API (`budget`, `disk_root`, `reserve`, `check_heavy_ram_headroom`,
    `record_snapshot`, `check_compliance`, `snapshot_totals`) without maintaining a
    second lock, counter set, or competing resource-control authority.
    """

    def __init__(self, budget: ResourceBudget | None = None, *, disk_root: str | Path | None = None) -> None:
        self._delegate = ResourceControllerV2.from_budget(budget, disk_root=disk_root, profile_id="LEGACY_FACADE")

    @property
    def canonical_controller(self) -> Any:
        return self._delegate

    @property
    def budget(self) -> ResourceBudget:
        return self._delegate.budget

    @property
    def disk_root(self) -> Path:
        return self._delegate.disk_root

    @property
    def profile(self) -> Any:
        return self._delegate.profile

    def check_heavy_ram_headroom(self) -> HostResourceState:
        return self._delegate.check_heavy_ram_headroom()

    def reserve(
        self,
        component: str,
        *,
        threads: int = 1,
        processes: int = 0,
        disk_mib: float = 0.0,
        api_tokens: int = 0,
        cost_usd: float = 0.0,
        heavy: bool = False,
        require_gpu: bool = False,
    ) -> Any:
        return self._delegate.reserve(
            component,
            threads=threads,
            processes=processes,
            disk_mib=disk_mib,
            api_tokens=api_tokens,
            cost_usd=cost_usd,
            heavy=heavy,
            require_gpu=require_gpu,
        )

    def record_snapshot(self, component: str, snap: ResourceSnapshot) -> None:
        self._delegate.record_snapshot(component, snap)

    def check_compliance(
        self,
        snap: ResourceSnapshot,
        *,
        require_job_object_on_windows: bool = True,
        require_measured_memory: bool = True,
    ) -> tuple[bool, tuple[str, ...]]:
        return self._delegate.check_compliance(
            snap,
            require_job_object_on_windows=require_job_object_on_windows,
            require_measured_memory=require_measured_memory,
        )

    def snapshot_totals(self) -> dict[str, Any]:
        return self._delegate.snapshot_totals()

    def snapshot(self) -> dict[str, Any]:
        return self._delegate.snapshot()
