"""Resource-adaptive execution profiles and OS thread-budget management for AMDE v6."""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterator, Optional

from .hardware import HardwareCapabilities, HardwareTier, detect_hardware_capabilities


class ExecutionProfile(str, Enum):
    """User-selectable or auto-detected execution resource profile."""

    AUTO = "auto"
    LOW_RESOURCE = "low_resource"
    BALANCED = "balanced"
    HIGH_PERFORMANCE = "high_performance"


@dataclass(frozen=True)
class ResourceOverrides:
    """Explicit manual overrides for advanced hardware tuning or testing."""

    max_workers: Optional[int] = None
    blas_threads: Optional[int] = None
    memory_budget_mb: Optional[float] = None
    backend: Optional[str] = None
    allow_gpu: Optional[bool] = None
    allow_native: Optional[bool] = None
    allow_multiprocessing: Optional[bool] = None
    explicit_budget_override: Optional[int] = None


@dataclass(frozen=True)
class ResourcePlan:
    """Concrete, bounded resource allocation plan produced by the scheduler."""

    requested_profile: ExecutionProfile
    effective_profile: ExecutionProfile
    tier: HardwareTier
    max_workers: int
    blas_threads: int
    memory_budget_mb: float
    allow_gpu: bool
    allow_native: bool
    allow_multiprocessing: bool
    prefer_in_place: bool
    backend_override: Optional[str] = None
    budget_change_notice: Optional[str] = None
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["requested_profile"] = self.requested_profile.value
        payload["effective_profile"] = self.effective_profile.value
        payload["tier"] = self.tier.value
        return payload


def _parse_profile(profile: ExecutionProfile | str) -> ExecutionProfile:
    if isinstance(profile, ExecutionProfile):
        return profile
    normalized = str(profile).strip().lower()
    for item in ExecutionProfile:
        if item.value == normalized:
            return item
    raise ValueError(
        f"Unsupported execution profile {profile!r}; expected one of {[p.value for p in ExecutionProfile]}"
    )


def build_resource_plan(
    caps: Optional[HardwareCapabilities] = None,
    profile: ExecutionProfile | str = ExecutionProfile.AUTO,
    overrides: Optional[ResourceOverrides] = None,
) -> ResourcePlan:
    """Construct a safe, non-monopolizing resource plan from hardware capabilities."""
    hw = caps or detect_hardware_capabilities()
    requested = _parse_profile(profile)
    ov = overrides or ResourceOverrides()

    if requested == ExecutionProfile.AUTO:
        if hw.tier == HardwareTier.TIER_0_CONSTRAINED:
            effective = ExecutionProfile.LOW_RESOURCE
        elif hw.tier in (HardwareTier.TIER_1_ENTRY, HardwareTier.TIER_2_MAINSTREAM):
            effective = ExecutionProfile.BALANCED
        else:
            effective = ExecutionProfile.HIGH_PERFORMANCE
    else:
        effective = requested

    cores = max(1, int(hw.effective_cpu_cores))
    avail_ram = max(256.0, float(hw.effective_available_ram_mb))

    if effective == ExecutionProfile.LOW_RESOURCE:
        workers = 1
        blas_threads = 1
        mem_budget = round(min(512.0, max(128.0, 0.35 * avail_ram)), 1)
        allow_gpu = False
        allow_mp = False
        prefer_in_place = True
        rationale = "Constrained/low-resource profile: single worker, 1 BLAS thread, strict RAM cap."
    elif effective == ExecutionProfile.BALANCED:
        # Leave headroom so interactive desktop and OS services remain responsive.
        workers = max(1, min(4, cores // 2 if cores >= 4 else 1))
        blas_threads = 1 if workers > 1 else max(1, min(2, cores))
        mem_budget = round(min(4096.0, max(256.0, 0.50 * avail_ram)), 1)
        allow_gpu = bool(hw.gpu_available and hw.tier in (HardwareTier.TIER_2_MAINSTREAM, HardwareTier.TIER_3_HIGH_PERF, HardwareTier.TIER_4_WORKSTATION))
        allow_mp = bool(hw.multiprocessing_available and cores >= 4 and avail_ram >= 2048.0)
        prefer_in_place = True
        rationale = f"Balanced profile on {hw.tier.value}: capped workers={workers} to prevent oversubscription."
    else:
        # HIGH_PERFORMANCE: use more cores while retaining >= 1 core headroom when cores > 2.
        workers = max(1, cores - 1 if cores > 2 else cores)
        blas_threads = 1 if workers > 1 else cores
        mem_budget = round(max(512.0, 0.75 * avail_ram), 1)
        allow_gpu = bool(hw.gpu_available)
        allow_mp = bool(hw.multiprocessing_available and cores >= 4 and avail_ram >= 2048.0)
        prefer_in_place = True
        rationale = f"High-performance profile on {hw.tier.value}: workers={workers}/{cores}, 75% available RAM cap."

    allow_native = bool(hw.native_c_available)

    if ov.max_workers is not None:
        workers = max(1, min(int(ov.max_workers), cores))
        if workers > 1 and ov.blas_threads is None:
            blas_threads = 1
    if ov.blas_threads is not None:
        blas_threads = max(1, min(int(ov.blas_threads), cores))
    if ov.memory_budget_mb is not None:
        mem_budget = round(max(64.0, float(ov.memory_budget_mb)), 1)
    if ov.allow_gpu is not None:
        allow_gpu = bool(ov.allow_gpu and hw.gpu_available)
    if ov.allow_native is not None:
        allow_native = bool(ov.allow_native and hw.native_c_available)
    if ov.allow_multiprocessing is not None:
        allow_mp = bool(ov.allow_multiprocessing and hw.multiprocessing_available)

    budget_notice: Optional[str] = None
    if ov.explicit_budget_override is not None:
        budget_notice = (
            f"User explicitly configured evaluation budget={int(ov.explicit_budget_override)}; "
            "scheduler did not alter scientific search or validation criteria."
        )

    return ResourcePlan(
        requested_profile=requested,
        effective_profile=effective,
        tier=hw.tier,
        max_workers=workers,
        blas_threads=blas_threads,
        memory_budget_mb=mem_budget,
        allow_gpu=allow_gpu,
        allow_native=allow_native,
        allow_multiprocessing=allow_mp,
        prefer_in_place=prefer_in_place,
        backend_override=ov.backend,
        budget_change_notice=budget_notice,
        rationale=rationale,
    )


_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@contextlib.contextmanager
def scoped_thread_limits(blas_threads: int) -> Iterator[None]:
    """Bound BLAS/OpenMP (and already-loaded Torch) thread counts within scope."""
    threads = max(1, int(blas_threads))
    previous = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
    prev_torch_threads: Optional[int] = None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            prev_torch_threads = int(torch_mod.get_num_threads())
            torch_mod.set_num_threads(threads)
        except Exception:
            prev_torch_threads = None

    for var in _THREAD_ENV_VARS:
        os.environ[var] = str(threads)
    try:
        yield
    finally:
        for var, old_val in previous.items():
            if old_val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old_val
        if torch_mod is not None and prev_torch_threads is not None:
            try:
                torch_mod.set_num_threads(prev_torch_threads)
            except Exception:
                pass
