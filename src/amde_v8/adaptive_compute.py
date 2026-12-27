"""Phase AK: Adaptive Compute Planner, Thread Budgeting & Truthful OS Enforcement Probe.

Reuses `amde_v75.resources.ResourceControllerV2` as the single enforcement authority.
Never imports `torch` or CUDA (`nvidia-smi` probed via bounded subprocess only).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import platform
import shutil
import subprocess
import threading
import time
from typing import Any

from amde_v75.core import ValidationError
from amde_v75.resources import (
    EnforcementLevel,
    HardMemoryEnforcementUnavailableError,
    ResourceControllerV2,
    ResourceProfile,
)

THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


class CancellationToken:
    """Thread-safe cancellation + deadline propagation handle."""

    def __init__(self, *, deadline_s: float | None = None) -> None:
        import math

        if deadline_s is not None:
            if isinstance(deadline_s, bool) or not isinstance(deadline_s, (int, float)) or not math.isfinite(float(deadline_s)) or float(deadline_s) < 0.0:
                raise ValueError(f"deadline_s must be finite and >= 0, got {deadline_s!r}")
        self._event = threading.Event()
        self._deadline = (time.monotonic() + float(deadline_s)) if deadline_s is not None else None

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set() or (self._deadline is not None and time.monotonic() >= self._deadline)

    def remaining_s(self) -> float | None:
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())


def probe_gpu_bounded(*, timeout_s: float = 3.0) -> dict[str, Any]:
    """Probe NVIDIA GPU presence via `nvidia-smi` without importing torch/CUDA."""
    import math

    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "backend": "none", "reason": "nvidia_smi_not_found"}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "backend": "nvidia_smi_error", "reason": proc.stderr.strip()[:200]}
        gpus = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                gpus.append({"name": parts[0], "total_mb": parts[1], "free_mb": parts[2]})
        return {"available": bool(gpus), "backend": "nvidia_smi", "gpus": gpus}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "backend": "probe_error", "reason": str(exc)[:200]}


def probe_os_hard_limit_capability() -> dict[str, Any]:
    """Report actual OS hard memory-limit support honestly without fabricating enforcement."""
    sys_name = platform.system()
    rep = ResourceControllerV2().verify_enforcement(require_hard_limit=False)
    win_job_api = False
    if sys_name == "Windows":
        try:
            import ctypes

            win_job_api = hasattr(ctypes.windll.kernel32, "CreateJobObjectW")
        except (AttributeError, OSError):
            win_job_api = False
    return {
        "platform": sys_name,
        "enforcement_level": rep.enforcement_level.value,
        "memory_limit_enforced": rep.memory_limit_enforced,
        "windows_job_object_api_present": win_job_api,
        "windows_job_object_applied": False,
        "cgroup_v2_writable": rep.cgroup_v2_writable,
        "reason": rep.reason,
    }


@dataclass(frozen=True)
class ComputePlan:
    selected_device: str
    max_threads: int
    thread_env: dict[str, str]
    memory_report: dict[str, Any]
    gpu_probe: dict[str, Any]
    enforcement_verified: bool
    deadline_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_adaptive_compute(
    *,
    requested_memory_mb: float = 512.0,
    configured_limit_mb: float = 2048.0,
    max_threads: int | None = None,
    allow_gpu: bool = False,
    require_hard_limit: bool = False,
    deadline_s: float | None = None,
) -> ComputePlan:
    if isinstance(requested_memory_mb, bool) or not math.isfinite(float(requested_memory_mb)) or float(requested_memory_mb) <= 0.0:
        raise ValidationError("requested_memory_mb must be finite and > 0")
    if isinstance(configured_limit_mb, bool) or not math.isfinite(float(configured_limit_mb)) or float(configured_limit_mb) <= 0.0:
        raise ValidationError("configured_limit_mb must be finite and > 0")
    if max_threads is not None and (isinstance(max_threads, bool) or not isinstance(max_threads, int) or max_threads < 1):
        raise ValidationError("max_threads must be a non-bool integer >= 1")
    if deadline_s is not None and (isinstance(deadline_s, bool) or not math.isfinite(float(deadline_s)) or float(deadline_s) < 0.0):
        raise ValidationError("deadline_s must be finite and >= 0")
    cpus = os.cpu_count() or 1
    threads = max(1, min(cpus, max_threads if max_threads is not None else min(4, cpus)))
    rc = ResourceControllerV2(
        ResourceProfile(
            max_threads=threads,
            requested_memory_mb=requested_memory_mb,
            configured_limit_mb=configured_limit_mb,
            require_hard_limit=require_hard_limit,
        )
    )
    mem_rep = rc.verify_enforcement(require_hard_limit=require_hard_limit)
    # Close documented RC1 edge case: only treat ENFORCED as verified when kernel cap <= configured cap.
    cap_sufficient = (
        mem_rep.os_enforced_limit_mb is not None
        and mem_rep.os_enforced_limit_mb <= configured_limit_mb
    )
    enforced_strict = bool(
        mem_rep.memory_limit_enforced
        and mem_rep.enforcement_level == EnforcementLevel.ENFORCED
        and cap_sufficient
    )
    if require_hard_limit and not enforced_strict:
        raise HardMemoryEnforcementUnavailableError(
            f"{mem_rep.reason}; kernel_limit={mem_rep.os_enforced_limit_mb} > configured={configured_limit_mb}"
        )
    gpu = probe_gpu_bounded() if allow_gpu else {"available": False, "backend": "disabled_cpu_first"}
    device = "cuda" if (allow_gpu and gpu.get("available")) else "cpu"
    env_plan = {k: str(threads) for k in THREAD_ENV_KEYS}
    return ComputePlan(
        selected_device=device,
        max_threads=threads,
        thread_env=env_plan,
        memory_report=mem_rep.to_dict(),
        gpu_probe=gpu,
        enforcement_verified=enforced_strict,
        deadline_s=deadline_s,
    )


__all__ = [
    "CancellationToken",
    "ComputePlan",
    "THREAD_ENV_KEYS",
    "plan_adaptive_compute",
    "probe_gpu_bounded",
    "probe_os_hard_limit_capability",
]
