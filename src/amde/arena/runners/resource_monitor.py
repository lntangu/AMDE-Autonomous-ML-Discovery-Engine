"""Hardware environment capture, resource budgeting, and dependency inventory."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
import time
from dataclasses import dataclass
from typing import Any

from amde.v6.backends import native_backend_info
from amde.v6.hardware import detect_hardware_capabilities


DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "amde-automl",
    "autogluon.tabular",
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "lightgbm",
    "xgboost",
    "catboost",
    "torch",
    "optuna",
    "flaml",
    "tpot",
    "tabpfn",
    "pyyaml",
    "openml",
    "psutil",
)


def collect_dependency_versions(extra_packages: tuple[str, ...] = ()) -> dict[str, str]:
    """Capture installed versions of core and competitor packages deterministically."""
    versions: dict[str, str] = {"python": platform.python_version()}
    aliases = {"xgboost": ("xgboost", "xgboost-cpu")}
    for name in sorted(set(DEFAULT_TRACKED_PACKAGES) | set(extra_packages)):
        dist_names = aliases.get(name, (name,))
        found = "NOT_INSTALLED"
        for cand in dist_names:
            try:
                found = importlib.metadata.version(cand)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        versions[name] = found
    return versions


def capture_environment_metadata(*, blas_threads: int = 1, max_workers: int = 1) -> dict[str, Any]:
    """Capture CPU, RAM, affinity, GPU, native compiler backend, and software lock state."""
    caps = detect_hardware_capabilities()
    nat = native_backend_info()
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hardware": caps.to_dict(),
        "native_backend": nat,
        "configured_blas_threads": int(blas_threads),
        "configured_max_workers": int(max_workers),
        "dependencies": collect_dependency_versions(),
    }


def current_peak_rss_mb() -> float:
    """Measure process peak resident memory in MiB cross-platform."""
    try:
        import psutil  # type: ignore

        rss = psutil.Process(os.getpid()).memory_info().rss
        return round(rss / (1024.0 * 1024.0), 3)
    except Exception:
        return 0.0


@dataclass
class ResourceUsageTracker:
    """Track wall-clock and CPU process times across a bounded evaluation."""

    _t0_wall: float = 0.0
    _t0_cpu: float = 0.0

    def start(self) -> None:
        self._t0_wall = time.perf_counter()
        self._t0_cpu = time.process_time()

    def finish(self) -> dict[str, float]:
        wall = max(0.0, time.perf_counter() - self._t0_wall)
        cpu = max(0.0, time.process_time() - self._t0_cpu)
        return {
            "wall_time_s": round(wall, 4),
            "cpu_time_s": round(cpu, 4),
            "peak_rss_mb": current_peak_rss_mb(),
        }
