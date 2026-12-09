"""AMDE Compute Runtime (ACR): Hardware-Adaptive CUDA-Free Dispatch Layer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .native import get_native_module, get_native_runtime_info

GPU_MIN_ELEMENTS = 262_144
SINGLE_STEP_NUMPY_CROSSOVER_DIM = 2048


@dataclass(frozen=True)
class AcrDevice:
    index: int
    name: str
    api: str
    device_type: str
    vendor_id: int
    driver: str
    driver_info: str
    max_storage_buffer_mb: float
    f64_shader_supported: bool


@dataclass(frozen=True)
class AcrWorkload:
    dim: int
    steps: int
    batch_size: int = 1
    is_built_in_task_suite: bool = True
    require_f64_strict: bool = True
    memory_limit_mb: float = 2048.0
    thread_limit: int = 4
    allow_gpu: bool = True


@dataclass(frozen=True)
class AcrDecision:
    selected_backend: str
    device_detected: str
    api_backend: str
    cpu_features: dict[str, Any]
    memory_limit_mb: float
    thread_count: int
    selection_reason: str
    fallback_reason: Optional[str]
    acceleration_active: bool
    cuda_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AMDEComputeRuntime:
    """Strictly CUDA-free adaptive compute dispatcher across Rust CPU/SIMD/Rayon and wgpu GPU."""

    def __init__(self) -> None:
        self._info = get_native_runtime_info()

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def list_devices(self) -> list[AcrDevice]:
        return [AcrDevice(**d) for d in self._info.get("wgpu_devices", [])]

    def hardware_gpu_devices(self) -> list[AcrDevice]:
        return [
            d
            for d in self.list_devices()
            if d.device_type in ("DiscreteGpu", "IntegratedGpu")
        ]

    def dispatch(self, workload: AcrWorkload) -> AcrDecision:
        mod = get_native_module()
        if mod is not None:
            raw = json.loads(
                mod.acr_dispatch_json(
                    json.dumps(
                        {
                            "dim": int(workload.dim),
                            "steps": int(workload.steps),
                            "batch_size": int(workload.batch_size),
                            "is_built_in_task_suite": bool(workload.is_built_in_task_suite),
                            "require_f64_strict": bool(workload.require_f64_strict),
                            "memory_limit_mb": float(workload.memory_limit_mb),
                            "thread_limit": int(workload.thread_limit),
                            "allow_gpu": bool(workload.allow_gpu),
                        }
                    )
                )
            )
            return AcrDecision(**raw)

        cores = max(1, os.cpu_count() or 1)
        threads = max(1, min(int(workload.thread_limit), cores))
        if workload.is_built_in_task_suite:
            backend = "compiled_numpy" if workload.dim > 16 else "pure_python"
            reason = "Pure-Python/NumPy fallback selected because Rust extension is unavailable"
        elif workload.dim >= SINGLE_STEP_NUMPY_CROSSOVER_DIM or workload.dim > 16:
            backend = "compiled_numpy"
            reason = "NumPy vectorized fallback selected because Rust extension is unavailable"
        else:
            backend = "pure_python"
            reason = "Pure-Python scalar bytecode fallback selected (dim <= 16, Rust unavailable)"

        return AcrDecision(
            selected_backend=backend,
            device_detected="CPU (pure-Python fallback)",
            api_backend="python_fallback",
            cpu_features=self._info.get("cpu_features", {}),
            memory_limit_mb=float(workload.memory_limit_mb),
            thread_count=threads,
            selection_reason=reason,
            fallback_reason=self._info.get("fallback_reason", "Native Rust library unavailable"),
            acceleration_active=False,
            cuda_used=False,
        )

    def benchmark_gpu(
        self,
        *,
        adapter_index: Optional[int] = None,
        elements: int = 262_144,
        steps: int = 40,
    ) -> dict[str, Any]:
        mod = get_native_module()
        if mod is None:
            return {
                "executed": False,
                "error": "Rust native extension unavailable",
                "cuda_used": False,
            }
        rep = json.loads(mod.acr_gpu_benchmark_json(adapter_index, int(elements), int(steps)))
        rep["cuda_used"] = False
        return rep
