"""AMDE Compute Runtime (ACR): Hardware-Adaptive CUDA-Free Dispatch Layer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .native import get_native_module, get_native_runtime_info

GPU_MIN_ELEMENTS = 262_144
SINGLE_STEP_NUMPY_CROSSOVER_DIM = 2048
MAX_SAFE_LOCAL_CORES = 6


@dataclass(frozen=True)
class ThreadBudgetPolicy:
    """Controlled nested-parallelism budget preventing BLAS/OpenMP/Rayon/Joblib oversubscription."""

    outer_workers: int
    inner_threads: int
    total_cap: int
    env_applied: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configure_nested_parallelism(
    outer_workers: int = 1,
    max_total_threads: Optional[int] = None,
    *,
    apply_env: bool = True,
) -> ThreadBudgetPolicy:
    """Coordinate outer search/Rayon workers against inner BLAS/OpenMP/Joblib pools."""
    detected = max(1, os.cpu_count() or 1)
    hard_cap = min(detected, MAX_SAFE_LOCAL_CORES if max_total_threads is None else max(1, int(max_total_threads)))
    eff_outer = max(1, min(int(outer_workers), hard_cap))
    eff_inner = max(1, hard_cap // eff_outer)
    env_map = {
        "OMP_NUM_THREADS": str(eff_inner),
        "OPENBLAS_NUM_THREADS": str(eff_inner),
        "MKL_NUM_THREADS": str(eff_inner),
        "VECLIB_MAXIMUM_THREADS": str(eff_inner),
        "NUMEXPR_NUM_THREADS": str(eff_inner),
        "LOKY_MAX_CPU_COUNT": str(eff_inner),
        "RAYON_NUM_THREADS": str(eff_outer),
    }
    if apply_env:
        for k, v in env_map.items():
            os.environ[k] = v
    return ThreadBudgetPolicy(
        outer_workers=eff_outer,
        inner_threads=eff_inner,
        total_cap=hard_cap,
        env_applied=env_map,
    )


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
    """Dispatch metadata for a workload.

    ``memory_limit_mb`` is advisory metadata echoed in the routing decision; ACR
    dispatch does not enforce an allocation cap.
    """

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
    memory_limit_enforced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AMDEComputeRuntime:
    """Strictly CUDA-free adaptive compute dispatcher across Rust CPU/SIMD/Rayon and wgpu GPU."""

    def __init__(self) -> None:
        self._info = get_native_runtime_info()

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def get_polyglot_runtime_summary(self) -> dict[str, Any]:
        """Return unified Rust/SIMD/ACR/wgpu polyglot runtime summary."""
        rust_avail = bool(self._info.get("native_rust", False))
        simd_isa = str(self._info.get("active_simd_isa", "scalar"))
        gpu_compiled = bool(self._info.get("gpu_feature_compiled", False))
        wgpu_devices = list(self._info.get("wgpu_devices", []))
        decision = self.dispatch(AcrWorkload(dim=4096, steps=20, allow_gpu=True))
        return {
            "rust_available": rust_avail,
            "simd_isa": simd_isa,
            "acr_backend": decision.selected_backend,
            "gpu_compiled": gpu_compiled,
            "wgpu_devices": wgpu_devices,
            "cuda_used": False,
        }

    def list_devices(self) -> list[AcrDevice]:
        return [AcrDevice(**d) for d in self._info.get("wgpu_devices", [])]

    def hardware_gpu_devices(self) -> list[AcrDevice]:
        return [
            d
            for d in self.list_devices()
            if d.device_type in ("DiscreteGpu", "IntegratedGpu")
        ]

    def gpu_support_classification(self) -> dict[str, Any]:
        """Classify ACR GPU capability honestly on the Section 7 L0-L6 scale (strictly CUDA-free)."""
        all_devs = self.list_devices()
        hw_devs = self.hardware_gpu_devices()
        sw_devs = [d for d in all_devs if d.device_type not in ("DiscreteGpu", "IntegratedGpu")]
        return {
            "level": "L3" if hw_devs else "L0",
            "capable_level": "L3-capable",
            "section_7_definition": (
                "L3 — GPU kernels executed (CUDA-free wgpu compute)"
                if hw_devs
                else "L0 — No usable GPU backend (CPU/SIMD fallback active)"
            ),
            "cuda_used": False,
            "native_rust": bool(self._info.get("native_rust", False)),
            "gpu_feature_compiled": bool(self._info.get("gpu_feature_compiled", False)),
            "physical_gpu_adapters": [asdict(d) for d in hw_devs],
            "software_adapters_rejected_for_implicit_gpu": [asdict(d) for d in sw_devs],
            "fallback_active": len(hw_devs) == 0,
        }

    def select_backend(self, workload: AcrWorkload) -> AcrDecision:
        """Backward-compatible alias for `dispatch(workload)`."""
        return self.dispatch(workload)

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

    def benchmark_concurrent_cpu_gpu(
        self,
        *,
        adapter_index: Optional[int] = None,
        elements: int = 262_144,
        steps: int = 40,
        gpu_fraction: float = 0.85,
        cpu_threads: int = 4,
    ) -> dict[str, Any]:
        mod = get_native_module()
        if mod is None or not hasattr(mod, "acr_concurrent_benchmark_json"):
            return {
                "executed": False,
                "fallback_used": True,
                "error": "Rust native extension unavailable for concurrent CPU+GPU dispatch",
                "cuda_used": False,
            }
        rep = json.loads(
            mod.acr_concurrent_benchmark_json(
                adapter_index,
                int(elements),
                int(steps),
                float(gpu_fraction),
                max(1, int(cpu_threads)),
            )
        )
        rep["cuda_used"] = False
        return rep
