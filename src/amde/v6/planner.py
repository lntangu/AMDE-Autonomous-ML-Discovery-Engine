"""Adaptive Workload Execution Planner for AMDE v6.

Selects backend (`pure_python`, `compiled_numpy`, `native_c`, `torch_gpu`) and
parallel execution mode (`sequential`, `processes`) using measured host performance
crossover thresholds and hardware/resource constraints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from .hardware import HardwareCapabilities, detect_hardware_capabilities
from .scheduler import ExecutionProfile, ResourceOverrides, ResourcePlan, build_resource_plan

# Empirically calibrated crossover thresholds from i7-8850H benchmarks:
# - dim <= 16: pure_python bytecode (32-50 us/step) beats compiled_numpy (40-70 us) and ctypes native_c (55-72 us).
# - 16 < dim < 4096: portable C99 native_c (53-77 us/step) beats compiled_numpy (74-100 us) when available.
# - dim >= 4096: NumPy runtime SIMD (AVX2/NEON BLAS, 239-2237 us/step) beats portable -O3 C99.
# - dim >= 65536 and >= 1M step-elements: torch_gpu amortizes device transfer and launch latency.
SMALL_VEC_PY_CROSSOVER_DIM = 16
LARGE_VEC_NUMPY_CROSSOVER_DIM = 4096
GPU_MIN_DIM = 65536
GPU_MIN_TOTAL_WORK = 1_000_000


@dataclass(frozen=True)
class WorkloadSpec:
    """Characterization of a pending AlgIR evaluation or discovery batch."""

    dim: int
    steps: int
    num_tasks: int = 1
    num_lrs: int = 1
    batch_size: int = 1
    tasks_pickleable: bool = False
    require_strict_determinism: bool = True

    @property
    def total_step_elements(self) -> int:
        return max(1, int(self.dim)) * max(1, int(self.steps)) * max(1, int(self.num_tasks)) * max(1, int(self.num_lrs))


@dataclass(frozen=True)
class ExecutionDecision:
    """Concrete backend and concurrency plan chosen for a WorkloadSpec."""

    backend: str
    parallel_mode: str
    workers: int
    blas_threads: int
    estimated_memory_mb: float
    fallback_chain: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fallback_chain"] = list(self.fallback_chain)
        return payload


class AdaptiveExecutionPlanner:
    """Hardware-aware execution planner matching workload characteristics to backend & concurrency."""

    def __init__(
        self,
        caps: Optional[HardwareCapabilities] = None,
        *,
        profile: ExecutionProfile | str = ExecutionProfile.AUTO,
        overrides: Optional[ResourceOverrides] = None,
    ) -> None:
        self.capabilities = caps or detect_hardware_capabilities()
        self.resource_plan: ResourcePlan = build_resource_plan(
            self.capabilities,
            profile=profile,
            overrides=overrides,
        )

    def plan(self, workload: WorkloadSpec) -> ExecutionDecision:
        hw = self.capabilities
        rp = self.resource_plan
        dim = max(1, int(workload.dim))
        batch = max(1, int(workload.batch_size))

        # Estimate working-set RAM: 8 float64 vector buffers per active task + worker headroom.
        vec_mb = (dim * 8.0 * 12.0) / (1024.0 * 1024.0)
        per_worker_mb = max(8.0, round(vec_mb + 12.0, 2))

        # 1. Backend selection using empirically measured crossovers
        fallback: list[str]
        if rp.backend_override:
            backend = str(rp.backend_override)
            rationale = f"Explicit user backend override={backend!r}."
            fallback = [b for b in ("pure_python", "native_c", "compiled_numpy") if b != backend]
        elif (
            rp.allow_gpu
            and hw.gpu_available
            and dim >= GPU_MIN_DIM
            and workload.total_step_elements >= GPU_MIN_TOTAL_WORK
            and (hw.gpu_usable_memory_mb is None or vec_mb * 4.0 <= hw.gpu_usable_memory_mb)
        ):
            backend = "torch_gpu"
            rationale = (
                f"Large workload (dim={dim}, total_work={workload.total_step_elements}) amortizes "
                f"{hw.gpu_backend} launch/transfer overhead."
            )
            fallback = ["compiled_numpy", "native_c", "pure_python"] if rp.allow_native else ["compiled_numpy", "pure_python"]
        elif dim <= SMALL_VEC_PY_CROSSOVER_DIM:
            backend = "pure_python"
            rationale = (
                f"dim={dim} <= {SMALL_VEC_PY_CROSSOVER_DIM}: pure-Python register bytecode avoids "
                "NumPy dispatch and ctypes marshaling overhead on small vectors."
            )
            fallback = ["native_c", "compiled_numpy"] if (rp.allow_native and hw.native_c_available) else ["compiled_numpy"]
        elif rp.allow_native and hw.native_c_available and dim < LARGE_VEC_NUMPY_CROSSOVER_DIM:
            backend = "native_c"
            rationale = (
                f"{SMALL_VEC_PY_CROSSOVER_DIM} < dim={dim} < {LARGE_VEC_NUMPY_CROSSOVER_DIM}: "
                "portable C99 kernel minimizes loop overhead."
            )
            fallback = ["compiled_numpy", "pure_python"]
        else:
            backend = "compiled_numpy"
            if dim >= LARGE_VEC_NUMPY_CROSSOVER_DIM:
                rationale = (
                    f"dim={dim} >= {LARGE_VEC_NUMPY_CROSSOVER_DIM}: NumPy runtime SIMD ({hw.blas_backend}) "
                    "outperforms portable C99 scalar loops."
                )
            else:
                rationale = f"No native kernel active for dim={dim}; vectorized NumPy VM selected."
            fallback = ["native_c", "pure_python"] if (rp.allow_native and hw.native_c_available) else ["pure_python"]

        if not rp.allow_native:
            fallback = [b for b in fallback if b != "native_c"]
        if not rp.allow_gpu:
            fallback = [b for b in fallback if b != "torch_gpu"]

        # 2. Parallel mode & bounded worker count:
        # Measured host trials show ThreadPoolExecutor over Python loss_and_grad closures + OpenBLAS
        # contends on GIL/BLAS locks (0.73x-0.79x vs sequential). Only use isolated processes when
        # tasks are pickleable and batch size >= 4; otherwise execute cleanly sequentially.
        if (
            not workload.tasks_pickleable
            or rp.max_workers <= 1
            or batch < 4
            or rp.effective_profile == ExecutionProfile.LOW_RESOURCE
            or not rp.allow_multiprocessing
        ):
            parallel_mode = "sequential"
            workers = 1
        else:
            parallel_mode = "processes"
            max_mem_workers = max(1, int((0.8 * rp.memory_budget_mb) // max(per_worker_mb, 32.0)))
            workers = max(1, min(rp.max_workers, batch, max_mem_workers))
            if workers == 1:
                parallel_mode = "sequential"

        return ExecutionDecision(
            backend=backend,
            parallel_mode=parallel_mode,
            workers=workers,
            blas_threads=rp.blas_threads,
            estimated_memory_mb=round(per_worker_mb * workers, 2),
            fallback_chain=tuple(fallback),
            rationale=rationale,
        )
