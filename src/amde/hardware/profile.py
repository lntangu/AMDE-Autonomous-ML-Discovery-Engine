"""AMDE 4.0 Hardware Capability Detection & Deployment Profiling.

Specifically tailored for the primary workstation environment:
- Intel Core i7-8850H (6 cores / 12 threads)
- 32 GB DDR4 RAM
- NVIDIA Quadro P2000 Mobile (4 GB GDDR5, Pascal arch, Compute Capability 6.1)
- Explicit non-assumption of Tensor Cores
- Telemetry distinction between unavailable vs zero
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Optional
import psutil

_CACHED_PROFILE: Optional["HardwareProfile"] = None


def _probe_cuda_via_nvsmi() -> Optional[tuple[str, float, str, bool]]:
    """Query GPU name, VRAM (MB), compute capability, and Tensor Core support via nvidia-smi."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    if not (os.name == "nt" or os.path.exists("/dev/nvidia0") or os.path.exists("/dev/dxg")):
        return None
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        res = subprocess.run(
            [nvsmi, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            creationflags=flags,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2]:
            return None
        gpu_name = parts[0]
        gpu_mem_mb = round(float(parts[1]), 1)
        compute_cap = parts[2]
        major = int(compute_cap.split(".", 1)[0])
        # Pascal (6.x) and earlier do NOT have Tensor Cores (Volta 7.0+ introduced Tensor Cores).
        tensor_cores = major >= 7
        return gpu_name, gpu_mem_mb, compute_cap, tensor_cores
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware capability profile and operational boundaries."""
    cpu_physical_cores: int
    cpu_logical_cores: int
    total_ram_mb: float
    cuda_available: bool
    gpu_name: Optional[str] = None
    gpu_total_memory_mb: Optional[float] = None
    gpu_compute_capability: Optional[str] = None
    has_tensor_cores: bool = False
    safe_worker_concurrency: int = 4
    safe_gpu_memory_cap_mb: float = 2560.0  # 2.5 GB cap on 4 GB Quadro P2000

    @classmethod
    def clear_cache(cls) -> None:
        """Clears the cached hardware profile for testing or re-probing."""
        global _CACHED_PROFILE
        _CACHED_PROFILE = None

    @classmethod
    def detect(cls, *, force_refresh: bool = False) -> "HardwareProfile":
        """Probes the live operating environment and builds an immutable capability profile."""
        global _CACHED_PROFILE
        if _CACHED_PROFILE is not None and not force_refresh:
            return _CACHED_PROFILE

        phys_cores = psutil.cpu_count(logical=False) or 6
        log_cores = psutil.cpu_count(logical=True) or 12
        ram_mb = round(psutil.virtual_memory().total / (1024.0 * 1024.0), 1)

        cuda_avail = False
        gpu_name: Optional[str] = None
        gpu_mem_mb: Optional[float] = None
        compute_cap: Optional[str] = None
        tensor_cores = False

        # Fast path 1: torch already loaded in-process.
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                    gpu_name = torch_mod.cuda.get_device_name(0)
                    gpu_mem_mb = round(torch_mod.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1)
                    major, minor = torch_mod.cuda.get_device_capability(0)
                    compute_cap = f"{major}.{minor}"
                    tensor_cores = major >= 7
                    try:
                        probe_val = float((torch_mod.ones(1, dtype=torch_mod.float32, device="cuda:0") + 1.0).item())
                        cuda_avail = probe_val == 2.0
                    except Exception:
                        cuda_avail = False
            except (AttributeError, OSError, RuntimeError):
                cuda_avail = False
        else:
            # Fast path 2: avoid cold-importing multi-hundred-MB PyTorch during CPU/CLI fits.
            nvsmi_info = _probe_cuda_via_nvsmi()
            if nvsmi_info is not None:
                try:
                    torch_spec = importlib.util.find_spec("torch")
                except (ImportError, ValueError):
                    torch_spec = None
                if torch_spec is not None:
                    torch_ver = ""
                    try:
                        torch_ver = importlib_metadata.version("torch").lower()
                    except importlib_metadata.PackageNotFoundError:
                        torch_ver = ""
                    if "+cpu" in torch_ver:
                        cuda_avail = False
                    elif "+cu" in torch_ver or os.path.exists("/dev/nvidia0"):
                        cuda_avail = True
                        gpu_name, gpu_mem_mb, compute_cap, tensor_cores = nvsmi_info
                    else:
                        try:
                            import torch

                            if hasattr(torch, "cuda") and torch.cuda.is_available():
                                cuda_avail = True
                                gpu_name = torch.cuda.get_device_name(0)
                                gpu_mem_mb = round(
                                    torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1
                                )
                                major, minor = torch.cuda.get_device_capability(0)
                                compute_cap = f"{major}.{minor}"
                                tensor_cores = major >= 7
                        except (ImportError, AttributeError, OSError, RuntimeError):
                            cuda_avail = False

        # Concurrency: default to min(4, physical cores) to prevent hyperthreading thrash on 6-core chip
        safe_workers = min(4, phys_cores)

        profile = cls(
            cpu_physical_cores=phys_cores,
            cpu_logical_cores=log_cores,
            total_ram_mb=ram_mb,
            cuda_available=cuda_avail,
            gpu_name=gpu_name,
            gpu_total_memory_mb=gpu_mem_mb,
            gpu_compute_capability=compute_cap,
            has_tensor_cores=tensor_cores,
            safe_worker_concurrency=safe_workers,
            safe_gpu_memory_cap_mb=min(2560.0, (gpu_mem_mb * 0.75) if gpu_mem_mb else 0.0),
        )
        _CACHED_PROFILE = profile
        return profile

    def sample_telemetry(self) -> dict[str, Any]:
        """Samples instantaneous resource telemetry, distinguishing unavailable from zero."""
        mem = psutil.virtual_memory()
        telemetry: dict[str, Any] = {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_mb": round((mem.total - mem.available) / (1024.0 * 1024.0), 1),
            "ram_available_mb": round(mem.available / (1024.0 * 1024.0), 1),
            "gpu_allocated_mb": None,
            "gpu_reserved_mb": None,
        }

        if self.cuda_available and "torch" in sys.modules:
            try:
                import torch

                telemetry["gpu_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0), 1)
                telemetry["gpu_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024.0 * 1024.0), 1)
            except Exception:
                pass

        return telemetry

    def subsystem_gpu_levels(self) -> dict[str, dict[str, Any]]:
        """Section 7 L0-L6 GPU support classification separating hardware presence from subsystem support."""
        return {
            "core_automl_tabular": {
                "level": "L0",
                "opt_in_level": "L5/L6" if self.cuda_available else "L0",
                "description": (
                    "Section 7 L0 default (device='cpu'); opt-in L5/L6 (device='gpu'|'hybrid'|'auto') "
                    "with verified XGBoost/CatBoost CUDA when available, L0 fallback when absent"
                ),
                "hardware_capable": self.cuda_available,
                "active_in_7_1_1": True,
                "cuda_mandatory": False,
            },
            "amde2_torch_trainer": {
                "level": "L4-capable" if self.cuda_available else "L0",
                "description": (
                    "Section 7 L4-capable real model training/inference when PyTorch CUDA kernel execution "
                    "is verified (sm_75+); L0 CPU fallback when incompatible (e.g. sm_61) or absent"
                ),
                "hardware_capable": self.cuda_available,
                "device": self.gpu_name if self.cuda_available else "cpu",
                "cuda_mandatory": False,
            },
            "v6_algir_torch_gpu": {
                "level": "L4-capable" if self.cuda_available else "L0",
                "description": (
                    "Section 7 L4-capable PyTorch CUDA/MPS AlgIR tensor VM (amde.v6.backends.step_torch_gpu) "
                    "when kernel execution is verified (sm_75+); L0 CPU fallback when incompatible or absent"
                ),
                "hardware_capable": self.cuda_available,
                "device": self.gpu_name if self.cuda_available else "cpu",
                "cuda_mandatory": False,
            },
            "v7_acr_wgpu": {
                "level": "L3-capable",
                "description": (
                    "Section 7 L3-capable (CUDA-free wgpu compute kernels on physical Vulkan/DX12/Metal adapter); "
                    "L0 CPU/SIMD fallback on software adapters (e.g., llvmpipe)"
                ),
                "cuda_used": False,
                "cuda_mandatory": False,
            },
            "hybrid_cpu_gpu_overlap": {
                "overlap_capable": self.cuda_available,
                "section_7_scale_member": False,
                "description": "Concurrent overlapping CPU + CUDA execution telemetry tracked separately from Section 7 L0-L6",
                "hardware_capable": self.cuda_available,
                "device": self.gpu_name if self.cuda_available else "cpu",
                "cuda_mandatory": False,
            },
        }
