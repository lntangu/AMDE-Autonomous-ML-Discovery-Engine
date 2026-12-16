"""Portable, low-overhead runtime hardware capability detection for AMDE v6.

Detects CPU architecture/ISA flags, physical/logical/affinity core counts, cgroup
CPU/memory quotas, system RAM, optional GPU availability (lazy, never assumes CUDA),
BLAS backend, and optional native kernel availability. Never executes unsupported
CPU instructions and never raises on restricted or headless hosts.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class HardwareTier(str, Enum):
    """Representative hardware tiers (0 = most constrained, 4 = workstation)."""

    TIER_0_CONSTRAINED = "tier_0_constrained"
    TIER_1_ENTRY = "tier_1_entry"
    TIER_2_MAINSTREAM = "tier_2_mainstream"
    TIER_3_HIGH_PERF = "tier_3_high_perf"
    TIER_4_WORKSTATION = "tier_4_workstation"


@dataclass(frozen=True)
class HardwareCapabilities:
    """Immutable snapshot of runtime hardware and numerical library capabilities."""

    os_name: str
    arch: str
    cpu_model: str
    isa_flags: tuple[str, ...]
    physical_cores: int
    logical_cores: int
    affinity_cores: int
    cgroup_cpu_limit: Optional[float]
    effective_cpu_cores: int
    total_ram_mb: float
    available_ram_mb: float
    cgroup_mem_limit_mb: Optional[float]
    effective_ram_mb: float
    effective_available_ram_mb: float
    gpu_available: bool
    gpu_backend: str
    gpu_name: Optional[str]
    gpu_memory_mb: Optional[float]
    gpu_usable_memory_mb: Optional[float]
    gpu_compute_capability: Optional[str]
    python_version: str
    numpy_version: Optional[str]
    blas_backend: str
    native_c_available: bool
    torch_installed: bool
    threading_available: bool
    multiprocessing_available: bool
    tier: HardwareTier
    detection_time_ms: float
    is_simulated: bool = False
    label: str = "live_host"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["isa_flags"] = list(self.isa_flags)
        payload["tier"] = self.tier.value
        return payload

    def subsystem_gpu_levels(self) -> dict[str, dict[str, Any]]:
        """Section 7 L0-L6 GPU classification separating detected hardware from actual subsystem execution."""
        has_gpu = bool(self.gpu_available)
        cuda_ok = has_gpu and self.gpu_backend == "cuda"
        return {
            "core_automl_tabular": {
                "level": "L0",
                "opt_in_level": "L5/L6" if has_gpu else "L0",
                "hardware_gpu_detected": has_gpu,
                "gpu_backend": "none",
                "notes": (
                    "Section 7 L0 default (device='cpu'); opt-in L5/L6 (device='gpu'|'hybrid'|'auto') "
                    "with verified XGBoost/CatBoost CUDA when available (zero mandatory CUDA)."
                ),
            },
            "amde2_torch_trainer": {
                "level": "L4-capable" if cuda_ok else "L0",
                "hardware_gpu_detected": has_gpu,
                "gpu_backend": self.gpu_backend if cuda_ok else "cpu",
                "notes": "Section 7 L4-capable when CUDA kernel execution is verified (sm_75+); L0 fallback when incompatible or absent.",
            },
            "v6_algir_torch_gpu": {
                "level": "L4-capable" if has_gpu else "L0",
                "hardware_gpu_detected": has_gpu,
                "gpu_backend": self.gpu_backend if has_gpu else "cpu",
                "notes": "Section 7 L4-capable when CUDA kernel execution is verified (sm_75+); L0 fallback when incompatible or absent.",
            },
            "v7_acr_wgpu": {
                "level": "L3-capable",
                "cuda_used": False,
                "notes": "Section 7 L3-capable (CUDA-free GPU compute kernels on physical Vulkan/DX12/Metal adapter); L0 CPU fallback on software adapters (llvmpipe).",
            },
            "hybrid_cpu_gpu_overlap": {
                "overlap_capable": cuda_ok,
                "section_7_scale_member": False,
                "notes": "Concurrent CPU+GPU execution overlap metadata tracked separately from Section 7 L0-L6.",
            },
        }


_CACHED_CAPABILITIES: Optional[HardwareCapabilities] = None

_TARGET_ISA_FLAGS = (
    "sse2",
    "sse4_1",
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "avx512f",
    "neon",
    "asimd",
    "sve",
)


def _read_text_quiet(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _detect_cgroup_cpu_limit() -> Optional[float]:
    """Detect cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us`) CPU limits."""
    cpu_max = _read_text_quiet(Path("/sys/fs/cgroup/cpu.max"))
    if cpu_max:
        parts = cpu_max.split()
        if len(parts) >= 2 and parts[0] != "max":
            try:
                quota = float(parts[0])
                period = float(parts[1])
                if quota > 0 and period > 0:
                    return round(quota / period, 3)
            except ValueError:
                pass
    quota_txt = _read_text_quiet(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period_txt = _read_text_quiet(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    if quota_txt and period_txt:
        try:
            quota = float(quota_txt)
            period = float(period_txt)
            if quota > 0 and period > 0:
                return round(quota / period, 3)
        except ValueError:
            pass
    return None


def _detect_cgroup_mem_limit_mb() -> Optional[float]:
    """Detect cgroup v2 (`memory.max`) or v1 (`memory.limit_in_bytes`) RAM limits."""
    for candidate in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        txt = _read_text_quiet(candidate)
        if not txt or txt == "max":
            continue
        try:
            raw_bytes = int(txt)
            # Ignore kernel "unlimited" sentinel values (>= 2^60).
            if 0 < raw_bytes < (1 << 60):
                return round(raw_bytes / (1024.0 * 1024.0), 1)
        except ValueError:
            continue
    return None


def _detect_cpu_model_and_isa() -> tuple[str, tuple[str, ...]]:
    """Safely inspect CPU model and supported ISA features without executing ISA probes."""
    arch = (platform.machine() or "unknown").lower()
    sys_name = platform.system()
    model = platform.processor() or arch
    flags: list[str] = []

    if sys_name == "Linux":
        cpuinfo = _read_text_quiet(Path("/proc/cpuinfo")) or ""
        raw_flags: set[str] = set()
        for line in cpuinfo.splitlines():
            low = line.lower()
            if low.startswith("model name") and ":" in line:
                candidate = line.split(":", 1)[1].strip()
                if candidate:
                    model = candidate
            elif low.startswith("hardware") and ":" in line and not model:
                model = line.split(":", 1)[1].strip()
            elif (low.startswith("flags") or low.startswith("features")) and ":" in line:
                raw_flags.update(line.split(":", 1)[1].strip().split())
        for flag in _TARGET_ISA_FLAGS:
            if flag in raw_flags:
                flags.append(flag)
    elif sys_name == "Windows":
        try:
            import winreg  # type: ignore

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if val:
                model = str(val).strip()
        except Exception:
            pass
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=False)
            # Safe Windows OS queries (IsProcessorFeaturePresent never faults):
            # 10=SSE2, 37=SSE4_1, 38=SSE4_2, 39=AVX, 40=AVX2
            feature_map = (
                (10, "sse2"),
                (37, "sse4_1"),
                (38, "sse4_2"),
                (39, "avx"),
                (40, "avx2"),
            )
            for code, name in feature_map:
                if bool(kernel32.IsProcessorFeaturePresent(code)):
                    flags.append(name)
        except Exception:
            pass
    elif sys_name == "Darwin":
        if "arm64" in arch or "aarch64" in arch:
            flags.append("neon")

    return model or "unknown", tuple(sorted(set(flags)))


def _detect_ram_mb() -> tuple[float, float]:
    """Return (total_ram_mb, available_ram_mb) using psutil with OS fallbacks."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return round(vm.total / (1024.0 * 1024.0), 1), round(vm.available / (1024.0 * 1024.0), 1)
    except Exception:
        pass

    meminfo = _read_text_quiet(Path("/proc/meminfo"))
    if meminfo:
        vals: dict[str, float] = {}
        for line in meminfo.splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                vals[k] = float(parts[0]) / 1024.0  # kB -> MB
        total = vals.get("MemTotal", 4096.0)
        avail = vals.get("MemAvailable", vals.get("MemFree", total * 0.5))
        return round(total, 1), round(avail, 1)

    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total = (pages * page_size) / (1024.0 * 1024.0)
            return round(total, 1), round(total * 0.5, 1)
        except (ValueError, OSError):
            pass

    return 4096.0, 2048.0


def _detect_blas_backend() -> tuple[Optional[str], str]:
    try:
        import numpy as np

        ver = getattr(np, "__version__", None)
        cfg = np.show_config("dicts") if hasattr(np, "show_config") else {}
        if isinstance(cfg, dict):
            deps = cfg.get("Build Dependencies", {})
            blas_info = deps.get("blas", {}) if isinstance(deps, dict) else {}
            if isinstance(blas_info, dict) and blas_info.get("name"):
                return ver, str(blas_info["name"])
        return ver, "numpy_default"
    except Exception:
        return None, "unavailable"


def _detect_native_c_available() -> bool:
    try:
        from . import _algir_native  # type: ignore  # noqa: F401

        return True
    except Exception:
        pass
    try:
        import _algir_native as _algir_native_top  # type: ignore  # noqa: F401

        return True
    except Exception:
        pass
    native_dir = Path(__file__).resolve().parent / "_native"
    for lib_name in ("_algir_core.so", "_algir_core.dll", "_algir_core.dylib"):
        candidate = native_dir / lib_name
        if candidate.is_file():
            try:
                ctypes.CDLL(str(candidate))
                return True
            except OSError:
                continue
    return False


def _detect_gpu(*, probe_gpu: bool) -> tuple[bool, bool, str, Optional[str], Optional[float], Optional[float], Optional[str]]:
    """Return (torch_installed, gpu_avail, backend, name, mem_mb, usable_mb, cc)."""
    import importlib.util
    import subprocess

    try:
        torch_installed = importlib.util.find_spec("torch") is not None
    except Exception:
        torch_installed = sys.modules.get("torch") is not None
    if not probe_gpu:
        return torch_installed, False, "none", None, None, None, None

    # Fast path 1: torch is already imported in process memory.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                props = torch_mod.cuda.get_device_properties(0)
                total_mb = round(props.total_memory / (1024.0 * 1024.0), 1)
                usable_mb = round(total_mb * 0.75, 1)
                cc = f"{props.major}.{props.minor}"
                try:
                    probe_val = float((torch_mod.ones(1, dtype=torch_mod.float32, device="cuda:0") + 1.0).item())
                    if probe_val == 2.0:
                        return True, True, "cuda", str(torch_mod.cuda.get_device_name(0)), total_mb, usable_mb, cc
                except Exception as k_exc:
                    return True, False, "none", f"{torch_mod.cuda.get_device_name(0)} (PyTorch CUDA kernel unavailable for sm_{props.major}{props.minor}: {type(k_exc).__name__})", total_mb, None, cc
            mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                return True, True, "mps", "Apple MPS", None, None, "mps"
        except Exception:
            pass
        return torch_installed, False, "none", None, None, None, None

    # Fast path 2: avoid importing multi-hundred-MB PyTorch on CPU hosts unless nvidia-smi reports a live GPU.
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi and (os.name == "nt" or os.path.exists("/dev/nvidia0") or os.path.exists("/dev/dxg")):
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
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0] or "NVIDIA GPU"
                    try:
                        mem_mb = round(float(parts[1]), 1)
                    except ValueError:
                        mem_mb = None
                    cc = parts[2] if len(parts) >= 3 and parts[2] else None
                    usable_mb = round(mem_mb * 0.75, 1) if mem_mb else None
                    if not torch_installed:
                        return False, False, "none", f"{gpu_name} (PyTorch not installed)", mem_mb, usable_mb, cc
                    # Skip expensive `import torch` if package metadata explicitly shows a CPU-only wheel (+cpu).
                    try:
                        import importlib.metadata as importlib_metadata

                        torch_ver = importlib_metadata.version("torch")
                        if "+cpu" in torch_ver.lower():
                            return True, False, "none", f"{gpu_name} (PyTorch {torch_ver} CPU-only build)", mem_mb, None, cc
                    except Exception:
                        pass
                    # Verify the installed torch build actually supports CUDA and has runnable kernels for this GPU.
                    try:
                        import torch  # type: ignore

                        if hasattr(torch, "cuda") and torch.cuda.is_available():
                            props = torch.cuda.get_device_properties(0)
                            t_mb = round(props.total_memory / (1024.0 * 1024.0), 1)
                            cc_str = f"{props.major}.{props.minor}"
                            try:
                                probe_val = float((torch.ones(1, dtype=torch.float32, device="cuda:0") + 1.0).item())
                                if probe_val == 2.0:
                                    return True, True, "cuda", str(torch.cuda.get_device_name(0)), t_mb, round(t_mb * 0.75, 1), cc_str
                            except Exception as k_exc:
                                return True, False, "none", f"{gpu_name} (PyTorch CUDA kernel unavailable for sm_{props.major}{props.minor}: {type(k_exc).__name__})", mem_mb, None, cc_str
                        return True, False, "none", f"{gpu_name} (PyTorch CUDA unavailable)", mem_mb, None, cc
                    except Exception:
                        return True, False, "none", f"{gpu_name} (PyTorch CUDA probe failed)", mem_mb, None, cc
        except Exception:
            pass

    if platform.system() == "Darwin" and "arm64" in (platform.machine() or "").lower() and torch_installed:
        return True, True, "mps", "Apple MPS (deferred)", None, None, "mps"

    return torch_installed, False, "none", None, None, None, None


def classify_hardware_tier(
    *,
    effective_cpu_cores: int,
    effective_ram_mb: float,
    gpu_available: bool,
    gpu_memory_mb: Optional[float] = None,
) -> HardwareTier:
    """Classify runtime hardware into representative tiers 0..4."""
    gpu_gb = (gpu_memory_mb or 0.0) / 1024.0 if gpu_available else 0.0
    ram_gb = effective_ram_mb / 1024.0

    if (effective_cpu_cores <= 2 or ram_gb < 6.0) and not gpu_available:
        return HardwareTier.TIER_0_CONSTRAINED
    if effective_cpu_cores <= 4 and ram_gb < 14.0 and not gpu_available:
        return HardwareTier.TIER_1_ENTRY
    if effective_cpu_cores >= 16 and ram_gb >= 48.0 and (not gpu_available or gpu_gb >= 12.0):
        return HardwareTier.TIER_4_WORKSTATION
    if effective_cpu_cores >= 12 and ram_gb >= 24.0 and (gpu_gb >= 6.0 or effective_cpu_cores >= 16):
        return HardwareTier.TIER_3_HIGH_PERF
    if gpu_available and gpu_gb >= 12.0 and ram_gb >= 32.0:
        return HardwareTier.TIER_3_HIGH_PERF
    return HardwareTier.TIER_2_MAINSTREAM


def detect_hardware_capabilities(
    *,
    force_refresh: bool = False,
    probe_gpu: bool = True,
) -> HardwareCapabilities:
    """Detect runtime hardware capabilities once and cache the immutable result."""
    global _CACHED_CAPABILITIES
    if _CACHED_CAPABILITIES is not None and not force_refresh:
        return _CACHED_CAPABILITIES

    t0 = time.perf_counter()
    cpu_model, isa_flags = _detect_cpu_model_and_isa()

    logical = os.cpu_count() or 2
    physical = logical
    try:
        import psutil  # type: ignore

        physical = psutil.cpu_count(logical=False) or logical
        logical = psutil.cpu_count(logical=True) or logical
    except Exception:
        pass

    affinity = logical
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass

    cgroup_cpu = _detect_cgroup_cpu_limit()
    effective_cores = min(logical, affinity)
    if cgroup_cpu is not None:
        effective_cores = max(1, min(effective_cores, int(max(1.0, cgroup_cpu))))

    total_ram_mb, avail_ram_mb = _detect_ram_mb()
    cgroup_mem_mb = _detect_cgroup_mem_limit_mb()
    effective_ram_mb = min(total_ram_mb, cgroup_mem_mb) if cgroup_mem_mb is not None else total_ram_mb
    effective_avail_mb = min(avail_ram_mb, effective_ram_mb)

    numpy_ver, blas_backend = _detect_blas_backend()
    native_c = _detect_native_c_available()
    torch_installed, gpu_avail, gpu_backend, gpu_name, gpu_mem_mb, gpu_usable_mb, gpu_cc = _detect_gpu(
        probe_gpu=probe_gpu
    )

    mp_avail = True
    try:
        import multiprocessing as mp  # noqa: F401
    except Exception:
        mp_avail = False

    tier = classify_hardware_tier(
        effective_cpu_cores=effective_cores,
        effective_ram_mb=effective_ram_mb,
        gpu_available=gpu_avail,
        gpu_memory_mb=gpu_mem_mb,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    caps = HardwareCapabilities(
        os_name=platform.system() or "unknown",
        arch=platform.machine() or "unknown",
        cpu_model=cpu_model,
        isa_flags=isa_flags,
        physical_cores=max(1, int(physical)),
        logical_cores=max(1, int(logical)),
        affinity_cores=max(1, int(affinity)),
        cgroup_cpu_limit=cgroup_cpu,
        effective_cpu_cores=max(1, int(effective_cores)),
        total_ram_mb=round(total_ram_mb, 1),
        available_ram_mb=round(avail_ram_mb, 1),
        cgroup_mem_limit_mb=cgroup_mem_mb,
        effective_ram_mb=round(effective_ram_mb, 1),
        effective_available_ram_mb=round(effective_avail_mb, 1),
        gpu_available=gpu_avail,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_memory_mb=gpu_mem_mb,
        gpu_usable_memory_mb=gpu_usable_mb,
        gpu_compute_capability=gpu_cc,
        python_version=platform.python_version(),
        numpy_version=numpy_ver,
        blas_backend=blas_backend,
        native_c_available=native_c,
        torch_installed=torch_installed,
        threading_available=True,
        multiprocessing_available=mp_avail,
        tier=tier,
        detection_time_ms=elapsed_ms,
        is_simulated=False,
        label="live_host",
    )
    if probe_gpu:
        _CACHED_CAPABILITIES = caps
    return caps


def make_simulated_capabilities(
    *,
    label: str,
    os_name: str = "Linux",
    arch: str = "x86_64",
    cpu_model: str = "Simulated CPU",
    isa_flags: tuple[str, ...] = ("sse2",),
    physical_cores: int = 4,
    logical_cores: int = 4,
    total_ram_mb: float = 8192.0,
    available_ram_mb: Optional[float] = None,
    gpu_available: bool = False,
    gpu_backend: str = "none",
    gpu_name: Optional[str] = None,
    gpu_memory_mb: Optional[float] = None,
    native_c_available: bool = True,
    torch_installed: bool = False,
) -> HardwareCapabilities:
    """Build explicitly labeled simulated capabilities for matrix testing and planning."""
    avail_mb = available_ram_mb if available_ram_mb is not None else round(total_ram_mb * 0.75, 1)
    gpu_usable = round(gpu_memory_mb * 0.75, 1) if (gpu_available and gpu_memory_mb) else None
    tier = classify_hardware_tier(
        effective_cpu_cores=logical_cores,
        effective_ram_mb=total_ram_mb,
        gpu_available=gpu_available,
        gpu_memory_mb=gpu_memory_mb,
    )
    return HardwareCapabilities(
        os_name=os_name,
        arch=arch,
        cpu_model=cpu_model,
        isa_flags=tuple(isa_flags),
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        affinity_cores=logical_cores,
        cgroup_cpu_limit=None,
        effective_cpu_cores=logical_cores,
        total_ram_mb=round(total_ram_mb, 1),
        available_ram_mb=round(avail_mb, 1),
        cgroup_mem_limit_mb=None,
        effective_ram_mb=round(total_ram_mb, 1),
        effective_available_ram_mb=round(avail_mb, 1),
        gpu_available=gpu_available,
        gpu_backend=gpu_backend if gpu_available else "none",
        gpu_name=gpu_name if gpu_available else None,
        gpu_memory_mb=gpu_memory_mb if gpu_available else None,
        gpu_usable_memory_mb=gpu_usable,
        gpu_compute_capability=None,
        python_version=platform.python_version(),
        numpy_version="simulated",
        blas_backend="simulated",
        native_c_available=native_c_available,
        torch_installed=torch_installed,
        threading_available=True,
        multiprocessing_available=True,
        tier=tier,
        detection_time_ms=0.0,
        is_simulated=True,
        label=label,
    )
