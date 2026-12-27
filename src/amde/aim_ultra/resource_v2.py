"""Explicit resource profiles, 6-metric memory accounting & thread-oversubscription guards (M1).

Hard honesty rules:
1. Never claim hard cgroup v2 enforcement on Windows or hosts where kernel enforcement
   was not actually verified (`enforcement_level` distinguishes `CGROUP_V2_ENFORCED`,
   `SOFTWARE_SELF_CAP_ONLY`, and `UNVERIFIED`).
2. Never eagerly import `torch` or CUDA (`nvidia-smi` probed via bounded subprocess only).
3. Treat each physical GPU (`gpu_0`, `gpu_1`) as a separate non-pooled VRAM budget.
4. Distinguish RSS, Commit/Virtual Memory, cgroup v2 usage (`memory.current`/`memory.peak`),
   file-backed page cache, swap, and GPU VRAM explicitly.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Mapping

import psutil

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    MetricStatus,
    ResourceBudget,
    ResourceLimitError,
    ResourceSnapshot,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
)

THREAD_LIMIT_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)

_SECRET_ENV_SUBSTRINGS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTH",
    "CREDENTIAL",
    "COOKIE",
    "SESSION",
    "AWS_",
    "AZURE_",
    "GCP_",
    "GOOGLE_APPLICATION_",
    "OPENAI",
    "ANTHROPIC",
    "GEMINI",
    "HF_TOKEN",
    "HUGGING_FACE",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "PRIVATE",
    "DATABASE_URL",
)

_ALLOWED_BASELINE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "OS",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "LANG",
        "LC_ALL",
    }
)


def scrub_environment(
    base_env: Mapping[str, str] | None = None,
    *,
    worker_threads: int = 1,
    allow_gpu: bool = False,
    allow_network: bool = False,
    temp_dir: str | Path | None = None,
    pythonpath: str | None = None,
    strict_allowlist: bool = True,
) -> dict[str, str]:
    """Build a scrubbed, thread-capped worker environment closing AIM V3 RR-08."""
    require_int_not_bool(worker_threads, "worker_threads", min_value=1, max_value=4)
    src = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for k, v in src.items():
        uk = k.upper()
        if any(tok in uk for tok in _SECRET_ENV_SUBSTRINGS):
            continue
        if strict_allowlist and uk not in _ALLOWED_BASELINE_ENV_KEYS:
            continue
        cleaned[k] = str(v)

    t_val = str(worker_threads)
    for var in THREAD_LIMIT_ENV_VARS:
        cleaned[var] = t_val

    cleaned["PYTHONUTF8"] = "1"
    cleaned["PYTHONIOENCODING"] = "utf-8"
    cleaned["PYTHONDONTWRITEBYTECODE"] = "1"
    # Preserve caller's PYTHONNOUSERSITE when user site-packages host required deps (e.g. numpy).
    cleaned["PYTHONNOUSERSITE"] = cleaned.get("PYTHONNOUSERSITE", "0")
    for danger_key in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONSTARTUP", "PYTHONINSPECT", "PYTHONPATH"):
        if danger_key != "PYTHONPATH" or pythonpath is None:
            cleaned.pop(danger_key, None)

    if not allow_gpu:
        cleaned["CUDA_VISIBLE_DEVICES"] = ""
        cleaned["HIP_VISIBLE_DEVICES"] = ""
        cleaned["ROCR_VISIBLE_DEVICES"] = ""

    if not allow_network:
        # Defense-in-depth hints; NOT a kernel network firewall (documented in isolation.py).
        cleaned["HF_HUB_OFFLINE"] = "1"
        cleaned["TRANSFORMERS_OFFLINE"] = "1"
        cleaned["PIP_NO_INDEX"] = "1"
        cleaned["NO_PROXY"] = "*"
        for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            cleaned.pop(proxy_key, None)

    if temp_dir is not None:
        td = str(Path(temp_dir))
        cleaned["TMP"] = td
        cleaned["TEMP"] = td
        cleaned["TMPDIR"] = td

    if pythonpath is not None:
        cleaned["PYTHONPATH"] = pythonpath

    return cleaned


@dataclass(frozen=True)
class HostResourceState(CanonicalRecord):
    """Snapshot of host resources collected without importing torch/CUDA."""

    logical_cpus: int
    total_ram_gib: float
    free_ram_gib: float
    disk_free_gib: float | None
    gpu_vram_total_mib: float | None
    gpu_status: str
    schema_version: str = SCHEMA_VERSION


def probe_host_resources(disk_path: str | Path | None = None) -> HostResourceState:
    vm = psutil.virtual_memory()
    disk_free_gib: float | None = None
    if disk_path is not None:
        try:
            du = psutil.disk_usage(str(disk_path))
            disk_free_gib = round(du.free / (1024.0**3), 3)
        except OSError:
            disk_free_gib = None
    return HostResourceState(
        logical_cpus=int(psutil.cpu_count(logical=True) or 1),
        total_ram_gib=round(vm.total / (1024.0**3), 3),
        free_ram_gib=round(vm.available / (1024.0**3), 3),
        disk_free_gib=disk_free_gib,
        gpu_vram_total_mib=None,
        gpu_status="NOT_PROBED_CPU_FIRST",
    )


def sample_process_memory_mib(pid: int | None = None) -> tuple[float | None, float | None, str]:
    """Return (rss_mib, commit_or_private_mib, commit_label). Never invents missing metrics."""
    try:
        proc = psutil.Process(pid) if pid is not None else psutil.Process(os.getpid())
        mi = proc.memory_info()
        rss_mib = round(mi.rss / (1024.0**2), 3)
        if os.name == "nt" and hasattr(mi, "private"):
            return rss_mib, round(mi.private / (1024.0**2), 3), "windows_private_commit"
        if hasattr(mi, "vms"):
            return rss_mib, round(mi.vms / (1024.0**2), 3), "virtual_vms"
        return rss_mib, None, "UNAVAILABLE"
    except (psutil.Error, OSError):
        return None, None, "UNAVAILABLE"


@dataclass
class ResourceUsageTotals:
    """Cumulative accounting across all leases sharing a ResourceControllerV2."""

    leases_granted: int = 0
    leases_rejected: int = 0
    active_threads: int = 0
    active_processes: int = 0
    reserved_disk_mib: float = 0.0
    total_wall_seconds: float = 0.0
    total_cpu_seconds: float = 0.0
    peak_rss_mib: float | None = None
    peak_commit_mib: float | None = None
    min_free_ram_gib: float | None = None
    total_gpu_vram_mib: float | None = None
    total_api_tokens: int = 0
    total_cost_usd: float = 0.0
    by_component: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "leases_granted": self.leases_granted,
            "leases_rejected": self.leases_rejected,
            "active_threads": self.active_threads,
            "active_processes": self.active_processes,
            "reserved_disk_mib": round(self.reserved_disk_mib, 3),
            "total_wall_seconds": round(self.total_wall_seconds, 6),
            "total_cpu_seconds": round(self.total_cpu_seconds, 6),
            "peak_rss_mib": self.peak_rss_mib,
            "peak_commit_mib": self.peak_commit_mib,
            "min_free_ram_gib": self.min_free_ram_gib,
            "total_gpu_vram_mib": self.total_gpu_vram_mib,
            "total_api_tokens": self.total_api_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "by_component": {k: dict(v) for k, v in sorted(self.by_component.items())},
        }


@dataclass(frozen=True)
class GpuDeviceBudget(CanonicalRecord):
    device_index: int
    max_vram_mib: float
    reserved_headroom_mib: float = 2048.0
    allow_bf16: bool = False  # False for Turing sm_75 (T4 has no native BF16 Tensor Cores!)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_int_not_bool(self.device_index, "device_index", min_value=0, max_value=15)
        require_finite_float(self.max_vram_mib, "max_vram_mib", min_value=0.0)
        require_finite_float(self.reserved_headroom_mib, "reserved_headroom_mib", min_value=0.0)
        if not isinstance(self.allow_bf16, bool):
            raise ContractValidationError("allow_bf16 must be bool")

    @property
    def usable_vram_mib(self) -> float:
        return max(0.0, self.max_vram_mib - self.reserved_headroom_mib)


@dataclass(frozen=True)
class ResourceProfile(CanonicalRecord):
    profile_id: str
    max_logical_threads: int = 4
    max_host_memory_bytes: int = 2147483648  # 2 GiB
    max_swap_bytes: int = 0
    min_free_ram_gib: float = 0.25
    require_cgroup_v2: bool = False
    gpu_devices: tuple[GpuDeviceBudget, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.profile_id, "profile_id", max_len=64)
        require_int_not_bool(self.max_logical_threads, "max_logical_threads", min_value=1, max_value=16)
        require_int_not_bool(self.max_host_memory_bytes, "max_host_memory_bytes", min_value=32 * 1024 * 1024)
        require_int_not_bool(self.max_swap_bytes, "max_swap_bytes", min_value=0)
        require_finite_float(self.min_free_ram_gib, "min_free_ram_gib", min_value=0.0)
        if not isinstance(self.require_cgroup_v2, bool):
            raise ContractValidationError("require_cgroup_v2 must be bool")
        seen_idx: set[int] = set()
        for dev in self.gpu_devices:
            if dev.device_index in seen_idx:
                raise ContractValidationError(f"Duplicate GPU device_index: {dev.device_index}")
            seen_idx.add(dev.device_index)


def profile_host_2gib_cgroup() -> ResourceProfile:
    return ResourceProfile(
        profile_id="HOST_2GIB_CGROUP",
        max_logical_threads=4,
        max_host_memory_bytes=2147483648,
        max_swap_bytes=0,
        min_free_ram_gib=0.25,
        require_cgroup_v2=True,
        gpu_devices=(),
    )


def profile_dev_workstation() -> ResourceProfile:
    return ResourceProfile(
        profile_id="DEV_WORKSTATION",
        max_logical_threads=4,
        max_host_memory_bytes=2147483648,
        max_swap_bytes=0,
        min_free_ram_gib=6.0,
        require_cgroup_v2=False,
        gpu_devices=(),
    )


def profile_kaggle_dual_t4() -> ResourceProfile:
    # Two SEPARATE 16 GiB T4 pools (NOT one shared 32 GiB pool); BF16 disabled on sm_75.
    return ResourceProfile(
        profile_id="KAGGLE_DUAL_T4",
        max_logical_threads=4,
        max_host_memory_bytes=2147483648,
        max_swap_bytes=0,
        min_free_ram_gib=0.25,
        require_cgroup_v2=False,  # Must verify live on Kaggle before claiming enforcement!
        gpu_devices=(
            GpuDeviceBudget(device_index=0, max_vram_mib=16384.0, reserved_headroom_mib=2048.0, allow_bf16=False),
            GpuDeviceBudget(device_index=1, max_vram_mib=16384.0, reserved_headroom_mib=2048.0, allow_bf16=False),
        ),
    )


@dataclass(frozen=True)
class MemoryReport(CanonicalRecord):
    """Explicit 6-metric memory snapshot. Unavailable metrics remain None, never invented."""

    rss_mib: float | None
    commit_or_vms_mib: float | None
    commit_label: str
    cgroup_max_bytes: int | None
    cgroup_current_bytes: int | None
    cgroup_peak_bytes: int | None
    cgroup_file_cache_bytes: int | None
    cgroup_swap_max_bytes: int | None
    cgroup_swap_current_bytes: int | None
    cgroup_oom_kill_count: int | None
    gpu_vram_by_device_mib: dict[str, dict[str, float | None]] = field(default_factory=dict)
    enforcement_level: str = "SOFTWARE_SELF_CAP_ONLY"
    cgroup_source: str = "NONE"


def _read_cgroup_limit_state(path: Path) -> tuple[int | None, str]:
    """Return `(value_bytes_or_None, state)` where state in `FINITE | UNLIMITED | UNREADABLE`."""
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, "UNREADABLE"
    if raw == "max":
        return None, "UNLIMITED"
    if not raw:
        return None, "UNREADABLE"
    try:
        val = int(raw)
        if val < 0:
            return None, "UNREADABLE"
        return val, "FINITE"
    except ValueError:
        return None, "UNREADABLE"


def _read_cgroup_kv(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    out[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def probe_gpu_vram_subprocess(timeout_s: float = 5.0) -> dict[str, dict[str, float | None]]:
    """Query per-GPU VRAM via `nvidia-smi` subprocess without ever importing torch/CUDA."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    devices: dict[str, dict[str, float | None]] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            idx = int(parts[0])
            used = float(parts[1])
            total = float(parts[2])
            devices[f"gpu_{idx}"] = {"used_mib": used, "total_mib": total}
        except ValueError:
            continue
    return devices


def collect_memory_report(
    pid: int | None = None,
    *,
    expected_cgroup_max_bytes: int | None = None,
    expected_swap_max_bytes: int | None = None,
    probe_gpu: bool = False,
    cgroup_dir_override: Path | None = None,
) -> MemoryReport:
    """Measure all 6 memory categories honestly without conflating metrics or fabricating values.

    `enforcement_level == "CGROUP_V2_ENFORCED"` ONLY when BOTH `memory.max` AND
    `memory.swap.max` are readable finite limits within the requested profile caps.
    """
    rss_mib, commit_mib, commit_label = sample_process_memory_mib(pid)

    cg_max = cg_cur = cg_peak = cg_file = cg_sw_max = cg_sw_cur = cg_oom = None
    enforcement = "SOFTWARE_SELF_CAP_ONLY"
    cgroup_source = "NOT_LINUX"

    cg_dir: Path | None = None
    if cgroup_dir_override is not None:
        cgroup_source = "TEST_OVERRIDE_NOT_KERNEL"
        cand_ov = Path(cgroup_dir_override)
        cg_dir = cand_ov if cand_ov.is_dir() and not cand_ov.is_symlink() else None
        if cg_dir is None:
            enforcement = "UNVERIFIED_CGROUP_READ_FAILED"
    elif sys.platform.startswith("linux"):
        cgroup_source = "UNAVAILABLE"
        try:
            cg_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
            cg_v2_line = next((ln.strip() for ln in cg_text.splitlines() if ln.startswith("0::")), "")
            if cg_v2_line:
                rel = cg_v2_line.split("::", 1)[1].lstrip("/")
                cg_root = Path("/sys/fs/cgroup").resolve()
                cand = (cg_root / rel).resolve()
                if cand.is_relative_to(cg_root) and cand.is_dir():
                    cg_dir = cand
                    cgroup_source = "KERNEL_PROC_SELF_CGROUP"
                else:
                    enforcement = "UNVERIFIED_CGROUP_V2_UNAVAILABLE"
            else:
                enforcement = "UNVERIFIED_CGROUP_V2_UNAVAILABLE"
        except OSError:
            enforcement = "UNVERIFIED_CGROUP_READ_FAILED"

    if cg_dir is not None:
        cg_max, mem_state = _read_cgroup_limit_state(cg_dir / "memory.max")
        cg_sw_max, swap_state = _read_cgroup_limit_state(cg_dir / "memory.swap.max")
        cg_cur, _ = _read_cgroup_limit_state(cg_dir / "memory.current")
        cg_peak, _ = _read_cgroup_limit_state(cg_dir / "memory.peak")
        cg_sw_cur, _ = _read_cgroup_limit_state(cg_dir / "memory.swap.current")
        mstat = _read_cgroup_kv(cg_dir / "memory.stat")
        cg_file = mstat.get("file")
        mev = _read_cgroup_kv(cg_dir / "memory.events")
        cg_oom = mev.get("oom_kill")

        if mem_state == "UNREADABLE":
            enforcement = "CGROUP_V2_INCOMPLETE_MEM_UNREADABLE"
        elif mem_state == "UNLIMITED":
            enforcement = "CGROUP_V2_INCOMPLETE_MEM_UNLIMITED"
        elif expected_cgroup_max_bytes is not None and (cg_max is None or cg_max > expected_cgroup_max_bytes):
            enforcement = "CGROUP_V2_INCOMPLETE_MEM_EXCEEDS"
        elif swap_state == "UNREADABLE":
            enforcement = "CGROUP_V2_INCOMPLETE_SWAP_UNREADABLE"
        elif swap_state == "UNLIMITED":
            enforcement = "CGROUP_V2_INCOMPLETE_SWAP_UNLIMITED"
        elif expected_swap_max_bytes is not None and (cg_sw_max is None or cg_sw_max > expected_swap_max_bytes):
            enforcement = "CGROUP_V2_INCOMPLETE_SWAP_EXCEEDS"
        elif cgroup_source == "TEST_OVERRIDE_NOT_KERNEL":
            enforcement = "CGROUP_V2_TEST_OVERRIDE"
        else:
            enforcement = "CGROUP_V2_ENFORCED"

    gpu_info = probe_gpu_vram_subprocess() if probe_gpu else {}
    return MemoryReport(
        rss_mib=rss_mib,
        commit_or_vms_mib=commit_mib,
        commit_label=commit_label,
        cgroup_max_bytes=cg_max,
        cgroup_current_bytes=cg_cur,
        cgroup_peak_bytes=cg_peak,
        cgroup_file_cache_bytes=cg_file,
        cgroup_swap_max_bytes=cg_sw_max,
        cgroup_swap_current_bytes=cg_sw_cur,
        cgroup_oom_kill_count=cg_oom,
        gpu_vram_by_device_mib=gpu_info,
        enforcement_level=enforcement,
        cgroup_source=cgroup_source,
    )


def verify_thread_caps(
    env: Mapping[str, str] | None = None,
    *,
    max_threads: int = 4,
    require_explicit: bool = True,
) -> dict[str, int]:
    """Fail closed if any BLAS/OpenMP/Rayon/Torch/TF thread env var exceeds `max_threads`."""
    require_int_not_bool(max_threads, "max_threads", min_value=1, max_value=16)
    target = os.environ if env is None else env
    observed: dict[str, int] = {}
    for var in THREAD_LIMIT_ENV_VARS:
        raw = str(target.get(var, "")).strip()
        if not raw:
            if require_explicit:
                raise ResourceLimitError(f"Thread cap env var {var} is unset (require explicit 1..{max_threads})")
            continue
        try:
            val = int(raw)
        except ValueError as exc:
            raise ResourceLimitError(f"Thread cap env var {var}={raw!r} is not an integer") from exc
        if val < 1 or val > max_threads:
            raise ResourceLimitError(f"Thread oversubscription detected: {var}={val} > cap {max_threads}")
        observed[var] = val
    return observed


def profile_from_budget(
    budget: ResourceBudget,
    *,
    profile_id: str = "FROM_BUDGET",
    max_swap_bytes: int = 0,
    require_cgroup_v2: bool = False,
) -> ResourceProfile:
    """Build a `ResourceProfile` matching an explicit `ResourceBudget` without widening caps."""
    max_host_bytes = max(32 * 1024 * 1024, int(round(budget.max_rss_mib * 1024.0 * 1024.0)))
    gpu_devs: tuple[GpuDeviceBudget, ...] = ()
    if budget.allow_gpu:
        gpu_devs = (
            GpuDeviceBudget(
                device_index=0,
                max_vram_mib=float(budget.max_vram_mib),
                reserved_headroom_mib=0.0,
                allow_bf16=False,  # Conservative default: never assume native BF16 support.
            ),
        )
    return ResourceProfile(
        profile_id=profile_id,
        max_logical_threads=int(budget.max_logical_threads),
        max_host_memory_bytes=max_host_bytes,
        max_swap_bytes=int(max_swap_bytes),
        min_free_ram_gib=float(budget.min_free_ram_gib),
        require_cgroup_v2=require_cgroup_v2,
        gpu_devices=gpu_devs,
    )


def _budget_from_profile(profile: ResourceProfile) -> ResourceBudget:
    """Derive a default `ResourceBudget` from `ResourceProfile` without widening limits."""
    mem_mib = max(32.0, float(profile.max_host_memory_bytes) / (1024.0**2))
    threads = min(4, max(1, int(profile.max_logical_threads)))
    has_gpu = len(profile.gpu_devices) > 0
    total_usable_vram = sum(d.usable_vram_mib for d in profile.gpu_devices) if has_gpu else 0.0
    return ResourceBudget(
        max_logical_threads=threads,
        worker_threads=1,
        max_rss_mib=mem_mib,
        max_commit_mib=mem_mib,
        min_free_ram_gib=max(0.5, float(profile.min_free_ram_gib)),
        allow_gpu=has_gpu,
        max_vram_mib=total_usable_vram,
    )


class ResourceControllerV2:
    """Canonical thread-safe resource-control authority for AIM ULTRA.

    Unifies profile-based OS enforcement verification (`cgroup v2` memory + swap,
    honest `SOFTWARE_SELF_CAP_ONLY` fallback), non-pooled per-GPU VRAM leases,
    shared thread/process/disk/API-token/cost leases, snapshot telemetry, and
    post-run compliance verification under ONE lock and ONE accounting state.
    """

    def __init__(
        self,
        profile: ResourceProfile,
        *,
        budget: ResourceBudget | None = None,
        disk_root: str | Path | None = None,
    ) -> None:
        self.profile = profile
        self.disk_root = Path(disk_root) if disk_root is not None else Path.cwd()
        if budget is not None:
            # Fail closed if an explicit budget tries to widen the ResourceProfile caps.
            if budget.max_logical_threads > profile.max_logical_threads:
                raise ResourceLimitError(
                    f"Budget max_logical_threads={budget.max_logical_threads} exceeds "
                    f"profile {profile.profile_id} cap {profile.max_logical_threads}"
                )
            if int(round(budget.max_rss_mib * 1024.0 * 1024.0)) > profile.max_host_memory_bytes:
                raise ResourceLimitError(
                    f"Budget max_rss_mib={budget.max_rss_mib:.2f} exceeds "
                    f"profile {profile.profile_id} host memory cap ({profile.max_host_memory_bytes} bytes)"
                )
            if budget.allow_gpu and not profile.gpu_devices:
                raise ResourceLimitError(
                    f"Budget allow_gpu=True conflicts with GPU-less profile {profile.profile_id}"
                )
            self.budget = budget
            self._min_free_ram_gib = float(budget.min_free_ram_gib)
        else:
            self.budget = _budget_from_profile(profile)
            self._min_free_ram_gib = float(profile.min_free_ram_gib)

        self._lock = threading.Lock()
        self._totals = ResourceUsageTotals()
        self._active_vram_mib: dict[int, float] = {d.device_index: 0.0 for d in profile.gpu_devices}
        self._gpu_map: dict[int, GpuDeviceBudget] = {d.device_index: d for d in profile.gpu_devices}

    @classmethod
    def from_budget(
        cls,
        budget: ResourceBudget | None = None,
        *,
        disk_root: str | Path | None = None,
        profile_id: str = "FROM_BUDGET",
        max_swap_bytes: int = 0,
        require_cgroup_v2: bool = False,
    ) -> ResourceControllerV2:
        eff = budget or ResourceBudget()
        prof = profile_from_budget(
            eff,
            profile_id=profile_id,
            max_swap_bytes=max_swap_bytes,
            require_cgroup_v2=require_cgroup_v2,
        )
        return cls(prof, budget=eff, disk_root=disk_root)

    def verify_enforcement(
        self,
        *,
        cgroup_dir_override: Path | None = None,
        allow_test_override: bool = False,
    ) -> MemoryReport:
        if cgroup_dir_override is not None and not allow_test_override:
            raise ResourceLimitError(
                "cgroup_dir_override is forbidden in verify_enforcement() without explicit allow_test_override=True"
            )
        rep = collect_memory_report(
            expected_cgroup_max_bytes=self.profile.max_host_memory_bytes,
            expected_swap_max_bytes=self.profile.max_swap_bytes,
            cgroup_dir_override=cgroup_dir_override,
        )
        accepted = {"CGROUP_V2_ENFORCED"}
        if allow_test_override and cgroup_dir_override is not None:
            accepted.add("CGROUP_V2_TEST_OVERRIDE")
        if self.profile.require_cgroup_v2 and rep.enforcement_level not in accepted:
            raise ResourceLimitError(
                f"Profile {self.profile.profile_id} requires verified Linux cgroup v2 "
                f"(memory.max<={self.profile.max_host_memory_bytes}, swap.max<={self.profile.max_swap_bytes}), "
                f"got {rep.enforcement_level}"
            )
        return rep

    def check_heavy_ram_headroom(self) -> HostResourceState:
        state = probe_host_resources(self.disk_root)
        with self._lock:
            if self._totals.min_free_ram_gib is None or state.free_ram_gib < self._totals.min_free_ram_gib:
                self._totals.min_free_ram_gib = state.free_ram_gib
        if state.free_ram_gib < self._min_free_ram_gib:
            with self._lock:
                self._totals.leases_rejected += 1
            raise ResourceLimitError(
                f"Free physical RAM {state.free_ram_gib:.2f} GiB < required floor {self._min_free_ram_gib:.2f} GiB"
            )
        return state

    @contextmanager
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
        gpu_device_index: int | None = None,
        vram_mib: float = 0.0,
    ) -> Iterator[str]:
        require_non_empty_str(component, "component", max_len=64)
        require_int_not_bool(threads, "threads", min_value=0, max_value=self.profile.max_logical_threads)
        require_int_not_bool(processes, "processes", min_value=0, max_value=self.budget.max_processes)
        require_finite_float(disk_mib, "disk_mib", min_value=0.0)
        require_int_not_bool(api_tokens, "api_tokens", min_value=0)
        require_finite_float(cost_usd, "cost_usd", min_value=0.0)
        require_finite_float(vram_mib, "vram_mib", min_value=0.0)
        if gpu_device_index is not None:
            require_int_not_bool(gpu_device_index, "gpu_device_index", min_value=0, max_value=15)

        if (require_gpu or gpu_device_index is not None or vram_mib > 0.0) and (
            not self.budget.allow_gpu or not self.profile.gpu_devices
        ):
            with self._lock:
                self._totals.leases_rejected += 1
            raise ResourceLimitError(f"Component {component!r} requested GPU but budget.allow_gpu=False or no GPU in profile")

        dev: GpuDeviceBudget | None = None
        if gpu_device_index is not None:
            dev = self._gpu_map.get(gpu_device_index)
            if dev is None:
                with self._lock:
                    self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"GPU device {gpu_device_index} not declared in profile {self.profile.profile_id}"
                )
        elif vram_mib > 0.0:
            with self._lock:
                self._totals.leases_rejected += 1
            raise ResourceLimitError("vram_mib > 0 requires explicit non-pooled gpu_device_index")

        if heavy:
            self.check_heavy_ram_headroom()

        with self._lock:
            max_threads = min(self.profile.max_logical_threads, self.budget.max_logical_threads)
            if self._totals.active_threads + threads > max_threads:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Thread budget exceeded for {component!r}: "
                    f"{self._totals.active_threads}+{threads} > {max_threads}"
                )
            if self._totals.active_processes + processes > self.budget.max_processes:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Process budget exceeded for {component!r}: "
                    f"{self._totals.active_processes}+{processes} > {self.budget.max_processes}"
                )
            if self._totals.reserved_disk_mib + disk_mib > self.budget.max_disk_mib:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Disk budget exceeded for {component!r}: "
                    f"{self._totals.reserved_disk_mib}+{disk_mib} > {self.budget.max_disk_mib} MiB"
                )
            if self._totals.total_api_tokens + api_tokens > self.budget.max_api_tokens:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"API token budget exceeded for {component!r}: "
                    f"{self._totals.total_api_tokens}+{api_tokens} > {self.budget.max_api_tokens}"
                )
            if self._totals.total_cost_usd + cost_usd > self.budget.max_cost_usd + 1e-12:
                self._totals.leases_rejected += 1
                raise ResourceLimitError(
                    f"Cost budget exceeded for {component!r}: "
                    f"{self._totals.total_cost_usd}+{cost_usd} > ${self.budget.max_cost_usd:.4f}"
                )
            if dev is not None:
                cur_vram = self._active_vram_mib[dev.device_index]
                if cur_vram + vram_mib > dev.usable_vram_mib + 1e-9:
                    self._totals.leases_rejected += 1
                    raise ResourceLimitError(
                        f"VRAM budget exceeded on gpu_{dev.device_index} for {component!r}: "
                        f"{cur_vram:.1f}+{vram_mib:.1f} > usable {dev.usable_vram_mib:.1f} MiB"
                    )

            self._totals.active_threads += threads
            self._totals.active_processes += processes
            self._totals.reserved_disk_mib += disk_mib
            self._totals.total_api_tokens += api_tokens
            self._totals.total_cost_usd += cost_usd
            if dev is not None:
                self._active_vram_mib[dev.device_index] += vram_mib
            self._totals.leases_granted += 1
            comp = self._totals.by_component.setdefault(
                component,
                {"leases": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "peak_rss_mib": None, "peak_commit_mib": None},
            )
            comp["leases"] += 1

        t0 = time.perf_counter()
        try:
            yield component
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            with self._lock:
                self._totals.active_threads = max(0, self._totals.active_threads - threads)
                self._totals.active_processes = max(0, self._totals.active_processes - processes)
                self._totals.reserved_disk_mib = max(0.0, self._totals.reserved_disk_mib - disk_mib)
                if dev is not None:
                    self._active_vram_mib[dev.device_index] = max(
                        0.0, self._active_vram_mib[dev.device_index] - vram_mib
                    )
                self._totals.total_wall_seconds += elapsed
                comp = self._totals.by_component[component]
                comp["wall_seconds"] = round(comp["wall_seconds"] + elapsed, 6)

    @contextmanager
    def reserve_threads(self, component: str, threads: int = 1) -> Iterator[None]:
        require_int_not_bool(threads, "threads", min_value=1, max_value=self.profile.max_logical_threads)
        with self.reserve(component, threads=threads, processes=0):
            yield

    @contextmanager
    def reserve_gpu_vram(self, component: str, *, device_index: int, vram_mib: float) -> Iterator[None]:
        with self.reserve(
            component,
            threads=0,
            processes=0,
            require_gpu=True,
            gpu_device_index=device_index,
            vram_mib=vram_mib,
        ):
            yield

    def record_snapshot(self, component: str, snap: ResourceSnapshot) -> None:
        """Record measured snapshot values honestly (None values never overwrite or get fabricated)."""
        with self._lock:
            comp = self._totals.by_component.setdefault(
                component,
                {"leases": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "peak_rss_mib": None, "peak_commit_mib": None},
            )
            if snap.cpu_seconds is not None:
                self._totals.total_cpu_seconds += snap.cpu_seconds
                comp["cpu_seconds"] = round(comp["cpu_seconds"] + snap.cpu_seconds, 6)
            if snap.peak_rss_mib is not None:
                if self._totals.peak_rss_mib is None or snap.peak_rss_mib > self._totals.peak_rss_mib:
                    self._totals.peak_rss_mib = snap.peak_rss_mib
                if comp["peak_rss_mib"] is None or snap.peak_rss_mib > comp["peak_rss_mib"]:
                    comp["peak_rss_mib"] = snap.peak_rss_mib
            if snap.peak_commit_mib is not None:
                if self._totals.peak_commit_mib is None or snap.peak_commit_mib > self._totals.peak_commit_mib:
                    self._totals.peak_commit_mib = snap.peak_commit_mib
                if comp["peak_commit_mib"] is None or snap.peak_commit_mib > comp["peak_commit_mib"]:
                    comp["peak_commit_mib"] = snap.peak_commit_mib
            for free_val in (snap.free_ram_gib_before, snap.free_ram_gib_after):
                if free_val is not None:
                    if self._totals.min_free_ram_gib is None or free_val < self._totals.min_free_ram_gib:
                        self._totals.min_free_ram_gib = free_val
            if snap.gpu_vram_mib is not None:
                self._totals.total_gpu_vram_mib = (self._totals.total_gpu_vram_mib or 0.0) + snap.gpu_vram_mib

    def check_compliance(
        self,
        snap: ResourceSnapshot,
        *,
        require_job_object_on_windows: bool = True,
        require_measured_memory: bool = True,
        cgroup_dir_override: Path | None = None,
        allow_test_override: bool = False,
    ) -> tuple[bool, tuple[str, ...]]:
        """Check snapshot compliance AND enforce verified cgroup v2 when required by profile."""
        violations: list[str] = []
        if require_measured_memory:
            if snap.peak_rss_mib is None:
                violations.append("peak_rss_mib unavailable")
            if snap.wall_seconds is None:
                violations.append("wall_seconds unavailable")
        if snap.peak_rss_mib is not None and snap.peak_rss_mib > self.budget.max_rss_mib:
            violations.append(f"peak_rss_mib={snap.peak_rss_mib:.2f} > {self.budget.max_rss_mib:.2f}")
        if snap.peak_commit_mib is not None and snap.peak_commit_mib > self.budget.max_commit_mib:
            violations.append(f"peak_commit_mib={snap.peak_commit_mib:.2f} > {self.budget.max_commit_mib:.2f}")
        if snap.wall_seconds is not None and snap.wall_seconds > self.budget.max_wall_seconds:
            violations.append(f"wall_seconds={snap.wall_seconds:.3f} > {self.budget.max_wall_seconds:.3f}")
        if snap.cpu_seconds is not None and snap.cpu_seconds > self.budget.max_cpu_seconds:
            violations.append(f"cpu_seconds={snap.cpu_seconds:.3f} > {self.budget.max_cpu_seconds:.3f}")
        if snap.disk_written_mib is not None and snap.disk_written_mib > self.budget.max_disk_mib:
            violations.append(f"disk_written_mib={snap.disk_written_mib:.2f} > {self.budget.max_disk_mib:.2f}")
        if snap.peak_process_count is not None and snap.peak_process_count > self.budget.max_processes:
            violations.append(f"peak_process_count={snap.peak_process_count} > {self.budget.max_processes}")
        if snap.gpu_vram_mib is not None and snap.gpu_vram_mib > self.budget.max_vram_mib:
            violations.append(f"gpu_vram_mib={snap.gpu_vram_mib:.2f} > {self.budget.max_vram_mib:.2f}")
        if snap.api_tokens_used > self.budget.max_api_tokens:
            violations.append(f"api_tokens_used={snap.api_tokens_used} > {self.budget.max_api_tokens}")
        if snap.cost_usd > self.budget.max_cost_usd + 1e-12:
            violations.append(f"cost_usd={snap.cost_usd:.6f} > {self.budget.max_cost_usd:.6f}")
        if os.name == "nt" and require_job_object_on_windows:
            if snap.job_object_assigned is not True:
                violations.append("Windows Job Object was not assigned to isolated worker")
            if snap.metric_status.get("peak_commit_mib") != MetricStatus.MEASURED.value:
                violations.append("Windows peak_commit_mib was not measured")
        if self.profile.require_cgroup_v2:
            try:
                self.verify_enforcement(
                    cgroup_dir_override=cgroup_dir_override,
                    allow_test_override=allow_test_override,
                )
            except ResourceLimitError as exc:
                violations.append(str(exc))
        return (len(violations) == 0, tuple(violations))

    def snapshot_totals(self) -> dict[str, Any]:
        with self._lock:
            out = self._totals.to_dict()
            out["profile_id"] = self.profile.profile_id
            out["thread_enforcement_level"] = "SOFTWARE_RESERVATION_ONLY"
            out["active_vram_by_device_mib"] = {
                f"gpu_{k}": round(v, 3) for k, v in sorted(self._active_vram_mib.items())
            }
            return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "profile_id": self.profile.profile_id,
                "active_threads": self._totals.active_threads,
                "active_processes": self._totals.active_processes,
                "reserved_disk_mib": round(self._totals.reserved_disk_mib, 3),
                "max_logical_threads": min(self.profile.max_logical_threads, self.budget.max_logical_threads),
                "thread_enforcement_level": "SOFTWARE_RESERVATION_ONLY",
                "active_vram_by_device_mib": {
                    f"gpu_{k}": round(v, 3) for k, v in sorted(self._active_vram_mib.items())
                },
                "leases_granted": self._totals.leases_granted,
                "leases_rejected": self._totals.leases_rejected,
            }
