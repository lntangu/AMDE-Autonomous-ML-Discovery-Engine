"""Hardware probing and 24-hour wall-clock feasibility modeling for AMDE GC2 One-Day."""

from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .one_day_protocol import (
    GC2_ONE_DAY_PROTOCOL_VERSION,
    ONE_DAY_FIDELITY_BUDGETS_S,
    ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS,
    ONE_DAY_MAX_WALL_CLOCK_S,
    ONE_DAY_MIN_CONFIRMATION_DATASETS,
    ONE_DAY_STAGE_C_CONDITIONS_COUNT,
)


DEFAULT_STARTUP_OVERHEADS_S: dict[str, float] = {
    "autogluon_tabular": 6.0,
    "flaml_automl": 2.0,
    "lightautoml": 3.0,
    "mljar_supervised": 8.0,
    "h2o_automl_oss": 50.0,
    "fedot_automl": 30.0,
    "tpot2_automl": 28.0,
    "pycaret_core": 4.0,
    "bluecast_automl": 4.0,
    "amde_v7_1_automl": 4.0,
}

DEFAULT_CONTAINER_SPAWN_OVERHEAD_S: float = 12.5


def _parse_size_to_gb(raw: str | None) -> float | None:
    if not raw:
        return None
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?i?b?)?\s*$", str(raw), flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "gb").lower()
    if unit.startswith("k"):
        return round(val / (1024.0 * 1024.0), 4)
    if unit.startswith("m"):
        return round(val / 1024.0, 4)
    if unit.startswith("t"):
        return round(val * 1024.0, 4)
    return round(val, 4)


def _fallback_memory_gb() -> tuple[float | None, float | None, float | None]:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                gb = 1024.0**3
                return (
                    round(stat.ullTotalPhys / gb, 2),
                    round(stat.ullAvailPhys / gb, 2),
                    round(float(stat.dwMemoryLoad), 1),
                )
        except Exception:
            return None, None, None
    elif Path("/proc/meminfo").exists():
        try:
            text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            tot_m = re.search(r"MemTotal:\s+(\d+)\s+kB", text)
            avail_m = re.search(r"MemAvailable:\s+(\d+)\s+kB", text)
            if tot_m:
                tot_gb = round(int(tot_m.group(1)) / (1024.0 * 1024.0), 2)
                avail_gb = round(int(avail_m.group(1)) / (1024.0 * 1024.0), 2) if avail_m else None
                used_pct = round(100.0 * (1.0 - avail_gb / tot_gb), 1) if (avail_gb is not None and tot_gb > 0) else None
                return tot_gb, avail_gb, used_pct
        except Exception:
            return None, None, None
    return None, None, None


def _parse_wslconfig(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {
            "found": False,
            "path": str(path),
            "memory_gb": None,
            "processors": None,
            "swap_gb": None,
            "raw_settings": {},
        }

    raw_settings: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(";") or stripped.startswith("["):
                continue
            if "=" in stripped:
                k, v = stripped.split("=", 1)
                raw_settings[k.strip().lower()] = v.strip()
    except Exception:
        return {
            "found": False,
            "path": str(path),
            "memory_gb": None,
            "processors": None,
            "swap_gb": None,
            "raw_settings": {},
        }

    proc_val: int | None = None
    if "processors" in raw_settings:
        try:
            proc_val = int(raw_settings["processors"])
        except ValueError:
            proc_val = None

    return {
        "found": True,
        "path": str(path),
        "memory_gb": _parse_size_to_gb(raw_settings.get("memory")),
        "processors": proc_val,
        "swap_gb": _parse_size_to_gb(raw_settings.get("swap")),
        "page_reporting": raw_settings.get("pagereporting"),
        "raw_settings": raw_settings,
    }


def _probe_gpu() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {
            "available": False,
            "nvidia_smi_found": False,
            "devices": [],
            "gpu_separate_track": True,
            "detail": "nvidia-smi not found on PATH",
        }
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "available": False,
                "nvidia_smi_found": True,
                "devices": [],
                "gpu_separate_track": True,
                "detail": (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip(),
            }
        devices: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    vram_tot = float(parts[1])
                except ValueError:
                    vram_tot = None
                try:
                    vram_free = float(parts[2])
                except ValueError:
                    vram_free = None
                devices.append(
                    {
                        "name": parts[0],
                        "vram_total_mb": vram_tot,
                        "vram_free_mb": vram_free,
                        "driver_version": parts[3],
                    }
                )
        return {
            "available": bool(devices),
            "nvidia_smi_found": True,
            "devices": devices,
            "gpu_separate_track": True,
            "detail": f"detected {len(devices)} GPU device(s) on separate track",
        }
    except Exception as exc:
        return {
            "available": False,
            "nvidia_smi_found": True,
            "devices": [],
            "gpu_separate_track": True,
            "detail": f"nvidia-smi probe error: {exc}",
        }


def _probe_docker() -> dict[str, Any]:
    exe = shutil.which("docker")
    if not exe:
        return {
            "cli_available": False,
            "daemon_available": False,
            "server_version": None,
            "detail": "docker CLI not found on PATH",
        }
    try:
        proc = subprocess.run(
            [exe, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return {
                "cli_available": True,
                "daemon_available": True,
                "server_version": proc.stdout.strip(),
                "detail": f"Docker daemon reachable (v{proc.stdout.strip()})",
            }
        err_msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return {
            "cli_available": True,
            "daemon_available": False,
            "server_version": None,
            "detail": err_msg[:240],
        }
    except Exception as exc:
        return {
            "cli_available": True,
            "daemon_available": False,
            "server_version": None,
            "detail": f"docker probe error: {exc}",
        }


def probe_local_hardware(
    *,
    staging_dir: Path | str | None = None,
    wslconfig_path: Path | str | None = None,
) -> dict[str, Any]:
    """Safely probe local CPU, RAM, GPU, WSL2 .wslconfig, Docker daemon, and staged datasets.

    Never fails if psutil, nvidia-smi, Docker, or .wslconfig are missing.
    """
    probe_errors: list[str] = []

    physical_cores: int | None = None
    logical_threads: int | None = os.cpu_count()
    freq_current: float | None = None
    freq_max: float | None = None
    mem_total_gb: float | None = None
    mem_avail_gb: float | None = None
    mem_used_pct: float | None = None
    thermal_measurable = False
    thermal_sensors: dict[str, Any] = {}
    psutil_available = False

    try:
        import psutil  # lazy optional dependency import

        psutil_available = True
        physical_cores = psutil.cpu_count(logical=False)
        logical_threads = psutil.cpu_count(logical=True) or logical_threads
        try:
            freq = psutil.cpu_freq()
            if freq is not None:
                freq_current = round(float(freq.current), 1)
                freq_max = round(float(freq.max), 1)
        except Exception as exc:
            probe_errors.append(f"cpu_freq unavailable: {exc}")

        try:
            vm = psutil.virtual_memory()
            gb = 1024.0**3
            mem_total_gb = round(float(vm.total) / gb, 2)
            mem_avail_gb = round(float(vm.available) / gb, 2)
            mem_used_pct = round(float(vm.percent), 1)
        except Exception as exc:
            probe_errors.append(f"virtual_memory unavailable: {exc}")

        if hasattr(psutil, "sensors_temperatures"):
            try:
                temps = psutil.sensors_temperatures()  # type: ignore[attr-defined]
                if temps:
                    thermal_measurable = True
                    thermal_sensors = {
                        k: [{"label": t.label, "current_c": t.current} for t in v[:4]]
                        for k, v in temps.items()
                    }
            except Exception:
                thermal_measurable = False
    except ImportError:
        probe_errors.append("psutil not installed; using stdlib/OS memory fallback")
        mem_total_gb, mem_avail_gb, mem_used_pct = _fallback_memory_gb()

    wsl_path = Path(wslconfig_path) if wslconfig_path is not None else (Path.home() / ".wslconfig")
    wsl_info = _parse_wslconfig(wsl_path)
    gpu_info = _probe_gpu()
    docker_info = _probe_docker()

    if staging_dir is not None:
        st_dir = Path(staging_dir)
    elif os.environ.get("GC2_STAGING_DIR"):
        st_dir = Path(os.environ["GC2_STAGING_DIR"])
    else:
        st_dir = Path.home() / "Downloads" / "AMDE_GC2_STAGED_DATA"

    ds_count = 0
    ds_exists = st_dir.exists() and st_dir.is_dir()
    if ds_exists:
        try:
            ds_count = sum(1 for p in st_dir.iterdir() if p.is_dir())
        except Exception as exc:
            probe_errors.append(f"staging_dir scan failed: {exc}")

    return {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "psutil_available": psutil_available,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "cpu": {
            "processor": platform.processor(),
            "physical_cores": physical_cores,
            "logical_threads": logical_threads,
            "freq_mhz_current": freq_current,
            "freq_mhz_max": freq_max,
        },
        "memory": {
            "total_gb": mem_total_gb,
            "available_gb": mem_avail_gb,
            "used_percent": mem_used_pct,
        },
        "gpu": gpu_info,
        "wslconfig": wsl_info,
        "docker": docker_info,
        "staged_datasets": {
            "path": str(st_dir),
            "exists": ds_exists,
            "dataset_dirs_count": ds_count,
            "ready": ds_exists and ds_count >= 62,
        },
        "thermal": {
            "measurable": thermal_measurable,
            "sensors": thermal_sensors,
        },
        "probe_errors": probe_errors,
    }


def _scaled_tier_counts(total: int, base_counts: tuple[int, int, int]) -> tuple[int, int, int]:
    base_sum = sum(base_counts)
    if total <= 0:
        return (0, 0, 0)
    if total == base_sum:
        return base_counts
    s = int(round(total * base_counts[0] / base_sum))
    m = int(round(total * base_counts[1] / base_sum))
    l = max(0, total - s - m)
    while s + m + l > total and m > 0:
        m -= 1
    while s + m + l > total and s > 0:
        s -= 1
    return (s, m, l)


def _sample_run_seconds(
    rng: np.random.Generator,
    *,
    budget_s: float,
    startup_s: float,
    spawn_s: float,
    utilization_mean: float,
    utilization_std: float,
    n_runs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_runs <= 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    util = np.clip(rng.normal(utilization_mean, utilization_std, size=n_runs), 0.25, 1.0)
    fit_s = budget_s * util
    startup_vec = np.clip(rng.normal(startup_s, max(0.5, 0.08 * startup_s), size=n_runs), 0.5, startup_s * 1.35)
    spawn_vec = np.clip(rng.normal(spawn_s, 1.5, size=n_runs), 10.0, 15.0)
    return fit_s, startup_vec, spawn_vec


def model_24h_feasibility(
    *,
    measured_runtimes_s: Mapping[str, Any] | None = None,
    startup_overheads_s: Mapping[str, float] | None = None,
    container_spawn_overhead_s: float = DEFAULT_CONTAINER_SPAWN_OVERHEAD_S,
    max_wall_clock_hours: float = ONE_DAY_MAX_WALL_CLOCK_S / 3600.0,
    n_entrants: int = 10,
    n_stage_a_datasets: int = 32,
    n_stage_b_datasets: int = 30,
    n_seeds_phase1: int = 2,
    n_seeds_phase2: int = 2,
    min_confirmation_datasets: int = ONE_DAY_MIN_CONFIRMATION_DATASETS,
    stage_c_conditions: int = ONE_DAY_STAGE_C_CONDITIONS_COUNT,
    stage_d_cases_per_entrant: int = 3,
    max_concurrent_main_entrants: int = ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS,
    gpu_separate_track: bool = True,
    n_mc_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Model P10/P50/P90/P99 wall-clock hours and bottleneck attribution across regimes.

    Enforces single active Main Track competitor (max_concurrent_main_entrants == 1) and
    GPU separate track (gpu_separate_track == True). Models clear_winner, moderate_gap,
    and ten_way_tie regimes using measured runtime/startup/container overhead distributions.
    """
    if int(max_concurrent_main_entrants) != ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS:
        raise ValueError(
            f"max_concurrent_main_entrants must be {ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS}, "
            f"got {max_concurrent_main_entrants!r}"
        )
    if gpu_separate_track is not True:
        raise ValueError("gpu_separate_track must be True.")
    if int(n_entrants) < 2:
        raise ValueError(f"n_entrants must be >= 2, got {n_entrants!r}")
    if float(max_wall_clock_hours) <= 0.0:
        raise ValueError(f"max_wall_clock_hours must be > 0, got {max_wall_clock_hours!r}")
    if int(n_mc_samples) < 50:
        raise ValueError(f"n_mc_samples must be >= 50, got {n_mc_samples!r}")

    startup_map = dict(DEFAULT_STARTUP_OVERHEADS_S)
    if startup_overheads_s:
        for k, v in startup_overheads_s.items():
            startup_map[str(k)] = max(0.0, float(v))

    entrant_names = list(startup_map.keys())[: int(n_entrants)]
    while len(entrant_names) < int(n_entrants):
        entrant_names.append(f"entrant_{len(entrant_names) + 1}")

    startup_values = [float(startup_map.get(e, 5.0)) for e in entrant_names]
    mean_startup_s = float(np.mean(startup_values))
    slow_startup_s = {
        k: startup_map[k]
        for k in ("h2o_automl_oss", "fedot_automl", "tpot2_automl")
        if k in startup_map
    }

    # Incorporate optional measured runtimes as utilization calibration
    util_mean_base = 0.62
    if measured_runtimes_s:
        ratios: list[float] = []
        for _, v in measured_runtimes_s.items():
            if isinstance(v, Mapping):
                for tier_name, budget_ref in ONE_DAY_FIDELITY_BUDGETS_S["high"].items():
                    if tier_name in v and isinstance(v[tier_name], (int, float)):
                        ratios.append(min(1.0, max(0.15, float(v[tier_name]) / budget_ref)))
                if "utilization" in v and isinstance(v["utilization"], (int, float)):
                    ratios.append(min(1.0, max(0.15, float(v["utilization"]))))
            elif isinstance(v, (int, float)):
                ratios.append(min(1.0, max(0.15, float(v) / 140.0)))
        if ratios:
            util_mean_base = float(np.mean(ratios))

    sa_tiers = _scaled_tier_counts(int(n_stage_a_datasets), (12, 19, 1))
    sb_tiers = _scaled_tier_counts(int(n_stage_b_datasets), (17, 11, 2))

    # Mean budget per dataset in Stage A & Stage B at low and high fidelity
    sa_high_mean_budget = (
        sa_tiers[0] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["small"]
        + sa_tiers[1] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["medium"]
        + sa_tiers[2] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["large"]
    ) / float(max(1, sum(sa_tiers)))
    sa_low_mean_budget = (
        sa_tiers[0] * ONE_DAY_FIDELITY_BUDGETS_S["low"]["small"]
        + sa_tiers[1] * ONE_DAY_FIDELITY_BUDGETS_S["low"]["medium"]
        + sa_tiers[2] * ONE_DAY_FIDELITY_BUDGETS_S["low"]["large"]
    ) / float(max(1, sum(sa_tiers)))
    sb_high_mean_budget = (
        sb_tiers[0] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["small"]
        + sb_tiers[1] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["medium"]
        + sb_tiers[2] * ONE_DAY_FIDELITY_BUDGETS_S["high"]["large"]
    ) / float(max(1, sum(sb_tiers)))

    rng = np.random.default_rng(int(seed))
    n_mc = int(n_mc_samples)
    spawn_s = float(container_spawn_overhead_s)
    k_ent = int(n_entrants)

    regime_specs = {
        "clear_winner": {
            "description": "Strong leader separates cleanly in Phase 1 (after >= 8 high-fidelity datasets) and certifies in Phase 2.",
            "low_cal_datasets": min(12, int(n_stage_a_datasets)),
            "p1_avg_ds_range": (11.0, 16.0),
            "p2_survivors_range": (2, 2),
            "p2_datasets_range": (max(12, min_confirmation_datasets), min(int(n_stage_b_datasets), max(16, min_confirmation_datasets + 4))),
            "exhaustive_tie": False,
        },
        "moderate_gap": {
            "description": "Moderate effect gap with gradual Phase-1 eliminations retaining 2-3 finalists for Phase 2.",
            "low_cal_datasets": min(12, int(n_stage_a_datasets)),
            "p1_avg_ds_range": (16.0, 22.0),
            "p2_survivors_range": (2, 3),
            "p2_datasets_range": (min(int(n_stage_b_datasets), max(16, min_confirmation_datasets + 4)), min(int(n_stage_b_datasets), max(22, min_confirmation_datasets + 10))),
            "exhaustive_tie": False,
        },
        "ten_way_tie": {
            "description": "Adversarial 10-way exact tie: zero Phase-1 eliminations; exhaustive 10-way confirmation exceeds 24h and halts cleanly under anytime-valid stop.",
            "low_cal_datasets": min(12, int(n_stage_a_datasets)),
            "p1_avg_ds_range": (float(n_stage_a_datasets), float(n_stage_a_datasets)),
            "p2_survivors_range": (k_ent, k_ent),
            "p2_datasets_range": (max(12, min_confirmation_datasets), min(int(n_stage_b_datasets), max(18, min_confirmation_datasets + 6))),
            "exhaustive_tie": True,
        },
    }

    regimes_out: dict[str, dict[str, Any]] = {}
    for r_name, spec in regime_specs.items():
        total_hours_samples = np.zeros(n_mc, dtype=np.float64)
        low_hours_samples = np.zeros(n_mc, dtype=np.float64)
        p1_hours_samples = np.zeros(n_mc, dtype=np.float64)
        p2_hours_samples = np.zeros(n_mc, dtype=np.float64)
        cd_hours_samples = np.zeros(n_mc, dtype=np.float64)
        overhead_hours_samples = np.zeros(n_mc, dtype=np.float64)
        total_runs_samples = np.zeros(n_mc, dtype=np.float64)

        for i in range(n_mc):
            # 1. Low-fidelity calibration runs
            n_low_runs = int(spec["low_cal_datasets"]) * k_ent
            low_fit, low_start, low_spawn = _sample_run_seconds(
                rng,
                budget_s=sa_low_mean_budget,
                startup_s=mean_startup_s,
                spawn_s=spawn_s,
                utilization_mean=min(0.95, util_mean_base + 0.15),
                utilization_std=0.10,
                n_runs=n_low_runs,
            )

            # 2. Phase-1 high-fidelity runs
            p1_lo, p1_hi = spec["p1_avg_ds_range"]
            p1_avg_ds = p1_lo if p1_lo == p1_hi else float(rng.uniform(p1_lo, p1_hi))
            n_p1_runs = int(round(p1_avg_ds * k_ent * int(n_seeds_phase1)))
            p1_fit, p1_start, p1_spawn = _sample_run_seconds(
                rng,
                budget_s=sa_high_mean_budget,
                startup_s=mean_startup_s,
                spawn_s=spawn_s,
                utilization_mean=util_mean_base,
                utilization_std=0.12,
                n_runs=n_p1_runs,
            )

            # 3. Phase-2 high-fidelity runs
            s_lo, s_hi = spec["p2_survivors_range"]
            n_surv = s_lo if s_lo == s_hi else int(rng.integers(s_lo, s_hi + 1))
            d_lo, d_hi = spec["p2_datasets_range"]
            n_p2_ds = d_lo if d_lo >= d_hi else int(rng.integers(d_lo, d_hi + 1))
            n_p2_runs = n_surv * n_p2_ds * int(n_seeds_phase2)
            # Survivors are top entrants (weighted average startup slightly lower unless all 10 tie)
            surv_startup = mean_startup_s if n_surv == k_ent else min(mean_startup_s, 14.0)
            p2_fit, p2_start, p2_spawn = _sample_run_seconds(
                rng,
                budget_s=sb_high_mean_budget,
                startup_s=surv_startup,
                spawn_s=spawn_s,
                utilization_mean=util_mean_base,
                utilization_std=0.12,
                n_runs=n_p2_runs,
            )

            # 4. Stage C (robustness) + Stage D (independent replay) for finalists
            n_cd_runs = n_surv * (int(stage_c_conditions) + int(stage_d_cases_per_entrant))
            cd_fit, cd_start, cd_spawn = _sample_run_seconds(
                rng,
                budget_s=180.0,
                startup_s=surv_startup,
                spawn_s=spawn_s,
                utilization_mean=util_mean_base,
                utilization_std=0.10,
                n_runs=n_cd_runs,
            )

            low_s = float(np.sum(low_fit) + np.sum(low_start) + np.sum(low_spawn))
            p1_s = float(np.sum(p1_fit) + np.sum(p1_start) + np.sum(p1_spawn))
            p2_s = float(np.sum(p2_fit) + np.sum(p2_start) + np.sum(p2_spawn))
            cd_s = float(np.sum(cd_fit) + np.sum(cd_start) + np.sum(cd_spawn))
            overhead_s = float(
                np.sum(low_start) + np.sum(low_spawn)
                + np.sum(p1_start) + np.sum(p1_spawn)
                + np.sum(p2_start) + np.sum(p2_spawn)
                + np.sum(cd_start) + np.sum(cd_spawn)
            )

            low_hours_samples[i] = low_s / 3600.0
            p1_hours_samples[i] = p1_s / 3600.0
            p2_hours_samples[i] = p2_s / 3600.0
            cd_hours_samples[i] = cd_s / 3600.0
            overhead_hours_samples[i] = overhead_s / 3600.0
            total_hours_samples[i] = (low_s + p1_s + p2_s + cd_s) / 3600.0
            total_runs_samples[i] = n_low_runs + n_p1_runs + n_p2_runs + n_cd_runs

        p10, p50, p90, p99 = [float(np.percentile(total_hours_samples, q)) for q in (10, 50, 90, 99)]
        mean_h = float(np.mean(total_hours_samples))
        feasible_p90 = p90 <= float(max_wall_clock_hours)
        feasible_p50 = p50 <= float(max_wall_clock_hours)
        p_over_budget = float(np.mean(total_hours_samples > float(max_wall_clock_hours)))

        regimes_out[r_name] = {
            "regime": r_name,
            "description": spec["description"],
            "p10_hours": round(p10, 2),
            "p50_hours": round(p50, 2),
            "p90_hours": round(p90, 2),
            "p99_hours": round(p99, 2),
            "mean_hours": round(mean_h, 2),
            "estimated_probability_exceeding_wall_clock": round(p_over_budget, 6),
            "monte_carlo_standard_error_probability_exceeding": round(
                math.sqrt(p_over_budget * (1.0 - p_over_budget) / float(n_mc)), 6
            ),
            "monte_carlo_repetitions": n_mc,
            "feasible_within_24h": feasible_p90,
            "p50_feasible_within_24h": feasible_p50,
            "expected_total_runs": int(round(float(np.mean(total_runs_samples)))),
            "breakdown_hours": {
                "low_fidelity_calibration_p50": round(float(np.median(low_hours_samples)), 2),
                "phase1_exploration_p50": round(float(np.median(p1_hours_samples)), 2),
                "phase2_confirmation_p50": round(float(np.median(p2_hours_samples)), 2),
                "stage_cd_reserve_p50": round(float(np.median(cd_hours_samples)), 2),
                "startup_and_container_overhead_p50": round(float(np.median(overhead_hours_samples)), 2),
            },
            "anytime_deadline_behavior": (
                "Halts cleanly at 24h budget preserving Phase-2 reserve and returns VERIFIED_TIE or INCONCLUSIVE without forcing a winner."
                if not feasible_p90
                else "Completes cleanly within 24h wall-clock budget."
            ),
        }

    clear_ok = regimes_out["clear_winner"]["feasible_within_24h"]
    mod_ok = regimes_out["moderate_gap"]["feasible_within_24h"]
    tie_ok = regimes_out["ten_way_tie"]["feasible_within_24h"]

    # Honest bottleneck attribution
    bottlenecks = [
        {
            "factor": "single_active_main_entrant_serialization",
            "detail": (
                "Protocol requires max_concurrent_main_entrants=1 (4 vCPU / 4-8 GiB RAM inside 6-vCPU / 12 GiB WSL2 envelope); "
                "all entrants serialize sequentially."
            ),
        },
        {
            "factor": "exhaustive_ten_way_tie_no_elimination",
            "detail": (
                "When all 10 systems tie within ROPE, zero Phase-1 eliminations occur (~640 Phase-1 + 240-480 Phase-2 + Stage C/D runs), "
                f"requiring ~{regimes_out['ten_way_tie']['p50_hours']}h P50 ({regimes_out['ten_way_tie']['p90_hours']}h P90) for exhaustive evaluation."
            ),
        },
        {
            "factor": "slow_startup_entrants",
            "detail": (
                f"H2O JVM startup (~{startup_map.get('h2o_automl_oss', 50.0):.0f}s), "
                f"FEDOT (~{startup_map.get('fedot_automl', 30.0):.0f}s), and TPOT2 (~{startup_map.get('tpot2_automl', 28.0):.0f}s) "
                "inflate low-fidelity and per-run wall time."
            ),
        },
        {
            "factor": "container_and_csv_spawn_overhead",
            "detail": f"Per-run Docker container + CSV dataset load overhead (~{spawn_s:.1f}s in 10-15s range).",
        },
    ]

    return {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "max_concurrent_main_entrants": int(max_concurrent_main_entrants),
        "gpu_separate_track": True,
        "max_wall_clock_hours": float(max_wall_clock_hours),
        "feasible_within_24h": bool(clear_ok and mod_ok),
        "exhaustive_tie_feasible_within_24h": bool(tie_ok),
        "minimum_feasible_hours": round(float(regimes_out["clear_winner"]["p50_hours"]), 2),
        "minimum_feasible_hours_ten_way_tie": round(float(regimes_out["ten_way_tie"]["p90_hours"]), 2),
        "estimated_probability_exceeding_wall_clock_by_regime": {
            name: data["estimated_probability_exceeding_wall_clock"] for name, data in regimes_out.items()
        },
        "maximum_regime_probability_exceeding_wall_clock": max(
            float(data["estimated_probability_exceeding_wall_clock"]) for data in regimes_out.values()
        ),
        "startup_overhead_model_s": {
            "h2o_automl_oss": startup_map.get("h2o_automl_oss", 50.0),
            "fedot_automl": startup_map.get("fedot_automl", 30.0),
            "tpot2_automl": startup_map.get("tpot2_automl", 28.0),
            "mean_entrant_startup_s": round(mean_startup_s, 2),
            "container_spawn_overhead_s": round(spawn_s, 2),
            "slow_startup_entrants": slow_startup_s,
        },
        "bottleneck_attribution": bottlenecks,
        "regimes": regimes_out,
    }


__all__ = [
    "DEFAULT_CONTAINER_SPAWN_OVERHEAD_S",
    "DEFAULT_STARTUP_OVERHEADS_S",
    "model_24h_feasibility",
    "probe_local_hardware",
]
