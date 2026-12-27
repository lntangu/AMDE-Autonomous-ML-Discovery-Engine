"""AMDE V8 Runtime Execution Profiles & Hardware-Aware Resource Intelligence.

Strictly separate from `amde_v8.profiles` (which defines install-time packaging profiles
`classic`, `aim`, `full`). This module defines runtime execution policies:

- `governed_deterministic` (DEFAULT): lightweight, bounded, single-thread on small data,
  conservative early pruning, deterministic FP replay, zero optional heavy backends.
- `extreme_performance` (OPT-IN): uses up to the resources explicitly allocated to the
  process (honoring CPU affinity, cgroup v2 / Win32 Job constraints), delayed or disabled
  pruning within a finite budget, evolutionary/symbolic feature synthesis, optional
  multi-layer OOF stacking, and optional GBDT families — WITHOUT weakening anti-leakage,
  calibration gates, or independent replay verification.

Execution profile, compute backend, and storage backend remain independent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import os
import platform
from typing import Any

from amde_v75.core import ValidationError
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.adaptive_compute import probe_gpu_bounded

PROFILE_GOVERNED_DETERMINISTIC = "governed_deterministic"
PROFILE_EXTREME_PERFORMANCE = "extreme_performance"
ALL_EXECUTION_PROFILES = (PROFILE_GOVERNED_DETERMINISTIC, PROFILE_EXTREME_PERFORMANCE)

PRUNING_POLICIES = ("conservative", "delayed", "disabled")
SEARCH_POLICIES = ("adaptive_budgeted", "adaptive_broad")
COMPUTE_BACKENDS = ("local", "local_multiprocess", "auto", "ray", "slurm")
STORAGE_BACKENDS = ("local_cas", "s3_compatible")


class DeterminismClass(str, Enum):
    """Honest execution determinism classification (SHA-256 proves identity, not determinism)."""

    BITWISE_REPRODUCIBLE = "BITWISE_REPRODUCIBLE"
    NUMERICALLY_EQUIVALENT = "NUMERICALLY_EQUIVALENT"
    NONDETERMINISTIC = "NONDETERMINISTIC"


@dataclass(frozen=True)
class ResourceBudgetSnapshot:
    """Actual process-allocated hardware/constraint view (never assumes full physical host)."""

    physical_or_reported_cpus: int
    usable_affinity_cpus: int
    allocated_max_threads: int
    available_memory_mb: float | None
    os_memory_limit_mb: float | None
    os_enforcement_level: str
    gpu_available: bool
    gpu_backend: str
    gpu_memory_mb: float | None
    platform_system: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "warnings": list(self.warnings),
        }


def _detect_usable_cpus() -> tuple[int, int]:
    reported = max(1, os.cpu_count() or 1)
    usable = reported
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                usable = max(1, min(reported, len(aff)))
        except OSError:
            pass
    return reported, usable


def _detect_available_memory_mb() -> float | None:
    if platform.system() == "Linux":
        meminfo = "/proc/meminfo"
        try:
            with open(meminfo, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return round(int(parts[1]) / 1024.0, 2)
        except OSError:
            pass
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.virtual_memory().available) / (1024.0 * 1024.0), 2)
    except (ImportError, OSError):
        return None


def detect_process_resources(
    *,
    requested_memory_mb: float = 512.0,
    configured_limit_mb: float = 2048.0,
    allow_gpu: bool = False,
    max_threads_cap: int | None = None,
) -> ResourceBudgetSnapshot:
    """Inspect process-usable CPUs (affinity-aware), RAM, OS limits, and optional GPU."""
    reported, usable = _detect_usable_cpus()
    rc = ResourceControllerV2(
        ResourceProfile(
            max_threads=usable,
            requested_memory_mb=max(1.0, float(requested_memory_mb)),
            configured_limit_mb=max(1.0, float(configured_limit_mb)),
            require_hard_limit=False,
        )
    )
    mem_rep = rc.verify_enforcement(require_hard_limit=False)
    avail_mb = _detect_available_memory_mb()
    os_lim = mem_rep.os_enforced_limit_mb

    warnings: list[str] = []
    alloc_threads = usable
    if max_threads_cap is not None:
        if isinstance(max_threads_cap, bool) or not isinstance(max_threads_cap, int) or max_threads_cap < 1:
            raise ValidationError("max_threads_cap must be a non-bool integer >= 1")
        alloc_threads = min(alloc_threads, max_threads_cap)
    if os_lim is not None and avail_mb is not None:
        eff_mem = min(avail_mb, os_lim)
    else:
        eff_mem = os_lim if os_lim is not None else avail_mb
    if eff_mem is not None and eff_mem < 1024.0 and alloc_threads > 2:
        alloc_threads = min(alloc_threads, 2)
        warnings.append(f"capped_threads_for_low_memory:{eff_mem:.0f}MB")

    gpu_info = probe_gpu_bounded() if allow_gpu else {"available": False, "backend": "disabled_cpu_first"}
    gpu_mem: float | None = None
    if gpu_info.get("available"):
        raw_gm = gpu_info.get("memory_total_mb") or gpu_info.get("vram_mb")
        if isinstance(raw_gm, (int, float)) and not isinstance(raw_gm, bool) and math.isfinite(float(raw_gm)):
            gpu_mem = float(raw_gm)
    if platform.system() == "Windows":
        warnings.append("windows_physical_rss_unverified_commit_only_opt_in")

    return ResourceBudgetSnapshot(
        physical_or_reported_cpus=reported,
        usable_affinity_cpus=usable,
        allocated_max_threads=max(1, alloc_threads),
        available_memory_mb=avail_mb,
        os_memory_limit_mb=os_lim,
        os_enforcement_level=mem_rep.enforcement_level.value,
        gpu_available=bool(gpu_info.get("available")),
        gpu_backend=str(gpu_info.get("backend", "none")),
        gpu_memory_mb=gpu_mem,
        platform_system=platform.system(),
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class ExecutionProfileSpec:
    """Immutable runtime policy separating execution, compute, discovery, and verification."""

    name: str = PROFILE_GOVERNED_DETERMINISTIC
    compute_backend: str = "local"
    storage_backend: str = "local_cas"
    cpu_budget: str = "auto"  # "auto" | "allocated_max" | numeric str
    gpu_budget: str = "disabled"  # "disabled" | "auto" | "allocated_max"
    memory_budget_mb: float | None = None
    search_policy: str = "adaptive_budgeted"
    pruning_policy: str = "conservative"
    allow_gpu: bool = False
    enable_racing: bool = True
    racing_eta: int = 2
    enable_feature_evolution: bool = False
    enable_symbolic_mutation: bool = False
    enable_multi_layer_stacking: bool = False
    max_stack_layers: int = 1
    enable_knowledge_transfer: bool = False
    include_optional_gbdt: bool = False
    screen_budget_frac: float = 0.20
    feature_evo_budget_frac: float = 0.0
    oof_budget_frac: float = 0.65
    stack_budget_frac: float = 0.0
    refit_reserve_frac: float = 0.15
    require_independent_replay: bool = True
    verification_policy: str = "strict"
    determinism_class: DeterminismClass = DeterminismClass.NUMERICALLY_EQUIVALENT
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.name not in ALL_EXECUTION_PROFILES:
            raise ValidationError(f"Unknown execution profile: {self.name!r}")
        if self.compute_backend not in COMPUTE_BACKENDS:
            raise ValidationError(f"Unsupported compute_backend: {self.compute_backend!r}")
        if self.storage_backend not in STORAGE_BACKENDS:
            raise ValidationError(f"Unsupported storage_backend: {self.storage_backend!r}")
        if self.search_policy not in SEARCH_POLICIES:
            raise ValidationError(f"Unsupported search_policy: {self.search_policy!r}")
        if self.pruning_policy not in PRUNING_POLICIES:
            raise ValidationError(f"Unsupported pruning_policy: {self.pruning_policy!r}")
        if self.cpu_budget not in ("auto", "allocated_max"):
            try:
                cb = int(self.cpu_budget)
                if cb < 1:
                    raise ValueError("non-positive")
            except ValueError as exc:
                raise ValidationError(f"Unsupported cpu_budget: {self.cpu_budget!r}") from exc
        if self.gpu_budget not in ("disabled", "auto", "allocated_max"):
            raise ValidationError(f"Unsupported gpu_budget: {self.gpu_budget!r}")
        if self.verification_policy != "strict":
            raise ValidationError("verification_policy must remain 'strict'; extreme_performance cannot weaken verification")
        if not self.require_independent_replay:
            raise ValidationError("require_independent_replay must remain True across all profiles")
        if isinstance(self.racing_eta, bool) or not isinstance(self.racing_eta, int) or self.racing_eta < 2:
            raise ValidationError("racing_eta must be a non-bool integer >= 2")
        if isinstance(self.max_stack_layers, bool) or not isinstance(self.max_stack_layers, int) or not (1 <= self.max_stack_layers <= 3):
            raise ValidationError("max_stack_layers must be an integer in [1, 3]")
        if self.memory_budget_mb is not None:
            if isinstance(self.memory_budget_mb, bool) or not math.isfinite(float(self.memory_budget_mb)) or float(self.memory_budget_mb) < 64.0:
                raise ValidationError("memory_budget_mb must be finite and >= 64")
        fracs = (
            self.screen_budget_frac,
            self.feature_evo_budget_frac,
            self.oof_budget_frac,
            self.stack_budget_frac,
            self.refit_reserve_frac,
        )
        if any(isinstance(f, bool) or not math.isfinite(float(f)) or float(f) < 0.0 for f in fracs):
            raise ValidationError("Budget fractions must be finite and >= 0")
        total = sum(float(f) for f in fracs)
        if total <= 0.0 or total > 1.0 + 1e-9:
            raise ValidationError(f"Budget fractions must sum within (0, 1.0], got {total:.4f}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution": {"profile": self.name},
            "compute": {
                "backend": self.compute_backend,
                "storage_backend": self.storage_backend,
                "cpu_budget": self.cpu_budget,
                "gpu_budget": self.gpu_budget,
                "memory_budget_mb": self.memory_budget_mb,
                "allow_gpu": self.allow_gpu,
            },
            "discovery": {
                "search_policy": self.search_policy,
                "pruning_policy": self.pruning_policy,
                "enable_racing": self.enable_racing,
                "racing_eta": self.racing_eta,
                "evolutionary": self.enable_feature_evolution,
                "symbolic_mutation": self.enable_symbolic_mutation,
                "multi_layer_stacking": self.enable_multi_layer_stacking,
                "max_stack_layers": self.max_stack_layers,
                "knowledge_transfer": self.enable_knowledge_transfer,
                "include_optional_gbdt": self.include_optional_gbdt,
                "budget_fractions": {
                    "screen": self.screen_budget_frac,
                    "feature_evo": self.feature_evo_budget_frac,
                    "oof": self.oof_budget_frac,
                    "stack": self.stack_budget_frac,
                    "refit_reserve": self.refit_reserve_frac,
                },
            },
            "verification": {
                "policy": self.verification_policy,
                "independent_replay": "required" if self.require_independent_replay else "optional",
                "determinism_class": self.determinism_class.value,
            },
            "metadata": dict(self.metadata),
        }


def governed_deterministic_profile() -> ExecutionProfileSpec:
    """Default lightweight, strict, deterministic-FP profile."""
    return ExecutionProfileSpec()


def extreme_performance_profile(
    *,
    pruning_policy: str = "delayed",
    memory_budget_mb: float | None = None,
    compute_backend: str = "auto",
    allow_gpu: bool = False,
) -> ExecutionProfileSpec:
    """Opt-in broad-search, resource-aware profile preserving strict verification & anti-leakage."""
    if pruning_policy not in PRUNING_POLICIES:
        raise ValidationError(f"Unsupported pruning_policy: {pruning_policy!r}")
    screen_frac = 0.0 if pruning_policy == "disabled" else 0.14
    oof_frac = 0.62 if pruning_policy == "disabled" else 0.48
    det_cls = DeterminismClass.NONDETERMINISTIC if (allow_gpu or compute_backend in ("ray", "slurm")) else DeterminismClass.NUMERICALLY_EQUIVALENT
    return ExecutionProfileSpec(
        name=PROFILE_EXTREME_PERFORMANCE,
        compute_backend=compute_backend,
        storage_backend="local_cas",
        cpu_budget="allocated_max",
        gpu_budget="allocated_max" if allow_gpu else "disabled",
        memory_budget_mb=memory_budget_mb,
        search_policy="adaptive_broad",
        pruning_policy=pruning_policy,
        allow_gpu=allow_gpu,
        enable_racing=(pruning_policy != "disabled"),
        racing_eta=2,
        enable_feature_evolution=True,
        enable_symbolic_mutation=True,
        enable_multi_layer_stacking=True,
        max_stack_layers=2,
        enable_knowledge_transfer=True,
        include_optional_gbdt=True,
        screen_budget_frac=screen_frac,
        feature_evo_budget_frac=0.14,
        oof_budget_frac=oof_frac,
        stack_budget_frac=0.12,
        refit_reserve_frac=0.12,
        require_independent_replay=True,
        verification_policy="strict",
        determinism_class=det_cls,
    )


def resolve_execution_profile(
    profile: ExecutionProfileSpec | str | None = None,
    *,
    pruning_policy: str | None = None,
) -> ExecutionProfileSpec:
    """Resolve `None` -> default `governed_deterministic`, string name, or validated spec."""
    if profile is None:
        base = governed_deterministic_profile()
    elif isinstance(profile, ExecutionProfileSpec):
        base = profile
    elif isinstance(profile, str):
        if profile == PROFILE_GOVERNED_DETERMINISTIC:
            base = governed_deterministic_profile()
        elif profile == PROFILE_EXTREME_PERFORMANCE:
            base = extreme_performance_profile(pruning_policy=pruning_policy or "delayed")
        else:
            raise ValidationError(f"Unknown execution profile {profile!r}; expected one of {list(ALL_EXECUTION_PROFILES)}")
    else:
        raise ValidationError(f"Invalid execution profile type: {type(profile).__name__}")
    if pruning_policy is not None and pruning_policy != base.pruning_policy:
        if pruning_policy not in PRUNING_POLICIES:
            raise ValidationError(f"Unsupported pruning_policy: {pruning_policy!r}")
        if pruning_policy == "disabled":
            s_frac = 0.0
            o_frac = base.oof_budget_frac + base.screen_budget_frac
            fe_frac = base.feature_evo_budget_frac
            st_frac = base.stack_budget_frac
            rf_frac = base.refit_reserve_frac
        else:
            s_frac = max(0.10, base.screen_budget_frac) if base.screen_budget_frac > 0.0 else 0.14
            rem = max(0.10, 1.0 - s_frac)
            other_sum = base.feature_evo_budget_frac + base.oof_budget_frac + base.stack_budget_frac + base.refit_reserve_frac
            scale = rem / other_sum if other_sum > 0.0 else 1.0
            fe_frac = base.feature_evo_budget_frac * scale
            o_frac = base.oof_budget_frac * scale
            st_frac = base.stack_budget_frac * scale
            rf_frac = base.refit_reserve_frac * scale
        base = ExecutionProfileSpec(
            name=base.name,
            compute_backend=base.compute_backend,
            storage_backend=base.storage_backend,
            cpu_budget=base.cpu_budget,
            gpu_budget=base.gpu_budget,
            memory_budget_mb=base.memory_budget_mb,
            search_policy=base.search_policy,
            pruning_policy=pruning_policy,
            allow_gpu=base.allow_gpu,
            enable_racing=(pruning_policy != "disabled"),
            racing_eta=base.racing_eta,
            enable_feature_evolution=base.enable_feature_evolution,
            enable_symbolic_mutation=base.enable_symbolic_mutation,
            enable_multi_layer_stacking=base.enable_multi_layer_stacking,
            max_stack_layers=base.max_stack_layers,
            enable_knowledge_transfer=base.enable_knowledge_transfer,
            include_optional_gbdt=base.include_optional_gbdt,
            screen_budget_frac=math.floor(s_frac * 10000.0) / 10000.0,
            feature_evo_budget_frac=math.floor(fe_frac * 10000.0) / 10000.0,
            oof_budget_frac=math.floor(o_frac * 10000.0) / 10000.0,
            stack_budget_frac=math.floor(st_frac * 10000.0) / 10000.0,
            refit_reserve_frac=math.floor(rf_frac * 10000.0) / 10000.0,
            require_independent_replay=base.require_independent_replay,
            verification_policy=base.verification_policy,
            determinism_class=base.determinism_class,
            metadata=base.metadata,
        )
    return base


def allocate_sequential_budgets(total_budget_s: float, spec: ExecutionProfileSpec) -> dict[str, float]:
    """Allocate sequential phase wall-clock budgets guaranteed to sum <= `total_budget_s`."""
    if isinstance(total_budget_s, bool) or not math.isfinite(float(total_budget_s)) or float(total_budget_s) <= 0.0:
        raise ValidationError("total_budget_s must be finite and > 0")
    total = float(total_budget_s)
    weights = {
        "screen": spec.screen_budget_frac,
        "feature_evo": spec.feature_evo_budget_frac if spec.enable_feature_evolution else 0.0,
        "oof": spec.oof_budget_frac,
        "stack": spec.stack_budget_frac if spec.enable_multi_layer_stacking else 0.0,
        "refit_reserve": spec.refit_reserve_frac,
    }
    w_sum = sum(weights.values())
    if w_sum <= 0.0:
        return {"screen": 0.0, "feature_evo": 0.0, "oof": math.floor(total * 8500.0) / 10000.0, "stack": 0.0, "refit_reserve": math.floor(total * 1500.0) / 10000.0}
    out = {k: math.floor(total * (v / w_sum) * 10000.0) / 10000.0 for k, v in weights.items()}
    return out


def resolve_effective_threads(
    spec: ExecutionProfileSpec,
    *,
    requested_n_jobs: int | None = None,
    n_rows: int,
    n_feats: int,
    resources: ResourceBudgetSnapshot | None = None,
) -> int:
    """Choose thread count avoiding oversubscription on small data & respecting affinity/limits.

    - `requested_n_jobs=None`: use profile default (`1` for `governed_deterministic`,
      `allocated_max_threads` for `extreme_performance` on sufficiently large matrices).
    - Explicit integer `requested_n_jobs`: honored up to `snap.allocated_max_threads`
      (clamped to `1` on tiny matrices in `governed_deterministic` to avoid barrier overhead).
    """
    snap = resources or detect_process_resources(allow_gpu=spec.allow_gpu)
    if requested_n_jobs is not None:
        if isinstance(requested_n_jobs, bool) or not isinstance(requested_n_jobs, int) or requested_n_jobs < 1:
            raise ValidationError("requested_n_jobs must be a non-bool integer >= 1")
        desired = min(requested_n_jobs, snap.allocated_max_threads)
    elif spec.name == PROFILE_EXTREME_PERFORMANCE and spec.cpu_budget == "allocated_max":
        desired = snap.allocated_max_threads
    else:
        desired = 1
    # Never pay multi-thread barrier overhead on tiny matrices.
    if n_rows * n_feats <= 200_000 and spec.name != PROFILE_EXTREME_PERFORMANCE:
        return 1
    if n_rows * n_feats <= 50_000:
        return 1
    return max(1, min(desired, snap.allocated_max_threads))


__all__ = [
    "ALL_EXECUTION_PROFILES",
    "COMPUTE_BACKENDS",
    "DeterminismClass",
    "ExecutionProfileSpec",
    "PRUNING_POLICIES",
    "PROFILE_EXTREME_PERFORMANCE",
    "PROFILE_GOVERNED_DETERMINISTIC",
    "ResourceBudgetSnapshot",
    "SEARCH_POLICIES",
    "STORAGE_BACKENDS",
    "allocate_sequential_budgets",
    "detect_process_resources",
    "extreme_performance_profile",
    "governed_deterministic_profile",
    "resolve_execution_profile",
    "resolve_effective_threads",
]
