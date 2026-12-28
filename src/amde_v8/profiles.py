"""AMDE V8 Three-Profile Product Definition (`classic`, `aim`, `full`).

Single coherent codebase, three independently installable extras under `amde-automl`
with zero code duplication and strict runtime-import isolation invariants (Classic NEVER
imports AIM, LLM, SciPy, or GPU directly; SciPy is installed transitively by `scikit-learn`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
from typing import Any

PROFILE_CLASSIC = "classic"
PROFILE_AIM = "aim"
PROFILE_FULL = "full"
ALL_PROFILES = (PROFILE_CLASSIC, PROFILE_AIM, PROFILE_FULL)


@dataclass(frozen=True)
class ProfileSpec:
    profile: str
    distribution_name: str
    extra_name: str
    requires_llm: bool
    requires_gpu: bool
    requires_aim: bool
    core_modules: tuple[str, ...]
    optional_deps: tuple[str, ...]
    deferred_capabilities: tuple[str, ...]
    release_scope_note: str


PROFILE_SPECS: dict[str, ProfileSpec] = {
    PROFILE_CLASSIC: ProfileSpec(
        profile=PROFILE_CLASSIC,
        distribution_name="amde-automl",
        extra_name="v8-classic",
        requires_llm=False,
        requires_gpu=False,
        requires_aim=False,
        core_modules=(
            "amde_v75.classic",
            "amde_v75.compute",
            "amde_v75.data",
            "amde_v75.ledger",
            "amde_v75.resources",
            "amde_v8.geometry",
            "amde_v8.optimizer_selector",
            "amde_v8.optimizer_router",
            "amde_v8.pipeline",
            "amde_v8.kaggle_readiness",
            "amde_v8.domain_packs",
            "amde_v8.task_contract",
            "amde_v8.capability_registry",
            "amde_v8.task_intelligence",
            "amde_v8.algorithm_ecosystem",
        ),
        optional_deps=("numpy>=1.24", "scikit-learn>=1.3"),
        deferred_capabilities=("gpu_acceleration", "deep_multimodal_neural_models"),
        release_scope_note=(
            "CPU-first, offline-capable, zero direct runtime AIM/LLM/GPU/SciPy import dependency. "
            "Unified wheel `amde-automl` is stdlib-first (`dependencies = []` in `pyproject.toml`); "
            "install via `[v8-classic]` (zero GBDT, Pillow, AIM, or GPU deps; SciPy is pulled "
            "transitively by `scikit-learn>=1.3`)."
        ),
    ),
    PROFILE_AIM: ProfileSpec(
        profile=PROFILE_AIM,
        distribution_name="amde-automl",
        extra_name="v8-aim",
        requires_llm=False,
        requires_gpu=False,
        requires_aim=True,
        core_modules=(
            "amde_v75.adapters.aim_ultra_ga",
            "amde_v75.knowledge",
            "amde_v8.algo_discovery",
            "amde_v8.scientific",
            "amde_v8.world_model",
            "amde_v8.research_intelligence",
            "amde_v8.voi",
            "amde_v8.evolution",
            "amde_v8.knowledge_atlas",
            "amde_v8.verifier",
            "amde_v8.failure_frontier",
            "amde_v8.primitive_library",
            "amde_v8.failure_diagnosis",
        ),
        optional_deps=("numpy>=1.24", "scikit-learn>=1.3"),
        deferred_capabilities=("calibrated_voi_probabilities", "autonomous_self_modification"),
        release_scope_note=(
            "Research/discovery profile with read-only AIM ULTRA GA adapter; VOI stays UNCALIBRATED. "
            "Unified wheel `amde-automl` is stdlib-first (`dependencies = []` in `pyproject.toml`); "
            "install via `[v8-aim]`."
        ),
    ),
    PROFILE_FULL: ProfileSpec(
        profile=PROFILE_FULL,
        distribution_name="amde-automl",
        extra_name="v8-full",
        requires_llm=False,
        requires_gpu=False,
        requires_aim=True,
        core_modules=(
            "amde_v75.classic",
            "amde_v75.compute",
            "amde_v75.adapters.aim_ultra_ga",
            "amde_v8.pipeline",
            "amde_v8.algo_discovery",
            "amde_v8.scientific",
            "amde_v8.world_model",
            "amde_v8.research_intelligence",
            "amde_v8.voi",
            "amde_v8.evolution",
            "amde_v8.optimizer_router",
            "amde_v8.nd_data",
            "amde_v8.failure_frontier",
            "amde_v8.kaggle_readiness",
            "amde_v8.domain_packs",
            "amde_v8.unified_bridge",
            "amde_v8.task_contract",
            "amde_v8.capability_registry",
            "amde_v8.task_intelligence",
            "amde_v8.nd_engine",
            "amde_v8.algorithm_ecosystem",
            "amde_v8.primitive_library",
            "amde_v8.adaptive_compute",
            "amde_v8.failure_diagnosis",
            "amde_v8.sdk",
            "amde_v8.modalities",
        ),
        optional_deps=("numpy>=1.24", "scikit-learn>=1.3", "scipy>=1.10", "psutil>=5.9"),
        deferred_capabilities=(
            "calibrated_voi_probabilities",
            "video_audio_3d_4d_neural_understanding",
            "distributed_multi_gpu_execution",
            "production_field_log_validation",
        ),
        release_scope_note=(
            "Unified Classic + AIM + N-D contracts + optional SciPy L-BFGS-B + Domain Packs. "
            "Unified wheel `amde-automl` is stdlib-first (`dependencies = []` in `pyproject.toml`); "
            "install via `[v8-full]` (optional `[gbdt]`/`[anmc-*]`/`[viz]` extras remain opt-in)."
        ),
    ),
}


def _mod_available(name: str) -> bool:
    if "." in name:
        from amde_v8.capability_registry import _module_exists_without_import

        return _module_exists_without_import(name)
    return importlib.util.find_spec(name) is not None


def inspect_profile(profile: str = PROFILE_FULL) -> dict[str, Any]:
    if profile not in PROFILE_SPECS:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {list(ALL_PROFILES)}")
    spec = PROFILE_SPECS[profile]
    module_status = {m: _mod_available(m) for m in spec.core_modules}
    optional_pkgs = {
        pkg: _mod_available(pkg)
        for pkg in ("numpy", "sklearn", "scipy", "psutil", "torch", "lightgbm", "_amde_v75_core")
    }
    return {
        "spec": asdict(spec),
        "all_core_modules_importable": all(module_status.values()),
        "module_status": module_status,
        "installed_optional_packages": optional_pkgs,
        "isolation_check": {
            "classic_independent_of_aim_llm_gpu": (not spec.requires_aim and not spec.requires_llm and not spec.requires_gpu) if profile == PROFILE_CLASSIC else None,
            "gpu_required": spec.requires_gpu,
            "llm_required": spec.requires_llm,
        },
    }


def list_profiles() -> list[dict[str, Any]]:
    return [asdict(PROFILE_SPECS[p]) for p in ALL_PROFILES]
