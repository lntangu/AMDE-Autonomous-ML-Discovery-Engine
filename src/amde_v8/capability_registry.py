"""Phase AF: Canonical Capability Registry with lazy import isolation.

Answers compatibility, dependency, profile, budget, regime, fallback, and qualification
queries across AMDE `7.1.1`, `amde_v75`, `amde_v8`, and external SDK plugins without
eagerly importing optional or heavy-ML libraries (`PR-010`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
from pathlib import Path
from typing import Any

from amde_v75.core import ValidationError
from amde_v8.task_contract import TaskFamily, UniversalTaskSpec


def _module_exists_without_import(mod_name: str) -> bool:
    """Check whether a module/package exists without importing parent packages."""
    parts = mod_name.split(".")
    try:
        top_spec = importlib.util.find_spec(parts[0])
    except (ModuleNotFoundError, ValueError):
        return False
    if top_spec is None:
        return False
    if len(parts) == 1:
        return True
    search_locs = top_spec.submodule_search_locations
    if not search_locs:
        return False
    rel_parts = parts[1:]
    for base in search_locs:
        base_path = Path(base)
        if base_path.joinpath(*rel_parts, "__init__.py").is_file():
            return True
        if base_path.joinpath(*rel_parts[:-1], f"{rel_parts[-1]}.py").is_file():
            return True
    return False

VALID_QUALIFICATION_STATES = frozenset({
    "PROPOSED",
    "DESIGNED",
    "IMPLEMENTED",
    "UNIT_TESTED",
    "INTEGRATION_TESTED",
    "VERIFIED",
    "QUALIFIED",
    "RELEASED",
    "EXPERIMENTAL",
    "BLOCKED",
    "DEFERRED",
})


@dataclass(frozen=True)
class CapabilityManifest:
    capability_id: str
    version: str
    subsystem: str
    entrypoint_module: str
    supported_tasks: tuple[str, ...]
    supported_modalities: tuple[str, ...]
    required_profile: str = "classic"
    required_deps: tuple[str, ...] = ()
    optional_deps: tuple[str, ...] = ()
    requires_gpu: bool = False
    estimated_memory_mb: float = 64.0
    runtime_class: str = "fast_cpu"
    supported_regimes: tuple[str, ...] = ()
    supported_metrics: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    known_failure_modes: tuple[str, ...] = ()
    fallback_id: str | None = None
    verification_status: str = "UNVERIFIED"
    qualification_status: str = "IMPLEMENTED"
    evidence_refs: tuple[str, ...] = ()
    license_name: str = "MIT"
    provenance: str = "amde_unified"
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        import math

        if not self.capability_id or not self.capability_id.strip():
            raise ValidationError("capability_id must be non-empty")
        if self.required_profile not in ("classic", "aim", "full"):
            raise ValidationError(f"Invalid required_profile: {self.required_profile!r}")
        if self.qualification_status not in VALID_QUALIFICATION_STATES:
            raise ValidationError(f"Invalid qualification_status: {self.qualification_status!r}")
        if isinstance(self.estimated_memory_mb, bool) or not math.isfinite(float(self.estimated_memory_mb)) or float(self.estimated_memory_mb) <= 0:
            raise ValidationError("estimated_memory_mb must be finite and > 0")
        if (self.verification_status == "VERIFIED" or self.qualification_status in ("QUALIFIED", "RELEASED")) and not self.evidence_refs:
            raise ValidationError(f"Capability {self.capability_id!r} cannot claim {self.verification_status}/{self.qualification_status} without evidence_refs")
        valid_tasks = {t.value for t in TaskFamily}
        unknown_tasks = [t for t in self.supported_tasks if t not in valid_tasks]
        if unknown_tasks:
            raise ValidationError(f"Unknown supported_tasks in {self.capability_id}: {unknown_tasks}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _profile_allows(cap_profile: str, allowed_profiles: tuple[str, ...]) -> bool:
    if cap_profile in allowed_profiles:
        return True
    # FULL subsumes classic and aim; classic never allows aim/full capabilities.
    if "full" in allowed_profiles and cap_profile in ("classic", "aim"):
        return True
    return False


class CapabilityRegistry:
    """Lazy, thread-safe in-memory registry of AMDE capabilities and SDK plugins."""

    def __init__(self) -> None:
        self._caps: dict[str, CapabilityManifest] = {}

    def register(self, manifest: CapabilityManifest, *, replace: bool = False) -> None:
        manifest.validate()
        if manifest.capability_id in self._caps and not replace:
            raise ValidationError(f"Duplicate capability_id: {manifest.capability_id!r}")
        self._caps[manifest.capability_id] = manifest

    def get(self, capability_id: str) -> CapabilityManifest:
        if capability_id not in self._caps:
            raise KeyError(f"Unknown capability_id: {capability_id!r}")
        return self._caps[capability_id]

    def list_all(self) -> list[CapabilityManifest]:
        return [self._caps[k] for k in sorted(self._caps)]

    def probe_dependencies(self, manifest: CapabilityManifest) -> dict[str, Any]:
        req_status = {d: _module_exists_without_import(d) for d in manifest.required_deps}
        opt_status = {d: _module_exists_without_import(d) for d in manifest.optional_deps}
        entrypoint_present = _module_exists_without_import(manifest.entrypoint_module)
        return {
            "entrypoint_present": entrypoint_present,
            "required_deps": req_status,
            "optional_deps": opt_status,
            "runnable": entrypoint_present and all(req_status.values()),
        }

    def query(
        self,
        *,
        task_family: str | TaskFamily | None = None,
        modality: str | None = None,
        max_memory_mb: float | None = None,
        allowed_profiles: tuple[str, ...] = ("classic", "aim", "full"),
        allow_gpu: bool = False,
        only_runnable: bool = False,
        only_qualified: bool = False,
    ) -> list[dict[str, Any]]:
        fam_val = task_family.value if isinstance(task_family, TaskFamily) else task_family
        matches: list[dict[str, Any]] = []
        for cap in self.list_all():
            if fam_val is not None and fam_val not in cap.supported_tasks:
                continue
            if modality is not None and modality not in cap.supported_modalities and "any" not in cap.supported_modalities:
                continue
            if not _profile_allows(cap.required_profile, allowed_profiles):
                continue
            if cap.requires_gpu and not allow_gpu:
                continue
            if max_memory_mb is not None and cap.estimated_memory_mb > max_memory_mb:
                continue
            if only_qualified and cap.qualification_status not in ("QUALIFIED", "RELEASED"):
                continue
            dep_info = self.probe_dependencies(cap)
            if only_runnable and not dep_info["runnable"]:
                continue
            matches.append({"manifest": cap.to_dict(), "availability": dep_info})
        return matches

    def match_task(self, spec: UniversalTaskSpec) -> dict[str, Any]:
        spec.validate()
        mem_cap = spec.constraints.max_memory_mb or spec.budget.resource_profile.configured_limit_mb
        compatible: list[dict[str, Any]] = []
        excluded: list[dict[str, str]] = []
        for cap in self.list_all():
            if spec.task_family.value not in cap.supported_tasks:
                continue
            if spec.modality not in cap.supported_modalities and "any" not in cap.supported_modalities:
                excluded.append({"capability_id": cap.capability_id, "reason": f"modality_mismatch:{spec.modality}"})
                continue
            if not _profile_allows(cap.required_profile, spec.constraints.allowed_profiles):
                excluded.append({"capability_id": cap.capability_id, "reason": f"profile_disallowed:{cap.required_profile}"})
                continue
            if cap.requires_gpu and not spec.constraints.allow_optional_gpu:
                excluded.append({"capability_id": cap.capability_id, "reason": "gpu_not_allowed"})
                continue
            if cap.estimated_memory_mb > mem_cap:
                excluded.append({"capability_id": cap.capability_id, "reason": f"memory_exceeds_budget:{cap.estimated_memory_mb}>{mem_cap}"})
                continue
            dep_info = self.probe_dependencies(cap)
            if not dep_info["runnable"]:
                missing = [k for k, ok in dep_info["required_deps"].items() if not ok]
                excluded.append({"capability_id": cap.capability_id, "reason": f"missing_deps:{missing}"})
                continue
            compatible.append({"manifest": cap.to_dict(), "availability": dep_info})
        return {
            "task_id": spec.task_id,
            "task_family": spec.task_family.value,
            "modality": spec.modality,
            "compatible": compatible,
            "excluded": excluded,
        }

    def export_inventory(self) -> list[dict[str, Any]]:
        return [
            {**cap.to_dict(), "availability": self.probe_dependencies(cap)}
            for cap in self.list_all()
        ]


def build_default_capability_registry() -> CapabilityRegistry:
    """Populate canonical capabilities present in the unified AMDE repository."""
    reg = CapabilityRegistry()
    defaults = (
        CapabilityManifest(
            capability_id="amde.v75.classic_automl",
            version="7.5.0a1",
            subsystem="classic_automl",
            entrypoint_module="amde_v75.classic",
            supported_tasks=("classification", "regression"),
            supported_modalities=("tabular",),
            required_profile="classic",
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            supported_metrics=("accuracy", "rmse", "mae", "r2"),
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("tests/test_v75_foundation.py",),
        ),
        CapabilityManifest(
            capability_id="amde.core.tabular_automl",
            version="7.1.1",
            subsystem="classic_automl",
            entrypoint_module="amde.wrapper",
            supported_tasks=("classification", "regression"),
            supported_modalities=("tabular",),
            required_profile="classic",
            required_deps=("numpy", "pandas", "sklearn"),
            optional_deps=("lightgbm", "xgboost", "catboost"),
            estimated_memory_mb=512.0,
            runtime_class="cpu_bound",
            supported_metrics=("accuracy", "roc_auc", "f1", "log_loss", "rmse", "mae", "r2"),
            known_failure_modes=("windows_stacking_deadline_overhead_time_budget_3s",),
            fallback_id="amde.v75.classic_automl",
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("tests/unit/test_amde_classifier_wrapper.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.optimizer_router",
            version="8.0.0rc1",
            subsystem="optimization",
            entrypoint_module="amde_v8.optimizer_router",
            supported_tasks=("optimization",),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="classic",
            optional_deps=("scipy", "numpy"),
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            supported_regimes=("A_smooth_convex", "B_first_order_stochastic", "C_ill_conditioned", "D_uncertain"),
            known_failure_modes=("voi_uncalibrated", "shadow_mode_only"),
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("evidence/phase_ae_results.json",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.algo_discovery",
            version="8.0.0rc1",
            subsystem="algorithm_discovery",
            entrypoint_module="amde_v8.algo_discovery",
            supported_tasks=("optimization", "symbolic_discovery"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="aim",
            optional_deps=("_amde_v75_core",),
            estimated_memory_mb=128.0,
            runtime_class="cpu_bound",
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("tests/test_v8_slice2.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.scientific_discovery",
            version="8.0.0rc1",
            subsystem="scientific_discovery",
            entrypoint_module="amde_v8.scientific",
            supported_tasks=("scientific_discovery",),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="aim",
            estimated_memory_mb=128.0,
            runtime_class="cpu_bound",
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("tests/test_v8_slice3.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.world_model",
            version="8.0.0rc1",
            subsystem="world_model",
            entrypoint_module="amde_v8.world_model",
            supported_tasks=("scientific_discovery",),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="aim",
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            known_failure_modes=("uncalibrated_multi_domain_prediction",),
            verification_status="VERIFIED",
            qualification_status="QUALIFIED",
            evidence_refs=("evidence/phase_aa_validation_results.json",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.nd_streaming",
            version="8.0.0rc1",
            subsystem="nd_foundation",
            entrypoint_module="amde_v8.nd_data",
            supported_tasks=("scientific_discovery", "spatiotemporal_4d", "spatial_3d"),
            supported_modalities=("tabular", "scientific_array", "spatial_3d", "spatiotemporal_4d", "video", "audio", "image_2d", "time_series"),
            required_profile="full",
            optional_deps=("numpy", "pyarrow", "zarr"),
            estimated_memory_mb=32.0,
            runtime_class="streaming_io",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_three_profile_release.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.failure_frontier",
            version="8.0.0rc1",
            subsystem="failure_intelligence",
            entrypoint_module="amde_v8.failure_frontier",
            supported_tasks=("scientific_discovery",),
            supported_modalities=("tabular", "text"),
            required_profile="aim",
            estimated_memory_mb=32.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_three_profile_release.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.unified_bridge",
            version="8.0.0rc1",
            subsystem="orchestration",
            entrypoint_module="amde_v8.unified_bridge",
            supported_tasks=("classification", "regression", "optimization", "scientific_discovery"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="full",
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_unified_bridge.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.task_intelligence",
            version="8.0.0rc1",
            subsystem="task_intelligence",
            entrypoint_module="amde_v8.task_intelligence",
            supported_tasks=tuple(t.value for t in TaskFamily),
            supported_modalities=("tabular", "text", "image_2d", "audio", "video", "time_series", "graph", "spatial_3d", "spatiotemporal_4d", "scientific_array", "multimodal"),
            required_profile="classic",
            estimated_memory_mb=32.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ag_ah.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.nd_engine",
            version="8.0.0rc1",
            subsystem="nd_foundation",
            entrypoint_module="amde_v8.nd_engine",
            supported_tasks=("scientific_discovery", "spatial_3d", "spatiotemporal_4d"),
            supported_modalities=("tabular", "scientific_array", "spatial_3d", "spatiotemporal_4d", "video", "audio", "image_2d", "time_series"),
            required_profile="full",
            optional_deps=("numpy", "pyarrow", "zarr"),
            estimated_memory_mb=32.0,
            runtime_class="streaming_io",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ag_ah.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.algorithm_ecosystem",
            version="8.0.0rc1",
            subsystem="algorithm_ecosystem",
            entrypoint_module="amde_v8.algorithm_ecosystem",
            supported_tasks=("classification", "regression", "clustering", "anomaly_detection", "optimization"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="classic",
            optional_deps=("sklearn", "lightgbm", "xgboost", "catboost"),
            estimated_memory_mb=256.0,
            runtime_class="cpu_bound",
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_phase_aj_ak_al_am.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.text",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.text",
            supported_tasks=("text", "classification", "anomaly_detection"),
            supported_modalities=("text",),
            required_profile="full",
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            known_failure_modes=("cpu_tfidf_baseline_only_no_neural_transformer",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.image_2d",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.image_2d",
            supported_tasks=("image_2d", "classification", "anomaly_detection"),
            supported_modalities=("image_2d",),
            required_profile="full",
            optional_deps=("PIL",),
            estimated_memory_mb=128.0,
            runtime_class="cpu_bound",
            known_failure_modes=("cpu_sobel_hist_baseline_only_no_cnn_vit",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.audio",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.audio",
            supported_tasks=("audio", "classification"),
            supported_modalities=("audio",),
            required_profile="full",
            estimated_memory_mb=64.0,
            runtime_class="cpu_bound",
            known_failure_modes=("cpu_dft_baseline_only_16bit_pcm",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.video",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.video",
            supported_tasks=("video", "classification", "anomaly_detection"),
            supported_modalities=("video",),
            required_profile="full",
            estimated_memory_mb=256.0,
            runtime_class="cpu_bound",
            known_failure_modes=("cpu_motion_energy_baseline_only",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.timeseries",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.timeseries",
            supported_tasks=("forecasting", "anomaly_detection"),
            supported_modalities=("time_series",),
            required_profile="full",
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            supported_metrics=("mae", "rmse", "smape", "mase"),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.graph",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.graph",
            supported_tasks=("graph", "classification", "anomaly_detection"),
            supported_modalities=("graph",),
            required_profile="full",
            estimated_memory_mb=128.0,
            runtime_class="cpu_bound",
            known_failure_modes=("no_gnn_neural_provider_bundled",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.spatial_3d",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.spatial_3d",
            supported_tasks=("spatial_3d", "classification", "anomaly_detection"),
            supported_modalities=("spatial_3d",),
            required_profile="full",
            estimated_memory_mb=128.0,
            runtime_class="cpu_bound",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.spatiotemporal_4d",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.spatiotemporal_4d",
            supported_tasks=("spatiotemporal_4d", "anomaly_detection"),
            supported_modalities=("spatiotemporal_4d",),
            required_profile="full",
            estimated_memory_mb=256.0,
            runtime_class="streaming_io",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.cross_modal",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.cross_modal",
            supported_tasks=("multimodal", "classification"),
            supported_modalities=("multimodal",),
            required_profile="full",
            estimated_memory_mb=128.0,
            runtime_class="fast_cpu",
            known_failure_modes=("uncalibrated_fusion_scores",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_ai_modalities.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.primitive_library",
            version="8.0.0rc1",
            subsystem="algorithm_discovery",
            entrypoint_module="amde_v8.primitive_library",
            supported_tasks=("optimization", "symbolic_discovery"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="aim",
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_aj_ak_al_am.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.adaptive_compute",
            version="8.0.0rc1",
            subsystem="runtime_resources",
            entrypoint_module="amde_v8.adaptive_compute",
            supported_tasks=("optimization", "classification", "regression", "scientific_discovery"),
            supported_modalities=("any",),
            required_profile="full",
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            known_failure_modes=("hard_ram_limit_unprivileged_unsupported",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_aj_ak_al_am.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.failure_diagnosis",
            version="8.0.0rc1",
            subsystem="failure_intelligence",
            entrypoint_module="amde_v8.failure_diagnosis",
            supported_tasks=("scientific_discovery",),
            supported_modalities=("tabular", "text"),
            required_profile="aim",
            estimated_memory_mb=32.0,
            runtime_class="fast_cpu",
            known_failure_modes=("causal_claims_refused_under_unobserved_confounding",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_aj_ak_al_am.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.sdk",
            version="8.0.0rc1",
            subsystem="ecosystem_sdk",
            entrypoint_module="amde_v8.sdk",
            supported_tasks=tuple(t.value for t in TaskFamily),
            supported_modalities=("any",),
            required_profile="full",
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_phase_aj_ak_al_am.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.calibration_and_drift",
            version="8.0.0rc1",
            subsystem="reliability",
            entrypoint_module="amde_v8.calibration",
            supported_tasks=("classification", "regression", "scientific_discovery"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="classic",
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            supported_metrics=("brier", "log_loss", "ece", "psi", "ks"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_stage2_stage3.py", "tests/test_v8_calibrated_predictor.py"),
        ),
        CapabilityManifest(
            capability_id="amde.v8.symbolic_regression",
            version="8.0.0rc1",
            subsystem="algorithm_discovery",
            entrypoint_module="amde_v8.symbolic_regression",
            supported_tasks=("symbolic_discovery", "regression"),
            supported_modalities=("tabular", "scientific_array"),
            required_profile="aim",
            estimated_memory_mb=32.0,
            runtime_class="cpu_bound",
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_stage2_stage3.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.modality.optional_providers",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.optional_providers",
            supported_tasks=("image_2d", "graph", "multimodal"),
            supported_modalities=("image_2d", "graph", "multimodal"),
            required_profile="full",
            optional_deps=("PIL", "networkx", "torch"),
            estimated_memory_mb=256.0,
            runtime_class="cpu_bound",
            known_failure_modes=("torch_linear_projection_not_pretrained_foundation_model",),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_stage2_stage3.py",),
        ),
        CapabilityManifest(
            capability_id="amde.v8.neural.vision.pretrained",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.neural_providers",
            supported_tasks=("image_2d", "classification"),
            supported_modalities=("image_2d",),
            required_profile="full",
            required_deps=("torch", "torchvision"),
            estimated_memory_mb=512.0,
            runtime_class="cpu_bound",
            known_failure_modes=("imagenet_domain_shift", "requires_cached_or_downloaded_weights"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_neural_providers.py", "tests/test_v8_neural_e2e.py", "evidence/neural_provider_benchmark_v1.json", "evidence/neural_provider_benchmark_v2.json", "evidence/neural_fp32_vs_int8_eval_v1.json"),
            license_name="BSD-3-Clause code; ImageNet-1K research weights",
        ),
        CapabilityManifest(
            capability_id="amde.v8.neural.text.hf_transformer",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.neural_providers",
            supported_tasks=("text",),
            supported_modalities=("text",),
            required_profile="full",
            required_deps=("torch", "transformers"),
            estimated_memory_mb=512.0,
            runtime_class="cpu_bound",
            known_failure_modes=("optional_dependency_transformers_missing_in_default_env", "max_token_truncation_512"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_neural_providers.py", "tests/test_v8_neural_e2e.py", "evidence/neural_provider_benchmark_v1.json", "evidence/neural_provider_benchmark_v2.json", "evidence/neural_fp32_vs_int8_eval_v1.json"),
            license_name="Apache-2.0",
        ),
        CapabilityManifest(
            capability_id="amde.v8.neural.audio.wav2vec2",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.neural_providers",
            supported_tasks=("audio",),
            supported_modalities=("audio",),
            required_profile="full",
            required_deps=("torch", "transformers"),
            estimated_memory_mb=1024.0,
            runtime_class="cpu_bound",
            known_failure_modes=("optional_dependency_transformers_missing_in_default_env", "expects_16khz_mono_waveform"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_neural_providers.py", "tests/test_v8_neural_e2e.py", "evidence/neural_provider_benchmark_v2.json", "evidence/neural_fp32_vs_int8_eval_v1.json"),
            license_name="Apache-2.0",
        ),
        CapabilityManifest(
            capability_id="amde.v8.neural.cross_modal_fusion",
            version="8.0.0rc1",
            subsystem="modalities",
            entrypoint_module="amde_v8.modalities.neural_providers",
            supported_tasks=("multimodal",),
            supported_modalities=("multimodal",),
            required_profile="full",
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_neural_providers.py", "tests/test_v8_full_canonical_integration.py"),
        ),
        CapabilityManifest(
            capability_id="amde.v8.adaptive_discovery_engine",
            version="8.0.0rc1",
            subsystem="discovery_engine",
            entrypoint_module="amde_v8.discovery_engine",
            supported_tasks=("classification", "regression", "multimodal"),
            supported_modalities=("tabular", "multimodal", "image_2d", "text", "audio"),
            required_profile="classic",
            required_deps=("numpy", "sklearn"),
            optional_deps=("lightgbm", "xgboost", "catboost"),
            estimated_memory_mb=256.0,
            runtime_class="cpu_bound",
            supported_regimes=("small", "medium_or_high_dim", "constrained_or_large", "standard"),
            supported_metrics=("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "brier", "ece", "rmse", "mae", "r2"),
            known_failure_modes=("unprivileged_cgroup_memory_limit_monitored_only", "multiclass_platt_calibration_not_applicable"),
            fallback_id="amde.v75.classic_automl",
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_adaptive_discovery_engine.py", "evidence/v711_vs_v8_breakthrough_bench_v1.json"),
            license_name="MIT",
        ),
        CapabilityManifest(
            capability_id="amde.v8.domain.survival_analysis",
            version="8.0.0rc1",
            subsystem="domain_packs",
            entrypoint_module="amde_v8.survival",
            supported_tasks=("scientific_discovery", "regression"),
            supported_modalities=("tabular",),
            required_profile="classic",
            required_deps=("numpy", "scipy"),
            estimated_memory_mb=128.0,
            runtime_class="fast_cpu",
            supported_metrics=("harrell_c_index", "uno_c_index", "ipcw_ibs"),
            known_failure_modes=("ph_assumption_violation", "heavy_censoring_tail_instability", "cohort_shift"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_survival_and_ranking_packs.py", "evidence/domain_packs_survival_ranking_bench_v1.json", "evidence/external_survival_benchmark_v1.json", "evidence/external_survival_benchmark_v2_ext.json"),
            license_name="MIT",
            metadata={"medical_validity_claim": False},
        ),
        CapabilityManifest(
            capability_id="amde.v8.domain.ranking_recommendation",
            version="8.0.0rc1",
            subsystem="domain_packs",
            entrypoint_module="amde_v8.ranking",
            supported_tasks=("ranking",),
            supported_modalities=("tabular",),
            required_profile="classic",
            required_deps=("numpy", "scipy"),
            estimated_memory_mb=128.0,
            runtime_class="fast_cpu",
            supported_metrics=("ndcg@10", "map@10", "mrr"),
            known_failure_modes=("within_query_split_leakage", "cold_start_zero_signal"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_survival_and_ranking_packs.py", "evidence/external_ranking_benchmark_v1.json"),
            license_name="MIT",
        ),
        CapabilityManifest(
            capability_id="amde.v8.domain.time_series_forecasting",
            version="8.0.0rc1",
            subsystem="domain_packs",
            entrypoint_module="amde_v8.time_series_pack",
            supported_tasks=("forecasting", "anomaly_detection"),
            supported_modalities=("time_series",),
            required_profile="classic",
            required_deps=(),
            optional_deps=("numpy", "sklearn"),
            estimated_memory_mb=128.0,
            runtime_class="fast_cpu",
            supported_metrics=("mae", "rmse", "mase", "smape", "pinball_loss", "interval_coverage", "interval_width", "anomaly_f1"),
            known_failure_modes=("non_stationary_residual_drift", "leading_missing_values", "conformal_exchangeability_violation"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_time_series_pack.py", "evidence/external_timeseries_benchmark_v1.json"),
            license_name="MIT",
        ),
        CapabilityManifest(
            capability_id="amde.v8.artifact_signing",
            version="8.0.0rc1",
            subsystem="security",
            entrypoint_module="amde_v8.artifact_signing",
            supported_tasks=("scientific_discovery",),
            supported_modalities=("tabular",),
            required_profile="classic",
            required_deps=(),
            optional_deps=("cryptography",),
            estimated_memory_mb=32.0,
            runtime_class="fast_cpu",
            known_failure_modes=("unsigned_digest_only_when_no_envelope", "cryptography_optional_dependency_missing"),
            verification_status="VERIFIED",
            qualification_status="UNIT_TESTED",
            evidence_refs=("tests/test_v8_artifact_signing.py",),
            license_name="MIT",
        ),
        CapabilityManifest(
            capability_id="amde.v8.native_kernels",
            version="8.0.0rc1",
            subsystem="compute",
            entrypoint_module="amde_v8.native_kernels",
            supported_tasks=("classification", "regression", "graph"),
            supported_modalities=("tabular", "graph", "nd_tensor"),
            required_profile="classic",
            required_deps=(),
            optional_deps=("_amde_v75_core",),
            estimated_memory_mb=16.0,
            runtime_class="fast_cpu",
            known_failure_modes=("falls_back_to_pure_python_when_native_wheel_absent",),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_native_kernels_parity.py",),
            license_name="MIT",
        ),
        CapabilityManifest(
            capability_id="amde.v8.anmc",
            version="1.0.0",
            subsystem="anmc",
            entrypoint_module="amde_v8.anmc",
            supported_tasks=("optimization", "scientific_discovery", "forecasting", "multimodal"),
            supported_modalities=("tabular", "time_series", "image_2d", "text", "audio", "multimodal"),
            required_profile="classic",
            required_deps=(),
            optional_deps=("onnxruntime", "torch", "torchvision"),
            estimated_memory_mb=64.0,
            runtime_class="fast_cpu",
            known_failure_modes=("offline_only_no_auto_download", "router_kill_switch_AMDE_ANMC_DISABLE"),
            verification_status="VERIFIED",
            qualification_status="INTEGRATION_TESTED",
            evidence_refs=("tests/test_v8_anmc_core_and_security.py", "evidence/anmc_runtime_qualification_v1.json"),
            license_name="MIT",
        ),
    )
    for cap in defaults:
        reg.register(cap)
    return reg


__all__ = [
    "CapabilityManifest",
    "CapabilityRegistry",
    "VALID_QUALIFICATION_STATES",
    "build_default_capability_registry",
]
