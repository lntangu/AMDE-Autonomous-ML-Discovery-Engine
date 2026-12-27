"""AMF Optimization Laboratory — quantization, pruning, fine-tuning, distillation, runtime lineage & comparisons."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import (
    CanonicalRecord,
    ModelProvenanceKind,
    ModelRegressionError,
    ProvenanceError,
    SCHEMA_VERSION,
    require_finite_float,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    utc_now_iso,
)
from .benchmark import ModelBenchmarkReport
from .registry import ModelCard


class OptimizationMethod(str, Enum):
    QUANTIZATION = "quantization"
    PRUNING = "pruning"
    FINE_TUNING = "fine_tuning"
    DISTILLATION = "distillation"
    RUNTIME_OPTIMIZATION = "runtime_optimization"


SUPPORTED_QUANT_FORMATS: frozenset[str] = frozenset({"fp32", "fp16", "bf16", "int8", "int4"})
SUPPORTED_PRUNING_MODES: frozenset[str] = frozenset({"structured", "unstructured"})
SUPPORTED_FT_MODES: frozenset[str] = frozenset({"full", "lora", "qlora"})
SUPPORTED_DISTILL_MODES: frozenset[str] = frozenset({"single_teacher", "multi_teacher"})
SUPPORTED_RUNTIME_MODES: frozenset[str] = frozenset({"kernel", "kv_cache", "batching", "threads"})


def evaluate_interaction_risks(methods: Sequence[OptimizationMethod]) -> list[str]:
    """Detect non-commutative / harmful optimization orderings across ALL ordered pairs (i < j)."""
    warnings: list[str] = []
    seen = list(methods)
    seen_tags: set[str] = set()
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            cur, nxt = seen[i], seen[j]
            if cur == OptimizationMethod.QUANTIZATION and nxt == OptimizationMethod.FINE_TUNING:
                tag = "INTERACTION_RISK:quantization_before_fine_tuning (requires QAT/QLoRA to avoid severe gradient distortion)"
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    warnings.append(tag)
            if cur == OptimizationMethod.QUANTIZATION and nxt == OptimizationMethod.PRUNING:
                tag = "INTERACTION_RISK:quantization_before_pruning (prune before quantizing or recalibrate quantization scales)"
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    warnings.append(tag)
            if cur == OptimizationMethod.PRUNING and nxt == OptimizationMethod.DISTILLATION:
                tag = "INTERACTION_RISK:pruning_before_distillation (verify pruned capacity suffices for teacher transfer)"
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    warnings.append(tag)
    if seen.count(OptimizationMethod.QUANTIZATION) > 1:
        warnings.append("INTERACTION_RISK:stacked_quantization (double quantization amplifies rounding error)")
    return warnings


@dataclass(frozen=True)
class OptimizationExperimentConfig(CanonicalRecord):
    experiment_id: str
    method: OptimizationMethod
    mode: str
    parent_model_ids: tuple[str, ...]
    child_model_id: str
    hyperparams: dict[str, Any] = field(default_factory=dict)
    prior_methods_in_lineage: tuple[OptimizationMethod, ...] = ()
    calibration_dataset_sha256: str | None = None
    max_allowed_accuracy_drop: float = 0.05
    max_allowed_latency_regression_ratio: float = 1.15
    provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.experiment_id, "experiment_id")
        if not isinstance(self.method, OptimizationMethod):
            object.__setattr__(self, "method", OptimizationMethod(self.method))
        if not self.parent_model_ids:
            raise ProvenanceError("parent_model_ids must contain at least one parent model")
        require_non_empty_str(self.child_model_id, "child_model_id")
        if self.child_model_id in self.parent_model_ids:
            raise ProvenanceError("child_model_id cannot equal a parent_model_id")
        if self.calibration_dataset_sha256 is not None:
            require_sha256(self.calibration_dataset_sha256, "calibration_dataset_sha256")
        require_finite_float(self.max_allowed_accuracy_drop, "max_allowed_accuracy_drop", min_value=0.0, max_value=1.0)
        require_finite_float(self.max_allowed_latency_regression_ratio, "max_allowed_latency_regression_ratio", min_value=1.0)
        mode_l = self.mode.strip().lower()
        if self.method == OptimizationMethod.QUANTIZATION and mode_l not in SUPPORTED_QUANT_FORMATS:
            raise ValueError(f"Unsupported quantization format: {self.mode!r}")
        if self.method == OptimizationMethod.PRUNING and mode_l not in SUPPORTED_PRUNING_MODES:
            raise ValueError(f"Unsupported pruning mode: {self.mode!r}")
        if self.method == OptimizationMethod.FINE_TUNING and mode_l not in SUPPORTED_FT_MODES:
            raise ValueError(f"Unsupported fine-tuning mode: {self.mode!r}")
        if self.method == OptimizationMethod.DISTILLATION:
            if mode_l not in SUPPORTED_DISTILL_MODES:
                raise ValueError(f"Unsupported distillation mode: {self.mode!r}")
            if mode_l == "multi_teacher" and len(self.parent_model_ids) < 2:
                raise ProvenanceError("multi_teacher distillation requires >= 2 parent_model_ids")
        if self.method == OptimizationMethod.RUNTIME_OPTIMIZATION and mode_l not in SUPPORTED_RUNTIME_MODES:
            raise ValueError(f"Unsupported runtime optimization mode: {self.mode!r}")
        object.__setattr__(self, "hyperparams", dict(self.hyperparams))


@dataclass(frozen=True)
class WeightTransformMetrics(CanonicalRecord):
    """Real numerical transform diagnostics for lightweight local fixture arrays."""

    parent_weight_sha256: str
    child_weight_sha256: str
    parent_nbytes: int
    child_nbytes_packed_est: int
    sparsity_fraction: float
    max_abs_error: float
    mse: float
    snr_db: float | None


@dataclass(frozen=True)
class OptimizationExperimentRecord(CanonicalRecord):
    experiment_id: str
    config_sha256: str
    method: OptimizationMethod
    mode: str
    parent_model_ids: tuple[str, ...]
    child_model_id: str
    interaction_warnings: tuple[str, ...]
    weight_metrics: WeightTransformMetrics | None
    accuracy_vs_parent_delta: float
    accuracy_vs_baseline_delta: float
    latency_ratio_vs_parent: float | None
    rss_ratio_vs_parent: float | None
    theoretical_param_reduction_only: bool
    passed_quality_gate: bool
    gate_reasons: tuple[str, ...]
    is_fixture_simulated: bool
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


def quantize_weights_numpy(weights: np.ndarray, mode: str) -> tuple[np.ndarray, WeightTransformMetrics]:
    """Deterministic symmetric quantization + dequantization check on small NumPy fixture weights."""
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32))
    if w.size and not bool(np.isfinite(w).all()):
        raise ValueError("quantize_weights_numpy received non-finite weights (NaN/Inf)")
    parent_sha = sha256_bytes(w.tobytes(order="C"))
    parent_bytes = int(w.nbytes)
    mode_l = mode.lower()

    if mode_l == "fp32":
        w_out = w.copy()
        packed_est = parent_bytes
    elif mode_l in ("fp16", "bf16"):
        if mode_l == "fp16":
            w_q = w.astype(np.float16)
            w_out = w_q.astype(np.float32)
        else:
            # Emulate bf16 truncation (upper 16 bits of IEEE-754 float32).
            bits = w.view(np.uint32)
            w_out = ((bits & np.uint32(0xFFFF0000))).view(np.float32)
        packed_est = int(w.size * 2)
    elif mode_l in ("int8", "int4"):
        qmax = 127.0 if mode_l == "int8" else 7.0
        max_abs = float(np.max(np.abs(w))) if w.size else 0.0
        scale = (max_abs / qmax) if max_abs > 0.0 else 1.0
        q = np.clip(np.round(w / scale), -qmax, qmax)
        w_out = (q * scale).astype(np.float32)
        packed_est = int(w.size if mode_l == "int8" else (w.size + 1) // 2)
    else:
        raise ValueError(f"Unsupported quant mode: {mode!r}")

    w_out = np.ascontiguousarray(w_out, dtype=np.float32)
    diff = w.astype(np.float64) - w_out.astype(np.float64)
    mse = float(np.mean(diff * diff)) if w.size else 0.0
    max_err = float(np.max(np.abs(diff))) if w.size else 0.0
    sig_pow = float(np.mean(w.astype(np.float64) ** 2)) if w.size else 0.0
    snr_db: float | None = None
    if mse > 0.0 and sig_pow > 0.0:
        snr_db = round(float(10.0 * np.log10(sig_pow / mse)), 4)
    sparsity = float(np.mean(w_out == 0.0)) if w.size else 0.0

    return w_out, WeightTransformMetrics(
        parent_weight_sha256=parent_sha,
        child_weight_sha256=sha256_bytes(w_out.tobytes(order="C")),
        parent_nbytes=parent_bytes,
        child_nbytes_packed_est=packed_est,
        sparsity_fraction=round(sparsity, 6),
        max_abs_error=round(max_err, 8),
        mse=round(mse, 10),
        snr_db=snr_db,
    )


def prune_weights_numpy(weights: np.ndarray, sparsity: float, mode: str) -> tuple[np.ndarray, WeightTransformMetrics]:
    """Apply deterministic magnitude pruning (unstructured or row-structured)."""
    require_finite_float(sparsity, "sparsity", min_value=0.0, max_value=0.99)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32))
    if w.size and not bool(np.isfinite(w).all()):
        raise ValueError("prune_weights_numpy received non-finite weights (NaN/Inf)")
    parent_sha = sha256_bytes(w.tobytes(order="C"))
    w_out = w.copy()
    if mode.lower() == "structured" and w.ndim >= 2:
        row_norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
        k_drop = int(round(sparsity * w.shape[0]))
        if k_drop > 0:
            drop_idx = np.argsort(row_norms, kind="stable")[:k_drop]
            w_out[drop_idx] = 0.0
    else:
        flat_abs = np.abs(w.ravel())
        if flat_abs.size > 0 and sparsity > 0.0:
            k_drop = int(round(sparsity * flat_abs.size))
            if k_drop > 0:
                drop_idx = np.argsort(flat_abs, kind="stable")[:k_drop]
                w_out.reshape(-1)[drop_idx] = 0.0

    diff = w.astype(np.float64) - w_out.astype(np.float64)
    mse = float(np.mean(diff * diff)) if w.size else 0.0
    max_err = float(np.max(np.abs(diff))) if w.size else 0.0
    actual_sp = float(np.mean(w_out == 0.0)) if w.size else 0.0
    sig_pow = float(np.mean(w.astype(np.float64) ** 2)) if w.size else 0.0
    snr_db = round(float(10.0 * np.log10(sig_pow / mse)), 4) if (mse > 0.0 and sig_pow > 0.0) else None
    return w_out, WeightTransformMetrics(
        parent_weight_sha256=parent_sha,
        child_weight_sha256=sha256_bytes(w_out.tobytes(order="C")),
        parent_nbytes=int(w.nbytes),
        child_nbytes_packed_est=int(w_out.nbytes),  # Dense layout keeps byte count until sparse kernel used!
        sparsity_fraction=round(actual_sp, 6),
        max_abs_error=round(max_err, 8),
        mse=round(mse, 10),
        snr_db=snr_db,
    )


class OptimizationLab:
    """Tracks optimization DAG lineage and compares child vs parent AND baseline end-to-end."""

    def __init__(self) -> None:
        self._records: list[OptimizationExperimentRecord] = []

    def records(self) -> tuple[OptimizationExperimentRecord, ...]:
        return tuple(self._records)

    def compare_and_record(
        self,
        config: OptimizationExperimentConfig,
        *,
        parent_report: ModelBenchmarkReport,
        baseline_report: ModelBenchmarkReport,
        child_report: ModelBenchmarkReport,
        weight_metrics: WeightTransformMetrics | None = None,
        raise_on_regression: bool = False,
    ) -> OptimizationExperimentRecord:
        if child_report.model_id != config.child_model_id:
            raise ProvenanceError(
                f"child_report.model_id={child_report.model_id!r} != config.child_model_id={config.child_model_id!r}"
            )
        if child_report.suite_sha256 != parent_report.suite_sha256 or child_report.suite_sha256 != baseline_report.suite_sha256:
            raise ProvenanceError("Parent, baseline, and child benchmark reports must use identical suite_sha256")
        if parent_report.model_id not in config.parent_model_ids:
            raise ProvenanceError("parent_report.model_id missing from config.parent_model_ids")

        warnings = evaluate_interaction_risks((*config.prior_methods_in_lineage, config.method))
        acc_parent = round(child_report.overall_accuracy - parent_report.overall_accuracy, 6)
        acc_base = round(child_report.overall_accuracy - baseline_report.overall_accuracy, 6)
        lat_ratio = (
            round(child_report.mean_latency_ms / parent_report.mean_latency_ms, 6)
            if parent_report.mean_latency_ms > 0.0
            else None
        )
        rss_ratio = (
            round(child_report.peak_rss_mib / parent_report.peak_rss_mib, 6)
            if (child_report.peak_rss_mib is not None and parent_report.peak_rss_mib is not None and parent_report.peak_rss_mib > 0.0)
            else None
        )

        reasons: list[str] = []
        if acc_parent < -config.max_allowed_accuracy_drop:
            reasons.append(f"accuracy_drop_vs_parent:{acc_parent}<-{config.max_allowed_accuracy_drop}")
        if (
            child_report.heldout_accuracy is not None
            and parent_report.heldout_accuracy is not None
            and (child_report.heldout_accuracy - parent_report.heldout_accuracy) < -config.max_allowed_accuracy_drop
        ):
            reasons.append(
                f"heldout_drop_vs_parent:{child_report.heldout_accuracy - parent_report.heldout_accuracy:.6f}<-{config.max_allowed_accuracy_drop}"
            )
        if lat_ratio is not None and lat_ratio > config.max_allowed_latency_regression_ratio:
            reasons.append(f"latency_regression:{lat_ratio}>{config.max_allowed_latency_regression_ratio}")
        if child_report.invalid_output_rate > parent_report.invalid_output_rate + 0.05:
            reasons.append(f"invalid_output_rate_increased:{child_report.invalid_output_rate}>{parent_report.invalid_output_rate}")

        # Report honestly if end-to-end runtime/memory deltas were unavailable.
        theoretical_only = (lat_ratio is None and rss_ratio is None)
        passed = len(reasons) == 0
        rec = OptimizationExperimentRecord(
            experiment_id=config.experiment_id,
            config_sha256=config.content_hash(),
            method=config.method,
            mode=config.mode,
            parent_model_ids=config.parent_model_ids,
            child_model_id=config.child_model_id,
            interaction_warnings=tuple(warnings),
            weight_metrics=weight_metrics,
            accuracy_vs_parent_delta=acc_parent,
            accuracy_vs_baseline_delta=acc_base,
            latency_ratio_vs_parent=lat_ratio,
            rss_ratio_vs_parent=rss_ratio,
            theoretical_param_reduction_only=theoretical_only,
            passed_quality_gate=passed,
            gate_reasons=tuple(reasons),
            is_fixture_simulated=(
                child_report.is_fixture_simulated
                or parent_report.is_fixture_simulated
                or config.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED
            ),
        )
        self._records.append(rec)
        if raise_on_regression and not passed:
            raise ModelRegressionError(f"Optimization {config.experiment_id} rejected: {'; '.join(reasons)}")
        return rec

    @staticmethod
    def build_child_model_card(
        parent_card: ModelCard,
        config: OptimizationExperimentConfig,
        weight_metrics: WeightTransformMetrics | None = None,
    ) -> ModelCard:
        return ModelCard(
            model_id=config.child_model_id,
            family=parent_card.family,
            architecture=parent_card.architecture,
            version=f"{parent_card.version}-{config.method.value}-{config.mode}",
            source_provider=parent_card.source_provider,
            artifact_ref=f"amf://optimized/{config.experiment_id}/{config.child_model_id}",
            license_id=parent_card.license_id,
            permitted_usage=parent_card.permitted_usage,
            provenance_kind=config.provenance_kind,
            weight_sha256=None if weight_metrics is None else weight_metrics.child_weight_sha256,
            tokenizer_sha256=parent_card.tokenizer_sha256,
            parameter_count=parent_card.parameter_count,
            context_length=parent_card.context_length,
            capabilities=parent_card.capabilities,
            supported_hardware=parent_card.supported_hardware,
            supported_runtimes=parent_card.supported_runtimes,
            quantization_format=config.mode if config.method == OptimizationMethod.QUANTIZATION else parent_card.quantization_format,
            parent_model_id=parent_card.model_id,
            training_lineage={
                "optimization_experiment_id": config.experiment_id,
                "method": config.method.value,
                "mode": config.mode,
                "parent_model_ids": list(config.parent_model_ids),
                "prior_methods": [m.value for m in config.prior_methods_in_lineage],
                "calibration_dataset_sha256": config.calibration_dataset_sha256,
                "config_sha256": config.content_hash(),
            },
            known_limitations=parent_card.known_limitations,
            estimated_ram_mib=parent_card.estimated_ram_mib,
            estimated_cost_per_1k_tokens_usd=parent_card.estimated_cost_per_1k_tokens_usd,
        )
