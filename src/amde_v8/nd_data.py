"""Universal N-D Data Contract, Modality Schema Registry & Bounded Out-of-Core Streaming Engine.

Strictly separates tensor rank from semantic dimensionality (e.g. `(T,H,W,C)` video vs `(T,D,H,W)`
time-varying volume). Zero eager heavy-ML imports (`PR-010`).

Scope honesty:
- Data contracts, schema validation, bounded chunking, and checkpoint/resume streaming reductions are IMPLEMENTED.
- Neural understanding models for text/image/audio/video/3D/4D are explicitly DEFERRED (`model_pipeline_status`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Callable, Iterator, Sequence

from amde_v75.core import ValidationError

VALID_DTYPES = frozenset({"float64", "float32", "int64", "int32", "uint8", "bool", "utf8"})
VALID_LAYOUTS = frozenset({"C", "F", "strided", "ragged"})
VALID_DEVICES = frozenset({"cpu", "cuda", "mps", "disk_mmap"})
VALID_ALIASING = frozenset({"owned", "borrowed_readonly", "borrowed_mutable", "view"})

# Explicit modality contract specs (tensor rank != semantic dimensionality!)
MODALITY_SPECS: dict[str, dict[str, Any]] = {
    "tabular": {"expected_axes": (("N", "F"),), "required_semantics": ("feature_names",), "model_pipeline_status": "IMPLEMENTED_VERIFIED"},
    "text": {"expected_axes": (("N", "L"), ("N",)), "required_semantics": ("encoding",), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "image_2d": {"expected_axes": (("H", "W", "C"), ("N", "H", "W", "C"), ("N", "C", "H", "W")), "required_semantics": ("color_space",), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "audio": {"expected_axes": (("T",), ("T", "C"), ("N", "T", "C")), "required_semantics": ("sample_rate_hz",), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "video": {"expected_axes": (("T", "H", "W", "C"), ("N", "T", "H", "W", "C")), "required_semantics": ("fps", "color_space"), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "time_series": {"expected_axes": (("T", "F"), ("N", "T", "F")), "required_semantics": ("time_unit", "sampling_policy"), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "graph": {"expected_axes": (("V", "F"), ("E", "2")), "required_semantics": ("directed", "node_count"), "model_pipeline_status": "CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL"},
    "scientific_array": {"expected_axes": (), "required_semantics": ("units",), "model_pipeline_status": "CONTRACT_AND_STREAMING_CPU"},
    "spatial_3d": {"expected_axes": (("D", "H", "W"), ("D", "H", "W", "C"), ("N", "3")), "required_semantics": ("units", "coordinate_frame"), "model_pipeline_status": "CPU_SUPERVISED_AND_BASELINE_NEURAL_OPTIONAL"},
    "spatiotemporal_4d": {"expected_axes": (("T", "D", "H", "W"), ("T", "D", "H", "W", "C")), "required_semantics": ("units", "coordinate_frame", "time_unit"), "model_pipeline_status": "CPU_SUPERVISED_AND_STREAMING_NEURAL_OPTIONAL"},
}


@dataclass(frozen=True)
class NDTensorContract:
    modality: str
    shape: tuple[int, ...]
    axis_roles: tuple[str, ...]
    dtype: str = "float64"
    strides: tuple[int, ...] | None = None
    layout: str = "C"
    device: str = "cpu"
    aliasing: str = "owned"
    mutable: bool = False
    units: str = "dimensionless"
    coordinate_frame: str | None = None
    time_semantics: str | None = None
    missing_policy: str = "reject_nonfinite"
    validity_mask_present: bool = False
    metadata: dict[str, Any] | None = None

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def validate(self) -> dict[str, Any]:
        if self.modality not in MODALITY_SPECS:
            raise ValidationError(f"Unsupported modality: {self.modality!r}")
        if not self.shape or any(d < 0 for d in self.shape):
            raise ValidationError(f"Invalid shape: {self.shape!r}")
        if len(self.axis_roles) != len(self.shape):
            raise ValidationError(f"axis_roles rank ({len(self.axis_roles)}) != shape rank ({len(self.shape)})")
        if self.strides is not None and len(self.strides) != len(self.shape):
            raise ValidationError("strides rank != shape rank")
        if self.dtype not in VALID_DTYPES:
            raise ValidationError(f"Unsupported dtype: {self.dtype!r}")
        if self.layout not in VALID_LAYOUTS:
            raise ValidationError(f"Unsupported layout: {self.layout!r}")
        if self.device not in VALID_DEVICES:
            raise ValidationError(f"Unsupported device: {self.device!r}")
        if self.aliasing not in VALID_ALIASING:
            raise ValidationError(f"Unsupported aliasing mode: {self.aliasing!r}")
        if self.aliasing == "borrowed_readonly" and self.mutable:
            raise ValidationError("borrowed_readonly buffer cannot be marked mutable=True")

        spec = MODALITY_SPECS[self.modality]
        expected_axes = spec["expected_axes"]
        if expected_axes and self.axis_roles not in expected_axes:
            raise ValidationError(f"Modality {self.modality!r} axis_roles {self.axis_roles} not in allowed {expected_axes}")

        meta = dict(self.metadata or {})
        missing_sem = []
        for req in spec["required_semantics"]:
            if req == "units" and not self.units:
                missing_sem.append(req)
            elif req == "coordinate_frame" and not self.coordinate_frame:
                missing_sem.append(req)
            elif req == "time_unit" and not (self.time_semantics or meta.get("time_unit")):
                missing_sem.append(req)
            elif req not in ("units", "coordinate_frame", "time_unit") and req not in meta:
                missing_sem.append(req)
        if missing_sem:
            raise ValidationError(f"Modality {self.modality!r} missing required semantics: {missing_sem}")

        digest = hashlib.sha256(str(asdict(self)).encode("utf-8")).hexdigest()
        return {
            "valid": True,
            "modality": self.modality,
            "rank": len(self.shape),
            "numel": self.numel(),
            "axis_roles": list(self.axis_roles),
            "model_pipeline_status": spec["model_pipeline_status"],
            "contract_sha256": digest,
        }


def iter_bounded_chunks(items: Sequence[Any], *, chunk_size: int) -> Iterator[tuple[int, list[Any]]]:
    """Deterministic out-of-core chunk generator enforcing bounded memory per batch."""
    if chunk_size < 1:
        raise ValidationError("chunk_size must be >= 1")
    for start in range(0, len(items), chunk_size):
        yield start, list(items[start : start + chunk_size])


class StreamingMeanVariance:
    """Checkpointable Welford streaming reducer with exact resume and NaN rejection."""

    def __init__(self, *, count: int = 0, mean: float = 0.0, m2: float = 0.0, last_offset: int = 0) -> None:
        self.count = count
        self.mean = mean
        self.m2 = m2
        self.last_offset = last_offset

    def update_chunk(self, offset: int, values: Sequence[float], *, reject_nonfinite: bool = True) -> None:
        if offset < self.last_offset:
            raise ValidationError(f"Non-monotonic chunk offset {offset} < {self.last_offset}")
        from amde_v8.modalities import require_finite_real

        cnt, mean, m2 = self.count, self.mean, self.m2
        for i, raw in enumerate(values):
            try:
                x = require_finite_real(raw, f"stream[{offset + i}]")
            except ValidationError:
                if reject_nonfinite:
                    raise
                # Only skip NaN/Inf real floats when reject_nonfinite=False; reject ndarrays/bool/np.bool_/str/etc.
                cand = raw
                if type(raw).__module__ == "numpy":
                    if type(raw).__name__ == "ndarray" or getattr(raw, "ndim", 0) != 0:
                        raise
                    if hasattr(raw, "item"):
                        try:
                            cand = raw.item()
                        except (TypeError, ValueError):
                            raise
                if isinstance(cand, float) and not math.isfinite(cand):
                    continue
                raise
            cnt += 1
            delta = x - mean
            if not math.isfinite(delta):
                raise ValidationError(f"StreamingMeanVariance delta overflowed float64 at offset {offset + i}")
            mean += delta / cnt
            delta2 = x - mean
            inc = delta * delta2
            if not math.isfinite(inc) or not math.isfinite(m2 + inc):
                raise ValidationError(f"StreamingMeanVariance variance accumulator overflowed float64 at offset {offset + i}")
            m2 += inc
        self.count, self.mean, self.m2 = cnt, mean, m2
        self.last_offset = offset + len(values)

    def checkpoint(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean, "m2": self.m2, "last_offset": self.last_offset}

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any]) -> "StreamingMeanVariance":
        cnt = data["count"]
        off = data["last_offset"]
        mean = float(data["mean"])
        m2 = float(data["m2"])
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0 or isinstance(off, bool) or not isinstance(off, int) or off < 0:
            raise ValidationError("Invalid StreamingMeanVariance checkpoint count/last_offset")
        if not (math.isfinite(mean) and math.isfinite(m2)) or m2 < 0.0:
            raise ValidationError("Invalid StreamingMeanVariance checkpoint mean/m2")
        return cls(count=cnt, mean=mean, m2=m2, last_offset=off)

    def finalize(self, fn_post: Callable[[float], float] | None = None) -> dict[str, Any]:
        var = (self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        mean_out = fn_post(self.mean) if fn_post else self.mean
        return {"count": self.count, "mean": mean_out, "variance": var, "last_offset": self.last_offset}


def list_modalities() -> list[dict[str, Any]]:
    return [
        {
            "modality": name,
            "expected_axes": [list(a) for a in spec["expected_axes"]],
            "required_semantics": list(spec["required_semantics"]),
            "model_pipeline_status": spec["model_pipeline_status"],
        }
        for name, spec in sorted(MODALITY_SPECS.items())
    ]
