"""SPEC-M4 (MODEL-006/007): Resource & Execution Forecast Specialist.

Predicts conservative `p50/p90` wall-clock latency (ms) and `p95` peak RSS (MiB)
via conformal-residual quantile adjustment over an analytical scaling model or
fitted native JSON tree ensemble.

Honesty constraint: `multi_host_qualified` stays `False` unless evaluated
across >= 4 genuinely distinct OS/hardware profiles (never fabricated from a
single WSL2 machine).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from amde_v8.anmc.contracts import ResourceForecast
from amde_v8.native_kernels import eval_tree_ensemble_f64


@dataclass(frozen=True)
class WorkloadHardwareFeatures:
    n_rows: int
    n_cols: int
    n_classes: int = 2
    model_family_code: int = 0
    cpu_threads: int = 2
    available_ram_mib: float = 2048.0
    is_neural: bool = False

    def to_vector(self) -> list[float]:
        return [
            math.log1p(max(0, self.n_rows)),
            math.log1p(max(0, self.n_cols)),
            math.log1p(max(0, self.n_rows * self.n_cols)),
            float(max(1, self.n_classes)),
            float(self.model_family_code),
            float(max(1, self.cpu_threads)),
            math.log1p(max(0.0, self.available_ram_mib)),
            1.0 if self.is_neural else 0.0,
        ]


class ResourceExecSpecialist:
    """SPEC-M4 Resource & Execution Forecast Specialist."""

    model_id = "SPEC-M4"

    def __init__(self, artifact: Mapping[str, Any] | None = None, *, artifact_sha256: str | None = None) -> None:
        self._artifact = dict(artifact) if artifact is not None else None
        self._artifact_sha256 = artifact_sha256

    @classmethod
    def from_json_file(cls, path: Path) -> "ResourceExecSpecialist":
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        return cls(data, artifact_sha256=hashlib.sha256(raw).hexdigest())

    @property
    def multi_host_qualified(self) -> bool:
        if self._artifact is None:
            return False
        return bool(self._artifact.get("multi_host_qualified", False)) and int(
            self._artifact.get("distinct_host_profiles", 0)
        ) >= 4

    def forecast(self, hw: WorkloadHardwareFeatures) -> ResourceForecast:
        cells = max(1, hw.n_rows * hw.n_cols)
        threads = max(1, hw.cpu_threads)
        # Analytical safe baseline (single-host fallback).
        base_wall_ms = (25.0 + 0.004 * cells / threads) * (3.0 if hw.is_neural else 1.0)
        base_rss_mib = (96.0 + (cells * 8.0 * 4.0) / (1024.0 * 1024.0)) * (2.5 if hw.is_neural else 1.0)
        wall_p50 = base_wall_ms
        wall_p90 = base_wall_ms * 1.65
        rss_p50 = base_rss_mib
        rss_p90 = base_rss_mib * 1.2
        rss_p95 = base_rss_mib * 1.35
        conformal_q_wall = 0.0
        conformal_q_rss = 0.0
        source = "heuristic_fallback"
        if self._artifact is not None:
            vec = hw.to_vector()
            wmj = self._artifact.get("wall_log1p_tree_model_json")
            rmj = self._artifact.get("rss_log1p_tree_model_json")
            conformal_q_wall = max(0.0, float(self._artifact.get("conformal_q90_wall_log1p", 0.0)))
            conformal_q_rss = max(0.0, float(self._artifact.get("conformal_q95_rss_log1p", 0.0)))
            if isinstance(wmj, str) and wmj:
                pred_log = float(eval_tree_ensemble_f64(wmj, [vec])[0])
                wall_p50 = max(1.0, math.expm1(max(0.0, pred_log)))
                wall_p90 = max(wall_p50, math.expm1(max(0.0, pred_log + conformal_q_wall)))
                source = "spec_m4_native_tree_json_multi_host" if self.multi_host_qualified else "spec_m4_native_tree_json_single_host"
            if isinstance(rmj, str) and rmj:
                pred_rlog = float(eval_tree_ensemble_f64(rmj, [vec])[0])
                rss_p50 = max(16.0, math.expm1(max(0.0, pred_rlog)))
                rss_p90 = max(rss_p50, math.expm1(max(0.0, pred_rlog + 0.8 * conformal_q_rss)))
                rss_p95 = max(rss_p90, math.expm1(max(0.0, pred_rlog + conformal_q_rss)))
        oom_risk = min(1.0, max(0.0, (rss_p95 / max(1.0, hw.available_ram_mib)) ** 2)) if hw.available_ram_mib > 0 else 1.0
        return ResourceForecast(
            candidate_id=f"family_{hw.model_family_code}",
            wall_ms_p50=round(wall_p50, 3),
            wall_ms_p90=round(wall_p90, 3),
            rss_mib_p50=round(rss_p50, 3),
            rss_mib_p90=round(rss_p90, 3),
            rss_mib_p95=round(rss_p95, 3),
            recommended_threads=threads,
            oom_risk_prob=round(oom_risk, 6),
            source=source,
        )


__all__ = ["ResourceExecSpecialist", "WorkloadHardwareFeatures"]
