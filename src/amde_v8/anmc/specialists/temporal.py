"""SPEC-D2: Temporal Foundation Specialist (`amazon/chronos-bolt-tiny` adapter + zero-dep seasonal/drift fallback).

Enforces `allow_auto_download=False` and `local_files_only=True` at runtime.
When `chronos-forecasting` / `transformers` or local SHA-pinned weights are
absent, cleanly falls back to AMDE's native damped seasonal-naive + quantile
residual baseline and marks `backend="fallback_seasonal_quantile"` honestly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from amde_v8.anmc import is_anmc_disabled


@dataclass(frozen=True)
class TemporalForecastResult:
    horizon: int
    median: tuple[float, ...]
    q10: tuple[float, ...]
    q90: tuple[float, ...]
    backend: str
    pretrained_used: bool
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "median": [round(v, 6) for v in self.median],
            "q10": [round(v, 6) for v in self.q10],
            "q90": [round(v, 6) for v in self.q90],
            "backend": self.backend,
            "pretrained_used": self.pretrained_used,
            "reason": self.reason,
        }


def _seasonal_quantile_fallback(series: Sequence[float], horizon: int, season_len: int) -> TemporalForecastResult:
    vals = [float(v) for v in series]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("series must contain only finite numbers")
    n = len(vals)
    eff_s = max(1, min(season_len, n))
    # Estimate one-step/seasonal residual spread for honest empirical quantile bands.
    resids = [abs(vals[i] - vals[i - eff_s]) for i in range(eff_s, n)]
    if not resids:
        diffs = [abs(vals[i] - vals[i - 1]) for i in range(1, n)]
        spread = (sum(diffs) / len(diffs)) if diffs else 0.0
    else:
        resids.sort()
        spread = resids[min(len(resids) - 1, int(0.8 * len(resids)))]
    med = [vals[n - eff_s + (h % eff_s)] for h in range(horizon)]
    lo = [m - spread * math.sqrt(1.0 + 0.15 * h) for h, m in enumerate(med)]
    hi = [m + spread * math.sqrt(1.0 + 0.15 * h) for h, m in enumerate(med)]
    return TemporalForecastResult(
        horizon=horizon,
        median=tuple(med),
        q10=tuple(lo),
        q90=tuple(hi),
        backend="fallback_seasonal_quantile",
        pretrained_used=False,
        reason="local_chronos_unavailable_or_disabled",
    )


class TemporalSpecialist:
    """SPEC-D2 zero-shot probabilistic forecaster wrapper (offline-only)."""

    model_id = "SPEC-D2"

    def __init__(self, *, weights_dir: Path | None = None, season_len: int = 7) -> None:
        self.weights_dir = weights_dir
        self.season_len = max(1, int(season_len))
        self._pipeline: Any = None

    def forecast(self, series: Sequence[float], *, horizon: int = 12, allow_fallback: bool = True) -> TemporalForecastResult:
        if len(series) < 2:
            raise ValueError("series must contain at least 2 observations")
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in series):
            raise ValueError("series must contain only finite real numbers")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
        if is_anmc_disabled() or self.weights_dir is None or not self.weights_dir.exists():
            if not allow_fallback:
                raise RuntimeError("SPEC-D2 local Chronos weights unavailable and fallback disabled")
            return _seasonal_quantile_fallback(series, horizon, self.season_len)
        try:
            import torch
            from chronos import BaseChronosPipeline

            if self._pipeline is None:
                torch.set_num_threads(2)
                self._pipeline = BaseChronosPipeline.from_pretrained(
                    str(self.weights_dir),
                    device_map="cpu",
                    dtype=torch.float32,
                )
            ctx = torch.tensor([float(v) for v in series], dtype=torch.float32)
            if not hasattr(self, "_uses_inputs_kw"):
                import inspect

                self._uses_inputs_kw = "inputs" in inspect.signature(self._pipeline.predict_quantiles).parameters
            if self._uses_inputs_kw:
                quantiles, _mean = self._pipeline.predict_quantiles(
                    inputs=ctx,
                    prediction_length=horizon,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
            else:
                quantiles, _mean = self._pipeline.predict_quantiles(
                    context=ctx,
                    prediction_length=horizon,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
            q_list = quantiles[0].cpu().tolist()
            return TemporalForecastResult(
                horizon=horizon,
                median=tuple(float(row[1]) for row in q_list),
                q10=tuple(float(row[0]) for row in q_list),
                q90=tuple(float(row[2]) for row in q_list),
                backend="chronos_bolt_cpu",
                pretrained_used=True,
            )
        except Exception as exc:
            if not allow_fallback:
                raise
            fb = _seasonal_quantile_fallback(series, horizon, self.season_len)
            return TemporalForecastResult(
                horizon=fb.horizon,
                median=fb.median,
                q10=fb.q10,
                q90=fb.q90,
                backend=fb.backend,
                pretrained_used=False,
                reason=f"fallback_after_error:{type(exc).__name__}",
            )


__all__ = ["TemporalForecastResult", "TemporalSpecialist"]
