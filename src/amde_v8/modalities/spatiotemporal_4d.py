"""Phase AI.8: 4D Spatiotemporal Modality Pipeline (streaming `(T,D,H,W)` volumes, flux, anomalies, checkpoints)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import ModalityResult
from amde_v8.modalities.spatial_3d import extract_voxel_features


def analyze_spatiotemporal_4d(
    volumes_tdhw: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    units: str = "kelvin",
    coordinate_frame: str = "grid",
    time_unit: str = "seconds",
    z_threshold: float = 1.5,
    checkpoint_path: Path | None = None,
) -> ModalityResult:
    """Stream `(T,D,H,W)` volume sequence computing volumetric flux, delta energy & anomalies."""
    if len(volumes_tdhw) < 2:
        raise ValidationError("4D spatiotemporal sequence requires >= 2 time steps")
    if not (units and coordinate_frame and time_unit):
        raise ValidationError("4D data requires explicit units, coordinate_frame, and time_unit")

    start_t = 0
    flux_curve: list[float] = []
    energy_curve: list[float] = []
    if checkpoint_path and checkpoint_path.is_file():
        ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        start_t = int(ck["next_t"])
        flux_curve = list(ck["flux_curve"])
        energy_curve = list(ck["energy_curve"])

    for t in range(start_t, len(volumes_tdhw)):
        vol = volumes_tdhw[t]
        vf = extract_voxel_features(vol)
        energy_curve.append(round(math.sqrt(sum(x * x for x in vf)), 6))
        if t > 0:
            prev = volumes_tdhw[t - 1]
            d, h, w = len(vol), len(vol[0]), len(vol[0][0])
            diff = sum(
                abs(float(vol[z][y][x]) - float(prev[z][y][x]))
                for z in range(d)
                for y in range(h)
                for x in range(w)
            )
            flux_curve.append(diff / max(1, d * h * w))
        if checkpoint_path:
            checkpoint_path.write_text(
                json.dumps({"next_t": t + 1, "flux_curve": flux_curve, "energy_curve": energy_curve}, sort_keys=True),
                encoding="utf-8",
            )

    mu = sum(flux_curve) / max(1, len(flux_curve))
    sd = math.sqrt(sum((f - mu) ** 2 for f in flux_curve) / max(1, len(flux_curve)))
    anomalies = [i + 1 for i, f in enumerate(flux_curve) if sd > 1e-12 and (f - mu) / sd >= z_threshold]
    return ModalityResult(
        "spatiotemporal_4d",
        "anomaly_detection",
        "amde.v8.spatiotemporal_4d_flux",
        {
            "timesteps": len(volumes_tdhw),
            "mean_flux": round(mu, 6),
            "max_flux": round(max(flux_curve, default=0.0), 6),
            "anomaly_timesteps": anomalies,
            "units": units,
            "coordinate_frame": coordinate_frame,
            "time_unit": time_unit,
        },
        anomalies,
        len(flux_curve),
    )


__all__ = ["analyze_spatiotemporal_4d"]
