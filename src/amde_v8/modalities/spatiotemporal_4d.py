"""Phase AI.8: 4D Spatiotemporal Modality Pipeline (streaming `(T,D,H,W)` volumes, flux, anomalies, checkpoints)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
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
    if isinstance(z_threshold, bool) or not isinstance(z_threshold, (int, float)) or not math.isfinite(float(z_threshold)) or float(z_threshold) <= 0.0:
        raise ValidationError(f"z_threshold must be finite and > 0, got {z_threshold!r}")

    import hashlib

    ref_d = len(volumes_tdhw[0])
    ref_h = len(volumes_tdhw[0][0]) if ref_d > 0 else 0
    ref_w = len(volumes_tdhw[0][0][0]) if ref_h > 0 else 0
    if ref_d == 0 or ref_h == 0 or ref_w == 0:
        raise ValidationError("4D volume dimensions (D, H, W) must all be > 0")
    ref_shape = (ref_d, ref_h, ref_w)
    full_shape = [len(volumes_tdhw), ref_d, ref_h, ref_w]
    hasher = hashlib.sha256()
    for t_idx, vol in enumerate(volumes_tdhw):
        if len(vol) != ref_d or any(len(plane) != ref_h or any(len(row) != ref_w for row in plane) for plane in vol):
            raise ValidationError(f"Inconsistent 4D volume shape at t={t_idx}; expected {ref_shape}")
        hasher.update(json.dumps(vol, allow_nan=False).encode("utf-8"))
    binding = {
        "shape": full_shape,
        "data_sha256": hasher.hexdigest(),
        "units": units,
        "coordinate_frame": coordinate_frame,
        "time_unit": time_unit,
    }

    start_t = 0
    flux_curve: list[float] = []
    energy_curve: list[float] = []
    if checkpoint_path and (checkpoint_path.is_file() or checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink()):
        if checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink():
            raise ValidationError(f"Symlink rejected at 4D checkpoint path: {checkpoint_path}")
        if checkpoint_path.stat().st_size > 16 * 1024 * 1024:
            raise ValidationError(f"4D checkpoint exceeds 16 MiB cap: {checkpoint_path}")
        try:
            ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValidationError(f"Corrupt 4D checkpoint {checkpoint_path}: {exc}") from exc
        if not isinstance(ck, dict):
            raise ValidationError("4D checkpoint must be a JSON object")
        if ck.get("binding") != binding:
            raise ValidationError("4D checkpoint input binding mismatch (shape/data/units/frame/time_unit)")
        raw_next_t = ck.get("next_t")
        raw_flux = ck.get("flux_curve")
        raw_energy = ck.get("energy_curve")
        if (
            isinstance(raw_next_t, bool)
            or not isinstance(raw_next_t, int)
            or not (0 <= raw_next_t <= len(volumes_tdhw))
            or not isinstance(raw_flux, list)
            or not isinstance(raw_energy, list)
            or len(raw_energy) != raw_next_t
            or len(raw_flux) != max(0, raw_next_t - 1)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in raw_flux + raw_energy)
        ):
            raise ValidationError(f"Invalid 4D checkpoint state in {checkpoint_path}")
        start_t = raw_next_t
        flux_curve = [float(v) for v in raw_flux]
        energy_curve = [float(v) for v in raw_energy]

    for t in range(start_t, len(volumes_tdhw)):
        vol = volumes_tdhw[t]
        _ = extract_voxel_features(vol)  # validates finite 3D shape/elements
        n_vox = max(1, ref_d * ref_h * ref_w)
        raw_sq = sum(
            float(vol[z][y][x]) * float(vol[z][y][x])
            for z in range(ref_d)
            for y in range(ref_h)
            for x in range(ref_w)
        )
        energy_curve.append(round(math.sqrt(raw_sq / n_vox), 6))
        if t > 0:
            prev = volumes_tdhw[t - 1]
            diff = sum(
                abs(float(vol[z][y][x]) - float(prev[z][y][x]))
                for z in range(ref_d)
                for y in range(ref_h)
                for x in range(ref_w)
            )
            flux_curve.append(diff / max(1, ref_d * ref_h * ref_w))
        if checkpoint_path:
            if checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink():
                raise ValidationError(f"Symlink rejected at 4D checkpoint path: {checkpoint_path}")
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{checkpoint_path.name}.", suffix=".tmp", dir=str(checkpoint_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"binding": binding, "next_t": t + 1, "flux_curve": flux_curve, "energy_curve": energy_curve}, sort_keys=True, allow_nan=False))
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, checkpoint_path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise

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
