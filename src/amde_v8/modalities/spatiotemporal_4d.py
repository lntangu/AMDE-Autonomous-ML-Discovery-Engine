"""Phase AI.8: 4D Spatiotemporal Modality Pipeline (streaming `(T,D,H,W)` volumes, flux, anomalies, checkpoints)."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import (
    ModalityResult,
    accuracy,
    l2_normalize,
    macro_f1,
    nearest_centroid_fit,
    nearest_centroid_predict,
    require_finite_real,
)


class _ScaledAcc:
    """Single-pass streaming accumulator immune to float64 sum/sum-of-squares overflow & underflow."""

    __slots__ = ("count", "scale", "s_val", "s_sq")

    def __init__(self) -> None:
        self.count = 0
        self.scale = 0.0
        self.s_val = 0.0
        self.s_sq = 0.0

    def add(self, v: float) -> None:
        self.count += 1
        av = abs(v)
        if av == 0.0:
            return
        if av > self.scale:
            ratio = self.scale / av if self.scale > 0.0 else 0.0
            self.s_val *= ratio
            self.s_sq *= ratio * ratio
            self.scale = av
        u = v / self.scale
        self.s_val += u
        self.s_sq += u * u

    def mean(self) -> float:
        if self.count == 0 or self.scale == 0.0:
            return 0.0
        return self.scale * (self.s_val / self.count)

    def rms(self) -> float:
        if self.count == 0 or self.scale == 0.0:
            return 0.0
        return self.scale * math.sqrt(self.s_sq / self.count)


def _abs_diff_finite(a: float, b: float, label: str) -> float:
    d = abs(a - b)
    if not math.isfinite(d):
        raise ValidationError(f"{label} overflowed float64 range")
    return d


def _validate_spacing_3d(spacing: Sequence[float]) -> tuple[float, float, float]:
    if len(spacing) != 3:
        raise ValidationError(f"spacing must have length 3 (dz, dy, dx), got {spacing!r}")
    return (
        require_finite_real(spacing[0], "spacing[0]", positive=True),
        require_finite_real(spacing[1], "spacing[1]", positive=True),
        require_finite_real(spacing[2], "spacing[2]", positive=True),
    )


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValidationError(f"Symlink rejected at 4D artifact path: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _read_checkpoint_safe(path: Path, max_bytes: int = 16 * 1024 * 1024) -> dict[str, Any]:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValidationError(f"Symlink rejected at 4D checkpoint path: {path}")
    if path.is_dir():
        raise ValidationError(f"Non-regular file rejected at 4D checkpoint path: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ELOOP:
            raise ValidationError(f"Symlink rejected at 4D checkpoint path: {path}") from exc
        raise ValidationError(f"Corrupt 4D checkpoint {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValidationError(f"Non-regular file rejected at 4D checkpoint path: {path}")
        if st.st_size > max_bytes:
            raise ValidationError(f"4D checkpoint exceeds {max_bytes} byte cap: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, min(65536, max_bytes - total + 1))
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise ValidationError(f"4D checkpoint exceeds {max_bytes} byte cap: {path}")
            chunks.append(buf)
        raw = b"".join(chunks).decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Corrupt 4D checkpoint {path}: {exc}") from exc
    finally:
        os.close(fd)
    try:
        ck = json.loads(raw)
    except ValueError as exc:
        raise ValidationError(f"Corrupt 4D checkpoint {path}: {exc}") from exc
    if not isinstance(ck, dict):
        raise ValidationError("4D checkpoint must be a JSON object")
    return ck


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
    z_thr = require_finite_real(z_threshold, "z_threshold", positive=True)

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
        for z in range(ref_d):
            for y in range(ref_h):
                for x in range(ref_w):
                    require_finite_real(vol[z][y][x], f"volume[{(t_idx, z, y, x)}]")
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
    if checkpoint_path and (os.path.lexists(checkpoint_path) or checkpoint_path.parent.is_symlink()):
        ck = _read_checkpoint_safe(checkpoint_path)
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
        ):
            raise ValidationError(f"Invalid 4D checkpoint state in {checkpoint_path}")
        flux_curve = [require_finite_real(v, "checkpoint.flux", non_negative=True) for v in raw_flux]
        energy_curve = [require_finite_real(v, "checkpoint.energy", non_negative=True) for v in raw_energy]
        start_t = raw_next_t

    for t in range(start_t, len(volumes_tdhw)):
        vol = volumes_tdhw[t]
        e_acc = _ScaledAcc()
        f_acc = _ScaledAcc()
        prev = volumes_tdhw[t - 1] if t > 0 else None
        for z in range(ref_d):
            for y in range(ref_h):
                for x in range(ref_w):
                    v = require_finite_real(vol[z][y][x], f"volume[{(t, z, y, x)}]")
                    e_acc.add(v)
                    if prev is not None:
                        pv = require_finite_real(prev[z][y][x], f"volume[{(t - 1, z, y, x)}]")
                        f_acc.add(_abs_diff_finite(v, pv, "4D temporal flux difference"))
        rms_t = e_acc.rms()
        if not math.isfinite(rms_t):
            raise ValidationError(f"4D energy RMS overflowed float64 at t={t}")
        energy_curve.append(rms_t)
        if prev is not None:
            flux_curve.append(f_acc.mean())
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

    mu_acc = _ScaledAcc()
    for f in flux_curve:
        mu_acc.add(f)
    mu = mu_acc.mean()
    sd_acc = _ScaledAcc()
    for f in flux_curve:
        sd_acc.add(_abs_diff_finite(f, mu, "4D flux anomaly deviation"))
    sd = sd_acc.rms()
    sd_floor = 1e-12 * abs(mu) if mu != 0.0 else 0.0
    anomalies = [i + 1 for i, f in enumerate(flux_curve) if sd > sd_floor and (f - mu) / sd >= z_thr]
    return ModalityResult(
        "spatiotemporal_4d",
        "anomaly_detection",
        "amde.v8.spatiotemporal_4d_flux",
        {
            "timesteps": len(volumes_tdhw),
            "mean_flux": mu,
            "max_flux": max(flux_curve, default=0.0),
            "anomaly_timesteps": anomalies,
            "units": units,
            "coordinate_frame": coordinate_frame,
            "time_unit": time_unit,
        },
        anomalies,
        len(flux_curve),
    )


__all__ = [
    "analyze_spatiotemporal_4d",
    "classify_spatiotemporal_4d",
    "extract_4d_spatiotemporal_features",
    "forecast_4d_energy_causal",
    "regress_spatiotemporal_4d",
    "verify_4d_replay_isolated",
]


def extract_4d_spatiotemporal_features(
    volumes_tdhw: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    units: str = "kelvin",
    coordinate_frame: str = "grid",
    time_unit: str = "seconds",
    threshold: float = 0.0,
) -> list[float]:
    """Extract fixed-size axis-semantic 4D descriptor (streaming over T; NEVER flattens volume!).

    Preserves `(T, D, H, W)` semantics with anisotropic physical spacing `(dz, dy, dx)`:
    - Spatial intensity trajectory (mean, std, min, max, linear slope, 2nd-half minus 1st-half delta)
    - Temporal flux trajectory (mean, std, max, normalized peak time)
    - Anisotropic 3D gradient magnitudes `(gz/dz, gy/dy, gx/dx)`
    - Center-vs-border radial contrast & active-voxel fraction trajectory
    - 8-bin normalized temporal RMS energy envelope
    """
    t_len = len(volumes_tdhw)
    if t_len < 2:
        raise ValidationError("4D spatiotemporal features require >= 2 time steps")
    if not (units and coordinate_frame and time_unit):
        raise ValidationError("4D data requires explicit units, coordinate_frame, and time_unit")
    thr = require_finite_real(threshold, "threshold")
    dz, dy, dx = _validate_spacing_3d(spacing)
    d = len(volumes_tdhw[0])
    h = len(volumes_tdhw[0][0]) if d > 0 else 0
    w = len(volumes_tdhw[0][0][0]) if h > 0 else 0
    if d == 0 or h == 0 or w == 0:
        raise ValidationError("4D volume dimensions (D, H, W) must all be > 0")
    n_vox = d * h * w
    cz, cy, cx = (d - 1) * 0.5, (h - 1) * 0.5, (w - 1) * 0.5
    # Normalize spacing for dimensionless radial distance (immune to 1e-300 clamp & 1e308 overflow).
    s_max = max(dz, dy, dx)
    sdz, sdy, sdx = dz / s_max, dy / s_max, dx / s_max
    max_r = math.hypot(cz * sdz, cy * sdy, cx * sdx)

    means: list[float] = []
    rms_e: list[float] = []
    occ_fracs: list[float] = []
    flux: list[float] = []
    gz_acc = _ScaledAcc()
    gy_acc = _ScaledAcc()
    gx_acc = _ScaledAcc()
    center_acc = _ScaledAcc()
    border_acc = _ScaledAcc()

    prev_vals: list[list[list[float]]] | None = None
    for t_idx, vol in enumerate(volumes_tdhw):
        if len(vol) != d or any(len(pl) != h or any(len(row) != w for row in pl) for pl in vol):
            raise ValidationError(f"Inconsistent 4D volume shape at t={t_idx}; expected {(d, h, w)}")
        e_acc = _ScaledAcc()
        f_acc = _ScaledAcc()
        occ = 0
        # Keep only the validated current volume (O(D*H*W), never full T*D*H*W) for backward gradients & flux.
        cur_vals: list[list[list[float]]] = []
        for z in range(d):
            pl = vol[z]
            cur_pl: list[list[float]] = []
            z_off = (z - cz) * sdz
            for y in range(h):
                row = pl[y]
                cur_row: list[float] = []
                y_off = (y - cy) * sdy
                for x in range(w):
                    v = require_finite_real(row[x], f"volume[{(t_idx, z, y, x)}]")
                    cur_row.append(v)
                    e_acc.add(v)
                    if v > thr:
                        occ += 1
                    if prev_vals is not None:
                        f_acc.add(_abs_diff_finite(v, prev_vals[z][y][x], "4D temporal flux difference"))
                    # Backward adjacent differences ensure every neighbor is already strictly validated.
                    if z > 0:
                        gz = _abs_diff_finite(v, cur_vals[z - 1][y][x], "4D z-gradient difference") / dz
                        if not math.isfinite(gz):
                            raise ValidationError("4D z-gradient magnitude overflowed float64 range")
                        gz_acc.add(gz)
                    if y > 0:
                        gy = _abs_diff_finite(v, cur_pl[y - 1][x], "4D y-gradient difference") / dy
                        if not math.isfinite(gy):
                            raise ValidationError("4D y-gradient magnitude overflowed float64 range")
                        gy_acc.add(gy)
                    if x > 0:
                        gx = _abs_diff_finite(v, cur_row[x - 1], "4D x-gradient difference") / dx
                        if not math.isfinite(gx):
                            raise ValidationError("4D x-gradient magnitude overflowed float64 range")
                        gx_acc.add(gx)
                    r_norm = 0.0 if max_r == 0.0 else math.hypot(z_off, y_off, (x - cx) * sdx) / max_r
                    if r_norm <= 0.5:
                        center_acc.add(v)
                    else:
                        border_acc.add(v)
                cur_pl.append(cur_row)
            cur_vals.append(cur_pl)
        means.append(e_acc.mean())
        rms_e.append(e_acc.rms())
        occ_fracs.append(occ / n_vox)
        if prev_vals is not None:
            flux.append(f_acc.mean())
        prev_vals = cur_vals

    def _safe_mean(seq: Sequence[float]) -> float:
        m = _ScaledAcc()
        for val in seq:
            m.add(val)
        return m.mean()

    def _safe_std(seq: Sequence[float], mu: float, label: str) -> float:
        s = _ScaledAcc()
        for val in seq:
            s.add(_abs_diff_finite(val, mu, label))
        return s.rms()

    mu_i = _safe_mean(means)
    sd_i = _safe_std(means, mu_i, "4D intensity std deviation")
    t_mid = (t_len - 1) * 0.5
    t_var = sum((i - t_mid) ** 2 for i in range(t_len)) + 1e-12
    dev_i: list[float] = []
    max_dev_i = 0.0
    for val in means:
        dv = val - mu_i
        if not math.isfinite(dv):
            raise ValidationError("4D intensity slope deviation overflowed float64 range")
        dev_i.append(dv)
        if abs(dv) > max_dev_i:
            max_dev_i = abs(dv)
    if max_dev_i == 0.0:
        slope_i = 0.0
    else:
        slope_i = max_dev_i * (sum((i - t_mid) * (dev_i[i] / max_dev_i) for i in range(t_len)) / t_var)
        if not math.isfinite(slope_i):
            raise ValidationError("4D intensity slope overflowed float64 range")
    half = t_len // 2
    hi_mean = _safe_mean(means[half:])
    lo_mean = _safe_mean(means[:half])
    dir_delta = hi_mean - lo_mean
    if not math.isfinite(dir_delta):
        raise ValidationError("4D intensity half-delta overflowed float64 range")

    mu_f = _safe_mean(flux)
    sd_f = _safe_std(flux, mu_f, "4D flux std deviation")
    mx_f = max(flux)
    pk_f = flux.index(mx_f) / max(1, len(flux) - 1) if len(flux) > 1 else 0.0

    gz_m = gz_acc.mean()
    gy_m = gy_acc.mean()
    gx_m = gx_acc.mean()
    if center_acc.count and border_acc.count:
        radial_contrast = center_acc.mean() - border_acc.mean()
        if not math.isfinite(radial_contrast):
            raise ValidationError("4D radial contrast overflowed float64 range")
    else:
        radial_contrast = 0.0
    occ_m = sum(occ_fracs) / t_len
    occ_delta = occ_fracs[-1] - occ_fracs[0]

    # 8-bin temporal RMS energy envelope (scale-normalized average per bin)
    bins = [0.0] * 8
    for bi in range(8):
        lo = (bi * t_len) // 8
        hi = max(lo + 1, ((bi + 1) * t_len) // 8)
        bins[bi] = _safe_mean(rms_e[lo:min(t_len, hi)])

    return l2_normalize([
        mu_i, sd_i, min(means), max(means), slope_i, dir_delta,
        mu_f, sd_f, mx_f, pk_f,
        gz_m, gy_m, gx_m, radial_contrast,
        occ_m, occ_delta,
        *bins,
    ])


def classify_spatiotemporal_4d(
    train_volumes: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    train_labels: Sequence[Any],
    test_volumes: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    *,
    test_labels: Sequence[Any] | None = None,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    model: str = "auto",
    workspace_dir: str | Path | None = None,
    seed: int = 42,
) -> ModalityResult:
    """Supervised 4D classification preserving axis semantics (centroid or lazy regularized logreg)."""
    if not train_volumes or len(train_volumes) != len(train_labels):
        raise ValidationError("classify_spatiotemporal_4d requires non-empty equal-length train_volumes and train_labels")
    if test_labels is not None and len(test_labels) != len(test_volumes):
        raise ValidationError("test_labels length must match test_volumes length")
    if model not in ("auto", "centroid", "logreg"):
        raise ValidationError(f"Unsupported 4D classifier model: {model!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationError(f"seed must be an integer, got {seed!r}")
    validated_spacing = list(_validate_spacing_3d(spacing))
    X_tr = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in train_volumes]
    X_te = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in test_volumes]
    use_logreg = (model == "logreg") or (model == "auto" and len(X_tr) >= 8 and len(set(train_labels)) >= 2)
    chosen_algo = "amde.v8.spatiotemporal_4d_logreg" if use_logreg else "amde.v8.spatiotemporal_4d_centroid"
    preds: list[Any]
    if use_logreg and test_volumes:
        try:
            import numpy as np
            from amde_v8.compat import build_logistic_regression

            clf = build_logistic_regression(c_value=1.0, max_iter=500, random_state=seed)
            clf.fit(np.asarray(X_tr, dtype=np.float64), np.asarray(train_labels))
            preds = clf.predict(np.asarray(X_te, dtype=np.float64)).tolist()
            chosen_algo = "amde.v8.spatiotemporal_4d_logreg"
        except (ImportError, ValueError):
            if model == "logreg":
                raise
            centroids = nearest_centroid_fit(X_tr, train_labels)
            preds = nearest_centroid_predict(X_te, centroids)
            chosen_algo = "amde.v8.spatiotemporal_4d_centroid"
    elif use_logreg:
        preds = []
    else:
        centroids = nearest_centroid_fit(X_tr, train_labels)
        preds = nearest_centroid_predict(X_te, centroids) if X_te else []

    metrics: dict[str, Any] = {
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "spacing": validated_spacing,
        "feature_dim": len(X_tr[0]),
        "isolated_replay": False,
    }
    if test_labels is not None and X_te:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    elif test_labels is not None:
        metrics["metric_status"] = "NO_TEST_SAMPLES"

    if workspace_dir is not None and test_labels is not None and X_te:
        # In-process fresh-feature deterministic replay check (NOT subprocess-isolated -> verified_independently stays False!)
        from amde_v8.replay_contract import (
            TaskReplaySpec, TolerancePolicy, canonical_digest_sha256,
            default_environment_fingerprint, make_verification_receipt,
        )
        ws = Path(workspace_dir)
        if ws.is_symlink():
            raise ValidationError(f"Symlink rejected at 4D workspace path: {ws}")
        ws.mkdir(parents=True, exist_ok=True)
        X_tr_r = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in train_volumes]
        X_te_r = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in test_volumes]
        if chosen_algo.endswith("logreg"):
            import numpy as np
            from amde_v8.compat import build_logistic_regression
            clf_r = build_logistic_regression(c_value=1.0, max_iter=500, random_state=seed)
            clf_r.fit(np.asarray(X_tr_r, dtype=np.float64), np.asarray(train_labels))
            preds_r = clf_r.predict(np.asarray(X_te_r, dtype=np.float64)).tolist()
        else:
            preds_r = nearest_centroid_predict(X_te_r, nearest_centroid_fit(X_tr_r, train_labels))
        rep_acc = round(accuracy(test_labels, preds_r), 6)
        abs_diff = abs(float(metrics["accuracy"]) - float(rep_acc))
        tol = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
        within_tol = abs_diff <= max(tol.abs_tol, tol.rel_tol * max(abs(float(metrics["accuracy"])), abs(float(rep_acc))))
        verdict = "VERIFIED" if within_tol and preds_r == preds else "FAILED"
        input_dig = canonical_digest_sha256({
            "X_tr": X_tr_r,
            "train_labels": list(train_labels),
            "X_te": X_te_r,
            "test_labels": list(test_labels),
            "spacing": validated_spacing,
        })
        run_tag = f"st4d_{chosen_algo.rsplit('_', 1)[-1]}_{seed}_{input_dig[:12]}"
        spec = TaskReplaySpec(
            orchestrator_id="amde.v8.spatiotemporal_4d",
            task_id=run_tag,
            objective="spatiotemporal_4d_classification",
            adapter_id=chosen_algo,
            adapter_version="1.0.0",
            input_digest_sha256=input_dig,
            preprocessing_spec={"descriptor": "axis_semantic_24d_streaming", "spacing": validated_spacing},
            split_spec={"n_train": len(X_tr), "n_test": len(X_te)},
            seed=seed,
            resource_budget={"isolated_replay": False},
            search_space={"model": model},
            constraints={"no_silent_flattening": True},
            environment_fingerprint=default_environment_fingerprint(),
            output_contract={"metric_id": "accuracy", "direction": "maximize"},
            tolerance_policy=tol,
        )
        cand_dig = canonical_digest_sha256({"preds": preds_r})
        rec = make_verification_receipt(
            receipt_id=f"rcpt_{run_tag}_{cand_dig[:12]}",
            spec=spec,
            candidate_id=chosen_algo,
            candidate_digest_sha256=cand_dig,
            verifier_id="amde.v8.spatiotemporal_4d.in_process_replay",
            verdict=verdict,
            reported_metric=float(metrics["accuracy"]),
            replayed_metric=float(rep_acc),
            abs_diff=abs_diff,
            within_tolerance=within_tol,
            checks=[
                {"name": "preds_match", "ok": preds_r == preds},
                {"name": "metric_within_tolerance", "ok": within_tol},
            ],
            reason="In-process fresh-feature deterministic replay (not subprocess-isolated)",
            source_role="VERIFIER",
            isolated_replay=False,
        )
        spec_path = ws / f"st4d_spec_{run_tag}.json"
        rcpt_path = ws / f"st4d_receipt_{run_tag}.json"
        payload_path = ws / f"st4d_payload_{run_tag}.json"
        _atomic_write_json(spec_path, spec.to_dict())
        _atomic_write_json(rcpt_path, rec.to_dict())
        _atomic_write_json(
            payload_path,
            {
                "task_id": run_tag,
                "train_volumes": train_volumes,
                "train_labels": list(train_labels),
                "test_volumes": test_volumes,
                "test_labels": list(test_labels),
                "spacing": validated_spacing,
                "model": model,
                "seed": seed,
            },
        )
        metrics["in_process_replay_verified"] = (rec.verdict == "VERIFIED")
        metrics["verification_receipt_sha256"] = rec.receipt_sha256
        metrics["verification_spec_sha256"] = spec.spec_sha256()
        metrics["verification_verdict"] = rec.verdict
    # Honest boundary: isolated subprocess replay is NOT run inline (use verify_4d_replay_isolated).
    return ModalityResult("spatiotemporal_4d", "classification", chosen_algo, metrics, preds, len(X_tr[0]), verified_independently=False)


def verify_4d_replay_isolated(
    spec_path: str | Path,
    receipt_path: str | Path,
    *,
    payload_path: str | Path | None = None,
    timeout_s: float = 30.0,
    max_bytes: int = 16 * 1024 * 1024,
) -> dict[str, Any]:
    """Replay a written 4D spec+receipt bundle from disk inside a fresh isolated Python subprocess.

    Sets `isolated_replay=True` ONLY when the fresh subprocess re-loads the spec, receipt, and
    raw volume payload from disk, re-extracts features, refits the classifier, verifies both input
    and candidate SHA-256 digests, and matches the reported metric within the spec tolerance policy.
    """
    import signal
    import subprocess
    import sys
    import tempfile

    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValidationError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1024:
        raise ValidationError(f"max_bytes must be an integer >= 1024, got {max_bytes!r}")

    sp = Path(spec_path)
    rp = Path(receipt_path)
    for label, p in (("spec_path", sp), ("receipt_path", rp)):
        if p.is_symlink() or p.parent.is_symlink():
            raise ValidationError(f"Symlink rejected at {label}: {p}")
    pp: Path | None = None
    if payload_path is not None:
        pp = Path(payload_path)
        if pp.is_symlink() or pp.parent.is_symlink():
            raise ValidationError(f"Symlink rejected at payload_path: {pp}")

    # Pre-validate spec/receipt exist as non-symlink regular JSON files via _read_checkpoint_safe.
    spec_doc_pre = _read_checkpoint_safe(sp, max_bytes=max_bytes)
    _read_checkpoint_safe(rp, max_bytes=max_bytes)
    if pp is None:
        task_id = spec_doc_pre.get("task_id")
        if isinstance(task_id, str) and task_id and "/" not in task_id and "\\" not in task_id and ".." not in task_id:
            candidate_pp = sp.parent / f"st4d_payload_{task_id}.json"
            if candidate_pp.is_symlink():
                raise ValidationError(f"Symlink rejected at auto-discovered payload_path: {candidate_pp}")
            if candidate_pp.exists():
                pp = candidate_pp

    src_root = str(Path(__file__).resolve().parents[2])
    worker_code = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from amde_v8.modalities import accuracy, nearest_centroid_fit, nearest_centroid_predict\n"
        "from amde_v8.modalities.spatiotemporal_4d import _read_checkpoint_safe, extract_4d_spatiotemporal_features\n"
        "from amde_v8.replay_contract import TaskReplaySpec, VerificationReceipt, canonical_digest_sha256, compare_metric_with_tolerance, make_verification_receipt\n"
        "sp = Path(sys.argv[2]); rp = Path(sys.argv[3]); pp_raw = sys.argv[4]; max_b = int(sys.argv[5]); out_p = Path(sys.argv[6])\n"
        "res = {'verified': False, 'isolated_replay': False, 'subprocess_pid': os.getpid()}\n"
        "try:\n"
        "    spec_doc = _read_checkpoint_safe(sp, max_bytes=max_b)\n"
        "    rcpt_doc = _read_checkpoint_safe(rp, max_bytes=max_b)\n"
        "    spec = TaskReplaySpec.from_dict(spec_doc)\n"
        "    rcpt = VerificationReceipt.from_dict(rcpt_doc)\n"
        "    int_ok, int_msg = rcpt.verify_integrity(spec, require_isolated=False)\n"
        "    res['integrity_ok'] = bool(int_ok)\n"
        "    res['integrity_msg'] = str(int_msg)\n"
        "    res['spec_sha256'] = spec.spec_sha256()\n"
        "    if not int_ok:\n"
        "        res['reason'] = f'bundle_integrity_failed:{int_msg}'\n"
        "    elif not pp_raw:\n"
        "        res['reason'] = 'raw_volume_payload_missing_for_execution_replay'\n"
        "    else:\n"
        "        payload = _read_checkpoint_safe(Path(pp_raw), max_bytes=max_b)\n"
        "        spacing = list(payload['spacing'])\n"
        "        train_vols = payload['train_volumes']\n"
        "        train_labels = payload['train_labels']\n"
        "        test_vols = payload['test_volumes']\n"
        "        test_labels = payload['test_labels']\n"
        "        seed = int(payload['seed'])\n"
        "        X_tr_r = [extract_4d_spatiotemporal_features(v, spacing=spacing) for v in train_vols]\n"
        "        X_te_r = [extract_4d_spatiotemporal_features(v, spacing=spacing) for v in test_vols]\n"
        "        input_dig = canonical_digest_sha256({'X_tr': X_tr_r, 'train_labels': list(train_labels), 'X_te': X_te_r, 'test_labels': list(test_labels), 'spacing': spacing})\n"
        "        input_ok = (input_dig == spec.input_digest_sha256)\n"
        "        if spec.adapter_id.endswith('logreg'):\n"
        "            import numpy as np\n"
        "            from amde_v8.compat import build_logistic_regression\n"
        "            clf_r = build_logistic_regression(c_value=1.0, max_iter=500, random_state=seed)\n"
        "            clf_r.fit(np.asarray(X_tr_r, dtype=np.float64), np.asarray(train_labels))\n"
        "            preds_r = clf_r.predict(np.asarray(X_te_r, dtype=np.float64)).tolist()\n"
        "        else:\n"
        "            preds_r = nearest_centroid_predict(X_te_r, nearest_centroid_fit(X_tr_r, train_labels))\n"
        "        cand_dig = canonical_digest_sha256({'preds': preds_r})\n"
        "        cand_ok = (cand_dig == rcpt.candidate_digest_sha256)\n"
        "        rep_acc = round(accuracy(test_labels, preds_r), 6)\n"
        "        reported = float(rcpt.reported_metric) if rcpt.reported_metric is not None else float('nan')\n"
        "        tol_ok, abs_diff = compare_metric_with_tolerance(reported, float(rep_acc), spec.tolerance_policy)\n"
        "        all_ok = bool(int_ok and input_ok and cand_ok and tol_ok)\n"
        "        new_rcpt = make_verification_receipt(\n"
        "            receipt_id=f'rcpt_iso_{spec.task_id}_{cand_dig[:12]}',\n"
        "            spec=spec,\n"
        "            candidate_id=spec.adapter_id,\n"
        "            candidate_digest_sha256=cand_dig,\n"
        "            verifier_id='amde.v8.spatiotemporal_4d.subprocess_isolated_replay',\n"
        "            verdict='VERIFIED' if all_ok else 'REJECTED',\n"
        "            reported_metric=reported,\n"
        "            replayed_metric=float(rep_acc),\n"
        "            abs_diff=abs_diff,\n"
        "            within_tolerance=tol_ok,\n"
        "            checks=[\n"
        "                {'name': 'bundle_integrity', 'ok': bool(int_ok)},\n"
        "                {'name': 'input_digest_match', 'ok': bool(input_ok)},\n"
        "                {'name': 'candidate_digest_match', 'ok': bool(cand_ok)},\n"
        "                {'name': 'metric_within_tolerance', 'ok': bool(tol_ok)},\n"
        "            ],\n"
        "            reason='Fresh subprocess isolated replay verified' if all_ok else 'Subprocess isolated replay mismatch',\n"
        "            source_role='VERIFIER',\n"
        "            isolated_replay=bool(all_ok),\n"
        "        )\n"
        "        res.update({\n"
        "            'verified': all_ok,\n"
        "            'isolated_replay': bool(all_ok),\n"
        "            'input_digest_matched': bool(input_ok),\n"
        "            'candidate_digest_matched': bool(cand_ok),\n"
        "            'reported_metric': reported,\n"
        "            'replayed_metric': float(rep_acc),\n"
        "            'abs_diff': float(abs_diff),\n"
        "            'receipt_sha256': new_rcpt.receipt_sha256,\n"
        "            'receipt': new_rcpt.to_dict(),\n"
        "            'reason': new_rcpt.reason,\n"
        "        })\n"
        "except Exception as exc:\n"
        "    res['reason'] = f'{type(exc).__name__}: {exc}'\n"
        "out_p.write_text(json.dumps(res), encoding='utf-8')\n"
    )

    with tempfile.TemporaryDirectory(prefix="amde_st4d_iso_") as tmp_dir:
        out_path = Path(tmp_dir) / "result.json"
        err_path = Path(tmp_dir) / "stderr.txt"
        popen_kwargs: dict[str, Any] = {"stdout": subprocess.DEVNULL}
        if hasattr(os, "setsid"):
            popen_kwargs["start_new_session"] = True
        with err_path.open("wb") as err_fh:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    worker_code,
                    src_root,
                    str(sp.resolve()),
                    str(rp.resolve()),
                    str(pp.resolve()) if pp is not None else "",
                    str(max_bytes),
                    str(out_path),
                ],
                stderr=err_fh,
                **popen_kwargs,
            )
            try:
                proc.wait(timeout=float(timeout_s))
            except subprocess.TimeoutExpired as exc:
                if hasattr(os, "killpg") and hasattr(os, "setsid"):
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=0.5)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=5.0)
                else:
                    proc.kill()
                    proc.wait(timeout=5.0)
                raise TimeoutError(f"4D isolated replay subprocess exceeded timeout_s={timeout_s}") from exc
        if not out_path.is_file():
            err_tail = err_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"4D isolated replay subprocess failed (rc={proc.returncode}): {err_tail}")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["parent_pid"] = os.getpid()
        if data.get("subprocess_pid") == os.getpid():
            data["verified"] = False
            data["isolated_replay"] = False
            data["reason"] = "subprocess_pid_matched_parent"
        return data


def regress_spatiotemporal_4d(
    train_volumes: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    train_targets: Sequence[float],
    test_volumes: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    *,
    test_targets: Sequence[float] | None = None,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    l2: float = 1.0,
) -> ModalityResult:
    """Supervised 4D regression (lazy Ridge vs mean-baseline comparison, RMSE/MAE/R2)."""
    if not train_volumes or len(train_volumes) != len(train_targets):
        raise ValidationError("regress_spatiotemporal_4d requires non-empty equal-length train_volumes and train_targets")
    if test_targets is not None and len(test_targets) != len(test_volumes):
        raise ValidationError("test_targets length must match test_volumes length")
    l2_f = require_finite_real(l2, "l2", non_negative=True)
    y_tr = [require_finite_real(y, "train_target") for y in train_targets]
    validated_spacing = list(_validate_spacing_3d(spacing))
    X_tr = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in train_volumes]
    X_te = [extract_4d_spatiotemporal_features(v, spacing=validated_spacing) for v in test_volumes]
    mean_y = sum(y_tr) / len(y_tr)
    algo = "amde.v8.spatiotemporal_4d_mean"
    numpy_fallback = False
    preds: list[float]
    if X_te and len(X_tr) >= 3:
        try:
            import numpy as np
        except ImportError:
            preds = [mean_y for _ in X_te]
            numpy_fallback = True
        else:
            Xa = np.asarray(X_tr, dtype=np.float64)
            ya = np.asarray(y_tr, dtype=np.float64)
            Xt = np.asarray(X_te, dtype=np.float64)
            mu = Xa.mean(axis=0)
            std_raw = Xa.std(axis=0)
            sd = np.where(std_raw > 1e-12, std_raw, 1.0)
            Z = (Xa - mu) / sd
            Zt = (Xt - mu) / sd
            yc = ya - mean_y
            # Augmented SVD least squares avoids squaring cond(Z) via Z.T @ Z.
            if l2_f > 0.0:
                A = np.vstack([Z, math.sqrt(l2_f) * np.eye(Z.shape[1], dtype=np.float64)])
                b = np.concatenate([yc, np.zeros(Z.shape[1], dtype=np.float64)])
                w, *_ = np.linalg.lstsq(A, b, rcond=None)
            else:
                # Truncated SVD on standardized Z avoids near-collinear singular value blowup when l2=0.
                w, *_ = np.linalg.lstsq(Z, yc, rcond=1e-4)
            pred_arr = mean_y + Zt @ w
            if not np.all(np.isfinite(pred_arr)):
                raise ValidationError("4D regression produced non-finite predictions")
            preds = pred_arr.tolist()
            algo = "amde.v8.spatiotemporal_4d_ridge"
    else:
        preds = [mean_y for _ in X_te]

    metrics: dict[str, Any] = {"n_train": len(X_tr), "n_test": len(X_te), "feature_dim": len(X_tr[0]), "isolated_replay": False}
    if numpy_fallback:
        metrics["numpy_fallback"] = True
    if test_targets is not None and X_te:
        yt = [require_finite_real(y, "test_target") for y in test_targets]
        rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, yt, strict=True)) / len(yt))
        mae = sum(abs(p - y) for p, y in zip(preds, yt, strict=True)) / len(yt)
        base_rmse = math.sqrt(sum((mean_y - y) ** 2 for y in yt) / len(yt))
        yt_mu = sum(yt) / len(yt)
        ss_tot = sum((y - yt_mu) ** 2 for y in yt)
        r2 = 1.0 - (sum((p - y) ** 2 for p, y in zip(preds, yt, strict=True)) / ss_tot) if ss_tot > 1e-12 else 0.0
        metrics.update({"rmse": round(rmse, 6), "mae": round(mae, 6), "r2": round(r2, 6), "baseline_mean_rmse": round(base_rmse, 6)})
    return ModalityResult("spatiotemporal_4d", "regression", algo, metrics, preds, len(X_tr[0]))


def forecast_4d_energy_causal(
    volumes_tdhw: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    horizon: int = 1,
    min_train: int = 3,
    units: str = "kelvin",
    coordinate_frame: str = "grid",
    time_unit: str = "seconds",
) -> ModalityResult:
    """Strict causal expanding-window forecast on 4D spatial RMS energy (zero future lookahead)."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValidationError("horizon must be an integer >= 1")
    if isinstance(min_train, bool) or not isinstance(min_train, int) or min_train < 2:
        raise ValidationError("min_train must be an integer >= 2")
    t_len = len(volumes_tdhw)
    if t_len < min_train + horizon:
        raise ValidationError(f"Need >= {min_train + horizon} timesteps for causal 4D forecast, got {t_len}")
    if not (units and coordinate_frame and time_unit):
        raise ValidationError("4D data requires explicit units, coordinate_frame, and time_unit")
    d = len(volumes_tdhw[0])
    h = len(volumes_tdhw[0][0]) if d > 0 else 0
    w = len(volumes_tdhw[0][0][0]) if h > 0 else 0
    if d == 0 or h == 0 or w == 0:
        raise ValidationError("4D volume dimensions (D, H, W) must all be > 0")
    n_vox = d * h * w
    energy: list[float] = []
    for t_idx, vol in enumerate(volumes_tdhw):
        if len(vol) != d or any(len(pl) != h or any(len(row) != w for row in pl) for pl in vol):
            raise ValidationError(f"Inconsistent 4D volume shape at t={t_idx}")
        # Overflow-safe scale-normalized RMS (avoids v*v -> inf on 1e200 finite inputs).
        vals: list[float] = []
        max_abs = 0.0
        for pl in vol:
            for row in pl:
                for raw in row:
                    v = require_finite_real(raw, f"volume[t={t_idx}]")
                    vals.append(v)
                    av = abs(v)
                    if av > max_abs:
                        max_abs = av
        if max_abs == 0.0:
            rms_v = 0.0
        else:
            s_sq = sum((v / max_abs) ** 2 for v in vals)
            rms_v = max_abs * math.sqrt(s_sq / n_vox)
        if not math.isfinite(rms_v):
            raise ValidationError(f"Non-finite RMS energy at t={t_idx}")
        energy.append(rms_v)

    preds_trend: list[float] = []
    preds_naive: list[float] = []
    actuals: list[float] = []
    for origin in range(min_train, t_len - horizon + 1):
        hist = energy[:origin]
        k = len(hist)
        t_mu = (k - 1) * 0.5
        ym_acc = _ScaledAcc()
        for val in hist:
            ym_acc.add(val)
        y_mu = ym_acc.mean()
        devs = [val - y_mu for val in hist]
        if any(not math.isfinite(dv) for dv in devs):
            raise ValidationError("Non-finite deviation in causal 4D forecast")
        max_dev = max(abs(dv) for dv in devs)
        if max_dev == 0.0:
            slope = 0.0
        else:
            denom = sum((i - t_mu) ** 2 for i in range(k)) + 1e-12
            slope = max_dev * (sum((i - t_mu) * (devs[i] / max_dev) for i in range(k)) / denom)
        # Damped linear trend (0.7) prevents overshoot on noisy volumes
        pred_t = hist[-1] + 0.7 * slope * horizon
        if not math.isfinite(pred_t):
            raise ValidationError("Non-finite causal 4D forecast prediction")
        preds_trend.append(pred_t)
        preds_naive.append(hist[-1])
        actuals.append(energy[origin + horizon - 1])
    rt_acc = _ScaledAcc()
    rn_acc = _ScaledAcc()
    for p, pn, a in zip(preds_trend, preds_naive, actuals, strict=True):
        rt_acc.add(_abs_diff_finite(p, a, "4D forecast trend error"))
        rn_acc.add(_abs_diff_finite(pn, a, "4D forecast naive error"))
    rmse_t = rt_acc.rms()
    rmse_n = rn_acc.rms()
    return ModalityResult(
        "spatiotemporal_4d",
        "forecasting",
        "amde.v8.spatiotemporal_4d_causal_energy_trend",
        {
            "horizon": horizon,
            "origins_evaluated": len(actuals),
            "rmse_damped_trend": round(rmse_t, 6),
            "rmse_naive_persistence": round(rmse_n, 6),
            "units": units,
            "coordinate_frame": coordinate_frame,
            "time_unit": time_unit,
        },
        [round(p, 6) for p in preds_trend],
        len(actuals),
    )
