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
from amde_v8.modalities.spatial_3d import extract_voxel_features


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
    if isinstance(z_threshold, bool) or not isinstance(z_threshold, (int, float)) or not math.isfinite(float(z_threshold)) or float(z_threshold) <= 0.0:
        raise ValidationError(f"z_threshold must be finite and > 0, got {z_threshold!r}")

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


__all__ = [
    "analyze_spatiotemporal_4d",
    "classify_spatiotemporal_4d",
    "extract_4d_spatiotemporal_features",
    "forecast_4d_energy_causal",
    "regress_spatiotemporal_4d",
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
    max_r = max(1e-12, math.sqrt((cz * dz) ** 2 + (cy * dy) ** 2 + (cx * dx) ** 2))

    means: list[float] = []
    rms_e: list[float] = []
    occ_fracs: list[float] = []
    flux: list[float] = []
    gz_sum = gy_sum = gx_sum = 0.0
    gz_cnt = gy_cnt = gx_cnt = 0
    center_sum = border_sum = 0.0
    center_cnt = border_cnt = 0

    prev_vol: Sequence[Sequence[Sequence[float]]] | None = None
    for t_idx, vol in enumerate(volumes_tdhw):
        if len(vol) != d or any(len(pl) != h or any(len(row) != w for row in pl) for pl in vol):
            raise ValidationError(f"Inconsistent 4D volume shape at t={t_idx}; expected {(d, h, w)}")
        s_val = s_sq = f_sum = 0.0
        occ = 0
        for z in range(d):
            pl = vol[z]
            for y in range(h):
                row = pl[y]
                for x in range(w):
                    v = require_finite_real(row[x], f"volume[{(t_idx, z, y, x)}]")
                    s_val += v
                    s_sq += v * v
                    if v > thr:
                        occ += 1
                    if prev_vol is not None:
                        f_sum += abs(v - float(prev_vol[z][y][x]))
                    if z + 1 < d:
                        gz_sum += abs(float(vol[z + 1][y][x]) - v) / dz
                        gz_cnt += 1
                    if y + 1 < h:
                        gy_sum += abs(float(pl[y + 1][x]) - v) / dy
                        gy_cnt += 1
                    if x + 1 < w:
                        gx_sum += abs(float(row[x + 1]) - v) / dx
                        gx_cnt += 1
                    r_norm = math.sqrt(((z - cz) * dz) ** 2 + ((y - cy) * dy) ** 2 + ((x - cx) * dx) ** 2) / max_r
                    if r_norm <= 0.5:
                        center_sum += v
                        center_cnt += 1
                    else:
                        border_sum += v
                        border_cnt += 1
        means.append(s_val / n_vox)
        rms_e.append(math.sqrt(s_sq / n_vox))
        occ_fracs.append(occ / n_vox)
        if prev_vol is not None:
            flux.append(f_sum / n_vox)
        prev_vol = vol

    mu_i = sum(means) / t_len
    sd_i = math.sqrt(sum((v - mu_i) ** 2 for v in means) / t_len)
    t_mid = (t_len - 1) * 0.5
    t_var = sum((i - t_mid) ** 2 for i in range(t_len)) + 1e-12
    slope_i = sum((i - t_mid) * (means[i] - mu_i) for i in range(t_len)) / t_var
    half = t_len // 2
    dir_delta = (sum(means[half:]) / max(1, t_len - half)) - (sum(means[:half]) / max(1, half))

    mu_f = sum(flux) / len(flux)
    sd_f = math.sqrt(sum((v - mu_f) ** 2 for v in flux) / len(flux))
    mx_f = max(flux)
    pk_f = flux.index(mx_f) / max(1, len(flux) - 1) if len(flux) > 1 else 0.0

    gz_m = gz_sum / gz_cnt if gz_cnt else 0.0
    gy_m = gy_sum / gy_cnt if gy_cnt else 0.0
    gx_m = gx_sum / gx_cnt if gx_cnt else 0.0
    c_m = center_sum / center_cnt if center_cnt else 0.0
    b_m = border_sum / border_cnt if border_cnt else 0.0
    radial_contrast = (c_m - b_m) if (center_cnt and border_cnt) else 0.0
    occ_m = sum(occ_fracs) / t_len
    occ_delta = occ_fracs[-1] - occ_fracs[0]

    # 8-bin temporal RMS energy envelope
    bins = [0.0] * 8
    for bi in range(8):
        lo = (bi * t_len) // 8
        hi = max(lo + 1, ((bi + 1) * t_len) // 8)
        bins[bi] = sum(rms_e[lo:hi]) / max(1, min(t_len, hi) - lo)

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
        _atomic_write_json(spec_path, spec.to_dict())
        _atomic_write_json(rcpt_path, rec.to_dict())
        metrics["in_process_replay_verified"] = (rec.verdict == "VERIFIED")
        metrics["verification_receipt_sha256"] = rec.receipt_sha256
        metrics["verification_spec_sha256"] = spec.spec_sha256()
        metrics["verification_verdict"] = rec.verdict
    # Honest boundary: isolated subprocess replay is NOT implemented here.
    return ModalityResult("spatiotemporal_4d", "classification", chosen_algo, metrics, preds, len(X_tr[0]), verified_independently=False)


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
        y_mu = sum(hist) / k
        denom = sum((i - t_mu) ** 2 for i in range(k)) + 1e-12
        slope = sum((i - t_mu) * (hist[i] - y_mu) for i in range(k)) / denom
        # Damped linear trend (0.7) prevents overshoot on noisy volumes
        pred_t = hist[-1] + 0.7 * slope * horizon
        if not math.isfinite(pred_t):
            raise ValidationError("Non-finite causal 4D forecast prediction")
        preds_trend.append(pred_t)
        preds_naive.append(hist[-1])
        actuals.append(energy[origin + horizon - 1])
    rmse_t = math.sqrt(sum((p - a) ** 2 for p, a in zip(preds_trend, actuals, strict=True)) / len(actuals))
    rmse_n = math.sqrt(sum((p - a) ** 2 for p, a in zip(preds_naive, actuals, strict=True)) / len(actuals))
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
