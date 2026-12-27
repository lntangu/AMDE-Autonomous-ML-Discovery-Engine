"""Phase AI.7: 3D Spatial Modality Pipeline (point clouds, voxels, geometric descriptors, classification, anomaly)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import (
    ModalityResult,
    _scaled_mean,
    accuracy,
    l2_normalize,
    macro_f1,
    nearest_centroid_fit,
    nearest_centroid_predict,
    require_finite_real,
)


def extract_point_cloud_features(
    points_xyz: Sequence[Sequence[float]],
    *,
    units: str = "meters",
    coordinate_frame: str = "world",
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> list[float]:
    """Compute centroid-normalized bounding-box aspect ratios, radial stats & covariance shape descriptors."""
    if len(points_xyz) < 3:
        raise ValidationError("Point cloud requires >= 3 points")
    if not units or not coordinate_frame:
        raise ValidationError("3D point cloud requires explicit units and coordinate_frame")
    if len(spacing) != 3:
        raise ValidationError(f"spacing must have length 3, got {spacing!r}")
    sx, sy, sz = (require_finite_real(v, "spacing", positive=True) for v in spacing)
    n = len(points_xyz)
    pts_scaled: list[tuple[float, float, float]] = []
    for p in points_xyz:
        if len(p) < 3:
            raise ValidationError("Each 3D point must contain 3 finite (x, y, z) coordinates")
        pts_scaled.append((
            require_finite_real(p[0], "point.x") * sx,
            require_finite_real(p[1], "point.y") * sy,
            require_finite_real(p[2], "point.z") * sz,
        ))
    if any(not math.isfinite(c) for p in pts_scaled for c in p):
        raise ValidationError("Scaled 3D point coordinates overflowed float64 range")
    cx = _scaled_mean([p[0] for p in pts_scaled])
    cy = _scaled_mean([p[1] for p in pts_scaled])
    cz = _scaled_mean([p[2] for p in pts_scaled])
    centered = [(p[0] - cx, p[1] - cy, p[2] - cz) for p in pts_scaled]
    if any(not math.isfinite(c) for p in centered for c in p):
        raise ValidationError("Centered 3D point coordinates overflowed float64 range")

    max_c = max((abs(c) for p in centered for c in p), default=0.0)
    c_scale = max_c if max_c > 0.0 else 1.0
    var_x = sum((p[0] / c_scale) ** 2 for p in centered) / n
    var_y = sum((p[1] / c_scale) ** 2 for p in centered) / n
    var_z = sum((p[2] / c_scale) ** 2 for p in centered) / n
    ext_x = max(p[0] for p in centered) - min(p[0] for p in centered)
    ext_y = max(p[1] for p in centered) - min(p[1] for p in centered)
    ext_z = max(p[2] for p in centered) - min(p[2] for p in centered)
    if not (math.isfinite(ext_x) and math.isfinite(ext_y) and math.isfinite(ext_z)):
        raise ValidationError("3D point-cloud extents overflowed float64 range")

    # Compute radii in c_scale-normalized space (immune to 1.5e308 hypot overflow & 1e-200 underflow).
    radii_s = [math.hypot(p[0] / c_scale, p[1] / c_scale, p[2] / c_scale) for p in centered]
    r_mean_s = _scaled_mean(radii_s)
    r_max_s = max(abs(r - r_mean_s) for r in radii_s)
    r_std_s = 0.0 if r_max_s == 0.0 else r_max_s * math.sqrt(sum(((r - r_mean_s) / r_max_s) ** 2 for r in radii_s) / n)
    r_cv = 0.0 if r_mean_s == 0.0 else r_std_s / r_mean_s

    # Sorted axis variances approximate PCA linearity/planarity/sphericity proxies
    eigs = sorted((var_x, var_y, var_z), reverse=True)
    e_sum = sum(eigs)
    if e_sum == 0.0:
        linearity = planarity = sphericity = 0.0
    else:
        linearity = (eigs[0] - eigs[1]) / e_sum
        planarity = (eigs[1] - eigs[2]) / e_sum
        sphericity = eigs[2] / e_sum

    exts = sorted((ext_x, ext_y, ext_z), reverse=True)
    ext_ratio_1 = 0.0 if exts[0] == 0.0 else exts[1] / exts[0]
    ext_ratio_2 = 0.0 if exts[0] == 0.0 else exts[2] / exts[0]
    return l2_normalize([
        linearity,
        planarity,
        sphericity,
        ext_ratio_1,
        ext_ratio_2,
        r_cv,
        ext_x,
        ext_y,
        ext_z,
    ])


def extract_voxel_features(voxels_dhw: Sequence[Sequence[Sequence[float]]], *, threshold: float = 0.0) -> list[float]:
    thr = require_finite_real(threshold, "threshold")
    d = len(voxels_dhw)
    if d == 0 or not voxels_dhw[0] or not voxels_dhw[0][0]:
        raise ValidationError("Empty 3D voxel volume")
    h, w = len(voxels_dhw[0]), len(voxels_dhw[0][0])
    for z, plane in enumerate(voxels_dhw):
        if len(plane) != h or any(len(row) != w for row in plane):
            raise ValidationError(f"Inconsistent 3D voxel slice shape at z={z}; expected ({h}, {w})")
    occ = 0
    max_val = -math.inf
    z_prof = [0.0] * d
    t_scale = 0.0
    t_sval = 0.0
    for z in range(d):
        z_scale = 0.0
        z_sval = 0.0
        for y in range(h):
            for x in range(w):
                val = require_finite_real(voxels_dhw[z][y][x], f"voxel({z},{y},{x})")
                av = abs(val)
                if av > z_scale:
                    z_sval = z_sval * (z_scale / av if z_scale > 0.0 else 0.0)
                    z_scale = av
                if z_scale > 0.0:
                    z_sval += val / z_scale
                if av > t_scale:
                    t_sval = t_sval * (t_scale / av if t_scale > 0.0 else 0.0)
                    t_scale = av
                if t_scale > 0.0:
                    t_sval += val / t_scale
                if val > thr:
                    occ += 1
                if val > max_val:
                    max_val = val
        z_prof[z] = 0.0 if z_scale == 0.0 else z_scale * (z_sval / (h * w))
    total = d * h * w
    mean_val = 0.0 if t_scale == 0.0 else t_scale * (t_sval / total)
    return l2_normalize([occ / total, mean_val, max_val] + z_prof[:8])


def classify_point_clouds(
    train_clouds: Sequence[Sequence[Sequence[float]]],
    train_labels: Sequence[Any],
    test_clouds: Sequence[Sequence[Sequence[float]]],
    test_labels: Sequence[Any] | None = None,
) -> ModalityResult:
    if not train_clouds or len(train_clouds) != len(train_labels):
        raise ValidationError("classify_point_clouds requires non-empty equal-length train_clouds and train_labels")
    X_tr = [extract_point_cloud_features(pc) for pc in train_clouds]
    X_te = [extract_point_cloud_features(pc) for pc in test_clouds]
    centroids = nearest_centroid_fit(X_tr, train_labels)
    preds = nearest_centroid_predict(X_te, centroids)
    metrics: dict[str, Any] = {"n_train": len(train_clouds), "n_test": len(test_clouds)}
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("spatial_3d", "classification", "amde.v8.spatial3d_geom_centroid", metrics, preds, len(X_tr[0]))


def detect_point_cloud_outliers(points_xyz: Sequence[Sequence[float]], *, k: int = 3) -> ModalityResult:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValidationError("k must be an integer >= 1")
    n = len(points_xyz)
    if n <= k:
        raise ValidationError(f"Need > k ({k}) points for kNN outlier scoring")
    pts_clean = [
        (
            require_finite_real(p[0], "point[0]"),
            require_finite_real(p[1], "point[1]"),
            require_finite_real(p[2], "point[2]"),
        )
        for p in points_xyz
        if len(p) >= 3
    ]
    if len(pts_clean) != n:
        raise ValidationError("Each 3D point must contain 3 finite (x, y, z) coordinates")
    scores: list[float] = []
    for i in range(n):
        pi = pts_clean[i]
        dists: list[float] = []
        for j in range(n):
            if j == i:
                continue
            pj = pts_clean[j]
            dx, dy, dz = pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                raise ValidationError("3D kNN distance difference overflowed float64 range")
            dist = math.hypot(dx, dy, dz)
            if not math.isfinite(dist):
                raise ValidationError("3D kNN Euclidean distance overflowed float64 range")
            dists.append(dist)
        dists.sort()
        kd = dists[:k]
        m_d = max(kd)
        scores.append(round(0.0 if m_d == 0.0 else m_d * (sum(d / m_d for d in kd) / k), 6))
    return ModalityResult("spatial_3d", "anomaly_detection", "amde.v8.spatial3d_knn_outlier", {"max_score": max(scores)}, scores, 3)


def regress_point_clouds(
    train_clouds: Sequence[Sequence[Sequence[float]]],
    train_targets: Sequence[float],
    test_clouds: Sequence[Sequence[Sequence[float]]],
    *,
    test_targets: Sequence[float] | None = None,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    l2: float = 1.0,
) -> ModalityResult:
    """Supervised 3D point-cloud regression using Ridge over geometric descriptors vs mean baseline."""
    if not train_clouds or len(train_clouds) != len(train_targets):
        raise ValidationError("regress_point_clouds requires non-empty equal-length train_clouds and train_targets")
    if test_targets is not None and len(test_targets) != len(test_clouds):
        raise ValidationError("test_targets length must match test_clouds length")
    l2_f = require_finite_real(l2, "l2", non_negative=True)
    y_tr = [require_finite_real(y, "train_target") for y in train_targets]
    if len(spacing) != 3:
        raise ValidationError(f"spacing must have length 3, got {spacing!r}")
    sp_val = [require_finite_real(v, "spacing", positive=True) for v in spacing]
    X_tr = [extract_point_cloud_features(pc, spacing=sp_val) for pc in train_clouds]
    X_te = [extract_point_cloud_features(pc, spacing=sp_val) for pc in test_clouds]
    mean_y = sum(y_tr) / len(y_tr)
    algo = "amde.v8.spatial3d_mean"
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
                raise ValidationError("3D point-cloud regression produced non-finite predictions")
            preds = pred_arr.tolist()
            algo = "amde.v8.spatial3d_geom_ridge"
    else:
        preds = [mean_y for _ in X_te]
    metrics: dict[str, Any] = {"n_train": len(X_tr), "n_test": len(X_te), "spacing": sp_val}
    if numpy_fallback:
        metrics["numpy_fallback"] = True
    if test_targets is not None and X_te:
        yt = [require_finite_real(y, "test_target") for y in test_targets]
        rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, yt, strict=True)) / len(yt))
        base_rmse = math.sqrt(sum((mean_y - y) ** 2 for y in yt) / len(yt))
        metrics.update({"rmse": round(rmse, 6), "baseline_mean_rmse": round(base_rmse, 6)})
    return ModalityResult("spatial_3d", "regression", algo, metrics, preds, len(X_tr[0]))


__all__ = [
    "classify_point_clouds",
    "detect_point_cloud_outliers",
    "extract_point_cloud_features",
    "extract_voxel_features",
    "regress_point_clouds",
]
