"""Phase AI.7: 3D Spatial Modality Pipeline (point clouds, voxels, geometric descriptors, classification, anomaly)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import (
    ModalityResult,
    accuracy,
    l2_normalize,
    macro_f1,
    nearest_centroid_fit,
    nearest_centroid_predict,
)


def extract_point_cloud_features(
    points_xyz: Sequence[Sequence[float]],
    *,
    units: str = "meters",
    coordinate_frame: str = "world",
) -> list[float]:
    """Compute centroid-normalized bounding-box aspect ratios, radial stats & covariance shape descriptors."""
    if len(points_xyz) < 3:
        raise ValidationError("Point cloud requires >= 3 points")
    if not units or not coordinate_frame:
        raise ValidationError("3D point cloud requires explicit units and coordinate_frame")
    n = len(points_xyz)
    if any(len(p) < 3 or any(not math.isfinite(float(p[c])) for c in range(3)) for p in points_xyz):
        raise ValidationError("Each 3D point must contain 3 finite (x, y, z) coordinates")
    cx = sum(float(p[0]) for p in points_xyz) / n
    cy = sum(float(p[1]) for p in points_xyz) / n
    cz = sum(float(p[2]) for p in points_xyz) / n
    centered = [(float(p[0]) - cx, float(p[1]) - cy, float(p[2]) - cz) for p in points_xyz]

    var_x = sum(p[0] ** 2 for p in centered) / n
    var_y = sum(p[1] ** 2 for p in centered) / n
    var_z = sum(p[2] ** 2 for p in centered) / n
    ext_x = max(p[0] for p in centered) - min(p[0] for p in centered)
    ext_y = max(p[1] for p in centered) - min(p[1] for p in centered)
    ext_z = max(p[2] for p in centered) - min(p[2] for p in centered)

    radii = [math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2) for p in centered]
    r_mean = sum(radii) / n
    r_std = math.sqrt(sum((r - r_mean) ** 2 for r in radii) / n)

    # Sorted axis variances approximate PCA linearity/planarity/sphericity proxies
    eigs = sorted((var_x, var_y, var_z), reverse=True)
    e_sum = sum(eigs) + 1e-12
    linearity = (eigs[0] - eigs[1]) / e_sum
    planarity = (eigs[1] - eigs[2]) / e_sum
    sphericity = eigs[2] / e_sum

    exts = sorted((ext_x, ext_y, ext_z), reverse=True)
    ext_scale = exts[0] + 1e-12
    return l2_normalize([
        linearity,
        planarity,
        sphericity,
        exts[1] / ext_scale,
        exts[2] / ext_scale,
        r_std / (r_mean + 1e-12),
        ext_x,
        ext_y,
        ext_z,
    ])


def extract_voxel_features(voxels_dhw: Sequence[Sequence[Sequence[float]]], *, threshold: float = 0.0) -> list[float]:
    d = len(voxels_dhw)
    if d == 0 or not voxels_dhw[0] or not voxels_dhw[0][0]:
        raise ValidationError("Empty 3D voxel volume")
    h, w = len(voxels_dhw[0]), len(voxels_dhw[0][0])
    for z, plane in enumerate(voxels_dhw):
        if len(plane) != h or any(len(row) != w for row in plane):
            raise ValidationError(f"Inconsistent 3D voxel slice shape at z={z}; expected ({h}, {w})")
    occ = 0
    total_val = 0.0
    max_val = -math.inf
    z_prof = [0.0] * d
    for z in range(d):
        s_z = 0.0
        for y in range(h):
            for x in range(w):
                val = float(voxels_dhw[z][y][x])
                s_z += val
                total_val += val
                if val > threshold:
                    occ += 1
                if val > max_val:
                    max_val = val
        z_prof[z] = s_z / (h * w)
    total = d * h * w
    return l2_normalize([occ / total, total_val / total, max_val] + z_prof[:8])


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
    if any(len(p) < 3 or any(not math.isfinite(float(p[c])) for c in range(3)) for p in points_xyz):
        raise ValidationError("Each 3D point must contain 3 finite (x, y, z) coordinates")
    scores: list[float] = []
    for i in range(n):
        dists = sorted(
            math.sqrt(sum((float(points_xyz[i][c]) - float(points_xyz[j][c])) ** 2 for c in range(3)))
            for j in range(n)
            if j != i
        )
        scores.append(round(sum(dists[:k]) / k, 6))
    return ModalityResult("spatial_3d", "anomaly_detection", "amde.v8.spatial3d_knn_outlier", {"max_score": max(scores)}, scores, 3)


__all__ = [
    "classify_point_clouds",
    "detect_point_cloud_outliers",
    "extract_point_cloud_features",
    "extract_voxel_features",
]
