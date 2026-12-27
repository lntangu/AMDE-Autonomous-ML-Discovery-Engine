"""Phase AI.2: 2D Image Modality Pipeline (grid/optional-PIL ingestion, histograms, Sobel edges, classification, anomaly)."""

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


def extract_image_features(image_hwc: Sequence[Sequence[Sequence[float]]], *, hist_bins: int = 8) -> list[float]:
    """Extract deterministic luminance histogram, Sobel edge energy, and spatial quadrant means."""
    if isinstance(hist_bins, bool) or not isinstance(hist_bins, int) or hist_bins < 1:
        raise ValidationError("hist_bins must be an integer >= 1")
    h = len(image_hwc)
    if h == 0 or not image_hwc[0]:
        raise ValidationError("Empty 2D image")
    w = len(image_hwc[0])
    if not image_hwc[0][0]:
        raise ValidationError("Empty pixel channel list")
    c = len(image_hwc[0][0])
    if c not in (1, 3, 4):
        raise ValidationError(f"Unsupported channel count {c}; expected 1, 3, or 4")

    gray = [[0.0] * w for _ in range(h)]
    ch_sums = [0.0] * c
    lums: list[float] = []
    max_val = 0.0
    for y in range(h):
        if len(image_hwc[y]) != w:
            raise ValidationError(f"Ragged 2D image row at y={y}; expected width {w}")
        for x in range(w):
            px = image_hwc[y][x]
            if len(px) != c:
                raise ValidationError(f"Inconsistent channel count at ({y},{x}); expected {c}")
            for ch in range(c):
                val = float(px[ch])
                if not math.isfinite(val):
                    raise ValidationError(f"Non-finite pixel value at ({y},{x},{ch})")
                ch_sums[ch] += val
                if val > max_val:
                    max_val = val
            lum = float(px[0]) if c == 1 else (0.299 * float(px[0]) + 0.587 * float(px[1]) + 0.114 * float(px[2]))
            gray[y][x] = lum
            lums.append(lum)
    scale = 255.0 if max_val > 1.0 else 1.0
    hist = [0.0] * hist_bins
    for lum in lums:
        norm_lum = lum / scale
        b = int(max(0.0, min(0.9999, norm_lum)) * hist_bins)
        hist[b] += 1.0

    total_px = float(h * w)
    ch_means = [s / total_px for s in ch_sums]
    hist_norm = [v / total_px for v in hist]

    # Sobel edge magnitude statistics
    gx_sum = 0.0
    gy_sum = 0.0
    edge_cnt = 0
    for y in range(1, max(1, h - 1)):
        for x in range(1, max(1, w - 1)):
            gx = (
                -gray[y - 1][x - 1] + gray[y - 1][x + 1]
                - 2.0 * gray[y][x - 1] + 2.0 * gray[y][x + 1]
                - gray[y + 1][x - 1] + gray[y + 1][x + 1]
            )
            gy = (
                -gray[y - 1][x - 1] - 2.0 * gray[y - 1][x] - gray[y - 1][x + 1]
                + gray[y + 1][x - 1] + 2.0 * gray[y + 1][x] + gray[y + 1][x + 1]
            )
            gx_sum += abs(gx)
            gy_sum += abs(gy)
            edge_cnt += 1
    sobel_x = gx_sum / max(1, edge_cnt)
    sobel_y = gy_sum / max(1, edge_cnt)

    # 2x2 spatial quadrant luminance means (preserves coarse spatial layout!)
    my, mx = max(1, h // 2), max(1, w // 2)
    quads: list[float] = []
    for y0, y1 in ((0, my), (my, h)):
        for x0, x1 in ((0, mx), (mx, w)):
            vals = [gray[y][x] for y in range(y0, y1) for x in range(x0, x1)]
            quads.append(sum(vals) / max(1, len(vals)))

    return l2_normalize(hist_norm + ch_means[:3] + [sobel_x, sobel_y] + quads)


def classify_images(
    train_images: Sequence[Sequence[Sequence[Sequence[float]]]],
    train_labels: Sequence[Any],
    test_images: Sequence[Sequence[Sequence[Sequence[float]]]],
    test_labels: Sequence[Any] | None = None,
) -> ModalityResult:
    if not train_images or len(train_images) != len(train_labels):
        raise ValidationError("classify_images requires non-empty equal-length train_images and train_labels")
    X_tr = [extract_image_features(im) for im in train_images]
    X_te = [extract_image_features(im) for im in test_images]
    centroids = nearest_centroid_fit(X_tr, train_labels)
    preds = nearest_centroid_predict(X_te, centroids)
    metrics: dict[str, Any] = {"n_train": len(train_images), "n_test": len(test_images)}
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("image_2d", "classification", "amde.v8.image_sobel_hist_centroid", metrics, preds, len(X_tr[0]))


def detect_image_anomalies(
    ref_images: Sequence[Sequence[Sequence[Sequence[float]]]],
    cand_images: Sequence[Sequence[Sequence[Sequence[float]]]],
) -> ModalityResult:
    if not ref_images:
        raise ValidationError("detect_image_anomalies requires non-empty ref_images")
    X_ref = [extract_image_features(im) for im in ref_images]
    dim = len(X_ref[0])
    mean_v = [sum(v[j] for v in X_ref) / len(X_ref) for j in range(dim)]
    scores = [
        round(math.sqrt(sum((fv[j] - mean_v[j]) ** 2 for j in range(dim))), 6)
        for fv in (extract_image_features(im) for im in cand_images)
    ]
    return ModalityResult("image_2d", "anomaly_detection", "amde.v8.image_l2_anomaly", {"max_score": max(scores, default=0.0)}, scores, dim)


__all__ = ["classify_images", "detect_image_anomalies", "extract_image_features"]
