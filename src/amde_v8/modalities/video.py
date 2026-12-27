"""Phase AI.4: Video Modality Pipeline (temporal frame-sequence features, motion energy, event detection, classification)."""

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
from amde_v8.modalities.image_2d import extract_image_features


def extract_video_features(
    frames_thwc: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    fps: float,
    sample_step: int = 1,
) -> tuple[list[float], list[float]]:
    """Extract temporal motion-difference trajectory + mean/std spatial dynamics (NOT unordered images!)."""
    if len(frames_thwc) < 2 or isinstance(fps, bool) or not math.isfinite(float(fps)) or float(fps) <= 0 or isinstance(sample_step, bool) or sample_step < 1:
        raise ValidationError("Video requires >= 2 frames, finite fps > 0, and sample_step >= 1")
    sampled = list(frames_thwc[::sample_step])
    if len(sampled) < 2:
        sampled = [frames_thwc[0], frames_thwc[-1]]
    frame_feats = [extract_image_features(fr) for fr in sampled]
    dim = len(frame_feats[0])
    mean_f = [sum(f[j] for f in frame_feats) / len(frame_feats) for j in range(dim)]
    std_f = [math.sqrt(sum((f[j] - mean_f[j]) ** 2 for f in frame_feats) / len(frame_feats)) for j in range(dim)]

    # Signed temporal directional delta (first half minus second half captures temporal order!)
    mid = len(frame_feats) // 2
    first_h = [sum(f[j] for f in frame_feats[:mid]) / max(1, mid) for j in range(dim)]
    second_h = [sum(f[j] for f in frame_feats[mid:]) / max(1, len(frame_feats) - mid) for j in range(dim)]
    dir_delta = [second_h[j] - first_h[j] for j in range(dim)]

    # Inter-frame pixel motion energy curve
    motion_curve: list[float] = []
    for t in range(1, len(sampled)):
        prev_f, cur_f = sampled[t - 1], sampled[t]
        h, w = len(cur_f), len(cur_f[0])
        c = len(cur_f[0][0])
        if len(prev_f) != h or len(prev_f[0]) != w or len(prev_f[0][0]) != c:
            raise ValidationError(f"Mismatched video frame shape at sampled index {t}")
        diff = 0.0
        for y in range(h):
            for x in range(w):
                for ch in range(c):
                    diff += abs(float(cur_f[y][x][ch]) - float(prev_f[y][x][ch]))
        motion_curve.append(diff / max(1, h * w * c))

    m_mean = sum(motion_curve) / len(motion_curve)
    m_max = max(motion_curve)
    m_peak_pos = motion_curve.index(m_max) / max(1, len(motion_curve) - 1) if len(motion_curve) > 1 else 0.0
    combined = l2_normalize(mean_f + std_f + dir_delta + [m_mean, m_max, m_peak_pos, len(frames_thwc) / fps])
    return combined, motion_curve


def detect_video_events(
    frames_thwc: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    fps: float,
    z_threshold: float = 1.5,
) -> ModalityResult:
    if isinstance(z_threshold, bool) or not math.isfinite(float(z_threshold)) or float(z_threshold) <= 0:
        raise ValidationError("z_threshold must be finite and > 0")
    _, motion = extract_video_features(frames_thwc, fps=fps)
    mu = sum(motion) / len(motion)
    sd = math.sqrt(sum((m - mu) ** 2 for m in motion) / len(motion))
    events = [i + 1 for i, m in enumerate(motion) if sd > 1e-12 and (m - mu) / sd >= z_threshold]
    return ModalityResult(
        "video",
        "event_detection",
        "amde.v8.video_motion_burst",
        {"event_count": len(events), "mean_motion": round(mu, 6), "max_motion": round(max(motion), 6)},
        events,
        len(motion),
    )


def classify_videos(
    train_videos: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    train_labels: Sequence[Any],
    test_videos: Sequence[Sequence[Sequence[Sequence[Sequence[float]]]]],
    *,
    fps: float,
    test_labels: Sequence[Any] | None = None,
) -> ModalityResult:
    if not train_videos or len(train_videos) != len(train_labels):
        raise ValidationError("classify_videos requires non-empty equal-length train_videos and train_labels")
    X_tr = [extract_video_features(v, fps=fps)[0] for v in train_videos]
    X_te = [extract_video_features(v, fps=fps)[0] for v in test_videos]
    centroids = nearest_centroid_fit(X_tr, train_labels)
    preds = nearest_centroid_predict(X_te, centroids)
    metrics: dict[str, Any] = {"n_train": len(train_videos), "n_test": len(test_videos), "fps": fps}
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("video", "classification", "amde.v8.video_spatiotemporal_centroid", metrics, preds, len(X_tr[0]))


__all__ = ["classify_videos", "detect_video_events", "extract_video_features"]
