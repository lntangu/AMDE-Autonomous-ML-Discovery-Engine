"""Phase AI.2: 2D Image Modality Pipeline (grid/optional-PIL ingestion, histograms, Sobel edges, classification, anomaly)."""

from __future__ import annotations

import errno
import math
import os
import stat
import warnings
from pathlib import Path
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


_SAFE_IMAGE_FORMATS: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "BMP")
_MAX_IMAGE_FILE_BYTES = 64 * 1024 * 1024


def load_image_rgb_safe(
    path: str | Path,
    *,
    max_pixels: int = 16_000_000,
    allowed_formats: Sequence[str] = _SAFE_IMAGE_FORMATS,
    resize: tuple[int, int] | None = None,
    max_bytes: int = _MAX_IMAGE_FILE_BYTES,
) -> list[list[list[float]]]:
    """Safely load an RGB image via lazy Pillow with symlink, format, and pixel-bomb guards.

    Enforces:
    - Rejects symlinks and non-regular files via `lstat` + `O_NOFOLLOW` + `fstat`.
    - Restricts Pillow decoders to a strict allowlist subset of `("PNG", "JPEG", "WEBP", "BMP")`,
      blocking EPS/TIFF/PDF decoders at plugin dispatch time.
    - Rejects oversized images (`width * height > max_pixels`) and decompression bombs before decode.
    - Never imports or invokes `PIL.ImageMath` or `PIL.ImageCms`.
    """
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 1 or max_pixels > 128_000_000:
        raise ValidationError(f"max_pixels must be an integer in [1, 128_000_000], got {max_pixels!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1 or max_bytes > 256 * 1024 * 1024:
        raise ValidationError(f"max_bytes must be an integer in [1, 268_435_456], got {max_bytes!r}")
    if isinstance(allowed_formats, (str, bytes)) or not allowed_formats:
        raise ValidationError("allowed_formats must be a non-empty sequence of allowed format names")
    norm_formats: list[str] = []
    for fmt in allowed_formats:
        if not isinstance(fmt, str):
            raise ValidationError(f"Invalid image format entry: {fmt!r}")
        up = fmt.strip().upper()
        if up not in _SAFE_IMAGE_FORMATS:
            raise ValidationError(f"Image format {fmt!r} is disallowed; permitted formats: {_SAFE_IMAGE_FORMATS}")
        if up not in norm_formats:
            norm_formats.append(up)
    if resize is not None:
        if (
            not isinstance(resize, tuple)
            or len(resize) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 or d > 2048 for d in resize)
            or resize[0] * resize[1] > 1_048_576
        ):
            raise ValidationError(f"Invalid resize target {resize!r}; expected (w, h) ints in [1, 2048] with area <= 1M")

    p = Path(path)
    try:
        lst = os.lstat(p)
    except OSError as exc:
        raise ValidationError(f"Unable to stat image path {p}: {exc}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValidationError(f"Symlink rejected at image path: {p}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValidationError(f"Non-regular file rejected at image path: {p}")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ELOOP:
            raise ValidationError(f"Symlink rejected at image path: {p}") from exc
        raise ValidationError(f"Unable to open image path {p}: {exc}") from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValidationError(f"Non-regular file rejected at image path: {p}")
        if fst.st_size > max_bytes:
            raise ValidationError(f"Image file exceeds {max_bytes} byte cap: {p}")
        fh = os.fdopen(fd, "rb")
        fd = -1
    except Exception:
        if fd >= 0:
            os.close(fd)
        raise

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        fh.close()
        raise ValidationError("Pillow (PIL) is required to load image files") from exc

    fmt_tuple = tuple(norm_formats)
    fmt_set = set(fmt_tuple)
    with fh:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(fh, formats=list(fmt_tuple)) as img:
                    actual_fmt = (img.format or "").upper()
                    if actual_fmt not in fmt_set:
                        raise ValidationError(f"Disallowed or unrecognized image format {img.format!r}; allowed={fmt_tuple}")
                    w, h = int(img.width), int(img.height)
                    if w <= 0 or h <= 0:
                        raise ValidationError(f"Invalid image dimensions: {w}x{h}")
                    if w * h > max_pixels:
                        raise ValidationError(f"Image exceeds max_pixels cap ({w * h} > {max_pixels}): {w}x{h}")
                    rgb = img.convert("RGB")
                    if resize is not None:
                        rgb = rgb.resize(resize)
                    rw, rh = rgb.size
                    px = rgb.load()
                    return [[[float(px[x, y][c]) for c in range(3)] for x in range(rw)] for y in range(rh)]
        except ValidationError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValidationError(f"Image rejected by decompression-bomb guard: {exc}") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValidationError(f"Image rejected (disallowed format or corrupt data): {exc}") from exc


__all__ = ["classify_images", "detect_image_anomalies", "extract_image_features", "load_image_rgb_safe"]
