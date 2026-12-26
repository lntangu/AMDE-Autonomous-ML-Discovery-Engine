"""Phase AI.3: Audio Modality Pipeline (PCM/WAV reading, spectral DFT features, classification, anomaly)."""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Any, Sequence
import wave

from amde_v75.core import ValidationError
from amde_v8.modalities import (
    ModalityResult,
    accuracy,
    l2_normalize,
    macro_f1,
    nearest_centroid_fit,
    nearest_centroid_predict,
)


def read_wav_mono(path: str | Path) -> tuple[list[float], int]:
    """Load 16-bit PCM WAV via stdlib `wave` and mix down to mono in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValidationError(f"Only 16-bit PCM WAV supported, got sample width {sw}")
    raw = struct.unpack(f"<{len(frames) // 2}h", frames)
    mono = [
        sum(raw[i : i + nch]) / (nch * 32768.0)
        for i in range(0, len(raw), nch)
    ]
    return mono, sr


def extract_audio_features(samples: Sequence[float], sample_rate_hz: int, *, n_bands: int = 8) -> list[float]:
    """Extract RMS, zero-crossing rate, spectral centroid, bandwidth, rolloff, and band energies."""
    n = len(samples)
    if n < 8 or sample_rate_hz <= 0:
        raise ValidationError("Audio requires >= 8 samples and sample_rate_hz > 0")
    rms = math.sqrt(sum(float(x) * float(x) for x in samples) / n)
    zc = sum(1 for i in range(1, n) if (samples[i - 1] >= 0.0) != (samples[i] >= 0.0)) / (n - 1)

    # Bounded DFT over up to 256 samples (fast O(N^2) pure-Python, zero NumPy needed)
    m = min(n, 128)
    win = [float(samples[i]) * (0.54 - 0.46 * math.cos(2.0 * math.pi * i / max(1, m - 1))) for i in range(m)]
    half = m // 2
    mags: list[float] = []
    freqs: list[float] = []
    for k in range(half):
        re = 0.0
        im = 0.0
        ang_base = -2.0 * math.pi * k / m
        for t in range(m):
            a = ang_base * t
            re += win[t] * math.cos(a)
            im += win[t] * math.sin(a)
        mags.append(math.sqrt(re * re + im * im))
        freqs.append(k * sample_rate_hz / m)

    mag_sum = sum(mags) + 1e-12
    centroid = sum(f * mg for f, mg in zip(freqs, mags, strict=True)) / mag_sum
    bandwidth = math.sqrt(sum(((f - centroid) ** 2) * mg for f, mg in zip(freqs, mags, strict=True)) / mag_sum)
    cum = 0.0
    rolloff = freqs[-1]
    for f, mg in zip(freqs, mags, strict=True):
        cum += mg
        if cum >= 0.85 * mag_sum:
            rolloff = f
            break

    band_size = max(1, half // n_bands)
    bands = [
        math.log1p(sum(mags[b * band_size : (b + 1) * band_size]) / max(1, band_size))
        for b in range(n_bands)
    ]
    nyq = sample_rate_hz / 2.0
    return l2_normalize([rms, zc, centroid / nyq, bandwidth / nyq, rolloff / nyq] + bands)


def classify_audio(
    train_clips: Sequence[Sequence[float]],
    train_labels: Sequence[Any],
    test_clips: Sequence[Sequence[float]],
    *,
    sample_rate_hz: int,
    test_labels: Sequence[Any] | None = None,
) -> ModalityResult:
    X_tr = [extract_audio_features(c, sample_rate_hz) for c in train_clips]
    X_te = [extract_audio_features(c, sample_rate_hz) for c in test_clips]
    centroids = nearest_centroid_fit(X_tr, train_labels)
    preds = nearest_centroid_predict(X_te, centroids)
    metrics: dict[str, Any] = {"n_train": len(train_clips), "n_test": len(test_clips), "sample_rate_hz": sample_rate_hz}
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("audio", "classification", "amde.v8.audio_spectral_centroid", metrics, preds, len(X_tr[0]))


__all__ = ["classify_audio", "extract_audio_features", "read_wav_mono"]
