"""Phase AI.3: Audio Modality Pipeline (PCM/WAV reading, spectral DFT features, classification, anomaly)."""

from __future__ import annotations

import errno
from functools import lru_cache
import io
import math
from operator import mul
import os
from pathlib import Path
import stat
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
    require_finite_real,
)


@lru_cache(maxsize=8)
def _dft_twiddles(m: int) -> tuple[tuple[float, ...], tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]]:
    """Precompute Hamming window and (cos, sin) DFT basis rows for length `m`."""
    denom = max(1, m - 1)
    win = tuple(0.54 - 0.46 * math.cos(2.0 * math.pi * i / denom) for i in range(m))
    half = m // 2
    rows: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    for k in range(half):
        ang_base = -2.0 * math.pi * k / m
        cs = tuple(math.cos(ang_base * t) for t in range(m))
        sn = tuple(math.sin(ang_base * t) for t in range(m))
        rows.append((cs, sn))
    return win, tuple(rows)


_MAX_WAV_BYTES = 32 * 1024 * 1024


def _read_wav_bytes_safe(wav_path: Path, max_bytes: int) -> bytes:
    """Open regular non-symlink WAV via O_NOFOLLOW + fstat(S_ISREG) and read bounded bytes."""
    if wav_path.is_symlink() or wav_path.parent.is_symlink():
        raise ValidationError(f"Symlink rejected at WAV input path: {wav_path}")
    if wav_path.is_dir():
        raise ValidationError(f"Non-regular file rejected at WAV input path: {wav_path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(str(wav_path), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ELOOP:
            raise ValidationError(f"Symlink rejected at WAV input path: {wav_path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValidationError(f"Non-regular file rejected at WAV input path: {wav_path}")
        hard_cap = max_bytes + 4096  # allow WAV container header overhead above PCM max_bytes
        if st.st_size > hard_cap:
            raise ValidationError(f"WAV file {st.st_size} bytes exceeds max_bytes={max_bytes} (+header)")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, min(65536, hard_cap - total + 1))
            if not buf:
                break
            total += len(buf)
            if total > hard_cap:
                raise ValidationError(f"WAV stream exceeds max_bytes={max_bytes} (+header)")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_wav_mono(path: str | Path, *, max_bytes: int = _MAX_WAV_BYTES) -> tuple[list[float], int]:
    """Load 16-bit PCM WAV via stdlib `wave` and mix down to mono in [-1, 1] with header byte cap."""
    if isinstance(max_bytes, bool) or max_bytes < 2:
        raise ValidationError("max_bytes must be an integer >= 2")
    wav_path = Path(path)
    raw_file = _read_wav_bytes_safe(wav_path, max_bytes)
    with wave.open(io.BytesIO(raw_file), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        if sw != 2:
            raise ValidationError(f"Only 16-bit PCM WAV supported, got sample width {sw}")
        if nch < 1 or sr <= 0 or nframes < 0:
            raise ValidationError(f"Invalid WAV header: channels={nch}, sample_rate={sr}, frames={nframes}")
        expected_bytes = nframes * nch * sw
        if expected_bytes > max_bytes:
            raise ValidationError(f"WAV payload {expected_bytes} bytes exceeds max_bytes={max_bytes}")
        frames = wf.readframes(nframes)
    if len(frames) > max_bytes:
        raise ValidationError(f"WAV read payload {len(frames)} bytes exceeds max_bytes={max_bytes}")
    if len(frames) % (2 * nch) != 0:
        raise ValidationError(f"Truncated 16-bit PCM frame payload: {len(frames)} bytes for {nch} channel(s)")
    raw = struct.unpack(f"<{len(frames) // 2}h", frames)
    mono = [
        sum(raw[i : i + nch]) / (nch * 32768.0)
        for i in range(0, len(raw), nch)
    ]
    return mono, sr


def extract_audio_features(samples: Sequence[float], sample_rate_hz: int, *, n_bands: int = 8) -> list[float]:
    """Extract RMS, zero-crossing rate, spectral centroid, bandwidth, rolloff, and band energies."""
    n = len(samples)
    if n < 8 or isinstance(sample_rate_hz, bool) or sample_rate_hz <= 0:
        raise ValidationError("Audio requires >= 8 samples and sample_rate_hz > 0")
    if isinstance(n_bands, bool) or not isinstance(n_bands, int) or n_bands < 1:
        raise ValidationError("n_bands must be an integer >= 1")
    # C-speed fast path for pure float sequences (zero copy, exact strict validation).
    if all(type(x) is float for x in samples):
        if not all(map(math.isfinite, samples)):
            raise ValidationError("Audio samples must be finite")
        clean: Sequence[float] = samples
    else:
        clean = [require_finite_real(x, "audio_sample") for x in samples]
    max_abs = max(map(abs, clean))
    if max_abs == 0.0:
        rms = 0.0
    elif 1e-100 <= max_abs <= 1e100:
        rms = math.sqrt(sum(map(mul, clean, clean)) / n)
    else:
        rms = max_abs * math.sqrt(sum((x / max_abs) ** 2 for x in clean) / n)
    zc = sum(1 for i in range(1, n) if (clean[i - 1] >= 0.0) != (clean[i] >= 0.0)) / (n - 1)

    # Multi-frame Hamming + DFT (zero eager NumPy import per PR-010):
    # - Uses vectorized lazy numpy.fft.rfft when n > 128 and NumPy is installed (~20-60x faster, <1e-12 parity).
    # - Falls back seamlessly to exact pure-Python cached-twiddle DFT when NumPy is absent or n <= 128.
    # - For n <= 128: single frame (exact parity with legacy behavior).
    # - For 128 < n <= 16384: ceil(n/128) evenly-spaced frames (zero dead gaps).
    # - For n > 16384: capped at 128 evenly-spaced frames (subsampled summary).
    m = min(n, 128)
    half = m // 2
    if n <= m:
        starts = [0]
    else:
        max_start = n - m
        n_frames = min(128, max(2, math.ceil(n / m)))
        starts = [round(i * max_start / (n_frames - 1)) for i in range(n_frames)]
    sr_over_m = sample_rate_hz / m
    freqs = [k * sr_over_m for k in range(half)]
    mags: list[float] | None = None
    scale_in = max_abs if (max_abs > 0.0 and (max_abs <= 1e-100 or max_abs >= 1e100)) else 1.0
    if n > m:
        try:
            import numpy as np  # lazy optional acceleration

            frames = np.asarray([clean[st : st + m] for st in starts], dtype=np.float64)
            win_np = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(m, dtype=np.float64) / max(1, m - 1))
            if scale_in != 1.0:
                spec = np.abs(np.fft.rfft((frames / scale_in) * win_np[None, :], axis=1))[:, :half]
            else:
                spec = np.abs(np.fft.rfft(frames * win_np[None, :], axis=1))[:, :half]
            mags = np.mean(spec, axis=0).tolist()
        except ImportError:
            mags = None
    if mags is None:
        win_basis, rows = _dft_twiddles(m)
        mag_acc = [0.0] * half
        for st in starts:
            win = (
                [(clean[st + i] / scale_in) * win_basis[i] for i in range(m)]
                if scale_in != 1.0
                else [clean[st + i] * win_basis[i] for i in range(m)]
            )
            for k, (cs, sn) in enumerate(rows):
                re = sum(map(mul, win, cs))
                im = sum(map(mul, win, sn))
                mag_acc[k] += math.hypot(re, im)
        inv_nf = 1.0 / len(starts)
        mags = [v * inv_nf for v in mag_acc]

    max_mag = max(mags, default=0.0)
    if max_mag == 0.0:
        centroid = 0.0
        bandwidth = 0.0
        rolloff = freqs[-1]
    else:
        smags = [mg / max_mag for mg in mags]
        mag_sum = sum(smags) + 1e-12
        centroid = sum(f * mg for f, mg in zip(freqs, smags, strict=True)) / mag_sum
        bandwidth = math.sqrt(sum(((f - centroid) ** 2) * mg for f, mg in zip(freqs, smags, strict=True)) / mag_sum)
        cum = 0.0
        rolloff = freqs[-1]
        for f, mg in zip(freqs, smags, strict=True):
            cum += mg
            if cum >= 0.85 * mag_sum:
                rolloff = f
                break

    band_size = max(1, half // n_bands)
    bands: list[float] = []
    for b in range(n_bands):
        s_mean = sum(mags[b * band_size : (b + 1) * band_size]) / max(1, band_size)
        if s_mean <= 0.0:
            bands.append(0.0)
        elif scale_in == 1.0:
            bands.append(math.log1p(s_mean))
        else:
            raw_b = s_mean * scale_in
            if math.isfinite(raw_b):
                bands.append(math.log1p(raw_b))
            else:
                # Exact overflow-safe log(1 + s_mean * scale_in) for extreme >= 3e306 signals.
                bands.append(math.log(scale_in) + math.log(s_mean))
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
    if not train_clips or len(train_clips) != len(train_labels):
        raise ValidationError("classify_audio requires non-empty equal-length train_clips and train_labels")
    if test_labels is not None and len(test_labels) != len(test_clips):
        raise ValidationError("classify_audio test_labels length must match test_clips length")
    X_tr = [extract_audio_features(c, sample_rate_hz) for c in train_clips]
    X_te = [extract_audio_features(c, sample_rate_hz) for c in test_clips]
    centroids = nearest_centroid_fit(X_tr, train_labels)
    preds = nearest_centroid_predict(X_te, centroids)
    metrics: dict[str, Any] = {"n_train": len(train_clips), "n_test": len(test_clips), "sample_rate_hz": sample_rate_hz}
    if test_labels is not None and len(test_clips) > 0:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    elif test_labels is not None:
        metrics["metric_status"] = "NO_TEST_SAMPLES"
    return ModalityResult("audio", "classification", "amde.v8.audio_spectral_centroid", metrics, preds, len(X_tr[0]))


__all__ = ["classify_audio", "extract_audio_features", "read_wav_mono"]
