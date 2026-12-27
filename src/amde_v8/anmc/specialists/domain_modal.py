"""SPEC-D3 (2D Vision) & SPEC-D5 (Audio) offline specialist wrappers + SPEC-FUSION calibrated gate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde_v8.anmc import is_anmc_disabled
from amde_v8.calibration import CalibratedPredictor
from amde_v8.modalities.cross_modal import fuse_multimodal_classify


@dataclass(frozen=True)
class EmbeddingBatchResult:
    embeddings: tuple[tuple[float, ...], ...]
    embedding_dim: int
    embedding_space_id: str
    backend: str
    pretrained_used: bool
    reason: str = "ok"


class Vision2DSpecialist:
    """SPEC-D3 penultimate-embedding wrapper delegating to AMDE's fixed Torchvision provider."""

    model_id = "SPEC-D3"

    def __init__(self, *, arch: str = "mobilenet_v3_small", weights_path: Path | None = None) -> None:
        self.arch = arch
        self.weights_path = weights_path

    def embed_tensors(self, batch_nchw: Any, *, allow_fallback: bool = True) -> EmbeddingBatchResult:
        if is_anmc_disabled() or self.weights_path is None or not self.weights_path.exists():
            if not allow_fallback:
                raise RuntimeError("SPEC-D3 local weights unavailable and fallback disabled")
            return self._fallback_spatial_stats(batch_nchw)
        from amde_v8.modalities.neural_providers import (
            TorchvisionMobileNetV3SmallProvider,
            TorchvisionResNet18Provider,
            TorchvisionViTB16Provider,
        )

        cls_map = {
            "mobilenet_v3_small": TorchvisionMobileNetV3SmallProvider,
            "resnet18": TorchvisionResNet18Provider,
            "vit_b_16": TorchvisionViTB16Provider,
        }
        if self.arch not in cls_map:
            raise ValueError(f"Unsupported vision arch: {self.arch!r}")
        prov = cls_map[self.arch](pretrained=False, weights_path=str(self.weights_path))
        res = prov.run(batch_nchw, task="embedding")
        rows = tuple(tuple(float(v) for v in r) for r in res["embeddings"])
        return EmbeddingBatchResult(
            embeddings=rows,
            embedding_dim=int(res["embedding_dim"]),
            embedding_space_id=str(res["embedding_space_id"]),
            backend=f"torchvision_{self.arch}_cpu",
            pretrained_used=True,
        )

    @staticmethod
    def _fallback_spatial_stats(batch_nchw: Any) -> EmbeddingBatchResult:
        import math

        rows: list[tuple[float, ...]] = []
        for img in batch_nchw:
            vec: list[float] = []
            for ch in img:
                flat = [float(v) for row in ch for v in row]
                n = max(1, len(flat))
                mu = sum(flat) / n
                var = sum((v - mu) ** 2 for v in flat) / n
                vec.extend([mu, math.sqrt(var), min(flat) if flat else 0.0, max(flat) if flat else 0.0])
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                vec = [v / norm for v in vec]
            rows.append(tuple(vec))
        dim = len(rows[0]) if rows else 0
        return EmbeddingBatchResult(tuple(rows), dim, "amde:vision_channel_stats_v1", "fallback_channel_stats", False)


class AudioSpecialist:
    """SPEC-D5 audio wrapper (offline HF revision-pinned or AMDE DSP spectral fallback)."""

    model_id = "SPEC-D5"

    def __init__(self, *, model_id_hf: str = "ntu-spml/distilhubert", revision: str | None = None) -> None:
        self.model_id_hf = model_id_hf
        self.revision = revision

    def embed_waveforms(self, waveforms: Sequence[Sequence[float]], *, sample_rate: int = 16000, allow_fallback: bool = True) -> EmbeddingBatchResult:
        if not waveforms:
            raise ValueError("waveforms must be non-empty")
        fb_reason = "anmc_disabled" if is_anmc_disabled() else "ok"
        if not is_anmc_disabled():
            try:
                from amde_v8.modalities.neural_providers import HuggingFaceAudioEncoderProvider

                prov = HuggingFaceAudioEncoderProvider(
                    model_id=self.model_id_hf,
                    local_files_only=True,
                    revision=self.revision,
                )
                res = prov.run(waveforms, task="embedding")
                rows = tuple(tuple(float(v) for v in r) for r in res["embeddings"])
                return EmbeddingBatchResult(
                    embeddings=rows,
                    embedding_dim=int(res["embedding_dim"]),
                    embedding_space_id=f"huggingface:{self.model_id_hf}:mean_l2_v1",
                    backend="hf_audio_cpu",
                    pretrained_used=True,
                )
            except Exception as exc:
                if not allow_fallback:
                    raise
                fb_reason = f"fallback_after_error:{type(exc).__name__}"
        from amde_v8.modalities.audio import extract_audio_features

        feats = [tuple(float(v) for v in extract_audio_features(w, sample_rate_hz=sample_rate)) for w in waveforms]
        return EmbeddingBatchResult(
            embeddings=tuple(feats),
            embedding_dim=len(feats[0]) if feats else 0,
            embedding_space_id="amde:audio_spectral_dsp_v1",
            backend="fallback_audio_dsp",
            pretrained_used=False,
            reason=fb_reason,
        )


def fuse_calibrated_multimodal(
    train_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    train_labels: Sequence[Any],
    cal_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    cal_labels: Sequence[Any],
    test_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    test_labels: Sequence[Any] | None = None,
    *,
    fusion: str = "hybrid",
    embedding_space_ids: Mapping[str, str] | None = None,
    test_embedding_space_ids: Mapping[str, str] | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """SPEC-FUSION: Fit temperature/Platt `CalibratedPredictor` on disjoint `cal` split before scoring `test`."""
    classes = sorted(set(train_labels), key=str)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    # Capture raw uncalibrated hybrid scores on calibration split.
    captured: list[list[float]] = []

    class _Spy:
        is_fitted = False

        def predict_proba(self, rows: list[list[float]]) -> list[list[float]]:
            captured.extend(rows)
            return rows

    cal_raw = fuse_multimodal_classify(
        train_modalities,
        train_labels,
        cal_modalities,
        cal_labels,
        fusion=fusion,
        weights=weights,
        embedding_space_ids=embedding_space_ids,
        calibrator=_Spy(),
    )
    y_cal_idx = [label_to_idx[y] for y in cal_labels]
    cal = CalibratedPredictor(method="auto", min_samples=8)
    cal.fit_from_calibration_split(
        captured,
        y_cal_idx,
        fit_strategy="dedicated_calibration_split",
        source_estimator=f"amde.v8.cross_modal_{fusion}",
    )

    class _ProbCalAdapter:
        is_fitted = bool(cal.calibration_applied)

        def predict_proba(self, rows: list[list[float]]) -> list[list[float]]:
            return cal.calibrate(rows)

    test_res = fuse_multimodal_classify(
        train_modalities,
        train_labels,
        test_modalities,
        test_labels,
        fusion=fusion,
        weights=weights,
        embedding_space_ids=embedding_space_ids,
        test_embedding_space_ids=test_embedding_space_ids,
        calibrator=_ProbCalAdapter(),
    )
    return {
        "result": test_res,
        "cal_accuracy": cal_raw.metrics.get("accuracy"),
        "scores_calibrated": bool(test_res.metrics.get("scores_calibrated", False)),
        "calibration_applied": bool(cal.calibration_applied),
        "reject_reason": cal.reject_reason,
        "calibration_summary": dict(cal.metadata),
    }


__all__ = ["AudioSpecialist", "EmbeddingBatchResult", "Vision2DSpecialist", "fuse_calibrated_multimodal"]
