"""SPEC-M1 (MODEL-001/002): Data Intelligence Specialist.

Consumes the deterministic 64-D Rust/Python `dataset_fingerprint_f64` descriptor
plus structural metadata (row/col counts, categorical ratio, missingness, class
balance, duplicate ratio, skewness hints) and produces:
  - Dataset profile embedding + OOD Mahalanobis distance vs training centroid
  - Recommended preprocessing & leakage-risk priors (ADVISORY ONLY)
  - Optional fitted GBDT/logistic JSON-exported tree ensemble artifact

Authority boundary: strictly advisory. Never bypasses AMDE preprocessing,
CV splitting, or `VerificationAuthorityBoundary`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde_v8.native_kernels import dataset_fingerprint_f64, eval_tree_ensemble_f64

DESCRIPTOR_DIM = 64
LEAKAGE_RISK_LABELS = ("low", "elevated", "high")


@dataclass(frozen=True)
class DataIntelPrediction:
    descriptor_64d: tuple[float, ...]
    ood_mahalanobis: float
    leakage_risk_score: float
    leakage_risk_label: str
    suggested_transforms: tuple[str, ...]
    suggested_cv_strategy: str
    params_calibrated: bool
    artifact_sha256: str | None = None
    backend: str = "deterministic_prior"

    def to_dict(self) -> dict[str, Any]:
        return {
            "descriptor_64d_len": len(self.descriptor_64d),
            "ood_mahalanobis": round(self.ood_mahalanobis, 6),
            "leakage_risk_score": round(self.leakage_risk_score, 6),
            "leakage_risk_label": self.leakage_risk_label,
            "suggested_transforms": list(self.suggested_transforms),
            "suggested_cv_strategy": self.suggested_cv_strategy,
            "params_calibrated": self.params_calibrated,
            "artifact_sha256": self.artifact_sha256,
            "backend": self.backend,
        }


def compute_mahalanobis_diag(vec: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> float:
    """Numerically safe diagonal Mahalanobis distance with variance floor."""
    if len(vec) != len(mean) or len(vec) != len(std) or not vec:
        raise ValueError("vec, mean, std must have equal non-zero lengths")
    acc = 0.0
    for v, mu, sd in zip(vec, mean, std, strict=True):
        denom = max(float(sd), 1e-3)
        z = max(-25.0, min(25.0, (float(v) - float(mu)) / denom))
        acc += z * z
    return math.sqrt(acc / len(vec))


def extract_data_intel_features(
    rows: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    is_classification: bool = False,
    has_group_col: bool = False,
    has_time_col: bool = False,
    categorical_count: int = 0,
    duplicate_row_fraction: float = 0.0,
) -> tuple[list[float], dict[str, float]]:
    """Compute canonical 64-D fingerprint + domain summary features."""
    fp = dataset_fingerprint_f64(rows, y)
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows > 0 else 0
    nan_count = 0
    total_cells = max(1, n_rows * n_cols)
    for r in rows:
        for v in r:
            if not math.isfinite(float(v)):
                nan_count += 1
    miss_frac = nan_count / total_cells
    cat_frac = min(1.0, max(0.0, categorical_count / max(1, n_cols)))
    dup_frac = min(1.0, max(0.0, float(duplicate_row_fraction)))
    summary = {
        "n_rows": float(n_rows),
        "n_cols": float(n_cols),
        "log1p_rows": math.log1p(n_rows),
        "log1p_cols": math.log1p(n_cols),
        "rows_to_cols": n_rows / max(1.0, float(n_cols)),
        "missing_fraction": miss_frac,
        "categorical_fraction": cat_frac,
        "duplicate_row_fraction": dup_frac,
        "is_classification": 1.0 if is_classification else 0.0,
        "has_group_col": 1.0 if has_group_col else 0.0,
        "has_time_col": 1.0 if has_time_col else 0.0,
    }
    return fp, summary


class DataIntelSpecialist:
    """SPEC-M1 Data Intelligence Specialist backed by optional JSON artifact."""

    model_id = "SPEC-M1"

    def __init__(self, artifact: Mapping[str, Any] | None = None, *, artifact_sha256: str | None = None) -> None:
        self._artifact = dict(artifact) if artifact is not None else None
        self._artifact_sha256 = artifact_sha256

    @classmethod
    def from_json_file(cls, path: Path) -> "DataIntelSpecialist":
        import hashlib

        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        return cls(data, artifact_sha256=hashlib.sha256(raw).hexdigest())

    def predict(
        self,
        rows: Sequence[Sequence[float]],
        y: Sequence[float],
        *,
        is_classification: bool = False,
        has_group_col: bool = False,
        has_time_col: bool = False,
        categorical_count: int = 0,
        duplicate_row_fraction: float = 0.0,
    ) -> DataIntelPrediction:
        fp, summary = extract_data_intel_features(
            rows,
            y,
            is_classification=is_classification,
            has_group_col=has_group_col,
            has_time_col=has_time_col,
            categorical_count=categorical_count,
            duplicate_row_fraction=duplicate_row_fraction,
        )
        ood = 0.0
        calibrated = False
        backend = "deterministic_prior"
        leak_score = min(
            1.0,
            max(
                0.0,
                0.45 * summary["duplicate_row_fraction"]
                + (0.25 if summary["has_time_col"] > 0.5 else 0.0)
                + (0.20 if summary["has_group_col"] > 0.5 else 0.0)
                + (0.15 if summary["rows_to_cols"] < 3.0 else 0.0),
            ),
        )
        if self._artifact is not None:
            mean = self._artifact.get("train_mean_64d")
            std = self._artifact.get("train_std_64d")
            if isinstance(mean, list) and isinstance(std, list) and len(mean) == DESCRIPTOR_DIM and len(std) == DESCRIPTOR_DIM:
                ood = compute_mahalanobis_diag(fp, mean, std)
            model_json = self._artifact.get("leakage_tree_model_json")
            if isinstance(model_json, str) and model_json:
                feat_vec = list(fp) + [
                    summary["log1p_rows"],
                    summary["log1p_cols"],
                    summary["missing_fraction"],
                    summary["categorical_fraction"],
                    summary["duplicate_row_fraction"],
                    summary["is_classification"],
                    summary["has_group_col"],
                    summary["has_time_col"],
                ]
                leak_score = float(eval_tree_ensemble_f64(model_json, [feat_vec])[0])
                calibrated = bool(self._artifact.get("params_calibrated", False))
                backend = "amde_native_tree_json"

        if leak_score >= 0.65:
            leak_label = "high"
        elif leak_score >= 0.30:
            leak_label = "elevated"
        else:
            leak_label = "low"

        transforms: list[str] = []
        if summary["missing_fraction"] > 0.0:
            transforms.append("median_impute_with_indicator")
        if summary["categorical_fraction"] > 0.0:
            transforms.append("oof_target_or_ordinal_encode")
        if summary["rows_to_cols"] < 10.0:
            transforms.append("regularized_feature_selection")
        if not transforms:
            transforms.append("standard_scale_numeric")

        if summary["has_time_col"] > 0.5:
            cv_strategy = "purged_time_series_split"
        elif summary["has_group_col"] > 0.5:
            cv_strategy = "group_kfold"
        elif is_classification:
            cv_strategy = "stratified_kfold"
        else:
            cv_strategy = "kfold"

        return DataIntelPrediction(
            descriptor_64d=tuple(round(v, 8) for v in fp),
            ood_mahalanobis=ood,
            leakage_risk_score=leak_score,
            leakage_risk_label=leak_label,
            suggested_transforms=tuple(transforms),
            suggested_cv_strategy=cv_strategy,
            params_calibrated=calibrated,
            artifact_sha256=self._artifact_sha256,
            backend=backend,
        )


__all__ = [
    "DESCRIPTOR_DIM",
    "DataIntelPrediction",
    "DataIntelSpecialist",
    "compute_mahalanobis_diag",
    "extract_data_intel_features",
]
