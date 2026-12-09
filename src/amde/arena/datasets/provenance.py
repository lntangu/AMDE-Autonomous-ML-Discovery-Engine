"""Dataset provenance, canonical row hashing, and frozen manifest tracking."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..artifacts.hashing import canonical_json_sha256


@dataclass(frozen=True)
class DatasetProvenance:
    """Immutable provenance record frozen prior to official Arena evaluation."""

    dataset_id: str
    source: str
    task_type: str
    track_scope: str
    license_spdx: str
    n_samples: int
    n_features: int
    feature_sha256: str
    target_sha256: str
    manifest_sha256: str
    pinned_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source": self.source,
            "task_type": self.task_type,
            "track_scope": self.track_scope,
            "license_spdx": self.license_spdx,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "feature_sha256": self.feature_sha256,
            "target_sha256": self.target_sha256,
            "manifest_sha256": self.manifest_sha256,
            "pinned_version": self.pinned_version,
        }


def compute_array_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA-256 digest of a numpy array's shape, dtype, and bytes."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.shape}:{a.dtype.str}:".encode("utf-8"))
    h.update(memoryview(a.view(np.uint8).ravel()))
    return h.hexdigest()


def build_dataset_provenance(
    *,
    dataset_id: str,
    source: str,
    task_type: str,
    track_scope: str,
    license_spdx: str,
    X: np.ndarray,
    y: np.ndarray,
    pinned_version: str = "1.0.0",
) -> DatasetProvenance:
    f_hash = compute_array_sha256(np.asarray(X, dtype=np.float64))
    t_hash = compute_array_sha256(np.asarray(y))
    manifest_hash = canonical_json_sha256(
        {
            "dataset_id": dataset_id,
            "source": source,
            "task_type": task_type,
            "track_scope": track_scope,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]) if X.ndim == 2 else 1,
            "feature_sha256": f_hash,
            "target_sha256": t_hash,
            "pinned_version": pinned_version,
        }
    )
    return DatasetProvenance(
        dataset_id=dataset_id,
        source=source,
        task_type=task_type,
        track_scope=track_scope,
        license_spdx=license_spdx,
        n_samples=int(len(X)),
        n_features=int(X.shape[1]) if X.ndim == 2 else 1,
        feature_sha256=f_hash,
        target_sha256=t_hash,
        manifest_sha256=manifest_hash,
        pinned_version=pinned_version,
    )
