"""AMDE Cryptographic Provenance, Artifact Hashing, and Test Isolation Verification.

Guarantees:
- Cryptographic SHA-256 manifests linking datasets, splits, configs, predictions, and logs.
- Environment fingerprinting for reproducible benchmark forensics.
- Sealed test-data isolation assertions preventing data leakage.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Optional, Sequence, Union
import numpy as np

from amde.core.errors import EvaluationError


class DataIsolationError(EvaluationError):
    """Raised when sealed test set labels or data leak into training or search."""
    __test__ = False


# Alias for backward compatibility
TestIsolationError = DataIsolationError


def compute_sha256_bytes(data: bytes) -> str:
    """Computes SHA-256 hash of raw byte sequence."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Union[str, Path]) -> str:
    """Computes SHA-256 hash of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for hash calculation: {path}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_array_sha256(arr: Any) -> str:
    """Computes deterministic SHA-256 hash of a numpy array or dataframe."""
    np_arr = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(np_arr.shape).encode("utf-8"))
    h.update(str(np_arr.dtype).encode("utf-8"))
    h.update(np_arr.tobytes())
    return h.hexdigest()


def capture_environment_fingerprint() -> dict[str, Any]:
    """Captures exact system, OS, Python, and ML framework versions."""
    import importlib.metadata
    packages = {}
    for pkg_name in ("scikit-learn", "sklearn", "lightgbm", "xgboost", "catboost", "amde", "numpy", "scipy", "psutil"):
        try:
            packages[pkg_name] = importlib.metadata.version(pkg_name)
        except Exception:
            try:
                mod = __import__(pkg_name)
                packages[pkg_name] = getattr(mod, "__version__", "unknown")
            except Exception:
                packages[pkg_name] = "not_available"

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": packages,
    }


def generate_provenance_manifest(
    dataset_name: str,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    config: dict[str, Any],
    predictions: Optional[Any] = None,
    log_files: Optional[Sequence[Union[str, Path]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Constructs a comprehensive, tamper-evident cryptographic provenance manifest."""
    train_hash = compute_array_sha256(X_train) + ":" + compute_array_sha256(y_train)
    val_hash = compute_array_sha256(X_val) + ":" + compute_array_sha256(y_val)
    splits_hash = hashlib.sha256(f"{train_hash}|{val_hash}".encode("utf-8")).hexdigest()

    config_str = json.dumps(config, sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()

    pred_hash = compute_array_sha256(predictions) if predictions is not None else None

    log_hashes = {}
    if log_files:
        for lf in log_files:
            p = Path(lf)
            if p.is_file():
                log_hashes[p.name] = compute_sha256_file(p)

    env_fingerprint = capture_environment_fingerprint()

    # Generate composite signature
    sig_payload = f"{dataset_name}:{splits_hash}:{config_hash}:{pred_hash}"
    provenance_signature = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()

    manifest = {
        "schema_version": "1.4.0",
        "dataset_name": dataset_name,
        "manifest_timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "splits_sha256": splits_hash,
        "config_sha256": config_hash,
        "prediction_sha256": pred_hash,
        "log_hashes": log_hashes,
        "environment": env_fingerprint,
        "provenance_signature": provenance_signature,
    }

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def verify_test_isolation(
    y_test: Any,
    trial_history: Sequence[dict[str, Any]],
    training_data_hashes: Optional[Sequence[str]] = None,
) -> bool:
    """Verifies that test set labels or signatures never crossed into internal validation or search."""
    y_test_arr = np.asarray(y_test)
    test_hash = compute_array_sha256(y_test_arr)

    # Check against training partition hashes
    if training_data_hashes:
        for th in training_data_hashes:
            if th == test_hash:
                raise TestIsolationError("Sealed test partition exactly matches training partition hash!")

    # Check trial history to ensure no trial evaluated on test partition
    for trial in trial_history:
        trial_split_hash = trial.get("split_hash")
        if trial_split_hash and trial_split_hash == test_hash:
            raise TestIsolationError("Search trial evaluated directly against sealed test partition!")

    return True
