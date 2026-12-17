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
from amde.util import atomic_write_text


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
    if hasattr(arr, "to_numpy"):
        np_arr = np.ascontiguousarray(arr.to_numpy())
    else:
        np_arr = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(np_arr.shape).encode("utf-8"))
    h.update(str(np_arr.dtype).encode("utf-8"))
    if np_arr.dtype == object or np_arr.dtype.hasobject:
        from amde.validation.split import _canonicalize_element

        for val in np_arr.flat:
            token = _canonicalize_element(val)
            h.update(len(token).to_bytes(4, "big"))
            h.update(token)
    else:
        h.update(np_arr.tobytes())
    return h.hexdigest()


def compute_row_feature_hashes(X: Any) -> list[str]:
    """Computes deterministic SHA-256 hashes for each sample/row in X.

    Uses canonical element normalization (Unicode NFC, float.hex, type tagging)
    from AMDE validation partitioning to ensure identical row identity.
    """
    if hasattr(X, "to_numpy"):
        rows = X.to_numpy()
    else:
        rows = np.asarray(X)

    from amde.validation.split import _canonicalize_element

    row_hashes = []
    for row in rows:
        if isinstance(row, np.ndarray) or isinstance(row, (list, tuple)):
            tokens = [_canonicalize_element(val) for val in row]
        else:
            tokens = [_canonicalize_element(row)]
        row_repr = b"\x1f".join(tokens)
        row_hashes.append(hashlib.sha256(row_repr).hexdigest())
    return row_hashes


def _detect_package_install_origin(pkg_file: Optional[str]) -> tuple[str, Optional[str]]:
    """Return (origin_hint, dist_version) using distribution metadata when installed."""
    import importlib.metadata

    dist_version: Optional[str] = None
    is_editable = False
    try:
        dist = importlib.metadata.distribution("amde-automl")
        dist_version = dist.version
        raw_direct = dist.read_text("direct_url.json")
        if raw_direct:
            direct_data = json.loads(raw_direct)
            if isinstance(direct_data, dict) and direct_data.get("dir_info", {}).get("editable"):
                is_editable = True
    except Exception:
        pass

    if is_editable:
        return "editable_install", dist_version
    if pkg_file:
        parts = {p.lower() for p in Path(pkg_file).resolve().parts}
        if "site-packages" in parts or "dist-packages" in parts:
            return "installed_wheel", dist_version
    return "source_tree", dist_version


def capture_environment_fingerprint(repo_root: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Captures exact system, OS, Python, package origin, git state (when present), and ML framework versions."""
    import importlib.metadata
    import subprocess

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

    pkg_origin: Optional[str] = None
    try:
        import amde as _amde_mod

        if getattr(_amde_mod, "__file__", None):
            pkg_origin = str(Path(_amde_mod.__file__).resolve())
    except Exception:
        pkg_origin = None

    install_hint, dist_version = _detect_package_install_origin(pkg_origin)

    # Candidate root for git inspection without inventing or fabricating history
    explicit_root = Path(repo_root).resolve() if repo_root is not None else None
    probe_cwd: Optional[Path] = explicit_root
    if probe_cwd is None:
        cwd_path = Path.cwd().resolve()
        if (cwd_path / ".git").exists():
            probe_cwd = cwd_path
        elif pkg_origin and install_hint != "installed_wheel":
            src_candidate = Path(__file__).resolve().parents[3]
            if (src_candidate / ".git").exists():
                probe_cwd = src_candidate
        elif (cwd_path / "pyproject.toml").exists():
            probe_cwd = cwd_path

    git_info: dict[str, Any] = {
        "available": False,
        "unavailable_reason": None,
        "commit": "unknown",
        "branch": "unknown",
        "detached": False,
        "dirty": False,
        "untracked_count": 0,
    }

    if explicit_root is not None and not explicit_root.exists():
        git_info["unavailable_reason"] = "explicit repo_root does not exist"
    elif explicit_root is not None and not (explicit_root / ".git").exists():
        git_info["unavailable_reason"] = "no .git metadata in explicit repo_root"
    elif install_hint == "installed_wheel" and explicit_root is None and (probe_cwd is None or not (probe_cwd / ".git").exists()):
        git_info["unavailable_reason"] = "installed wheel without source .git checkout"
    elif probe_cwd is None:
        git_info["unavailable_reason"] = "no .git checkout detected from working directory or package origin"
    else:
        try:
            top_res = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(probe_cwd),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if top_res.returncode != 0:
                reason = (top_res.stderr or top_res.stdout or "").strip() or f"git exited with code {top_res.returncode}"
                git_info["unavailable_reason"] = reason
            else:
                top_path = Path(top_res.stdout.strip()).resolve()
                if explicit_root is not None and top_path != explicit_root and explicit_root not in top_path.parents and top_path not in explicit_root.parents:
                    git_info["unavailable_reason"] = "git repository belongs to unrelated parent path"
                else:
                    c_res = subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=str(probe_cwd),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    b_res = subprocess.run(
                        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                        cwd=str(probe_cwd),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    s_res = subprocess.run(
                        ["git", "status", "--porcelain"],
                        cwd=str(probe_cwd),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    if c_res.returncode == 0 and b_res.returncode == 0:
                        git_info["available"] = True
                        git_info["commit"] = c_res.stdout.strip()
                        branch = b_res.stdout.strip()
                        git_info["branch"] = branch
                        git_info["detached"] = branch == "HEAD"
                        if s_res.returncode == 0:
                            lines = [line for line in s_res.stdout.splitlines() if line]
                            git_info["untracked_count"] = sum(1 for line in lines if line.startswith("??"))
                            git_info["dirty"] = any(not line.startswith("??") for line in lines)
                    else:
                        reason = (c_res.stderr or b_res.stderr or "").strip() or "git rev-parse failed"
                        git_info["unavailable_reason"] = reason
        except FileNotFoundError:
            git_info["unavailable_reason"] = "git executable unavailable"
        except Exception as exc:
            git_info["unavailable_reason"] = f"git lookup error: {type(exc).__name__}"

    if install_hint == "installed_wheel" and explicit_root is None:
        source_origin = "installed_wheel"
    elif install_hint == "editable_install" and git_info["available"]:
        source_origin = "editable_install"
    elif git_info["available"]:
        source_origin = "git_checkout"
    elif probe_cwd is not None and probe_cwd.is_dir() and (
        (probe_cwd / "pyproject.toml").is_file()
        or (probe_cwd / "PKG-INFO").is_file()
    ):
        source_origin = "source_archive"
    else:
        source_origin = "unknown"

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "distribution_version": dist_version or packages.get("amde", "unknown"),
        "package_origin": pkg_origin,
        "source_origin": source_origin,
        "packages": packages,
        "git": git_info,
        "git_commit": git_info["commit"],
        "git_branch": git_info["branch"],
        "git_dirty": git_info["dirty"],
        "git_untracked_count": git_info["untracked_count"],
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
        atomic_write_text(out_p, json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest


def capture_pip_freeze() -> list[str]:
    """Return sorted `name==version` entries from installed distributions (no shell)."""
    import importlib.metadata

    entries: list[str] = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") or getattr(dist, "name", None)
        version = getattr(dist, "version", None)
        if name and version:
            entries.append(f"{name}=={version}")
    return sorted(set(entries), key=str.lower)


def capture_hardware_metadata() -> dict[str, Any]:
    """Capture CPU, RAM, and optional GPU metadata cleanly without side-effect allocations."""
    import subprocess

    ram_total_mb: Optional[float] = None
    ram_available_mb: Optional[float] = None
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        ram_total_mb = round(vm.total / (1024.0 * 1024.0), 2)
        ram_available_mb = round(vm.available / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    gpu_info: dict[str, Any] = {"detected": False, "devices": []}
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            devices = []
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    devices.append({
                        "index": parts[0],
                        "name": parts[1],
                        "driver_version": parts[2],
                        "memory_total_mb": float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else parts[3],
                        "compute_cap": parts[4] if len(parts) >= 5 else None,
                    })
            gpu_info = {"detected": bool(devices), "devices": devices}
    except Exception as exc:
        gpu_info["probe_error"] = f"{type(exc).__name__}: {exc}"

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_mb": ram_total_mb,
        "ram_available_mb": ram_available_mb,
        "gpu": gpu_info,
    }


def verify_test_isolation(
    y_test: Any,
    trial_history: Sequence[dict[str, Any]],
    training_data_hashes: Optional[Sequence[str]] = None,
    X_train: Optional[Any] = None,
    X_test: Optional[Any] = None,
) -> bool:
    """Verifies that test set labels, signatures, or individual rows never crossed into training or search.

    Checks:
    1. Whole-partition label array hash matches.
    2. Trial history evaluation against test split hashes.
    3. Row-level feature hash intersection between X_train and X_test (zero-crossover).
    """
    y_test_arr = np.asarray(y_test)
    test_hash = compute_array_sha256(y_test_arr)

    # 1. Check against training partition hashes
    if training_data_hashes:
        for th in training_data_hashes:
            if th == test_hash:
                raise TestIsolationError("Sealed test partition exactly matches training partition hash!")

    # 2. Check trial history to ensure no trial evaluated on test partition
    for trial in trial_history:
        trial_split_hash = trial.get("split_hash")
        if trial_split_hash and trial_split_hash == test_hash:
            raise TestIsolationError("Search trial evaluated directly against sealed test partition!")

    # 3. Row-level feature isolation check
    if X_train is not None and X_test is not None:
        train_hashes = set(compute_row_feature_hashes(X_train))
        test_hashes = set(compute_row_feature_hashes(X_test))
        overlap = train_hashes.intersection(test_hashes)
        if overlap:
            raise TestIsolationError(
                f"Row-level data leakage detected: {len(overlap)} test sample(s) found in training set!"
            )

    return True
