"""Explicit capability registry for AMDE Classical ML evaluation backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from amde._native_runtime import preload_lightgbm_runtime
from amde.errors import InfrastructureError

CLASSICAL_ML_FAMILIES: Tuple[str, ...] = (
    "hist_gradient_boosting",
    "gradient_boosting",
    "random_forest",
    "linear",
    "mlp",
    "kernel_svc",
    "lgbm",
    "xgboost",
    "catboost",
)

SEARCH_SPACE_FAMILIES: Tuple[str, ...] = (
    "tree_ensemble",
    "mlp",
    "linear",
    "kernel_svc",
    "lgbm",
    "xgboost",
    "catboost",
)

_CACHED_CAPABILITIES: Optional[Dict[str, "BackendCapability"]] = None
_CACHED_CAPABILITIES_GPU_DISABLED: Optional[bool] = None
_CACHED_CUDA_PROBE: Optional[Dict[str, Any]] = None
_PROBE_STATE = threading.local()


class GPUUnavailableError(InfrastructureError, RuntimeError):
    """Raised when strict GPU execution is requested but no verified CUDA backend is usable."""


def is_gpu_disabled() -> bool:
    """Return True when AMDE_DISABLE_GPU disables GPU probing and execution."""
    return os.environ.get("AMDE_DISABLE_GPU", "").strip().lower() in ("1", "true", "yes")


def set_cached_cuda_probe(probe: Optional[Mapping[str, Any]]) -> None:
    """Seed the process-local CUDA probe cache (used by spawned workers to avoid re-probing)."""
    global _CACHED_CUDA_PROBE, _CACHED_CAPABILITIES, _CACHED_CAPABILITIES_GPU_DISABLED
    _CACHED_CUDA_PROBE = dict(probe) if probe is not None else None
    _CACHED_CAPABILITIES = None
    _CACHED_CAPABILITIES_GPU_DISABLED = None


class cpu_only_capability_scope:
    """Context manager skipping CUDA smoke probing during CPU-only capability checks if unset."""

    def __enter__(self) -> None:
        self._prev = getattr(_PROBE_STATE, "skip_gpu_probe", False)
        _PROBE_STATE.skip_gpu_probe = True

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        _PROBE_STATE.skip_gpu_probe = self._prev


@dataclass(frozen=True)
class BackendCapability:
    """Truthful capability descriptor for a Classical ML backend or sub-family."""

    family: str
    tasks: Tuple[str, ...]
    supports_multiclass: bool = True
    supports_single_class: bool = False
    supports_nan: bool = False
    supports_cpu: bool = True
    supports_gpu: bool = False
    installed: bool = True
    version: Optional[str] = None
    availability_error: Optional[str] = None
    supports_categorical: bool = False
    canonical_family: Optional[str] = None
    ensemble_type: Optional[str] = None
    execution_level: str = "L0"

    @property
    def available(self) -> bool:
        return bool(self.installed and self.availability_error is None)

    def supports_task(self, task_type: str) -> bool:
        return task_type in self.tasks

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tasks"] = list(self.tasks)
        payload["available"] = self.available
        return payload


def _probe_sklearn() -> Tuple[bool, Optional[str], Optional[str]]:
    if importlib.util.find_spec("sklearn") is None:
        return False, None, "scikit-learn is not installed."
    try:
        sklearn = importlib.import_module("sklearn")
        return True, str(getattr(sklearn, "__version__", "unknown")), None
    except (ImportError, OSError) as exc:
        return False, None, f"scikit-learn failed to load: {type(exc).__name__}: {exc}"


def _probe_lgbm() -> Tuple[bool, Optional[str], Optional[str]]:
    preload_error = preload_lightgbm_runtime()
    if preload_error:
        spec_present = importlib.util.find_spec("lightgbm") is not None
        return spec_present, None, preload_error
    if importlib.util.find_spec("lightgbm") is None:
        return False, None, "lightgbm is not installed for model family 'lgbm'. Please install lightgbm."
    try:
        lgb = importlib.import_module("lightgbm")
        return True, str(getattr(lgb, "__version__", "unknown")), None
    except (ImportError, OSError) as exc:
        return False, None, f"lightgbm failed to load: {type(exc).__name__}: {exc}"


def _probe_optional_package(pkg_name: str, family: str) -> Tuple[bool, Optional[str], Optional[str]]:
    if importlib.util.find_spec(pkg_name) is None:
        return False, None, f"{pkg_name} is not installed for model family '{family}'. Please install {pkg_name}."
    try:
        mod = importlib.import_module(pkg_name)
        return True, str(getattr(mod, "__version__", "unknown")), None
    except (ImportError, OSError) as exc:
        return False, None, f"{pkg_name} failed to load: {type(exc).__name__}: {exc}"


def query_nvidia_smi_telemetry() -> Optional[dict[str, Any]]:
    """Query live NVIDIA GPU telemetry via nvidia-smi without importing torch."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            shell=False,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return None
        return {
            "gpu_name": parts[0],
            "memory_total_mb": float(parts[1]),
            "memory_used_mb": float(parts[2]),
            "utilization_gpu_pct": float(parts[3]),
        }
    except Exception:
        return None


def probe_cuda_gpu_backends(*, refresh: bool = False) -> dict[str, Any]:
    """Probe CUDA GPU availability and verify 8-row smoke execution for XGBoost and CatBoost.

    Runs smoke fits in a short-lived subprocess so the parent process does not retain CUDA
    VRAM allocations, and caches the result. Safe on CPU-only machines.
    """
    global _CACHED_CUDA_PROBE
    if is_gpu_disabled():
        return {
            "cuda_available": False,
            "gpu_name": None,
            "gpu_memory_total_mb": None,
            "xgboost_gpu": False,
            "catboost_gpu": False,
            "xgboost_error": "GPU disabled via AMDE_DISABLE_GPU",
            "catboost_error": "GPU disabled via AMDE_DISABLE_GPU",
        }

    if _CACHED_CUDA_PROBE is not None and not refresh:
        return dict(_CACHED_CUDA_PROBE)

    smi_info = query_nvidia_smi_telemetry()
    if smi_info is None:
        res = {
            "cuda_available": False,
            "gpu_name": None,
            "gpu_memory_total_mb": None,
            "xgboost_gpu": False,
            "catboost_gpu": False,
            "xgboost_error": "No NVIDIA CUDA GPU detected via nvidia-smi",
            "catboost_error": "No NVIDIA CUDA GPU detected via nvidia-smi",
        }
        _CACHED_CUDA_PROBE = res
        return dict(res)

    smoke_script = (
        "import importlib.util, json, numpy as np\n"
        "X = np.array([[0.1,-0.2,0.3,0.4],[-0.4,0.2,-0.1,0.5],[0.8,0.1,-0.3,-0.2],"
        "[-0.7,-0.5,0.2,0.1],[0.3,0.4,0.5,-0.6],[-0.2,-0.8,0.1,0.7],"
        "[0.9,-0.3,0.4,0.2],[-0.6,0.6,-0.5,-0.1]], dtype=np.float32)\n"
        "y = np.array([1,0,1,0,1,0,1,0], dtype=np.int32)\n"
        "out = {'xgboost_gpu': False, 'catboost_gpu': False, 'xgboost_error': None, 'catboost_error': None}\n"
        "if importlib.util.find_spec('xgboost') is None:\n"
        "    out['xgboost_error'] = 'xgboost is not installed'\n"
        "else:\n"
        "    try:\n"
        "        from xgboost import XGBClassifier\n"
        "        XGBClassifier(n_estimators=2, max_depth=2, tree_method='hist', device='cuda', random_state=42, verbosity=0).fit(X, y)\n"
        "        out['xgboost_gpu'] = True\n"
        "    except Exception as e:\n"
        "        out['xgboost_error'] = f'{type(e).__name__}: {e}'\n"
        "if importlib.util.find_spec('catboost') is None:\n"
        "    out['catboost_error'] = 'catboost is not installed'\n"
        "else:\n"
        "    try:\n"
        "        from catboost import CatBoostClassifier\n"
        "        CatBoostClassifier(iterations=2, depth=2, task_type='GPU', random_seed=42, allow_writing_files=False, verbose=False).fit(X, y)\n"
        "        out['catboost_gpu'] = True\n"
        "    except Exception as e:\n"
        "        out['catboost_error'] = f'{type(e).__name__}: {e}'\n"
        "print(json.dumps(out))\n"
    )
    xgb_gpu = False
    cat_gpu = False
    xgb_err: Optional[str] = None
    cat_err: Optional[str] = None
    try:
        import json as _json
        proc = subprocess.run(
            [sys.executable, "-c", smoke_script],
            capture_output=True,
            text=True,
            timeout=15.0,
            shell=False,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = _json.loads(proc.stdout.strip().splitlines()[-1])
            xgb_gpu = bool(parsed.get("xgboost_gpu", False))
            cat_gpu = bool(parsed.get("catboost_gpu", False))
            xgb_err = parsed.get("xgboost_error")
            cat_err = parsed.get("catboost_error")
        else:
            err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            xgb_err = f"GPU smoke probe failed: {err_msg}"
            cat_err = xgb_err
    except Exception as exc:
        xgb_err = f"GPU smoke probe failed: {type(exc).__name__}: {exc}"
        cat_err = xgb_err

    res = {
        "cuda_available": bool(xgb_gpu or cat_gpu),
        "gpu_name": smi_info["gpu_name"],
        "gpu_memory_total_mb": smi_info["memory_total_mb"],
        "xgboost_gpu": xgb_gpu,
        "catboost_gpu": cat_gpu,
        "xgboost_error": xgb_err,
        "catboost_error": cat_err,
    }
    _CACHED_CUDA_PROBE = res
    return dict(res)


def require_cuda_gpu_backends(*, refresh: bool = False) -> dict[str, Any]:
    """Enforce that GPU execution is enabled and at least one CUDA backend (XGBoost or CatBoost) works."""
    if is_gpu_disabled():
        raise GPUUnavailableError(
            "GPU execution requested (device='gpu'), but GPU is disabled via AMDE_DISABLE_GPU."
        )
    probe = probe_cuda_gpu_backends(refresh=refresh)
    if not (probe.get("cuda_available") and (probe.get("xgboost_gpu") or probe.get("catboost_gpu"))):
        xgb_err = probe.get("xgboost_error") or "unavailable"
        cat_err = probe.get("catboost_error") or "unavailable"
        raise GPUUnavailableError(
            f"GPU execution requested (device='gpu'), but no verified CUDA GPU backend is available "
            f"(xgboost_gpu={probe.get('xgboost_gpu')}, catboost_gpu={probe.get('catboost_gpu')}, "
            f"xgboost_error={xgb_err!r}, catboost_error={cat_err!r})."
        )
    return probe


def discover_backend_capabilities(*, refresh: bool = False) -> Dict[str, BackendCapability]:
    """Probe installed Classical ML backends and return truthful CPU/GPU capability entries."""
    global _CACHED_CAPABILITIES, _CACHED_CAPABILITIES_GPU_DISABLED
    disabled = is_gpu_disabled()
    skip_gpu = bool(getattr(_PROBE_STATE, "skip_gpu_probe", False))
    if (
        _CACHED_CAPABILITIES is not None
        and not refresh
        and _CACHED_CAPABILITIES_GPU_DISABLED == disabled
    ):
        return dict(_CACHED_CAPABILITIES)

    sk_ok, sk_ver, sk_err = _probe_sklearn()
    lgb_ok, lgb_ver, lgb_err = _probe_lgbm()
    xgb_ok, xgb_ver, xgb_err = _probe_optional_package("xgboost", "xgboost")
    cat_ok, cat_ver, cat_err = _probe_optional_package("catboost", "catboost")
    if skip_gpu and _CACHED_CUDA_PROBE is None:
        gpu_probe = {"cuda_available": False, "xgboost_gpu": False, "catboost_gpu": False}
    else:
        gpu_probe = probe_cuda_gpu_backends(refresh=refresh)
    xgb_gpu_ok = bool(xgb_ok and gpu_probe.get("xgboost_gpu", False))
    cat_gpu_ok = bool(cat_ok and gpu_probe.get("catboost_gpu", False))

    caps: Dict[str, BackendCapability] = {
        "hist_gradient_boosting": BackendCapability(
            family="hist_gradient_boosting",
            canonical_family="tree_ensemble",
            ensemble_type="hist_gradient_boosting",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=True,
            supports_categorical=True,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "gradient_boosting": BackendCapability(
            family="gradient_boosting",
            canonical_family="tree_ensemble",
            ensemble_type="gradient_boosting",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "random_forest": BackendCapability(
            family="random_forest",
            canonical_family="tree_ensemble",
            ensemble_type="random_forest",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "tree_ensemble": BackendCapability(
            family="tree_ensemble",
            canonical_family="tree_ensemble",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "linear": BackendCapability(
            family="linear",
            canonical_family="linear",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "mlp": BackendCapability(
            family="mlp",
            canonical_family="mlp",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "kernel_svc": BackendCapability(
            family="kernel_svc",
            canonical_family="kernel_svc",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=False,
            supports_categorical=False,
            supports_cpu=True,
            supports_gpu=False,
            installed=sk_ok,
            version=sk_ver,
            availability_error=sk_err,
            execution_level="L0",
        ),
        "lgbm": BackendCapability(
            family="lgbm",
            canonical_family="lgbm",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=True,
            supports_categorical=True,
            supports_cpu=True,
            supports_gpu=False,
            installed=lgb_ok,
            version=lgb_ver,
            availability_error=lgb_err,
            execution_level="L0",
        ),
        "xgboost": BackendCapability(
            family="xgboost",
            canonical_family="xgboost",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=True,
            supports_categorical=True,
            supports_cpu=True,
            supports_gpu=xgb_gpu_ok,
            installed=xgb_ok,
            version=xgb_ver,
            availability_error=xgb_err,
            execution_level="L2" if xgb_gpu_ok else "L0",
        ),
        "catboost": BackendCapability(
            family="catboost",
            canonical_family="catboost",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=True,
            supports_categorical=True,
            supports_cpu=True,
            supports_gpu=cat_gpu_ok,
            installed=cat_ok,
            version=cat_ver,
            availability_error=cat_err,
            execution_level="L2" if cat_gpu_ok else "L0",
        ),
    }

    if not (skip_gpu and _CACHED_CUDA_PROBE is None and not disabled):
        _CACHED_CAPABILITIES = caps
        _CACHED_CAPABILITIES_GPU_DISABLED = disabled
    return dict(caps)


def get_backend_capabilities(*, refresh: bool = False) -> Dict[str, BackendCapability]:
    """Alias for ``discover_backend_capabilities`` returning the capability registry."""
    return discover_backend_capabilities(refresh=refresh)


def resolve_backend_capability(
    family: str,
    ensemble_type: Optional[str] = None,
    capabilities: Optional[Mapping[str, BackendCapability]] = None,
) -> Optional[BackendCapability]:
    """Resolve a genome family (and optional tree ensemble_type) to its BackendCapability."""
    caps = capabilities if capabilities is not None else get_backend_capabilities()
    if family == "tree_ensemble" and ensemble_type:
        if ensemble_type in caps:
            return caps[ensemble_type]
        return caps.get("tree_ensemble")
    if family == "kernel_ridge":
        return caps.get("kernel_svc")
    return caps.get(family)


def list_available_search_families(
    task_type: str = "classification",
    capabilities: Optional[Mapping[str, BackendCapability]] = None,
) -> Tuple[str, ...]:
    """Return available search-space model families for the given task."""
    caps = capabilities if capabilities is not None else get_backend_capabilities()
    available: list[str] = []
    for fam in SEARCH_SPACE_FAMILIES:
        if fam == "tree_ensemble":
            sub_fams = ("hist_gradient_boosting", "gradient_boosting", "random_forest", "tree_ensemble")
            if any(
                (c := caps.get(sf)) is not None and c.available and c.supports_task(task_type)
                for sf in sub_fams
            ):
                available.append(fam)
        else:
            cap = caps.get(fam)
            if cap is not None and cap.available and cap.supports_task(task_type):
                available.append(fam)
    return tuple(available)
