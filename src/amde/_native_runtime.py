"""Native runtime loading safeguards for supported AMDE backends."""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
from pathlib import Path
import sys
from typing import Optional

_PRELOAD_ATTEMPTED = False
_PRELOAD_FAILURE: Optional[str] = None
_PRELOAD_ORDER_VERIFIED = False


def _find_bundled_libgomp_linux() -> Optional[Path]:
    """Locate a bundled ``libgomp.so.1`` without importing heavy packages like torch CUDA."""
    candidates: list[Path] = []
    try:
        torch_spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError, OSError):
        torch_spec = None
    if torch_spec is not None:
        if torch_spec.origin:
            candidates.append(Path(torch_spec.origin).resolve().parent / "lib" / "libgomp.so.1")
        if torch_spec.submodule_search_locations:
            for loc in torch_spec.submodule_search_locations:
                candidates.append(Path(loc).resolve() / "lib" / "libgomp.so.1")

    for base in (Path(sys.prefix), Path(sys.exec_prefix)):
        candidates.append(base / "lib" / "libgomp.so.1")

    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _preload_lightgbm_linux() -> Optional[str]:
    """Safely preload ``libgomp.so.1`` for LightGBM on Linux when missing from default loader path."""
    global _PRELOAD_ATTEMPTED, _PRELOAD_FAILURE, _PRELOAD_ORDER_VERIFIED

    if _PRELOAD_ORDER_VERIFIED:
        return None
    if _PRELOAD_ATTEMPTED:
        return _PRELOAD_FAILURE

    _PRELOAD_ATTEMPTED = True

    if "lightgbm" in sys.modules:
        _PRELOAD_ORDER_VERIFIED = True
        return None

    try:
        lgbm_spec = importlib.util.find_spec("lightgbm")
    except (ImportError, ValueError, OSError):
        lgbm_spec = None
    if lgbm_spec is None:
        # Optional dependency is absent; capability registry and model loader report it cleanly.
        return None

    try:
        importlib.import_module("lightgbm")
        _PRELOAD_ORDER_VERIFIED = True
        return None
    except OSError as initial_exc:
        gomp_path = _find_bundled_libgomp_linux()
        if gomp_path is not None:
            try:
                ctypes.CDLL(str(gomp_path), mode=ctypes.RTLD_GLOBAL)
                importlib.import_module("lightgbm")
                _PRELOAD_ORDER_VERIFIED = True
                return None
            except (ImportError, OSError) as retry_exc:
                _PRELOAD_FAILURE = (
                    f"LightGBM runtime preload failed after loading '{gomp_path}': {retry_exc}"
                )
                return _PRELOAD_FAILURE
        _PRELOAD_FAILURE = f"LightGBM runtime preload failed: {initial_exc}"
        return _PRELOAD_FAILURE
    except ImportError as exc:
        _PRELOAD_FAILURE = f"LightGBM runtime preload failed: {exc}"
        return _PRELOAD_FAILURE


def preload_lightgbm_runtime() -> Optional[str]:
    """Safely initialize LightGBM's OpenMP runtime across Windows and Linux.

    On Windows, LightGBM's DLL imports ``vcomp140.dll``. If scikit-learn's private
    copy has already been loaded, the LightGBM DLL can bind to that copy and
    fail inside its C API while setting dataset metadata. Loading LightGBM
    first lets Windows resolve its runtime dependency before scikit-learn is
    imported. When that order is already lost, do not invoke the unsafe native
    path; return a message that the candidate evaluator can report explicitly.

    On Linux, if ``libgomp.so.1`` is absent from the system dynamic linker path,
    discover a bundled ``libgomp.so.1`` (e.g., from installed ``torch/lib``
    without importing ``torch``) and load it via ``RTLD_GLOBAL`` before importing
    ``lightgbm``, or surface the exact ``OSError`` message.
    """
    global _PRELOAD_ATTEMPTED, _PRELOAD_FAILURE, _PRELOAD_ORDER_VERIFIED

    if sys.platform.startswith("linux"):
        return _preload_lightgbm_linux()
    if sys.platform != "win32":
        return None
    if _PRELOAD_ORDER_VERIFIED:
        return None
    if _PRELOAD_ATTEMPTED:
        return _PRELOAD_FAILURE

    _PRELOAD_ATTEMPTED = True

    from threadpoolctl import threadpool_info

    sklearn_vcomp_loaded = any(
        pool.get("user_api") == "openmp"
        and str(pool.get("prefix", "")).lower() == "vcomp"
        and "sklearn" in str(pool.get("filepath", "")).lower()
        for pool in threadpool_info()
    )
    if sklearn_vcomp_loaded:
        _PRELOAD_FAILURE = (
            "LightGBM is unavailable in this Windows process because "
            "scikit-learn's bundled vcomp140.dll is already loaded and AMDE "
            "cannot verify a safe OpenMP DLL load order. Restart the process "
            "and import AMDE before scikit-learn's native runtime is loaded."
        )
        return _PRELOAD_FAILURE

    if "lightgbm" in sys.modules:
        # LightGBM was imported before scikit-learn's private OpenMP runtime
        # became visible. Preserve that established load order on later calls.
        _PRELOAD_ORDER_VERIFIED = True
        return None

    try:
        importlib.import_module("lightgbm")
        _PRELOAD_ORDER_VERIFIED = True
    except ModuleNotFoundError as exc:
        if exc.name == "lightgbm":
            # The dependency is optional to some direct source/API use cases;
            # the existing model loader will report a missing LightGBM install.
            return None
        _PRELOAD_FAILURE = f"LightGBM runtime preload failed: {exc}"
    except (ImportError, OSError) as exc:
        _PRELOAD_FAILURE = f"LightGBM runtime preload failed: {exc}"

    return _PRELOAD_FAILURE
