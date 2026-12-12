"""Native runtime loading safeguards for supported AMDE backends."""

from __future__ import annotations

import importlib
import sys
from typing import Optional

_PRELOAD_ATTEMPTED = False
_PRELOAD_FAILURE: Optional[str] = None
_PRELOAD_ORDER_VERIFIED = False


def preload_lightgbm_runtime() -> Optional[str]:
    """Load LightGBM before scikit-learn's private OpenMP runtime on Windows.

    LightGBM's Windows DLL imports ``vcomp140.dll``. If scikit-learn's private
    copy has already been loaded, the LightGBM DLL can bind to that copy and
    fail inside its C API while setting dataset metadata. Loading LightGBM
    first lets Windows resolve its runtime dependency before scikit-learn is
    imported. When that order is already lost, do not invoke the unsafe native
    path; return a message that the candidate evaluator can report explicitly.
    """
    global _PRELOAD_ATTEMPTED, _PRELOAD_FAILURE, _PRELOAD_ORDER_VERIFIED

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
