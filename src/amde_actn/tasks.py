"""Declarative, allowlisted offline task & benchmark suite registry for ACTN.

Zero remote code execution, zero dataset downloads, zero neural network training,
and zero eager heavy-ML imports at module load.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

from amde_actn import BENCHMARK_SUITE_VERSION
from amde_actn.constants import DEFAULT_TASK_MAX_MEMORY_MB, DEFAULT_TASK_MAX_WALL_S

CC0_SYNTHETIC_LICENSE = "CC0-1.0 (in-memory deterministic synthetic dataset)"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_version: str
    suite: str
    category: str
    dataset_source: str
    license: str
    seed: int | None
    n_samples: int
    n_features: int
    metric_definitions: tuple[str, ...]
    max_wall_s: float
    max_memory_mb: float
    expected_output_schema: str
    amde_version_constraint: str
    executor_key: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_version": self.task_version,
            "suite": self.suite,
            "category": self.category,
            "dataset_source": self.dataset_source,
            "license": self.license,
            "seed": self.seed,
            "input_shape": [self.n_samples, self.n_features],
            "metric_definitions": list(self.metric_definitions),
            "resource_limits": {
                "max_wall_s": self.max_wall_s,
                "max_memory_mb": self.max_memory_mb,
            },
            "expected_output_schema": self.expected_output_schema,
            "amde_version_constraint": self.amde_version_constraint,
            "description": self.description,
        }


class ActnTaskError(RuntimeError):
    """Structured failure raised by an allowlisted ACTN task executor."""

    def __init__(self, category: str, stage: str, message: str) -> None:
        super().__init__(message)
        self.category = category
        self.stage = stage
        self.message = message


def _try_import_ml() -> tuple[Any, Any, Any, Any]:
    try:
        import numpy as np  # type: ignore[import-not-found]
        from sklearn import datasets as sk_datasets  # type: ignore[import-not-found]
        from sklearn.model_selection import train_test_split  # type: ignore[import-not-found]
        from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
    except ImportError as exc:
        raise ActnTaskError(
            "COMPATIBILITY_ISSUE",
            "import",
            f"Optional ML runtime dependency missing ({exc}). Install `amde-automl[v8-classic]`.",
        ) from exc
    return np, sk_datasets, train_test_split, AdaptiveDiscoveryEngine


def _check_finite_metrics(metrics: dict[str, Any], *, task_kind: str) -> None:
    if task_kind == "classification":
        auc = metrics.get("roc_auc")
        if auc is not None and (not isinstance(auc, (int, float)) or not math.isfinite(float(auc)) or not (0.0 <= float(auc) <= 1.0)):
            raise ActnTaskError("INVALID_OUTPUT", "validation", f"Invalid classification roc_auc: {auc!r}")
        acc = metrics.get("accuracy")
        if acc is None or not isinstance(acc, (int, float)) or not math.isfinite(float(acc)) or not (0.0 <= float(acc) <= 1.0):
            raise ActnTaskError("INVALID_OUTPUT", "validation", f"Invalid classification accuracy: {acc!r}")
    else:
        if "roc_auc" in metrics:
            raise ActnTaskError("INVALID_OUTPUT", "validation", "Regression task unexpectedly emitted roc_auc")
        rmse = metrics.get("rmse")
        if rmse is None or not isinstance(rmse, (int, float)) or not math.isfinite(float(rmse)) or float(rmse) < 0.0:
            raise ActnTaskError("INVALID_OUTPUT", "validation", f"Invalid regression rmse: {rmse!r}")


# --- Allowlisted Executors (never dynamically loaded from untrusted input) ---


def _exec_compat_python(_spec: TaskSpec, _ctx: dict[str, Any]) -> dict[str, Any]:
    vi = sys.version_info
    ok = (3, 10) <= (vi.major, vi.minor) < (3, 15)
    if not ok:
        raise ActnTaskError("COMPATIBILITY_ISSUE", "python_check", f"Unsupported Python {vi.major}.{vi.minor}; expected >=3.10,<3.15")
    return {"python_minor": f"{vi.major}.{vi.minor}", "supported": True}


def _exec_compat_lazy_import(spec: TaskSpec, _ctx: dict[str, Any]) -> dict[str, Any]:
    code = (
        "import json, sys, amde_v8, amde_v8.cli; "
        "heavy = sorted(m for m in ('numpy','scipy','sklearn','pandas','torch','lightgbm','xgboost','catboost') if m in sys.modules); "
        "print(json.dumps({'amde_v8_version': amde_v8.__version__, 'heavy_loaded': heavy}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=min(spec.max_wall_s, 30.0))
    if proc.returncode != 0:
        raise ActnTaskError("IMPORT_FAILURE", "lazy_import", (proc.stderr or proc.stdout).strip()[:500])
    import json

    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if info["heavy_loaded"]:
        raise ActnTaskError("COMPATIBILITY_ISSUE", "lazy_import", f"Eager heavy ML imports detected: {info['heavy_loaded']}")
    return {"heavy_ml_loaded_count": 0, "amde_v8_version": info["amde_v8_version"]}


def _exec_compat_cli_info_doctor(spec: TaskSpec, _ctx: dict[str, Any]) -> dict[str, Any]:
    import json

    timeout = min(spec.max_wall_s, 30.0)
    r_info = subprocess.run([sys.executable, "-m", "amde_v8", "info"], capture_output=True, text=True, timeout=timeout)
    if r_info.returncode != 0:
        raise ActnTaskError("COMPATIBILITY_ISSUE", "cli_info", f"python -m amde_v8 info failed rc={r_info.returncode}: {r_info.stderr[:300]}")
    info = json.loads(r_info.stdout)
    r_doc = subprocess.run([sys.executable, "-m", "amde_v8", "doctor"], capture_output=True, text=True, timeout=timeout)
    if r_doc.returncode != 0:
        raise ActnTaskError("COMPATIBILITY_ISSUE", "cli_doctor", f"python -m amde_v8 doctor failed rc={r_doc.returncode}: {r_doc.stderr[:300]}")
    return {
        "cli_info_ok": True,
        "cli_doctor_ok": True,
        "cli_version": str(info.get("version", "unknown")),
    }


def _exec_compat_input_validation(_spec: TaskSpec, _ctx: dict[str, Any]) -> dict[str, Any]:
    try:
        from amde_v75.core import ValidationError
        from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
    except ImportError as exc:
        raise ActnTaskError("IMPORT_FAILURE", "import", str(exc)) from exc

    with tempfile.TemporaryDirectory(prefix="actn_val_") as td:
        eng = AdaptiveDiscoveryEngine(td)
        bad_task_rejected = False
        try:
            eng.discover_tabular([[1.0, 2.0]], [0], task="unsupported_task", time_budget_s=2.0)
        except ValidationError:
            bad_task_rejected = True
        bad_budget_rejected = False
        try:
            eng.discover_tabular([[1.0, 2.0]], [0], task="classification", time_budget_s=-1.0)
        except ValidationError:
            bad_budget_rejected = True
    if not (bad_task_rejected and bad_budget_rejected):
        raise ActnTaskError(
            "INVALID_OUTPUT",
            "input_validation",
            f"Validation rejection failed (bad_task={bad_task_rejected}, bad_budget={bad_budget_rejected})",
        )
    return {"bad_task_rejected": True, "bad_budget_rejected": True}


def _exec_compat_optional_deps(_spec: TaskSpec, _ctx: dict[str, Any]) -> dict[str, Any]:
    import importlib.metadata as md

    present: dict[str, str] = {}
    missing: list[str] = []
    for pkg in ("numpy", "scipy", "scikit-learn", "psutil", "lightgbm", "xgboost", "catboost", "torch"):
        try:
            present[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            missing.append(pkg)
    return {"present_count": len(present), "missing_optional_count": len(missing), "present": present, "missing": missing}


def _run_classification_task(
    spec: TaskSpec,
    ctx: dict[str, Any],
    *,
    n_classes: int,
    weights: list[float] | None = None,
    flip_y: float = 0.01,
    class_sep: float = 1.5,
) -> dict[str, Any]:
    np, sk_datasets, train_test_split, AdaptiveDiscoveryEngine = _try_import_ml()
    seed = int(ctx.get("seed_override") if ctx.get("seed_override") is not None else (spec.seed or 42))
    budget = float(min(float(ctx.get("time_budget_s", 6.0)), spec.max_wall_s))
    n_jobs = max(1, int(ctx.get("max_threads", 1)))
    n_info = min(spec.n_features, max(4, n_classes + 2))
    X, y = sk_datasets.make_classification(
        n_samples=spec.n_samples,
        n_features=spec.n_features,
        n_informative=n_info,
        n_redundant=min(2, max(0, spec.n_features - n_info)),
        n_classes=n_classes,
        n_clusters_per_class=1,
        weights=weights,
        flip_y=flip_y,
        class_sep=class_sep,
        random_state=seed,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    with tempfile.TemporaryDirectory(prefix="actn_clf_") as td:
        rep = AdaptiveDiscoveryEngine(td).discover_tabular(
            X_tr,
            y_tr,
            X_test=X_te,
            y_test=y_te,
            task="classification",
            run_id=f"actn-{spec.task_id}-{seed}",
            dataset_id=spec.task_id,
            time_budget_s=budget,
            seed=seed,
            n_jobs=n_jobs,
            include_optional_gbdt=False,
        )
    metrics = dict(rep.test_metrics or {})
    _check_finite_metrics(metrics, task_kind="classification")
    # Ensure no non-finite values leaked into report metrics
    for k, v in list(metrics.items()):
        if isinstance(v, float) and not math.isfinite(v):
            raise ActnTaskError("INVALID_OUTPUT", "metrics", f"Non-finite metric {k}={v!r}")
    out: dict[str, Any] = {
        "engine_status": rep.status,
        "verification_status": rep.verification_status,
        "elapsed_ms": round(float(rep.elapsed_ms), 2),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    for k in ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "roc_auc", "brier", "ece"):
        if k in metrics:
            out[k] = metrics[k]
    return out


def _run_regression_task(spec: TaskSpec, ctx: dict[str, Any], *, noise: float = 5.0, target_scale: float = 1.0) -> dict[str, Any]:
    np, sk_datasets, train_test_split, AdaptiveDiscoveryEngine = _try_import_ml()
    seed = int(ctx.get("seed_override") if ctx.get("seed_override") is not None else (spec.seed or 42))
    budget = float(min(float(ctx.get("time_budget_s", 6.0)), spec.max_wall_s))
    n_jobs = max(1, int(ctx.get("max_threads", 1)))
    X, y = sk_datasets.make_regression(
        n_samples=spec.n_samples,
        n_features=spec.n_features,
        n_informative=min(spec.n_features, 6),
        noise=noise,
        random_state=seed,
    )
    y = np.asarray(y, dtype=np.float64) * target_scale
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    with tempfile.TemporaryDirectory(prefix="actn_reg_") as td:
        rep = AdaptiveDiscoveryEngine(td).discover_tabular(
            X_tr,
            y_tr,
            X_test=X_te,
            y_test=y_te,
            task="regression",
            run_id=f"actn-{spec.task_id}-{seed}",
            dataset_id=spec.task_id,
            time_budget_s=budget,
            seed=seed,
            n_jobs=n_jobs,
            include_optional_gbdt=False,
        )
    metrics = dict(rep.test_metrics or {})
    _check_finite_metrics(metrics, task_kind="regression")
    out: dict[str, Any] = {
        "engine_status": rep.status,
        "verification_status": rep.verification_status,
        "elapsed_ms": round(float(rep.elapsed_ms), 2),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    for k in ("rmse", "mae", "r2"):
        if k in metrics:
            out[k] = metrics[k]
    return out


def _exec_determinism_binary(spec: TaskSpec, ctx: dict[str, Any]) -> dict[str, Any]:
    m1 = _run_classification_task(spec, ctx, n_classes=2, class_sep=1.5)
    m2 = _run_classification_task(spec, ctx, n_classes=2, class_sep=1.5)
    keys = [k for k in ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "roc_auc") if k in m1 and k in m2]
    mismatches = [k for k in keys if m1[k] != m2[k]]
    if mismatches:
        raise ActnTaskError(
            "NON_DETERMINISTIC",
            "determinism_compare",
            f"Same-seed repeat differed on metrics {mismatches}: run1={m1}, run2={m2}",
        )
    return {"exact_match": True, "compared_metrics": keys, "roc_auc": m1.get("roc_auc"), "accuracy": m1.get("accuracy")}


def _exec_determinism_regression(spec: TaskSpec, ctx: dict[str, Any]) -> dict[str, Any]:
    m1 = _run_regression_task(spec, ctx, noise=5.0, target_scale=1.0)
    m2 = _run_regression_task(spec, ctx, noise=5.0, target_scale=1.0)
    keys = [k for k in ("rmse", "mae", "r2") if k in m1 and k in m2]
    mismatches = [k for k in keys if m1[k] != m2[k]]
    if mismatches:
        raise ActnTaskError(
            "NON_DETERMINISTIC",
            "determinism_compare",
            f"Same-seed regression repeat differed on metrics {mismatches}: run1={m1}, run2={m2}",
        )
    return {"exact_match": True, "compared_metrics": keys, "rmse": m1.get("rmse")}


def _exec_runtime_binary(spec: TaskSpec, ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _run_classification_task(spec, ctx, n_classes=2, class_sep=1.2)
    wall = round(time.perf_counter() - t0, 4)
    res["measured_wall_s"] = wall
    return res


def _exec_runtime_regression(spec: TaskSpec, ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _run_regression_task(spec, ctx, noise=10.0, target_scale=1.0)
    wall = round(time.perf_counter() - t0, 4)
    res["measured_wall_s"] = wall
    return res


EXECUTOR_REGISTRY: dict[str, Callable[[TaskSpec, dict[str, Any]], dict[str, Any]]] = {
    "compat_python": _exec_compat_python,
    "compat_lazy_import": _exec_compat_lazy_import,
    "compat_cli_info_doctor": _exec_compat_cli_info_doctor,
    "compat_input_validation": _exec_compat_input_validation,
    "compat_optional_deps": _exec_compat_optional_deps,
    "quick_binary": lambda s, c: _run_classification_task(s, c, n_classes=2, class_sep=1.5),
    "quick_multiclass": lambda s, c: _run_classification_task(s, c, n_classes=3, class_sep=1.5),
    "quick_regression": lambda s, c: _run_regression_task(s, c, noise=5.0, target_scale=1.0),
    "quick_determinism": _exec_determinism_binary,
    "bin_linear_sep": lambda s, c: _run_classification_task(s, c, n_classes=2, class_sep=2.0),
    "bin_imbalanced": lambda s, c: _run_classification_task(s, c, n_classes=2, weights=[0.85, 0.15], class_sep=1.2),
    "bin_noisy_highdim": lambda s, c: _run_classification_task(s, c, n_classes=2, flip_y=0.1, class_sep=0.9),
    "multi_balanced_3c": lambda s, c: _run_classification_task(s, c, n_classes=3, class_sep=1.6),
    "multi_overlapping_5c": lambda s, c: _run_classification_task(s, c, n_classes=5, class_sep=1.1),
    "reg_linear_noisy": lambda s, c: _run_regression_task(s, c, noise=15.0, target_scale=1.0),
    "reg_scaled_large": lambda s, c: _run_regression_task(s, c, noise=25.0, target_scale=10000.0),
    "rt_binary": _exec_runtime_binary,
    "rt_regression": _exec_runtime_regression,
    "repro_binary": _exec_determinism_binary,
    "repro_regression": _exec_determinism_regression,
}


def _make_task_registry() -> dict[str, TaskSpec]:
    v = BENCHMARK_SUITE_VERSION
    specs = [
        # --- Quick Test suite (offline, lightweight, zero neural nets) ---
        TaskSpec("compat.python_version", v, "quick_test", "compatibility", "runtime_probe", CC0_SYNTHETIC_LICENSE, None, 0, 0, ("supported",), 10.0, 256.0, "compat_bool_v1", ">=8.0.0", "compat_python", "Verify Python version is in supported >=3.10,<3.15 range."),
        TaskSpec("compat.amde_import_lazy", v, "quick_test", "compatibility", "subprocess_probe", CC0_SYNTHETIC_LICENSE, None, 0, 0, ("heavy_ml_loaded_count",), 30.0, 512.0, "compat_lazy_v1", ">=8.0.0", "compat_lazy_import", "Verify amde_v8 imports without eagerly loading heavy ML libraries."),
        TaskSpec("compat.cli_info_doctor", v, "quick_test", "compatibility", "subprocess_probe", CC0_SYNTHETIC_LICENSE, None, 0, 0, ("cli_info_ok", "cli_doctor_ok"), 30.0, 512.0, "compat_cli_v1", ">=8.0.0", "compat_cli_info_doctor", "Verify `python -m amde_v8 info` and `doctor` exit 0 offline."),
        TaskSpec("compat.input_validation", v, "quick_test", "correctness", "synthetic_invalid_args", CC0_SYNTHETIC_LICENSE, None, 1, 2, ("bad_task_rejected", "bad_budget_rejected"), 20.0, 512.0, "compat_validation_v1", ">=8.0.0", "compat_input_validation", "Verify invalid task and negative budget raise ValidationError."),
        TaskSpec("compat.optional_deps_probe", v, "compatibility", "compatibility", "importlib_metadata", CC0_SYNTHETIC_LICENSE, None, 0, 0, ("present_count", "missing_optional_count"), 10.0, 256.0, "compat_deps_v1", ">=8.0.0", "compat_optional_deps", "Report installed vs missing optional packages without failing."),
        TaskSpec("quick.binary_clf_synthetic", v, "quick_test", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 42, 180, 10, ("accuracy", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "quick_binary", "Synthetic binary classification smoke & quality check."),
        TaskSpec("quick.multiclass_clf_synthetic", v, "quick_test", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 42, 180, 10, ("accuracy", "roc_auc", "f1_macro"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "quick_multiclass", "Synthetic 3-class classification smoke & quality check."),
        TaskSpec("quick.regression_synthetic", v, "quick_test", "predictive_quality", "sklearn.make_regression", CC0_SYNTHETIC_LICENSE, 42, 160, 8, ("rmse", "mae", "r2"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "reg_metrics_v1", ">=8.0.0", "quick_regression", "Synthetic regression smoke & quality check (ensures roc_auc omitted)."),
        TaskSpec("quick.determinism_check", v, "quick_test", "reproducibility", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 42, 120, 8, ("exact_match",), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "repro_check_v1", ">=8.0.0", "quick_determinism", "Run binary task twice with identical seed and compare metrics."),
        # --- Standard Benchmark Suites ---
        TaskSpec("std.bin.linear_sep_v1", v, "binary_classification", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 101, 240, 12, ("accuracy", "balanced_accuracy", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "bin_linear_sep", "Well-separated binary tabular synthetic task."),
        TaskSpec("std.bin.imbalanced_v1", v, "binary_classification", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 102, 260, 12, ("accuracy", "balanced_accuracy", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "bin_imbalanced", "Imbalanced 85/15 binary tabular synthetic task."),
        TaskSpec("std.bin.noisy_highdim_v1", v, "binary_classification", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 103, 220, 24, ("accuracy", "balanced_accuracy", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "bin_noisy_highdim", "Noisy higher-dimensional binary tabular synthetic task."),
        TaskSpec("std.multi.balanced_3c_v1", v, "multiclass_classification", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 201, 240, 12, ("accuracy", "f1_macro", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "multi_balanced_3c", "Balanced 3-class synthetic classification task."),
        TaskSpec("std.multi.overlapping_5c_v1", v, "multiclass_classification", "predictive_quality", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 202, 300, 14, ("accuracy", "f1_macro", "roc_auc", "log_loss"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "clf_metrics_v1", ">=8.0.0", "multi_overlapping_5c", "Overlapping 5-class synthetic classification task."),
        TaskSpec("std.reg.linear_noisy_v1", v, "regression", "predictive_quality", "sklearn.make_regression", CC0_SYNTHETIC_LICENSE, 301, 240, 12, ("rmse", "mae", "r2"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "reg_metrics_v1", ">=8.0.0", "reg_linear_noisy", "Noisy linear synthetic regression task."),
        TaskSpec("std.reg.scaled_large_target_v1", v, "regression", "predictive_quality", "sklearn.make_regression", CC0_SYNTHETIC_LICENSE, 302, 240, 12, ("rmse", "mae", "r2"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "reg_metrics_v1", ">=8.0.0", "reg_scaled_large", "Large target scale (1e4) regression task guarding TD-003."),
        TaskSpec("rt.binary_timing_mem_v1", v, "runtime_memory", "runtime", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 401, 300, 16, ("measured_wall_s", "elapsed_ms", "accuracy"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "runtime_v1", ">=8.0.0", "rt_binary", "Binary runtime wall-clock and memory observation task."),
        TaskSpec("rt.regression_timing_mem_v1", v, "runtime_memory", "runtime", "sklearn.make_regression", CC0_SYNTHETIC_LICENSE, 402, 300, 16, ("measured_wall_s", "elapsed_ms", "rmse"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "runtime_v1", ">=8.0.0", "rt_regression", "Regression runtime wall-clock and memory observation task."),
        TaskSpec("repro.binary_repeat_v1", v, "reproducibility", "reproducibility", "sklearn.make_classification", CC0_SYNTHETIC_LICENSE, 501, 160, 10, ("exact_match", "roc_auc"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "repro_check_v1", ">=8.0.0", "repro_binary", "Repeat identical-seed binary discovery and verify metric equality."),
        TaskSpec("repro.regression_repeat_v1", v, "reproducibility", "reproducibility", "sklearn.make_regression", CC0_SYNTHETIC_LICENSE, 502, 160, 10, ("exact_match", "rmse"), DEFAULT_TASK_MAX_WALL_S, DEFAULT_TASK_MAX_MEMORY_MB, "repro_check_v1", ">=8.0.0", "repro_regression", "Repeat identical-seed regression discovery and verify metric equality."),
    ]
    return {s.task_id: s for s in specs}


TASK_REGISTRY: dict[str, TaskSpec] = _make_task_registry()

SUITE_DEFINITIONS: dict[str, tuple[str, ...]] = {
    "quick_test": (
        "compat.python_version",
        "compat.amde_import_lazy",
        "compat.cli_info_doctor",
        "compat.input_validation",
        "quick.binary_clf_synthetic",
        "quick.multiclass_clf_synthetic",
        "quick.regression_synthetic",
        "quick.determinism_check",
    ),
    "compatibility": (
        "compat.python_version",
        "compat.amde_import_lazy",
        "compat.cli_info_doctor",
        "compat.input_validation",
        "compat.optional_deps_probe",
    ),
    "binary_classification": (
        "std.bin.linear_sep_v1",
        "std.bin.imbalanced_v1",
        "std.bin.noisy_highdim_v1",
    ),
    "multiclass_classification": (
        "std.multi.balanced_3c_v1",
        "std.multi.overlapping_5c_v1",
    ),
    "regression": (
        "std.reg.linear_noisy_v1",
        "std.reg.scaled_large_target_v1",
    ),
    "runtime_memory": (
        "rt.binary_timing_mem_v1",
        "rt.regression_timing_mem_v1",
    ),
    "reproducibility": (
        "repro.binary_repeat_v1",
        "repro.regression_repeat_v1",
    ),
}


def list_suites() -> list[dict[str, Any]]:
    return [
        {
            "suite": name,
            "version": BENCHMARK_SUITE_VERSION,
            "task_count": len(tids),
            "tasks": list(tids),
        }
        for name, tids in SUITE_DEFINITIONS.items()
    ]


def resolve_suite_tasks(suite: str, task_ids: list[str] | None = None) -> list[TaskSpec]:
    """Resolve an allowlisted suite or task subset; reject unregistered names."""
    if suite not in SUITE_DEFINITIONS:
        raise ValueError(f"Unknown benchmark suite: {suite!r}. Allowed: {sorted(SUITE_DEFINITIONS)}")
    if not task_ids:
        return [TASK_REGISTRY[tid] for tid in SUITE_DEFINITIONS[suite]]
    resolved: list[TaskSpec] = []
    for tid in task_ids:
        if tid not in TASK_REGISTRY:
            raise ValueError(f"Unregistered/disallowed task_id: {tid!r}")
        resolved.append(TASK_REGISTRY[tid])
    return resolved


def get_task_spec(task_id: str) -> TaskSpec:
    if task_id not in TASK_REGISTRY:
        raise ValueError(f"Unregistered/disallowed task_id: {task_id!r}")
    return TASK_REGISTRY[task_id]


# --- Metric Comparison Policy for Independent Reproduction (verify-rerun) ---
# Mode is one of: "exact", "tolerance", or "non_comparable".
# Tolerance policy compares abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b), 1e-12)).
METRIC_COMPARISON_POLICY: dict[str, dict[str, Any]] = {
    # Exact reproducibility / correctness / compatibility metrics
    "supported": {"mode": "exact"},
    "heavy_ml_loaded_count": {"mode": "exact"},
    "cli_info_ok": {"mode": "exact"},
    "cli_doctor_ok": {"mode": "exact"},
    "bad_task_rejected": {"mode": "exact"},
    "bad_budget_rejected": {"mode": "exact"},
    "exact_match": {"mode": "exact"},
    "engine_status": {"mode": "exact"},
    "verification_status": {"mode": "exact"},
    "n_train": {"mode": "exact"},
    "n_test": {"mode": "exact"},
    # Predictive quality — classification (tolerance-based across minor BLAS/platform variance)
    "accuracy": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    "balanced_accuracy": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    "f1_macro": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    "roc_auc": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    "log_loss": {"mode": "tolerance", "abs_tol": 0.05, "rel_tol": 0.05},
    "brier": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    "ece": {"mode": "tolerance", "abs_tol": 0.05, "rel_tol": 0.0},
    # Predictive quality — regression (rejects material drift in RMSE/MAE/R2)
    "rmse": {"mode": "tolerance", "abs_tol": 1e-4, "rel_tol": 0.02},
    "mae": {"mode": "tolerance", "abs_tol": 1e-4, "rel_tol": 0.02},
    "r2": {"mode": "tolerance", "abs_tol": 0.02, "rel_tol": 0.0},
    # Hardware-dependent / informational (never compared as predictive correctness)
    "elapsed_ms": {"mode": "non_comparable"},
    "measured_wall_s": {"mode": "non_comparable"},
    "present": {"mode": "non_comparable"},
    "missing": {"mode": "non_comparable"},
    "present_count": {"mode": "non_comparable"},
    "missing_optional_count": {"mode": "non_comparable"},
    "compared_metrics": {"mode": "non_comparable"},
    "cli_version": {"mode": "non_comparable"},
    "amde_v8_version": {"mode": "non_comparable"},
    "python_minor": {"mode": "non_comparable"},
}

REQUIRED_COMPARABLE_METRICS_BY_SCHEMA: dict[str, tuple[str, ...]] = {
    "compat_bool_v1": ("supported",),
    "compat_lazy_v1": ("heavy_ml_loaded_count",),
    "compat_cli_v1": ("cli_info_ok", "cli_doctor_ok"),
    "compat_validation_v1": ("bad_task_rejected", "bad_budget_rejected"),
    "compat_deps_v1": (),
    "clf_metrics_v1": ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "roc_auc"),
    "reg_metrics_v1": ("rmse", "mae", "r2"),
    "repro_check_v1": ("exact_match",),
    "runtime_v1": (),
}

ALLOWED_OPTIONAL_COMPARABLE_BY_SCHEMA: dict[str, tuple[str, ...]] = {
    "clf_metrics_v1": ("brier", "ece", "engine_status", "verification_status", "n_train", "n_test"),
    "reg_metrics_v1": ("engine_status", "verification_status", "n_train", "n_test"),
    "repro_check_v1": ("accuracy", "roc_auc", "rmse"),
    "runtime_v1": ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "roc_auc", "brier", "ece", "rmse", "mae", "r2", "engine_status", "verification_status", "n_train", "n_test"),
}


def get_comparable_metric_spec(spec: TaskSpec) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required_comparable_keys, optional_comparable_keys)` for a registered TaskSpec."""
    req = list(REQUIRED_COMPARABLE_METRICS_BY_SCHEMA.get(spec.expected_output_schema, ()))
    if spec.expected_output_schema == "runtime_v1":
        for mk in spec.metric_definitions:
            if mk in METRIC_COMPARISON_POLICY and METRIC_COMPARISON_POLICY[mk]["mode"] != "non_comparable" and mk not in req:
                req.append(mk)
    elif spec.expected_output_schema == "repro_check_v1":
        for mk in spec.metric_definitions:
            if mk in ("roc_auc", "rmse", "accuracy") and mk not in req:
                req.append(mk)
    opt = tuple(k for k in ALLOWED_OPTIONAL_COMPARABLE_BY_SCHEMA.get(spec.expected_output_schema, ()) if k not in req)
    return tuple(req), opt
