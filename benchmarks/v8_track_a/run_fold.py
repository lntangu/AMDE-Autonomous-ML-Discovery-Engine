#!/usr/bin/env python3
"""AMDE V8 Track-A Isolated Fold Runner (OpenML AMLB Constrained Cohort).

Executes a single `(framework, task_id, fold_idx)` inside a clean subprocess,
records exact cgroup v2 limits and oom_kill deltas, enforces strict anti-leakage
(y_test is never accessed until after fit() and predict()/predict_proba() finish),
and outputs one structured JSON record with separate quality and efficiency fields.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any


def _read_cgroup_text(rel: str) -> str | None:
    p = Path("/sys/fs/cgroup") / rel
    try:
        return p.read_text(encoding="utf-8").strip() if p.is_file() else None
    except OSError:
        return None


def _read_oom_kill_count() -> int | None:
    txt = _read_cgroup_text("memory.events")
    if not txt:
        return None
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "oom_kill":
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def get_cgroup_info() -> dict[str, Any]:
    peak_raw = _read_cgroup_text("memory.peak")
    peak_mib = round(int(peak_raw) / (1024.0 * 1024.0), 2) if (peak_raw and peak_raw.isdigit()) else None
    return {
        "cpu_max": _read_cgroup_text("cpu.max"),
        "memory_max": _read_cgroup_text("memory.max"),
        "memory_swap_max": _read_cgroup_text("memory.swap.max"),
        "memory_peak_mib": peak_mib,
        "oom_kill": _read_oom_kill_count(),
    }


def _align_proba(proba: Any, model_classes: Any, all_classes: list[Any]) -> Any:
    import numpy as np

    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1 and len(all_classes) == 2:
        arr = arr[:, 0]
    if arr.ndim == 1:
        p1 = np.clip(np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
        arr = np.column_stack([1.0 - p1, p1])
    n_rows = arr.shape[0]
    n_cls = len(all_classes)
    aligned = np.zeros((n_rows, n_cls), dtype=np.float64)
    idx_map = {str(c): i for i, c in enumerate(all_classes)}
    if model_classes is not None:
        for col_i, c in enumerate(list(model_classes)):
            if col_i < arr.shape[1] and str(c) in idx_map:
                aligned[:, idx_map[str(c)]] = arr[:, col_i]
    else:
        lim = min(arr.shape[1], n_cls)
        aligned[:, :lim] = arr[:, :lim]
    aligned = np.nan_to_num(aligned, nan=1.0 / n_cls, posinf=1.0, neginf=0.0)
    aligned = np.clip(aligned, 1e-15, 1.0 - 1e-15)
    row_sum = aligned.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum <= 0.0, 1.0, row_sum)
    return aligned / row_sum


def _encode_numeric_train_only(X_train: Any, X_test: Any) -> tuple[Any, Any]:
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c]) and not pd.api.types.is_bool_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    Xtr = X_train.copy()
    Xte = X_test.copy()
    for c in cat_cols:
        Xtr[c] = Xtr[c].astype(object).where(Xtr[c].notna(), np.nan)
        Xte[c] = Xte[c].astype(object).where(Xte[c].notna(), np.nan)
        Xtr[c] = Xtr[c].map(lambda v: v if (v is np.nan or (isinstance(v, float) and math.isnan(v))) else str(v))
        Xte[c] = Xte[c].map(lambda v: v if (v is np.nan or (isinstance(v, float) and math.isnan(v))) else str(v))
    Xtr_np = np.asarray(ct.fit_transform(Xtr), dtype=np.float64)
    Xte_np = np.asarray(ct.transform(Xte), dtype=np.float64)
    Xtr_np = np.nan_to_num(Xtr_np, nan=0.0, posinf=0.0, neginf=0.0)
    Xte_np = np.nan_to_num(Xte_np, nan=0.0, posinf=0.0, neginf=0.0)
    return Xtr_np, Xte_np


def _sanitize_df_for_framework(X_train: Any, X_test: Any, *, cast_categories_to_str: bool = False) -> tuple[Any, Any]:
    import pandas as pd

    Xtr = X_train.copy()
    Xte = X_test.copy()
    if cast_categories_to_str:
        for c in Xtr.columns:
            if isinstance(Xtr[c].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(Xtr[c]) or pd.api.types.is_bool_dtype(Xtr[c]):
                Xtr[c] = Xtr[c].astype("string").fillna("__MISSING__").astype(str)
                Xte[c] = Xte[c].astype("string").fillna("__MISSING__").astype(str)
    return Xtr, Xte


def _load_dataset_fold(task_id: int, fold_idx: int, cache_dir: Path, synthetic_kind: str | None = None) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    if synthetic_kind:
        from sklearn.datasets import make_classification, make_regression
        from sklearn.model_selection import train_test_split

        if synthetic_kind == "binary":
            X, y = make_classification(n_samples=220, n_features=10, n_informative=6, n_classes=2, random_state=42)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42 + fold_idx)
            kind = "binary"
            classes = [0, 1]
        elif synthetic_kind == "multiclass":
            X, y = make_classification(n_samples=240, n_features=12, n_informative=8, n_classes=3, random_state=42)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42 + fold_idx)
            kind = "multiclass"
            classes = [0, 1, 2]
        else:
            X, y = make_regression(n_samples=220, n_features=10, n_informative=6, noise=5.0, random_state=42)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42 + fold_idx)
            kind = "regression"
            classes = []
        cols = [f"f{i}" for i in range(X_tr.shape[1])]
        return {
            "task_id": -1,
            "name": f"synthetic_{synthetic_kind}",
            "kind": kind,
            "classes": classes,
            "X_train": pd.DataFrame(X_tr, columns=cols),
            "y_train": pd.Series(y_tr, name="target"),
            "X_test": pd.DataFrame(X_te, columns=cols),
            "y_test": pd.Series(y_te, name="target"),
        }

    import openml

    openml.config.set_root_cache_directory(str(cache_dir))
    task = openml.tasks.get_task(task_id, download_splits=True, download_data=True, download_qualities=True)
    X, y = task.get_X_and_y(dataset_format="dataframe")
    train_idx, test_idx = task.get_train_test_split_indices(repeat=0, fold=fold_idx)
    X_tr = X.iloc[train_idx].reset_index(drop=True)
    X_te = X.iloc[test_idx].reset_index(drop=True)
    y_tr = y.iloc[train_idx].reset_index(drop=True)
    y_te = y.iloc[test_idx].reset_index(drop=True)

    is_reg = "regression" in str(task.task_type).lower()
    if is_reg:
        kind = "regression"
        classes: list[Any] = []
        y_tr = pd.to_numeric(y_tr, errors="raise").astype(np.float64)
        y_te = pd.to_numeric(y_te, errors="raise").astype(np.float64)
    else:
        classes = sorted(list(pd.Series(y_tr).dropna().unique().tolist()), key=lambda v: str(v))
        # Ensure all observed task labels map stably.
        if len(classes) == 2:
            kind = "binary"
        else:
            kind = "multiclass"
    return {
        "task_id": task_id,
        "name": task.get_dataset().name,
        "kind": kind,
        "classes": classes,
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
    }


def _model_size_kib(obj: Any, workdir: Path) -> float | None:
    if workdir.exists():
        total = sum(p.stat().st_size for p in workdir.rglob("*") if p.is_file())
        if total > 0:
            return round(total / 1024.0, 2)
    try:
        buf = io.BytesIO()
        pickle.dump(obj, buf)
        return round(len(buf.getvalue()) / 1024.0, 2)
    except Exception:
        return None


def _run_framework_inner(
    framework: str,
    data: dict[str, Any],
    budget_s: int,
    seed: int,
    n_jobs: int,
    tmp_dir: Path,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        log_loss,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        roc_auc_score,
    )

    kind = data["kind"]
    X_tr_raw = data["X_train"]
    X_te_raw = data["X_test"]
    y_tr_raw = data["y_train"]
    y_te_raw = data["y_test"]
    classes = data["classes"]
    is_cls = kind in ("binary", "multiclass")

    # Anti-leakage: do NOT pass y_te_raw into any framework block.
    cls_to_int = {str(c): i for i, c in enumerate(classes)}
    if is_cls:
        y_tr_int = np.array([cls_to_int[str(v)] for v in y_tr_raw], dtype=np.int64)
        int_classes = list(range(len(classes)))
    else:
        y_tr_int = np.asarray(y_tr_raw, dtype=np.float64)
        int_classes = []

    fit_t0 = time.perf_counter()
    cpu_t0 = time.process_time()
    model_dir = tmp_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    y_pred: Any = None
    y_proba: Any = None
    pred_single_ms = 0.0
    pred_batch_ms = 0.0
    size_kib: float | None = None
    model_meta: dict[str, Any] = {}

    if framework in ("amde_v8_automl", "amde_v7_1_1"):
        from amde import AMDEClassifier, AMDERegressor

        X_tr_fw, X_te_fw = _sanitize_df_for_framework(X_tr_raw, X_te_raw, cast_categories_to_str=False)
        ledger_p = tmp_dir / "ledger.sqlite3"
        if is_cls:
            model = AMDEClassifier(
                time_budget_s=budget_s,
                random_state=seed,
                n_jobs=n_jobs,
                device="cpu",
                metric="balanced_accuracy",
                ledger_path=str(ledger_p),
            )
            model.fit(X_tr_fw, y_tr_int)
            fit_s = time.perf_counter() - fit_t0
            t1 = time.perf_counter()
            _ = model.predict_proba(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = model.predict_proba(X_te_fw)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, getattr(model, "classes_", int_classes), int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            model = AMDERegressor(
                time_budget_s=budget_s,
                random_state=seed,
                n_jobs=n_jobs,
                device="cpu",
                metric="neg_rmse",
                ledger_path=str(ledger_p),
            )
            model.fit(X_tr_fw, y_tr_int)
            fit_s = time.perf_counter() - fit_t0
            t1 = time.perf_counter()
            _ = model.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(model.predict(X_te_fw), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(model, model_dir)
        model_meta["best_metric_optimized"] = "balanced_accuracy" if is_cls else "neg_rmse"

    elif framework == "flaml":
        from flaml import AutoML

        X_tr_fw, X_te_fw = _sanitize_df_for_framework(X_tr_raw, X_te_raw, cast_categories_to_str=False)
        for c in X_tr_fw.columns:
            if pd.api.types.is_object_dtype(X_tr_fw[c]) or pd.api.types.is_string_dtype(X_tr_fw[c]):
                X_tr_fw[c] = X_tr_fw[c].astype("category")
                X_te_fw[c] = pd.Categorical(X_te_fw[c], categories=X_tr_fw[c].cat.categories)
        automl = AutoML()
        metric = "roc_auc" if kind == "binary" else ("log_loss" if kind == "multiclass" else "rmse")
        task_name = "classification" if is_cls else "regression"
        automl.fit(
            X_train=X_tr_fw,
            y_train=y_tr_int,
            task=task_name,
            metric=metric,
            time_budget=budget_s,
            n_jobs=n_jobs,
            seed=seed,
            verbose=0,
            log_file_name="",
        )
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = automl.predict_proba(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = automl.predict_proba(X_te_fw)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, getattr(automl, "classes_", int_classes), int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = automl.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(automl.predict(X_te_fw), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(automl, model_dir)
        model_meta["best_estimator"] = str(getattr(automl, "best_estimator", ""))
        model_meta["best_metric_optimized"] = metric

    elif framework == "autogluon_tabular":
        from autogluon.tabular import TabularPredictor

        X_tr_fw, X_te_fw = _sanitize_df_for_framework(X_tr_raw, X_te_raw, cast_categories_to_str=False)
        tr_df = X_tr_fw.copy()
        tr_df["__amde_target__"] = y_tr_int
        metric = "roc_auc" if kind == "binary" else ("log_loss" if kind == "multiclass" else "root_mean_squared_error")
        problem_type = "binary" if kind == "binary" else ("multiclass" if kind == "multiclass" else "regression")
        predictor = TabularPredictor(
            label="__amde_target__",
            problem_type=problem_type,
            eval_metric=metric,
            path=str(model_dir),
            verbosity=0,
        )
        predictor.fit(
            train_data=tr_df,
            time_limit=budget_s,
            num_cpus=n_jobs,
            num_gpus=0,
            ag_args_fit={"random_seed": seed},
        )
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = predictor.predict_proba(X_te_fw.iloc[[0]], as_pandas=True)
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p_df = predictor.predict_proba(X_te_fw, as_pandas=True)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p_df.to_numpy(), list(raw_p_df.columns), int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = predictor.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(predictor.predict(X_te_fw), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(None, model_dir)
        model_meta["best_metric_optimized"] = metric

    elif framework == "lightautoml":
        from lightautoml.automl.presets.tabular_presets import TabularAutoML
        from lightautoml.tasks import Task

        X_tr_fw, X_te_fw = _sanitize_df_for_framework(X_tr_raw, X_te_raw, cast_categories_to_str=True)
        tr_df = X_tr_fw.copy()
        tr_df["__amde_target__"] = y_tr_int
        task_name = "binary" if kind == "binary" else ("multiclass" if kind == "multiclass" else "reg")
        task_obj = Task(task_name)
        automl = TabularAutoML(
            task=task_obj,
            timeout=budget_s,
            cpu_limit=n_jobs,
            reader_params={"n_jobs": n_jobs, "random_state": seed},
            general_params={"use_algos": [["linear_l2", "lgb", "lgb_tuned", "cb", "cb_tuned"]]},
        )
        automl.fit_predict(tr_df, roles={"target": "__amde_target__"}, verbose=0)
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = automl.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = automl.predict(X_te_fw).data
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, int_classes, int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = automl.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(automl.predict(X_te_fw).data, dtype=np.float64).ravel()
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(automl, model_dir)
        model_meta["best_metric_optimized"] = task_name

    elif framework == "mljar_supervised":
        from supervised.automl import AutoML

        X_tr_fw, X_te_fw = _sanitize_df_for_framework(X_tr_raw, X_te_raw, cast_categories_to_str=False)
        mode = "Explain" if budget_s <= 60 else "Perform"
        eval_metric = "auc" if kind == "binary" else ("logloss" if kind == "multiclass" else "rmse")
        ml_task = "binary_classification" if kind == "binary" else ("multiclass_classification" if kind == "multiclass" else "regression")
        automl = AutoML(
            results_path=str(model_dir),
            mode=mode,
            total_time_limit=budget_s,
            eval_metric=eval_metric,
            ml_task=ml_task,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=0,
        )
        automl.fit(X_tr_fw, y_tr_int)
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = automl.predict_proba(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = automl.predict_proba(X_te_fw)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, int_classes, int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = automl.predict(X_te_fw.iloc[[0]])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(automl.predict(X_te_fw), dtype=np.float64).ravel()
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(None, model_dir)
        model_meta["best_metric_optimized"] = eval_metric

    elif framework in ("sklearn_rf", "sklearn_hgb"):
        Xtr_np, Xte_np = _encode_numeric_train_only(X_tr_raw, X_te_raw)
        if framework == "sklearn_rf":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            est = (
                RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs)
                if is_cls
                else RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=n_jobs)
            )
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

            est = (
                HistGradientBoostingClassifier(random_state=seed)
                if is_cls
                else HistGradientBoostingRegressor(random_state=seed)
            )
        est.fit(Xtr_np, y_tr_int)
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = est.predict_proba(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = est.predict_proba(Xte_np)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, getattr(est, "classes_", int_classes), int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = est.predict(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(est.predict(Xte_np), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(est, model_dir)
        model_meta["role"] = "reference_estimator_not_automl"

    elif framework == "tpot":
        import tpot

        Xtr_np, Xte_np = _encode_numeric_train_only(X_tr_raw, X_te_raw)
        max_time_min = max(0.5, budget_s / 60.0)
        est = tpot.TPOTEstimator(
            search_space="linear",
            scorers=["roc_auc"] if kind == "binary" else (["neg_log_loss"] if kind == "multiclass" else ["neg_root_mean_squared_error"]),
            scorers_weights=[1],
            classification=is_cls,
            max_time_mins=max_time_min,
            max_eval_time_mins=min(0.25, max_time_min / 2.0),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=0,
        )
        est.fit(Xtr_np, y_tr_int)
        fit_s = time.perf_counter() - fit_t0
        fitted = est.fitted_pipeline_
        if is_cls:
            t1 = time.perf_counter()
            _ = fitted.predict_proba(Xte_np[:1]) if hasattr(fitted, "predict_proba") else fitted.predict(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            if hasattr(fitted, "predict_proba"):
                raw_p = fitted.predict_proba(Xte_np)
                y_proba = _align_proba(raw_p, getattr(fitted, "classes_", int_classes), int_classes)
                y_pred = np.argmax(y_proba, axis=1)
            else:
                y_pred = np.asarray(fitted.predict(Xte_np), dtype=np.int64)
                y_proba = np.full((len(y_pred), len(int_classes)), 1e-6, dtype=np.float64)
                for idx, cls_i in enumerate(y_pred):
                    y_proba[idx, int(cls_i)] = 1.0
                y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        else:
            t1 = time.perf_counter()
            _ = fitted.predict(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(fitted.predict(Xte_np), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(fitted, model_dir)

    elif framework == "gama":
        from gama import GamaClassifier, GamaRegressor

        Xtr_np, Xte_np = _encode_numeric_train_only(X_tr_raw, X_te_raw)
        scoring = "roc_auc" if kind == "binary" else ("neg_log_loss" if kind == "multiclass" else "neg_root_mean_squared_error")
        est = (
            GamaClassifier(max_total_time=budget_s, scoring=scoring, n_jobs=n_jobs, random_state=seed)
            if is_cls
            else GamaRegressor(max_total_time=budget_s, scoring=scoring, n_jobs=n_jobs, random_state=seed)
        )
        est.fit(Xtr_np, y_tr_int)
        fit_s = time.perf_counter() - fit_t0
        if is_cls:
            t1 = time.perf_counter()
            _ = est.predict_proba(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            raw_p = est.predict_proba(Xte_np)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
            y_proba = _align_proba(raw_p, getattr(est, "classes_", int_classes), int_classes)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            t1 = time.perf_counter()
            _ = est.predict(Xte_np[:1])
            pred_single_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_pred = np.asarray(est.predict(Xte_np), dtype=np.float64)
            pred_batch_ms = (time.perf_counter() - t2) * 1000.0
        size_kib = _model_size_kib(est.model, model_dir)
    else:
        raise ValueError(f"Unknown framework: {framework!r}")

    cpu_s = time.process_time() - cpu_t0
    peak_rss_self_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    peak_rss_children_mib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 2)
    cg_peak_raw = _read_cgroup_text("memory.peak")
    cg_peak_mib = round(int(cg_peak_raw) / (1024.0 * 1024.0), 2) if (cg_peak_raw and cg_peak_raw.isdigit()) else None
    peak_rss_mib = cg_peak_mib if cg_peak_mib is not None else max(peak_rss_self_mib, peak_rss_children_mib)

    # Anti-leakage: evaluate y_te_raw ONLY here after fit & predict have fully completed.
    metrics: dict[str, Any] = {}
    if is_cls:
        y_te_mapped = np.array([cls_to_int.get(str(v), -1) for v in y_te_raw], dtype=np.int64)
        valid = y_te_mapped >= 0
        yt = y_te_mapped[valid]
        yp = y_pred[valid]
        pr = y_proba[valid]
        metrics["log_loss"] = round(float(log_loss(yt, pr, labels=int_classes)), 6)
        metrics["accuracy"] = round(float(accuracy_score(yt, yp)), 6)
        metrics["balanced_accuracy"] = round(float(balanced_accuracy_score(yt, yp)), 6)
        metrics["f1_macro"] = round(float(f1_score(yt, yp, average="macro", zero_division=0)), 6)
        if kind == "binary":
            try:
                metrics["roc_auc"] = round(float(roc_auc_score(yt, pr[:, 1])), 6)
            except ValueError:
                metrics["roc_auc"] = None
            metrics["primary_metric"] = "roc_auc"
            metrics["primary_value"] = metrics["roc_auc"]
            metrics["primary_higher_better"] = True
        else:
            metrics["primary_metric"] = "log_loss"
            metrics["primary_value"] = metrics["log_loss"]
            metrics["primary_higher_better"] = False
    else:
        yt = np.asarray(y_te_raw, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        if not np.all(np.isfinite(yp)):
            raise ValueError("Framework produced non-finite regression predictions")
        rmse = math.sqrt(float(mean_squared_error(yt, yp)))
        metrics["rmse"] = round(rmse, 6)
        metrics["mae"] = round(float(mean_absolute_error(yt, yp)), 6)
        metrics["r2"] = round(float(r2_score(yt, yp)), 6)
        metrics["primary_metric"] = "rmse"
        metrics["primary_value"] = metrics["rmse"]
        metrics["primary_higher_better"] = False

    return {
        "status": "OK",
        "metrics": metrics,
        "efficiency": {
            "fit_time_s": round(fit_s, 3),
            "cpu_time_s": round(cpu_s, 3),
            "predict_single_ms": round(pred_single_ms, 3),
            "predict_batch_ms": round(pred_batch_ms, 3),
            "peak_rss_mib": peak_rss_mib,
            "peak_rss_self_mib": peak_rss_self_mib,
            "peak_rss_children_mib": peak_rss_children_mib,
            "cgroup_memory_peak_mib": cg_peak_mib,
            "model_size_kib": size_kib,
            "n_test_rows": int(len(X_te_raw)),
            "n_train_rows": int(len(X_tr_raw)),
        },
        "model_meta": model_meta,
    }


def _child_main(args: argparse.Namespace) -> int:
    out_p = Path(args.out_json)
    cg_before = get_cgroup_info()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="amde_bench_") as td:
        data = _load_dataset_fold(args.task_id, args.fold_idx, Path(args.cache_dir), synthetic_kind=args.synthetic)
        res = _run_framework_inner(args.framework, data, args.budget_s, args.seed, args.n_jobs, Path(td))
    cg_after = get_cgroup_info()
    record = {
        "framework": args.framework,
        "task_id": data["task_id"],
        "task_name": data["name"],
        "kind": data["kind"],
        "fold_idx": args.fold_idx,
        "seed": args.seed,
        "budget_s": args.budget_s,
        "n_jobs": args.n_jobs,
        "wall_total_s": round(time.monotonic() - t0, 3),
        "cgroup_before": cg_before,
        "cgroup_after": cg_after,
        **res,
    }
    out_p.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True)
    ap.add_argument("--task-id", type=int, default=-1)
    ap.add_argument("--synthetic", choices=["binary", "multiclass", "regression"], default=None)
    ap.add_argument("--fold-idx", type=int, default=0)
    ap.add_argument("--budget-s", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--grace-s", type=int, default=25)
    ap.add_argument("--_inner", action="store_true")
    args = ap.parse_args()

    if args._inner:
        try:
            return _child_main(args)
        except Exception as exc:
            err_rec = {
                "framework": args.framework,
                "task_id": args.task_id,
                "kind": args.synthetic or "",
                "fold_idx": args.fold_idx,
                "seed": args.seed,
                "budget_s": args.budget_s,
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:500],
                "traceback_tail": traceback.format_exc()[-1000:],
            }
            Path(args.out_json).write_text(json.dumps(err_rec, sort_keys=True) + "\n", encoding="utf-8")
            return 1

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cg_before = get_cgroup_info()
    cmd = [
        sys.executable,
        __file__,
        "--_inner",
        "--framework", args.framework,
        "--task-id", str(args.task_id),
        "--fold-idx", str(args.fold_idx),
        "--budget-s", str(args.budget_s),
        "--seed", str(args.seed),
        "--n-jobs", str(args.n_jobs),
        "--cache-dir", args.cache_dir,
        "--out-json", str(out_p),
    ]
    if args.synthetic:
        cmd.extend(["--synthetic", args.synthetic])
    t0 = time.monotonic()
    hard_timeout = args.budget_s + args.grace_s
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        rc = proc.wait(timeout=hard_timeout)
        cg_after = get_cgroup_info()
        if out_p.is_file() and out_p.stat().st_size > 0:
            return rc
        oom_delta = None
        if cg_before.get("oom_kill") is not None and cg_after.get("oom_kill") is not None:
            oom_delta = cg_after["oom_kill"] - cg_before["oom_kill"]
        status = "OOM" if (oom_delta is not None and oom_delta > 0) else "CRASH"
        rec = {
            "framework": args.framework,
            "task_id": args.task_id,
            "fold_idx": args.fold_idx,
            "seed": args.seed,
            "budget_s": args.budget_s,
            "status": status,
            "returncode": rc,
            "oom_kill_delta": oom_delta,
            "wall_total_s": round(time.monotonic() - t0, 3),
            "cgroup_before": cg_before,
            "cgroup_after": cg_after,
            "error_msg": f"Child exited rc={rc} without output JSON (oom_kill_delta={oom_delta})",
        }
        out_p.write_text(json.dumps(rec, sort_keys=True) + "\n", encoding="utf-8")
        return 1
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        cg_after = get_cgroup_info()
        rec = {
            "framework": args.framework,
            "task_id": args.task_id,
            "fold_idx": args.fold_idx,
            "seed": args.seed,
            "budget_s": args.budget_s,
            "status": "TIMEOUT",
            "wall_total_s": round(time.monotonic() - t0, 3),
            "hard_timeout_s": hard_timeout,
            "cgroup_before": cg_before,
            "cgroup_after": cg_after,
            "error_msg": f"Hard timeout exceeded ({hard_timeout}s); process group killed",
        }
        out_p.write_text(json.dumps(rec, sort_keys=True) + "\n", encoding="utf-8")
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
