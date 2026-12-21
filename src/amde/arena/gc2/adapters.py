"""Competitor adapters for AMDE Global Championship II (Main Track + Track B)."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import random
import shutil
import socket
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np

from amde.v6.scheduler import scoped_thread_limits

from ..adapters.automl.base import AutoMLFitResult
from .protocol import FailureClass
from .registry import AMDEv71AutoMLAdapter, measure_peak_rss_mb


_VALID_TASK_TYPES = frozenset({"binary", "multiclass", "regression"})


def _pkg_version(dist_name: str, fallback: str = "unknown") -> str:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return fallback


def _to_dataframe(X: Any, cols: Optional[list[str]] = None) -> tuple[Any, list[str]]:
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        df = X.copy()
        names = [str(c) for c in df.columns]
        df.columns = names
        return df, names
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}")
    names = cols or [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=names), names


def _to_numeric_matrix(X: Any, fit_encoders: Optional[dict[str, dict[str, int]]] = None) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    import pandas as pd

    if not isinstance(X, pd.DataFrame):
        return np.asarray(X, dtype=np.float64), fit_encoders or {}

    df = X.copy()
    encoders = dict(fit_encoders) if fit_encoders is not None else {}
    fitting = fit_encoders is None
    for col in df.columns:
        dt = str(df[col].dtype)
        if (
            dt in ("object", "category", "string", "str", "bool", "boolean")
            or dt.startswith("datetime")
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(df[col].dtype)
        ):
            ser = df[col].astype("object").where(df[col].notna(), "__NA__").map(str)
            if fitting:
                cats = sorted(set(ser.tolist()))
                encoders[str(col)] = {c: i for i, c in enumerate(cats)}
            mapping = encoders.get(str(col), {})
            df[col] = ser.map(lambda v: mapping.get(v, -1)).astype(np.float64)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return df.to_numpy(dtype=np.float64, na_value=np.nan), encoders


def _validate_inputs(
    *,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    X_test: Any,
    task_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    if task_type not in _VALID_TASK_TYPES:
        raise ValueError(f"Unsupported task_type: {task_type!r}")
    if len(X_train) < 4:
        raise ValueError(f"Insufficient training rows: n_train={len(X_train)}")
    if X_test is None:
        raise ValueError("X_test must be provided for post-fit prediction.")
    y_tr = np.asarray(y_train)
    y_va = np.asarray(y_val)
    if len(y_tr) != len(X_train) or len(y_va) != len(X_val):
        raise ValueError("Feature/target row count mismatch in train or val split.")
    return y_tr, y_va


import re as _re

_STRICT_INT_LIKE_STR_RE = _re.compile(r"^-?(?:0|[1-9]\d*)(?:\.0*)?$")


def _is_bool_label(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _is_int_label(val: Any) -> bool:
    return not _is_bool_label(val) and isinstance(val, (int, np.integer))


def _is_float_label(val: Any) -> bool:
    return isinstance(val, (float, np.floating))


def _is_str_label(val: Any) -> bool:
    return isinstance(val, (str, np.str_))


def _typed_label_key(val: Any, *, numeric_schema: bool = False) -> tuple[str, Any]:
    if _is_bool_label(val):
        return ("bool", bool(val))
    if _is_int_label(val):
        return ("num", float(int(val))) if numeric_schema else ("int", int(val))
    if _is_float_label(val):
        fv = float(val)
        if not np.isfinite(fv):
            return ("nonfinite", str(val))
        norm = 0.0 if fv == 0.0 else fv
        if numeric_schema:
            return ("num", norm)
        return ("int", int(norm)) if norm.is_integer() else ("float", norm)
    if _is_str_label(val):
        return ("str", str(val))
    return ("obj", repr(val))


def _strict_numeric_token(val: Any) -> Optional[str]:
    """Canonical integer token ONLY for unambiguous numeric values/strings (rejects '001', bools, '1.5')."""
    if _is_bool_label(val):
        return None
    if _is_int_label(val):
        return str(int(val))
    if _is_float_label(val):
        fv = float(val)
        if np.isfinite(fv) and fv.is_integer():
            return "0" if fv == 0.0 else str(int(fv))
        return None
    if _is_str_label(val):
        s = str(val).strip()
        if not _STRICT_INT_LIKE_STR_RE.match(s):
            return None
        try:
            fv = float(s)
        except ValueError:
            return None
        if np.isfinite(fv) and fv.is_integer():
            return "0" if fv == 0.0 else str(int(fv))
    return None


def _build_unique_numeric_token_map(labels: list[Any], *, context: str = "classes") -> dict[str, Any]:
    """Build bijective numeric-equivalence token map; raise ValueError on canonical-token collision."""
    seen_exact: dict[tuple[str, Any], Any] = {}
    for c in labels:
        ek = _typed_label_key(c, numeric_schema=False)
        if ek not in seen_exact:
            seen_exact[ek] = c
    tok_map: dict[str, Any] = {}
    tok_src: dict[str, tuple[str, Any]] = {}
    for ek, c in seen_exact.items():
        tok = _strict_numeric_token(c)
        if tok is None:
            return {}
        if tok in tok_map and tok_src[tok] != ek:
            raise ValueError(
                f"Ambiguous canonical label collision in {context}: {tok_map[tok]!r} and {c!r} both map to {tok!r}."
            )
        tok_map[tok] = c
        tok_src[tok] = ek
    return tok_map


def _is_zero_based_index_vocab(est_list: list[Any]) -> bool:
    if not est_list:
        return False
    toks: list[int] = []
    for e in est_list:
        if _is_bool_label(e):
            return False
        if _is_int_label(e):
            toks.append(int(e))
        elif _is_float_label(e) and np.isfinite(float(e)) and float(e).is_integer():
            toks.append(int(float(e)))
        else:
            return False
    return sorted(toks) == list(range(len(est_list)))


def verify_proba_prediction_consistency(
    y_pred: Any,
    y_proba: Any,
    *,
    classes: np.ndarray,
) -> bool:
    """Verify argmax(y_proba) class labels match restored y_pred using authoritative class order."""
    pred_arr = np.asarray(y_pred)
    prob_arr = np.asarray(y_proba, dtype=np.float64)
    target_list = list(classes)
    if (
        pred_arr.ndim != 1
        or prob_arr.ndim != 2
        or prob_arr.shape[0] != len(pred_arr)
        or prob_arr.shape[1] != len(target_list)
        or not np.all(np.isfinite(prob_arr))
    ):
        return False
    argmax_labels = [target_list[int(i)] for i in np.argmax(prob_arr, axis=1)]
    return all(
        _typed_label_key(p, numeric_schema=False) == _typed_label_key(a, numeric_schema=False)
        for p, a in zip(pred_arr.tolist(), argmax_labels)
    )


def _restore_original_labels(
    preds: Any,
    *,
    classes: np.ndarray,
    estimator_classes: Any = None,
    target_dtype_kind: Optional[str] = None,
    strict: bool = False,
) -> np.ndarray:
    """Map integer-encoded or stringified predictions back to original `y_train` class labels.

    Preserves distinct string labels ('001', '1', '1.0', '1.') verbatim and fails closed
    (raises ValueError) on canonical-token collisions or missing encoder metadata when strict=True.
    """
    arr = np.asarray(preds)
    if arr.ndim != 1 or len(arr) == 0:
        return arr
    target_list = list(classes)
    inferred_kind = target_dtype_kind or np.asarray(classes).dtype.kind
    numeric_schema = inferred_kind in ("i", "u", "f") or (
        inferred_kind == "O"
        and len(target_list) > 0
        and all((_is_int_label(c) or _is_float_label(c)) for c in target_list)
    )

    # 1. Exact typed match (preserves '001' vs '1' vs '1.0' vs '1.' verbatim; merges int/float only under numeric_schema).
    target_exact_map: dict[tuple[str, Any], Any] = {}
    for c in target_list:
        ek = _typed_label_key(c, numeric_schema=numeric_schema)
        if ek in target_exact_map:
            raise ValueError(f"Duplicate authoritative target class key {ek!r} for {target_exact_map[ek]!r} and {c!r}.")
        target_exact_map[ek] = c

    arr_vals = arr.tolist()
    if all(_typed_label_key(v, numeric_schema=numeric_schema) in target_exact_map for v in arr_vals):
        # Preserve original array untouched if already matching authoritative types/values.
        if all(
            _typed_label_key(v, numeric_schema=False) in {_typed_label_key(c, numeric_schema=False) for c in target_list}
            for v in arr_vals
        ):
            return arr
        return np.asarray([target_exact_map[_typed_label_key(v, numeric_schema=numeric_schema)] for v in arr_vals])

    # 2. Explicit estimator_classes mapping (supports reversed/permuted orders and LabelEncoder 0..K-1).
    if estimator_classes is not None and len(estimator_classes) == len(target_list):
        est_list = list(estimator_classes)
        est_exact_map: dict[tuple[str, Any], int] = {}
        for i, ec in enumerate(est_list):
            ek = _typed_label_key(ec, numeric_schema=numeric_schema)
            if ek in est_exact_map:
                raise ValueError(f"Duplicate estimator class key {ek!r} in estimator_classes.")
            est_exact_map[ek] = i

        # 2a. Estimator classes match target classes directly (possibly reordered/reversed).
        if set(est_exact_map.keys()) == set(target_exact_map.keys()):
            if all(_typed_label_key(v, numeric_schema=numeric_schema) in est_exact_map for v in arr_vals):
                return np.asarray([target_exact_map[_typed_label_key(v, numeric_schema=numeric_schema)] for v in arr_vals])

        # 2b. Estimator classes are 0..K-1 indices (e.g. TPOT2/LabelEncoder).
        if _is_zero_based_index_vocab(est_list):
            sorted_targets = sorted(target_list, key=lambda x: str(x))
            idx_map = {int(float(ec)): i for i, ec in enumerate(est_list)}
            mapped_indices: list[int] = []
            all_valid_idx = True
            for v in arr_vals:
                tok = _strict_numeric_token(v)
                if tok is None or int(tok) not in idx_map:
                    all_valid_idx = False
                    break
                mapped_indices.append(int(tok))
            if all_valid_idx:
                return np.asarray([sorted_targets[i] for i in mapped_indices])

    # 3. Strict collision-free numeric-token equivalence (e.g. '0'/'1' vs 0/1, H2O '1.'/'2.'/'3.' vs '1'/'2'/'3').
    tok_map = _build_unique_numeric_token_map(target_list, context="target classes")
    if tok_map:
        arr_toks = [_strict_numeric_token(v) for v in arr_vals]
        if all(t is not None and t in tok_map for t in arr_toks):
            return np.asarray([tok_map[t] for t in arr_toks])  # type: ignore[index]

    # 4. Non-numeric 0..K-1 fallback when targets are purely non-numeric strings (e.g. ['bad','good'] vs [0,1]).
    # Refused when strict=True without explicit estimator_classes metadata.
    if (
        all(_is_int_label(v) or (_is_float_label(v) and np.isfinite(float(v)) and float(v).is_integer()) for v in arr_vals)
        and all(_is_str_label(c) and not _re.fullmatch(r"\s*-?\d+(?:\.\d*)?\s*", str(c)) for c in target_list)
    ):
        if strict and estimator_classes is None:
            raise ValueError(
                "Missing estimator_classes metadata required to restore integer-encoded predictions."
            )
        yi = [int(v) for v in arr_vals]
        if min(yi) >= 0 and max(yi) < len(target_list):
            sorted_targets = sorted(target_list, key=lambda x: str(x))
            return np.asarray([sorted_targets[i] for i in yi])

    if strict:
        raise ValueError(
            f"Cannot safely restore predictions onto authoritative classes {target_list!r} without ambiguity."
        )
    return arr


def _align_and_validate_proba(
    proba: Any,
    *,
    n_samples: int,
    classes: np.ndarray,
    estimator_classes: Any = None,
    y_pred: Any = None,
    verify_pred_argmax: bool = False,
) -> Optional[np.ndarray]:
    if proba is None:
        return None
    p = np.asarray(proba, dtype=np.float64)
    target_list = list(classes)
    if p.ndim == 1 and len(target_list) == 2:
        p = np.column_stack([1.0 - p, p])
    if p.ndim != 2 or p.shape[0] != n_samples or p.shape[1] != len(target_list):
        return None
    if not np.all(np.isfinite(p)):
        return None
    if estimator_classes is not None:
        est_list = list(estimator_classes)
        if len(est_list) != len(target_list):
            return None
        inferred_kind = np.asarray(classes).dtype.kind
        numeric_schema = inferred_kind in ("i", "u", "f") or (
            inferred_kind == "O"
            and len(target_list) > 0
            and all((_is_int_label(c) or _is_float_label(c)) for c in target_list)
        )
        # Check exact typed-key uniqueness first.
        est_pos_exact: dict[tuple[str, Any], int] = {}
        for i, ec in enumerate(est_list):
            ek = _typed_label_key(ec, numeric_schema=numeric_schema)
            if ek in est_pos_exact:
                raise ValueError(f"Duplicate estimator class key {ek!r} in estimator_classes.")
            est_pos_exact[ek] = i
        tgt_keys_exact = [_typed_label_key(c, numeric_schema=numeric_schema) for c in target_list]
        if len(set(tgt_keys_exact)) != len(target_list):
            raise ValueError("Duplicate class key in authoritative target classes.")

        if set(est_pos_exact.keys()) == set(tgt_keys_exact):
            idx = [est_pos_exact[tk] for tk in tgt_keys_exact]
            p = p[:, idx]
        elif _is_zero_based_index_vocab(est_list) and all(
            _is_str_label(c) and not _re.fullmatch(r"\s*-?\d+(?:\.\d*)?\s*", str(c)) for c in target_list
        ):
            sorted_targets = sorted(target_list, key=lambda x: str(x))
            est_idx_by_int = {int(float(ec)): i for i, ec in enumerate(est_list)}
            sorted_pos = { _typed_label_key(c, numeric_schema=False): i for i, c in enumerate(sorted_targets)}
            idx = [est_idx_by_int[sorted_pos[_typed_label_key(c, numeric_schema=False)]] for c in target_list]
            p = p[:, idx]
        else:
            # Collision-checked numeric-token alignment (e.g., H2O '1'/'2'/'3' vs '1.'/'2.'/'3.').
            est_tok_map = _build_unique_numeric_token_map(est_list, context="estimator_classes")
            tgt_tok_map = _build_unique_numeric_token_map(target_list, context="target classes")
            if est_tok_map and tgt_tok_map and set(est_tok_map.keys()) == set(tgt_tok_map.keys()):
                est_pos_tok = {_strict_numeric_token(ec): i for i, ec in enumerate(est_list)}
                idx = [est_pos_tok[_strict_numeric_token(c)] for c in target_list]  # type: ignore[index]
                p = p[:, idx]
            else:
                return None

    p = np.clip(p, 0.0, 1.0)
    row_sums = np.sum(p, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        return None
    p = p / row_sums
    if verify_pred_argmax and y_pred is not None:
        if not verify_proba_prediction_consistency(y_pred, p, classes=classes):
            raise ValueError("Aligned probability argmax does not match restored prediction labels.")
    return p


def _missing_pkg_result(entrant_id: str, pkg: str, exc: Exception) -> AutoMLFitResult:
    return AutoMLFitResult(
        entrant_id=entrant_id,
        status="not_installed",
        train_time_s=0.0,
        inference_time_s=0.0,
        peak_rss_mb=0.0,
        eval_trials=0,
        error=f"Package `{pkg}` is not installed: {exc}",
        metadata={"failure_class": FailureClass.INSTALL_FAILURE.value, "package_name": pkg},
    )


def _failure_result(
    entrant_id: str,
    exc: Exception,
    t0: float,
    pkg_name: str,
    pkg_ver: str,
) -> AutoMLFitResult:
    msg = f"{type(exc).__name__}: {exc}"
    low = msg.lower()
    if isinstance(exc, TimeoutError) or "timeout" in low or "timed out" in low:
        status = "timeout"
        fclass = FailureClass.TIMEOUT.value
    elif isinstance(exc, MemoryError) or "out of memory" in low or "oom" in low:
        status = "failed"
        fclass = FailureClass.ENTRANT_OOM.value
    elif isinstance(exc, ValueError) and "unsupported task" in low:
        status = "unsupported_task"
        fclass = FailureClass.UNSUPPORTED_TASK.value
    else:
        status = "failed"
        fclass = FailureClass.MODEL_FAILURE.value
    return AutoMLFitResult(
        entrant_id=entrant_id,
        status=status,
        train_time_s=round(time.perf_counter() - t0, 4),
        inference_time_s=0.0,
        peak_rss_mb=measure_peak_rss_mb(),
        eval_trials=0,
        error=msg,
        metadata={
            "failure_class": fclass,
            "package_name": pkg_name,
            "package_version": pkg_ver,
            "python_version": sys.version.split()[0],
        },
    )


def _meta(
    *,
    pkg_name: str,
    pkg_ver: str,
    cpu_time_s: float,
    budget_protocol: str,
    time_budget_s: float,
    max_workers: int,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "package_name": pkg_name,
        "package_version": pkg_ver,
        "python_version": sys.version.split()[0],
        "cpu_time_s": round(cpu_time_s, 4),
        "budget_protocol": budget_protocol,
        "time_budget_s": float(time_budget_s),
        "max_workers": int(max_workers),
        "failure_class": FailureClass.NONE.value,
    }
    if extra:
        out.update(extra)
    return out


class GC2AutoGluonAdapter:
    """GC2 Main Track adapter for AutoGluon Tabular (preserves native categorical DataFrames)."""

    entrant_id = "autogluon_tabular"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            import pandas as pd  # noqa: F401
            from autogluon.tabular import TabularPredictor  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "autogluon.tabular", exc)

        pkg_ver = _pkg_version("autogluon.tabular")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)
            df_tr["__target__"] = y_tr
            df_va["__target__"] = y_va

            prob_type = "regression" if task_type == "regression" else ("binary" if task_type == "binary" else "multiclass")
            eval_metric = "root_mean_squared_error" if task_type == "regression" else ("roc_auc" if task_type == "binary" else "log_loss")
            excl = None if importlib.util.find_spec("torch") is not None else ["NN_TORCH", "FASTAI"]

            with tempfile.TemporaryDirectory(prefix="gc2_ag_") as tmpdir:
                with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    predictor = TabularPredictor(
                        label="__target__",
                        problem_type=prob_type,
                        eval_metric=eval_metric,
                        path=str(Path(tmpdir) / "ag_models"),
                        verbosity=0,
                    ).fit(
                        train_data=df_tr,
                        tuning_data=df_va if len(df_va) > 0 else None,
                        num_bag_folds=0,
                        num_stack_levels=0,
                        time_limit=max(4.0, float(time_budget_s)),
                        presets="medium_quality",
                        excluded_model_types=excl,
                        num_cpus=max(1, int(max_workers)),
                        num_gpus=0,
                        verbosity=0,
                    )
                    train_time_s = round(time.perf_counter() - t0, 4)

                    classes = np.unique(y_tr)
                    val_pred = np.asarray(predictor.predict(df_va.drop(columns=["__target__"]), as_pandas=False)) if len(df_va) else None
                    val_proba = None
                    if len(df_va) and task_type in ("binary", "multiclass"):
                        vp = predictor.predict_proba(df_va.drop(columns=["__target__"]), as_multiclass=True)
                        val_proba = _align_and_validate_proba(vp[list(classes)] if all(c in vp.columns for c in classes) else vp, n_samples=len(df_va), classes=classes)

                    t_inf0 = time.perf_counter()
                    df_te, _ = _to_dataframe(X_test, cols)
                    test_pred = np.asarray(predictor.predict(df_te, as_pandas=False))
                    test_proba = None
                    if task_type in ("binary", "multiclass"):
                        tp = predictor.predict_proba(df_te, as_multiclass=True)
                        test_proba = _align_and_validate_proba(tp[list(classes)] if all(c in tp.columns for c in classes) else tp, n_samples=len(df_te), classes=classes)
                    inf_time_s = round(time.perf_counter() - t_inf0, 5)
                    cpu_time_s = time.process_time() - cpu0
                    models = list(predictor.model_names())

                return AutoMLFitResult(
                    entrant_id=self.entrant_id,
                    status="ok",
                    train_time_s=train_time_s,
                    inference_time_s=inf_time_s,
                    peak_rss_mb=measure_peak_rss_mb(),
                    y_val_pred=val_pred,
                    y_val_proba=val_proba,
                    y_test_pred=test_pred,
                    y_test_proba=test_proba,
                    eval_trials=max(1, len(models)),
                    metadata=_meta(
                        pkg_name="autogluon.tabular",
                        pkg_ver=pkg_ver,
                        cpu_time_s=cpu_time_s,
                        budget_protocol=budget_protocol,
                        time_budget_s=time_budget_s,
                        max_workers=max_workers,
                        extra={"models": models, "seed_note": int(seed)},
                    ),
                )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "autogluon.tabular", pkg_ver)


class GC2FLAMLAdapter:
    """GC2 Main Track adapter for Microsoft FLAML."""

    entrant_id = "flaml_automl"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from flaml import AutoML  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "flaml", exc)

        pkg_ver = _pkg_version("flaml")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            X_tr_arr, enc = _to_numeric_matrix(X_train)
            X_va_arr, _ = _to_numeric_matrix(X_val, enc)

            task_str = "regression" if task_type == "regression" else "classification"
            metric = "rmse" if task_type == "regression" else ("roc_auc" if task_type == "binary" else "log_loss")
            flaml_max_iter = None if budget_protocol == "compute_budget" else max(2, int(max_evals))

            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                automl = AutoML()
                fit_kwargs: dict[str, Any] = {
                    "X_train": X_tr_arr,
                    "y_train": y_tr,
                    "task": task_str,
                    "metric": metric,
                    "time_budget": max(2.0, float(time_budget_s)),
                    "max_iter": flaml_max_iter,
                    "n_jobs": max(1, int(max_workers)),
                    "seed": int(seed),
                    "verbose": 0,
                    "estimator_list": ["lgbm", "rf", "extra_tree", "xgboost"],
                }
                if len(X_va_arr) > 0:
                    fit_kwargs["X_val"] = X_va_arr
                    fit_kwargs["y_val"] = y_va
                automl.fit(**fit_kwargs)
                train_time_s = round(time.perf_counter() - t0, 4)

                classes = np.unique(y_tr)
                est_classes = getattr(automl, "classes_", None)
                val_pred = np.asarray(automl.predict(X_va_arr)) if len(X_va_arr) else None
                val_proba = (
                    _align_and_validate_proba(automl.predict_proba(X_va_arr), n_samples=len(X_va_arr), classes=classes, estimator_classes=est_classes)
                    if (len(X_va_arr) and task_type in ("binary", "multiclass"))
                    else None
                )
                t_inf0 = time.perf_counter()
                X_te_arr, _ = _to_numeric_matrix(X_test, enc)
                test_pred = np.asarray(automl.predict(X_te_arr))
                test_proba = (
                    _align_and_validate_proba(automl.predict_proba(X_te_arr), n_samples=len(X_te_arr), classes=classes, estimator_classes=est_classes)
                    if task_type in ("binary", "multiclass")
                    else None
                )
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

                track_iter = getattr(automl, "_track_iter", None)
                n_trials = (int(track_iter) + 1) if track_iter is not None else max(1, len(getattr(automl, "_config_history", {}) or {}))

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=n_trials,
                metadata=_meta(
                    pkg_name="flaml",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"best_estimator": getattr(automl, "best_estimator", None)},
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "flaml", pkg_ver)


class GC2H2OAutoMLAdapter:
    """GC2 Main Track adapter for open-source H2O AutoML (strictly pinned <3.48 OSS line)."""

    entrant_id = "h2o_automl_oss"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
        max_mem_mb: int = 1536,
    ) -> AutoMLFitResult:
        try:
            import h2o  # type: ignore
            from h2o.automl import H2OAutoML  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "h2o", exc)

        pkg_ver = _pkg_version("h2o")
        if pkg_ver.startswith("3.48") or pkg_ver.startswith("3.49"):
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="failed",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                eval_trials=0,
                error=f"Disallowed H2O version {pkg_ver}: enterprise license gate excluded; must pin 3.46.0.x OSS.",
                metadata={"failure_class": FailureClass.UNSUPPORTED_TASK.value, "package_version": pkg_ver},
            )
        if shutil.which("java") is None:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="incompatible",
                train_time_s=0.0,
                inference_time_s=0.0,
                peak_rss_mb=0.0,
                eval_trials=0,
                error="Java runtime (`java`) not available for H2O AutoML.",
                metadata={"failure_class": FailureClass.UNSUPPORTED_TASK.value, "package_version": pkg_ver},
            )

        t0 = time.perf_counter()
        cpu0 = time.process_time()
        ice_tmp: Optional[tempfile.TemporaryDirectory[str]] = None
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)
            df_tr["__target__"] = y_tr
            df_va["__target__"] = y_va

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                h2o_port = int(sock.getsockname()[1])
            ice_tmp = tempfile.TemporaryDirectory(prefix="gc2_h2o_")
            mem_mb = max(512, min(6144, int(max_mem_mb)))
            h2o.init(
                ip="127.0.0.1",
                port=h2o_port,
                start_h2o=True,
                strict_version_check=False,
                ice_root=ice_tmp.name,
                nthreads=max(1, int(max_workers)),
                max_mem_size=f"{mem_mb}M",
                verbose=False,
            )

            hf_tr = h2o.H2OFrame(df_tr)
            hf_va = h2o.H2OFrame(df_va) if len(df_va) else None
            if task_type in ("binary", "multiclass"):
                hf_tr["__target__"] = hf_tr["__target__"].asfactor()
                if hf_va is not None:
                    hf_va["__target__"] = hf_va["__target__"].asfactor()

            aml = H2OAutoML(
                max_runtime_secs=max(4, int(round(time_budget_s))),
                max_models=None if budget_protocol == "compute_budget" else max(2, int(max_evals)),
                seed=int(seed),
                nfolds=0 if hf_va is not None else 3,
                verbosity="warn",
            )
            train_kw: dict[str, Any] = {"x": cols, "y": "__target__", "training_frame": hf_tr}
            if hf_va is not None:
                train_kw["leaderboard_frame"] = hf_va
            aml.train(**train_kw)
            train_time_s = round(time.perf_counter() - t0, 4)

            if aml.leader is None:
                raise RuntimeError("H2OAutoML completed with no trained leader model before timeout.")

            classes = np.unique(y_tr)
            prob_col_names = [str(c) for c in classes]
            val_pred = None
            val_proba = None
            if hf_va is not None:
                vpdf = aml.leader.predict(hf_va).as_data_frame()
                val_pred = np.asarray(vpdf.iloc[:, 0])
                if task_type in ("binary", "multiclass"):
                    val_pred = _restore_original_labels(val_pred, classes=classes)
                if task_type in ("binary", "multiclass") and vpdf.shape[1] > 1:
                    v_prob_df = vpdf[prob_col_names] if all(col in vpdf.columns for col in prob_col_names) else vpdf.iloc[:, 1:]
                    val_proba = _align_and_validate_proba(v_prob_df.to_numpy(dtype=np.float64), n_samples=len(df_va), classes=classes)

            t_inf0 = time.perf_counter()
            df_te, _ = _to_dataframe(X_test, cols)
            hf_te = h2o.H2OFrame(df_te)
            tpdf = aml.leader.predict(hf_te).as_data_frame()
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = time.process_time() - cpu0

            test_pred = np.asarray(tpdf.iloc[:, 0])
            if task_type in ("binary", "multiclass"):
                test_pred = _restore_original_labels(test_pred, classes=classes)
            test_proba = None
            if task_type in ("binary", "multiclass") and tpdf.shape[1] > 1:
                t_prob_df = tpdf[prob_col_names] if all(col in tpdf.columns for col in prob_col_names) else tpdf.iloc[:, 1:]
                test_proba = _align_and_validate_proba(t_prob_df.to_numpy(dtype=np.float64), n_samples=len(df_te), classes=classes)

            lb_rows = int(aml.leaderboard.nrows) if aml.leaderboard is not None else 1
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=max(1, lb_rows),
                metadata=_meta(
                    pkg_name="h2o",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"leader_id": getattr(aml.leader, "model_id", None), "max_mem_size": f"{mem_mb}M", "port": h2o_port},
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "h2o", pkg_ver)
        finally:
            try:
                if h2o.connection() is not None:
                    h2o.cluster().shutdown(prompt=False)
            except Exception:
                pass
            time.sleep(1.0)
            if ice_tmp is not None:
                ice_tmp.cleanup()


class LightAutoMLAdapter:
    """GC2 Main Track adapter for LightAutoML (LAMA)."""

    entrant_id = "lightautoml"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from lightautoml.automl.presets.tabular_presets import TabularAutoML  # type: ignore
            from lightautoml.tasks import Task  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "lightautoml", exc)

        pkg_ver = _pkg_version("lightautoml")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)

            classes = np.unique(y_tr)
            if task_type == "regression":
                df_tr["__target__"] = y_tr.astype(np.float64)
                df_va["__target__"] = y_va.astype(np.float64)
                task_obj = Task("reg")
            else:
                class_map = {c: idx for idx, c in enumerate(classes)}
                df_tr["__target__"] = [class_map[v] for v in y_tr]
                df_va["__target__"] = [class_map[v] for v in y_va]
                task_obj = Task("binary" if task_type == "binary" else "multiclass")

            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                automl = TabularAutoML(
                    task=task_obj,
                    timeout=max(4, int(round(time_budget_s))),
                    cpu_limit=max(1, int(max_workers)),
                    gpu_ids=None,
                    general_params={"use_algos": [["linear_l2", "lgb", "lgb_tuned"]]},
                    tuning_params={"max_tuning_iter": max(5, int(max_evals))},
                )
                automl.fit_predict(
                    df_tr,
                    roles={"target": "__target__"},
                    valid_data=df_va if len(df_va) > 0 else None,
                    verbose=0,
                )
                train_time_s = round(time.perf_counter() - t0, 4)

                def _extract(pred_ds: Any, n_rows: int) -> tuple[np.ndarray, Optional[np.ndarray]]:
                    arr = np.asarray(pred_ds.data, dtype=np.float64)
                    if task_type == "regression":
                        return arr.reshape(-1), None
                    if task_type == "binary":
                        p1 = arr.reshape(-1)
                        probs = np.column_stack([1.0 - p1, p1])
                    else:
                        probs = arr
                    probs = _align_and_validate_proba(probs, n_samples=n_rows, classes=classes)
                    if probs is None:
                        raise RuntimeError("LightAutoML returned invalid classification probabilities.")
                    preds = classes[np.argmax(probs, axis=1)]
                    return preds, probs

                val_pred, val_proba = _extract(automl.predict(df_va), len(df_va)) if len(df_va) else (None, None)
                t_inf0 = time.perf_counter()
                df_te, _ = _to_dataframe(X_test, cols)
                test_pred, test_proba = _extract(automl.predict(df_te), len(df_te))
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=max(1, int(max_evals)),
                metadata=_meta(
                    pkg_name="lightautoml",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"seed": int(seed)},
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "lightautoml", pkg_ver)


class MLJARSupervisedAdapter:
    """GC2 Main Track adapter for mljar-supervised."""

    entrant_id = "mljar_supervised"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            import pandas as pd
            from supervised.automl import AutoML  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "mljar-supervised", exc)

        pkg_ver = _pkg_version("mljar-supervised")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)

            ml_task = "regression" if task_type == "regression" else ("binary_classification" if task_type == "binary" else "multiclass_classification")
            metric = "rmse" if task_type == "regression" else "logloss"
            classes = np.unique(y_tr)
            if len(df_va) > 0:
                df_comb = pd.concat([df_tr, df_va], ignore_index=True)
                y_comb = np.concatenate([y_tr, y_va])
                cv_arg: Any = [(np.arange(len(df_tr)), np.arange(len(df_tr), len(df_comb)))]
                val_strat = {"validation_type": "custom"}
            else:
                df_comb, y_comb, cv_arg = df_tr, y_tr, None
                val_strat = {"validation_type": "kfold", "k_folds": 3, "shuffle": True}

            with tempfile.TemporaryDirectory(prefix="gc2_mljar_") as tmpdir:
                with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    automl = AutoML(
                        results_path=str(Path(tmpdir) / "mljar_res"),
                        total_time_limit=max(4, int(round(time_budget_s))),
                        mode="Perform" if float(time_budget_s) >= 20.0 else "Explain",
                        ml_task=ml_task,
                        eval_metric=metric,
                        validation_strategy=val_strat,
                        explain_level=0,
                        n_jobs=max(1, int(max_workers)),
                        random_state=int(seed),
                        verbose=0,
                    )
                    automl.fit(df_comb, y_comb, cv=cv_arg)
                    train_time_s = round(time.perf_counter() - t0, 4)

                    val_pred = np.asarray(automl.predict(df_va)) if len(df_va) else None
                    if val_pred is not None and task_type in ("binary", "multiclass"):
                        val_pred = _restore_original_labels(val_pred, classes=classes)
                    val_proba = (
                        _align_and_validate_proba(automl.predict_proba(df_va), n_samples=len(df_va), classes=classes)
                        if (len(df_va) and task_type in ("binary", "multiclass"))
                        else None
                    )
                    t_inf0 = time.perf_counter()
                    df_te, _ = _to_dataframe(X_test, cols)
                    test_pred = np.asarray(automl.predict(df_te))
                    if task_type in ("binary", "multiclass"):
                        test_pred = _restore_original_labels(test_pred, classes=classes)
                    test_proba = (
                        _align_and_validate_proba(automl.predict_proba(df_te), n_samples=len(df_te), classes=classes)
                        if task_type in ("binary", "multiclass")
                        else None
                    )
                    inf_time_s = round(time.perf_counter() - t_inf0, 5)
                    cpu_time_s = time.process_time() - cpu0
                    n_models = len(getattr(automl, "_models", []) or []) or max(1, len(automl.get_leaderboard()))

                return AutoMLFitResult(
                    entrant_id=self.entrant_id,
                    status="ok",
                    train_time_s=train_time_s,
                    inference_time_s=inf_time_s,
                    peak_rss_mb=measure_peak_rss_mb(),
                    y_val_pred=val_pred,
                    y_val_proba=val_proba,
                    y_test_pred=test_pred,
                    y_test_proba=test_proba,
                    eval_trials=n_models,
                    metadata=_meta(
                        pkg_name="mljar-supervised",
                        pkg_ver=pkg_ver,
                        cpu_time_s=cpu_time_s,
                        budget_protocol=budget_protocol,
                        time_budget_s=time_budget_s,
                        max_workers=max_workers,
                    ),
                )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "mljar-supervised", pkg_ver)


class FEDOTAutoMLAdapter:
    """GC2 Main Track adapter for FEDOT."""

    entrant_id = "fedot_automl"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from fedot.api.main import Fedot  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "fedot", exc)

        pkg_ver = _pkg_version("fedot")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            y_tr, _ = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            X_tr_arr, enc = _to_numeric_matrix(X_train)
            X_va_arr, _ = _to_numeric_matrix(X_val, enc)
            problem = "regression" if task_type == "regression" else "classification"
            classes = np.unique(y_tr)

            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = Fedot(
                    problem=problem,
                    timeout=max(0.08, float(time_budget_s) / 60.0),
                    seed=int(seed),
                    logging_level=50,
                    n_jobs=max(1, int(max_workers)),
                )
                model.fit(features=X_tr_arr, target=y_tr)
                train_time_s = round(time.perf_counter() - t0, 4)

                val_pred = np.asarray(model.predict(features=X_va_arr)).reshape(-1) if len(X_va_arr) else None
                val_proba = None
                if len(X_va_arr) and task_type in ("binary", "multiclass"):
                    vp = model.predict_proba(features=X_va_arr, probs_for_all_classes=True)
                    val_proba = _align_and_validate_proba(vp, n_samples=len(X_va_arr), classes=classes)

                t_inf0 = time.perf_counter()
                X_te_arr, _ = _to_numeric_matrix(X_test, enc)
                test_pred = np.asarray(model.predict(features=X_te_arr)).reshape(-1)
                test_proba = None
                if task_type in ("binary", "multiclass"):
                    tp = model.predict_proba(features=X_te_arr, probs_for_all_classes=True)
                    test_proba = _align_and_validate_proba(tp, n_samples=len(X_te_arr), classes=classes)
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=1,
                metadata=_meta(
                    pkg_name="fedot",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "fedot", pkg_ver)


class GC2TPOT2Adapter:
    """GC2 Main Track adapter for TPOT (1.1.0+ TPOT2 graph architecture)."""

    entrant_id = "tpot2_automl"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from tpot import TPOTClassifier, TPOTEstimator, TPOTRegressor  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "tpot", exc)

        pkg_ver = _pkg_version("tpot")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            y_tr, _ = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            X_tr_arr, enc = _to_numeric_matrix(X_train)
            X_va_arr, _ = _to_numeric_matrix(X_val, enc)

            cls = TPOTRegressor if task_type == "regression" else TPOTClassifier
            sig = inspect.signature(cls.__init__)
            est_sig = inspect.signature(TPOTEstimator.__init__)
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            mins = max(0.08, float(time_budget_s) / 60.0)
            cand_kwargs: dict[str, Any] = {
                "max_time_mins": mins,
                "max_eval_time_mins": max(0.04, mins * 0.4),
                "cv": 3,
                "n_jobs": max(1, int(max_workers)),
                "random_state": int(seed),
                "verbose": 0,
            }
            if "processes" in sig.parameters or (accepts_var_kw and "processes" in est_sig.parameters):
                # Avoid Dask subprocess spawning overhead/PID pressure under gVisor runsc containers.
                cand_kwargs["processes"] = False
            if task_type == "binary":
                cand_kwargs["scorers"] = ["roc_auc"]
            elif task_type == "multiclass":
                cand_kwargs["scorers"] = ["neg_log_loss"]
            else:
                cand_kwargs["scorers"] = ["neg_mean_squared_error"]
            filtered = {
                k: v
                for k, v in cand_kwargs.items()
                if k in sig.parameters or (accepts_var_kw and k in est_sig.parameters)
            }

            classes = np.unique(y_tr)
            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = cls(**filtered)
                est.fit(X_tr_arr, y_tr)
                train_time_s = round(time.perf_counter() - t0, 4)

                est_classes = getattr(est, "classes_", None)
                val_pred = np.asarray(est.predict(X_va_arr)) if len(X_va_arr) else None
                if val_pred is not None and task_type in ("binary", "multiclass"):
                    val_pred = _restore_original_labels(val_pred, classes=classes, estimator_classes=est_classes)
                val_proba = (
                    _align_and_validate_proba(est.predict_proba(X_va_arr), n_samples=len(X_va_arr), classes=classes, estimator_classes=est_classes)
                    if (len(X_va_arr) and task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                t_inf0 = time.perf_counter()
                X_te_arr, _ = _to_numeric_matrix(X_test, enc)
                test_pred = np.asarray(est.predict(X_te_arr))
                if task_type in ("binary", "multiclass"):
                    test_pred = _restore_original_labels(test_pred, classes=classes, estimator_classes=est_classes)
                test_proba = (
                    _align_and_validate_proba(est.predict_proba(X_te_arr), n_samples=len(X_te_arr), classes=classes, estimator_classes=est_classes)
                    if (task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            eval_df = getattr(est, "evaluated_individuals", None)
            n_trials = int(len(eval_df)) if eval_df is not None else 1
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=max(1, n_trials),
                metadata=_meta(
                    pkg_name="tpot",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "tpot", pkg_ver)


class PyCaretCoreAdapter:
    """GC2 Main Track adapter for PyCaret (pycaret-core 3.5.0+)."""

    entrant_id = "pycaret_core"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from pycaret.classification import ClassificationExperiment  # type: ignore
            from pycaret.regression import RegressionExperiment  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "pycaret-core", exc)

        pkg_ver = _pkg_version("pycaret-core", _pkg_version("pycaret"))
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)
            df_tr["__target__"] = y_tr

            classes = np.unique(y_tr)
            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if task_type == "regression":
                    exp: Any = RegressionExperiment()
                    sort_metric = "RMSE"
                else:
                    exp = ClassificationExperiment()
                    sort_metric = "AUC" if task_type == "binary" else "Accuracy"

                exp.setup(
                    data=df_tr,
                    target="__target__",
                    test_data=df_va.assign(__target__=y_va) if len(df_va) > 0 else None,
                    index=False,
                    preprocess=True,
                    session_id=int(seed),
                    n_jobs=max(1, int(max_workers)),
                    use_gpu=False,
                    html=False,
                    system_log=False,
                    log_experiment=False,
                    verbose=False,
                )
                if task_type == "multiclass" and hasattr(exp, "add_metric"):
                    from sklearn.metrics import log_loss as _sk_log_loss

                    def _mc_log_loss(yt: Any, yp: Any) -> float:
                        return float(_sk_log_loss(yt, yp, labels=classes))

                    try:
                        exp.add_metric(
                            id="logloss",
                            name="Log Loss",
                            score_func=_mc_log_loss,
                            target="pred_proba",
                            greater_is_better=False,
                        )
                        sort_metric = "Log Loss"
                    except (RuntimeError, ValueError, TypeError):
                        sort_metric = "Accuracy"
                best = exp.compare_models(
                    fold=3,
                    sort=sort_metric,
                    n_select=1,
                    budget_time=max(0.08, float(time_budget_s) / 60.0),
                    turbo=True,
                    verbose=False,
                )
                train_time_s = round(time.perf_counter() - t0, 4)

                def _predict_exp(df_in: Any) -> tuple[np.ndarray, Optional[np.ndarray]]:
                    if task_type == "regression":
                        out_df = exp.predict_model(best, data=df_in, verbose=False)
                        return np.asarray(out_df["prediction_label"], dtype=np.float64), None
                    out_df = exp.predict_model(best, data=df_in, raw_score=True, verbose=False)
                    score_cols = [f"prediction_score_{c}" for c in classes]
                    if all(sc in out_df.columns for sc in score_cols):
                        probs = _align_and_validate_proba(out_df[score_cols].to_numpy(dtype=np.float64), n_samples=len(df_in), classes=classes)
                    elif task_type == "binary" and "prediction_score" in out_df.columns:
                        # Binary PyCaret fallback when only predicted-class confidence is emitted
                        p_win = out_df["prediction_score"].to_numpy(dtype=np.float64)
                        lbl = out_df["prediction_label"].to_numpy()
                        p1 = np.where(lbl == classes[1], p_win, 1.0 - p_win)
                        probs = _align_and_validate_proba(np.column_stack([1.0 - p1, p1]), n_samples=len(df_in), classes=classes)
                    else:
                        probs = None
                    return _restore_original_labels(np.asarray(out_df["prediction_label"]), classes=classes), probs

                val_pred, val_proba = _predict_exp(df_va) if len(df_va) else (None, None)
                t_inf0 = time.perf_counter()
                df_te, _ = _to_dataframe(X_test, cols)
                test_pred, test_proba = _predict_exp(df_te)
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0
                lb = exp.pull()
                n_trials = int(len(lb)) if lb is not None else 1

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=max(1, n_trials),
                metadata=_meta(
                    pkg_name="pycaret-core",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"best_model_type": type(best).__name__},
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "pycaret-core", pkg_ver)


class BlueCastAdapter:
    """GC2 Main Track adapter for BlueCast (bluecast==1.6.x)."""

    entrant_id = "bluecast_automl"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            import os

            os.environ.setdefault("MPLBACKEND", "Agg")
            from bluecast.blueprints.cast import BlueCast  # type: ignore
            from bluecast.blueprints.cast_regression import BlueCastRegression  # type: ignore
            from bluecast.config.training_config import TrainingConfig  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "bluecast", exc)

        pkg_ver = _pkg_version("bluecast")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            random.seed(int(seed))
            np.random.seed(int(seed))
            y_tr, y_va = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            df_tr, cols = _to_dataframe(X_train)
            df_va, _ = _to_dataframe(X_val, cols)
            df_tr["__target__"] = y_tr

            tc = TrainingConfig()
            tc.global_random_state = int(seed)
            tc.hyperparameter_tuning_max_runtime_secs = max(5, int(round(time_budget_s)))
            tc.hyperparameter_tuning_rounds = max(5, int(max_evals)) if budget_protocol != "compute_budget" else 25
            tc.hypertuning_cv_folds = 3
            tc.autotune_on_device = "cpu"
            tc.calculate_shap_values = False
            tc.plot_hyperparameter_tuning_overview = False
            tc.enable_grid_search_fine_tuning = False
            tc.show_detailed_tuning_logs = False

            classes = np.unique(y_tr)
            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if task_type == "regression":
                    model: Any = BlueCastRegression(class_problem="regression", conf_training=tc)
                    model.fit(df_tr, target_col="__target__")
                    train_time_s = round(time.perf_counter() - t0, 4)

                    val_pred = np.asarray(model.predict(df_va.copy()), dtype=np.float64).reshape(-1) if len(df_va) else None
                    val_proba = None
                    t_inf0 = time.perf_counter()
                    df_te, _ = _to_dataframe(X_test, cols)
                    test_pred = np.asarray(model.predict(df_te.copy()), dtype=np.float64).reshape(-1)
                    test_proba = None
                else:
                    model = BlueCast(class_problem="binary" if task_type == "binary" else "multiclass", conf_training=tc)
                    model.fit(df_tr, target_col="__target__")
                    train_time_s = round(time.perf_counter() - t0, 4)

                    def _cls_pred(frame: Any) -> tuple[np.ndarray, Optional[np.ndarray]]:
                        raw_p, raw_c = model.predict(frame.copy(), return_original_labels=False)
                        probs = _align_and_validate_proba(raw_p, n_samples=len(frame), classes=classes)
                        preds = classes[np.asarray(raw_c, dtype=np.int64)] if probs is not None else np.asarray(raw_c)
                        return preds, probs

                    val_pred, val_proba = _cls_pred(df_va) if len(df_va) else (None, None)
                    t_inf0 = time.perf_counter()
                    df_te, _ = _to_dataframe(X_test, cols)
                    test_pred, test_proba = _cls_pred(df_te)

                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=1,
                metadata=_meta(
                    pkg_name="bluecast",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                ),
            )
        except Exception as exc:
            return _failure_result(self.entrant_id, exc, t0, "bluecast", pkg_ver)


class TabICLAdapter:
    """Track B (Tabular Foundation Model) adapter for TabICL — never mixed into Main Track."""

    entrant_id = "tabicl_v2"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
        allow_auto_download: bool = False,
    ) -> AutoMLFitResult:
        try:
            from tabicl import TabICLClassifier, TabICLRegressor  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "tabicl", exc)

        pkg_ver = _pkg_version("tabicl")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            y_tr, _ = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            X_tr_arr, enc = _to_numeric_matrix(X_train)
            X_va_arr, _ = _to_numeric_matrix(X_val, enc)

            classes = np.unique(y_tr)
            cls = TabICLRegressor if task_type == "regression" else TabICLClassifier
            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = cls(
                    device="cpu",
                    allow_auto_download=bool(allow_auto_download),
                    random_state=int(seed),
                    n_jobs=max(1, int(max_workers)),
                    verbose=False,
                )
                est.fit(X_tr_arr, y_tr)
                train_time_s = round(time.perf_counter() - t0, 4)

                val_pred = np.asarray(est.predict(X_va_arr)) if len(X_va_arr) else None
                val_proba = (
                    _align_and_validate_proba(est.predict_proba(X_va_arr), n_samples=len(X_va_arr), classes=classes, estimator_classes=getattr(est, "classes_", None))
                    if (len(X_va_arr) and task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                t_inf0 = time.perf_counter()
                X_te_arr, _ = _to_numeric_matrix(X_test, enc)
                test_pred = np.asarray(est.predict(X_te_arr))
                test_proba = (
                    _align_and_validate_proba(est.predict_proba(X_te_arr), n_samples=len(X_te_arr), classes=classes, estimator_classes=getattr(est, "classes_", None))
                    if (task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=1,
                metadata=_meta(
                    pkg_name="tabicl",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"track": "track_b_tabular_foundation_models"},
                ),
            )
        except Exception as exc:
            res = _failure_result(self.entrant_id, exc, t0, "tabicl", pkg_ver)
            if any(tok in (res.error or "").lower() for tok in ("download", "huggingface", "connection", "offline", "checkpoint")):
                res.status = "unavailable_external_access"
                res.metadata["failure_class"] = FailureClass.ARTIFACT_TRANSFER_FAILURE.value
            return res


class GC2TabPFNAdapter:
    """Track B (Tabular Foundation Model) adapter for TabPFN — never mixed into Main Track."""

    entrant_id = "tabpfn_v2"

    def run_task(
        self,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor  # type: ignore
        except ImportError as exc:
            return _missing_pkg_result(self.entrant_id, "tabpfn", exc)

        pkg_ver = _pkg_version("tabpfn")
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            y_tr, _ = _validate_inputs(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, task_type=task_type
            )
            X_tr_arr, enc = _to_numeric_matrix(X_train)
            X_va_arr, _ = _to_numeric_matrix(X_val, enc)
            classes = np.unique(y_tr)

            with scoped_thread_limits(max(1, int(max_workers))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = TabPFNRegressor(device="cpu", random_state=int(seed)) if task_type == "regression" else TabPFNClassifier(device="cpu", random_state=int(seed))
                est.fit(X_tr_arr, y_tr)
                train_time_s = round(time.perf_counter() - t0, 4)

                val_pred = np.asarray(est.predict(X_va_arr)) if len(X_va_arr) else None
                val_proba = (
                    _align_and_validate_proba(est.predict_proba(X_va_arr), n_samples=len(X_va_arr), classes=classes, estimator_classes=getattr(est, "classes_", None))
                    if (len(X_va_arr) and task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                t_inf0 = time.perf_counter()
                X_te_arr, _ = _to_numeric_matrix(X_test, enc)
                test_pred = np.asarray(est.predict(X_te_arr))
                test_proba = (
                    _align_and_validate_proba(est.predict_proba(X_te_arr), n_samples=len(X_te_arr), classes=classes, estimator_classes=getattr(est, "classes_", None))
                    if (task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"))
                    else None
                )
                inf_time_s = round(time.perf_counter() - t_inf0, 5)
                cpu_time_s = time.process_time() - cpu0

            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=val_pred,
                y_val_proba=val_proba,
                y_test_pred=test_pred,
                y_test_proba=test_proba,
                eval_trials=1,
                metadata=_meta(
                    pkg_name="tabpfn",
                    pkg_ver=pkg_ver,
                    cpu_time_s=cpu_time_s,
                    budget_protocol=budget_protocol,
                    time_budget_s=time_budget_s,
                    max_workers=max_workers,
                    extra={"track": "track_b_tabular_foundation_models"},
                ),
            )
        except Exception as exc:
            res = _failure_result(self.entrant_id, exc, t0, "tabpfn", pkg_ver)
            if any(tok in (res.error or "").lower() for tok in ("huggingface", "token", "offline", "connection", "download", "network")):
                res.status = "unavailable_external_access"
                res.metadata["failure_class"] = FailureClass.ARTIFACT_TRANSFER_FAILURE.value
            return res


GC2_ADAPTER_REGISTRY: dict[str, type] = {
    "autogluon_tabular": GC2AutoGluonAdapter,
    "flaml_automl": GC2FLAMLAdapter,
    "h2o_automl_oss": GC2H2OAutoMLAdapter,
    "lightautoml": LightAutoMLAdapter,
    "mljar_supervised": MLJARSupervisedAdapter,
    "fedot_automl": FEDOTAutoMLAdapter,
    "tpot2_automl": GC2TPOT2Adapter,
    "pycaret_core": PyCaretCoreAdapter,
    "bluecast_automl": BlueCastAdapter,
    "amde_v7_1_automl": AMDEv71AutoMLAdapter,
    "tabicl_v2": TabICLAdapter,
    "tabpfn_v2": GC2TabPFNAdapter,
}


def resolve_adapter_class(dotted_path: str) -> type:
    """Resolve an `adapter_class` dotted symbol string; raises ImportError/AttributeError if unimplemented."""
    if not dotted_path or "." not in dotted_path:
        raise ValueError(f"Invalid adapter_class dotted path: {dotted_path!r}")
    mod_name, cls_name = dotted_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls


def build_gc2_adapter(entrant_id: str) -> Any:
    """Instantiate an official GC2 Main Track or Track B adapter by `entrant_id`."""
    cls = GC2_ADAPTER_REGISTRY.get(entrant_id)
    if cls is None:
        raise KeyError(f"Unknown GC2 entrant_id: {entrant_id!r}")
    return cls()
