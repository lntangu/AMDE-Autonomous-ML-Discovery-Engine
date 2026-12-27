#!/usr/bin/env python3
"""WP-008: Build DATA-003, DATA-004 (single-host honest), and DATA-005 manifests.

Strict Q4 / holdout-isolation rules:
- Loads `P-TRAIN` and `P-DEV-CAL` records from `evidence/GLOBAL_FAMILY_REGISTRY.json`.
- Extracts ONLY `dataset_id`, `portal_id`, and `generating_family_id` of
  `P-HOLDOUT-LOCKED` into an in-memory exclusion blocklist to verify the canonical
  vault SHA-256 and assert zero ID/family overlap. NEVER fetches, downloads, loads,
  inspects, logs, or evaluates any `P-HOLDOUT-LOCKED` dataset.
- Caches all raw downloads and generated JSONL artifacts strictly under
  `/home/lnta/AMDE_BUILD_CACHE/data/anmc_data/` (never `/tmp`, never inside git).
- Marks `DATA-004` honestly as `PARTIAL_SINGLE_HOST_ONLY` with
  `distinct_host_profiles=1` and `multi_host_qualified=False`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import signal
import sys
import time
import tracemalloc
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

# Strict thread caps before importing BLAS/numpy/sklearn.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = Path("/home/lnta/AMDE_BUILD_CACHE/wheel_ext_test")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if EXT_DIR.exists() and str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

import arff  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
from sklearn import datasets as sk_datasets  # noqa: E402
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold  # noqa: E402
from sklearn.neural_network import MLPClassifier, MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

from amde_v8.native_kernels import (  # noqa: E402
    backend_used,
    dataset_fingerprint_f64,
    reset_native_kernels_cache,
)

REGISTRY_PATH = REPO_ROOT / "evidence" / "GLOBAL_FAMILY_REGISTRY.json"
REGISTRY_SUMMARY_PATH = REPO_ROOT / "evidence" / "global_family_registry_summary.json"
DEFAULT_CACHE_DIR = Path("/home/lnta/AMDE_BUILD_CACHE/data/anmc_data")
DEFAULT_MANIFEST_OUT = REPO_ROOT / "evidence" / "anmc_data_manifests_v1.json"

FAMILIES: tuple[str, ...] = (
    "ridge_linear",
    "hist_gbdt",
    "extra_trees",
    "random_forest",
    "mlp_tabular",
)
FAMILY_CODES: dict[str, int] = {fam: idx for idx, fam in enumerate(FAMILIES)}
DEFAULT_FAMILY = "hist_gbdt"

MAX_EVAL_ROWS = 4000
MAX_EVAL_COLS = 80
MAX_RAW_ROWS_DEV_BACKUP = 6500
MAX_RAW_DOWNLOAD_BYTES = 16 * 1024 * 1024
HTTP_TIMEOUT_S = 20
ALARM_TIMEOUT_S = 45
DELTA_MIN_BEATS_DEFAULT = 0.005


class _TimeoutError(TimeoutError):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _TimeoutError(f"Operation exceeded {ALARM_TIMEOUT_S}s deadline")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_id_digest(ids: list[str] | set[str]) -> str:
    return _sha256_bytes("\n".join(sorted(ids)).encode("utf-8"))


def _host_profile() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    cpu_count = os.cpu_count() or 1
    profile_str = f"{platform.system()}|{platform.release()}|{platform.machine()}|cpu={cpu_count}|ram_gib={round(mem.total / (1024**3), 1)}"
    profile_id = f"host-{_sha256_bytes(profile_str.encode('utf-8'))[:12]}"
    return {
        "host_profile_id": profile_id,
        "os": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": cpu_count,
        "cpu_threads_cap": 2,
        "total_ram_mib": round(mem.total / (1024 * 1024), 1),
        "available_ram_mib_start": round(mem.available / (1024 * 1024), 1),
        "distinct_host_profiles": 1,
        "multi_host_qualified": False,
    }


def _http_get_bytes(url: str, *, max_bytes: int = MAX_RAW_DOWNLOAD_BYTES, timeout: int = HTTP_TIMEOUT_S) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AMDE-V8-WP008-MetaDatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"download_exceeds_max_bytes({max_bytes})")
            chunks.append(chunk)
        return b"".join(chunks)


def _load_partitions_strict() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    summary = json.loads(REGISTRY_SUMMARY_PATH.read_text(encoding="utf-8"))
    expected_vault = reg["vault_integrity"]["p_holdout_locked_id_vault_sha256"]
    expected_fam_vault = reg["vault_integrity"]["p_holdout_locked_family_vault_sha256"]

    p_train: list[dict[str, Any]] = []
    p_dev_cal: list[dict[str, Any]] = []
    # Keep ONLY opaque IDs/family strings of P-HOLDOUT-LOCKED in memory for exclusion assertion.
    locked_ids: set[str] = set()
    locked_portal_ids: set[int] = set()
    locked_families: set[str] = set()
    excluded_dup_ids: set[str] = set()

    for rec in reg["records"]:
        part = rec["partition"]
        if part == "P-HOLDOUT-LOCKED":
            locked_ids.add(str(rec["dataset_id"]))
            if isinstance(rec.get("portal_id"), int):
                locked_portal_ids.add(int(rec["portal_id"]))
            locked_families.add(str(rec["generating_family_id"]))
        elif part == "P-TRAIN":
            p_train.append(dict(rec))
        elif part == "P-DEV-CAL":
            p_dev_cal.append(dict(rec))
        elif part == "EXCLUDED_DUP":
            excluded_dup_ids.add(str(rec["dataset_id"]))

    actual_vault = _canonical_id_digest(locked_ids)
    actual_fam_vault = _canonical_id_digest(locked_families)
    if actual_vault != expected_vault:
        raise RuntimeError(f"Holdout vault SHA-256 mismatch: {actual_vault} != {expected_vault}")
    if actual_fam_vault != expected_fam_vault:
        raise RuntimeError(f"Holdout family vault SHA-256 mismatch: {actual_fam_vault} != {expected_fam_vault}")

    train_ids = {r["dataset_id"] for r in p_train}
    dev_ids = {r["dataset_id"] for r in p_dev_cal}
    train_fams = {r["generating_family_id"] for r in p_train}
    dev_fams = {r["generating_family_id"] for r in p_dev_cal}

    assert not (train_ids & locked_ids), "P-TRAIN ID leaked into P-HOLDOUT-LOCKED"
    assert not (dev_ids & locked_ids), "P-DEV-CAL ID leaked into P-HOLDOUT-LOCKED"
    assert not (train_ids & dev_ids), "P-TRAIN ID leaked into P-DEV-CAL"
    assert not (train_fams & locked_families), "P-TRAIN family leaked into P-HOLDOUT-LOCKED"
    assert not (dev_fams & locked_families), "P-DEV-CAL family leaked into P-HOLDOUT-LOCKED"
    assert not (train_fams & dev_fams), "P-TRAIN family leaked into P-DEV-CAL"
    assert not ((train_ids | dev_ids) & excluded_dup_ids), "EXCLUDED_DUP ID in active partition"

    # Sort deterministically by portal_id / dataset_id.
    p_train.sort(key=lambda r: (0 if r["portal"] == "openml" else 1, str(r["dataset_id"])))
    p_dev_cal.sort(key=lambda r: (0 if r["portal"] == "openml" else 1, str(r["dataset_id"])))

    vault_info = {
        "p_holdout_locked_count": len(locked_ids),
        "p_holdout_locked_id_vault_sha256": actual_vault,
        "p_holdout_locked_family_vault_sha256": actual_fam_vault,
        "registry_summary_partition_counts": summary["partition_counts"],
        "cross_partition_id_overlap": 0,
        "cross_partition_family_overlap": 0,
        "holdout_data_fetched_or_read": False,
        "_locked_ids": locked_ids,
        "_locked_portal_ids": locked_portal_ids,
        "_locked_families": locked_families,
    }
    return p_train, p_dev_cal, vault_info


def _fetch_and_parse_openml(
    portal_id: int,
    expected_task: str,
    cache_dir: Path,
    *,
    locked_portal_ids: set[int],
) -> tuple[pd.DataFrame, pd.Series, str, dict[str, Any]]:
    """Fetch OpenML metadata + raw file into cache_dir/openml and return (X, y, raw_sha256, meta)."""
    if portal_id in locked_portal_ids:
        raise PermissionError(f"Q4 VIOLATION BLOCKED: openml_{portal_id} is in P-HOLDOUT-LOCKED")

    oml_dir = cache_dir / "openml"
    oml_dir.mkdir(parents=True, exist_ok=True)
    meta_path = oml_dir / f"{portal_id}.meta.json"
    arff_path = oml_dir / f"{portal_id}.arff"
    pq_path = oml_dir / f"{portal_id}.parquet"

    if meta_path.exists():
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta_bytes = _http_get_bytes(f"https://api.openml.org/api/v1/json/data/{portal_id}", max_bytes=2 * 1024 * 1024)
        meta_doc = json.loads(meta_bytes.decode("utf-8"))
        meta_path.write_bytes(meta_bytes)

    desc = meta_doc.get("data_set_description") or {}
    if str(desc.get("status", "active")).lower() == "deactivated":
        raise ValueError("openml_deactivated")
    fmt = str(desc.get("format", "")).lower()
    if "sparse" in fmt:
        raise ValueError(f"unsupported_sparse_format({fmt})")

    target_attr = desc.get("default_target_attribute")
    if not target_attr or "," in str(target_attr):
        raise ValueError(f"missing_or_multilabel_target({target_attr!r})")
    target_name = str(target_attr).strip()

    ignore_raw = desc.get("ignore_attribute") or []
    if isinstance(ignore_raw, str):
        ignore_cols = [c.strip() for c in ignore_raw.split(",") if c.strip()]
    else:
        ignore_cols = [str(c).strip() for c in ignore_raw if str(c).strip()]
    row_id_attr = desc.get("row_id_attribute")
    if row_id_attr:
        for rc in str(row_id_attr).split(","):
            rc_s = rc.strip()
            if rc_s and rc_s not in ignore_cols:
                ignore_cols.append(rc_s)

    raw_bytes: bytes | None = None
    raw_sha256: str
    df: pd.DataFrame

    if pq_path.exists():
        raw_sha256 = _sha256_file(pq_path)
        df = pd.read_parquet(pq_path)
    elif arff_path.exists():
        raw_bytes = arff_path.read_bytes()
        raw_sha256 = _sha256_bytes(raw_bytes)
        parsed = arff.loads(raw_bytes.decode("utf-8", errors="replace"))
        cols = [a[0] for a in parsed["attributes"]]
        df = pd.DataFrame(parsed["data"], columns=cols)
    else:
        minio_url = desc.get("minio_url")
        arff_url = desc.get("url")
        if isinstance(minio_url, str) and minio_url.startswith("https://") and minio_url.endswith(".pq"):
            raw_bytes = _http_get_bytes(minio_url)
            pq_path.write_bytes(raw_bytes)
            raw_sha256 = _sha256_bytes(raw_bytes)
            df = pd.read_parquet(pq_path)
        elif isinstance(arff_url, str) and arff_url.startswith("https://"):
            raw_bytes = _http_get_bytes(arff_url)
            arff_path.write_bytes(raw_bytes)
            raw_sha256 = _sha256_bytes(raw_bytes)
            parsed = arff.loads(raw_bytes.decode("utf-8", errors="replace"))
            cols = [a[0] for a in parsed["attributes"]]
            df = pd.DataFrame(parsed["data"], columns=cols)
        else:
            raise ValueError("no_supported_download_url")

    # Resolve target column case-insensitively if needed.
    col_map = {str(c).lower(): c for c in df.columns}
    if target_name in df.columns:
        tcol = target_name
    elif target_name.lower() in col_map:
        tcol = col_map[target_name.lower()]
    else:
        raise ValueError(f"target_col_not_found({target_name!r})")

    y = df[tcol].copy()
    drop_cols = [tcol]
    for ic in ignore_cols:
        if ic in df.columns and ic not in drop_cols:
            drop_cols.append(ic)
        elif ic.lower() in col_map and col_map[ic.lower()] not in drop_cols:
            drop_cols.append(col_map[ic.lower()])
    X = df.drop(columns=drop_cols)

    meta_out = {
        "openml_name": desc.get("name"),
        "openml_format": fmt,
        "openml_licence": desc.get("licence"),
        "target_col": str(tcol),
        "expected_task": expected_task,
        "raw_n_rows": int(df.shape[0]),
        "raw_n_cols": int(X.shape[1]),
    }
    return X, y, raw_sha256, meta_out


def _load_sklearn_builtin(dataset_id: str) -> tuple[pd.DataFrame, pd.Series, str, dict[str, Any]]:
    loaders = {
        "sklearn_breast_cancer_wisconsin": (sk_datasets.load_breast_cancer, "classification"),
        "sklearn_diabetes_efron2004": (sk_datasets.load_diabetes, "regression"),
        "sklearn_digits_uci": (sk_datasets.load_digits, "classification"),
        "sklearn_wine_uci": (sk_datasets.load_wine, "classification"),
    }
    fn, task = loaders[dataset_id]
    bunch = fn(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target.copy()
    digest_payload = np.ascontiguousarray(X.to_numpy(dtype=np.float64)).tobytes() + np.ascontiguousarray(
        y.to_numpy(dtype=np.float64)
    ).tobytes()
    return X, y, _sha256_bytes(digest_payload), {
        "openml_name": dataset_id,
        "openml_format": "sklearn_builtin",
        "openml_licence": "BSD-3-Clause",
        "target_col": "target",
        "expected_task": task,
        "raw_n_rows": int(X.shape[0]),
        "raw_n_cols": int(X.shape[1]),
    }


def _prepare_xy_and_fingerprint(
    X_raw: pd.DataFrame,
    y_raw: pd.Series,
    task: str,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], list[float], dict[str, Any]]:
    # Drop rows with missing target.
    valid_mask = y_raw.notna()
    X = X_raw.loc[valid_mask].copy().reset_index(drop=True)
    y_s = y_raw.loc[valid_mask].copy().reset_index(drop=True)

    # Drop all-missing or constant columns? Keep columns with >=1 non-null value.
    keep_cols = [c for c in X.columns if X[c].notna().any()]
    X = X[keep_cols]
    if X.shape[1] == 0:
        raise ValueError("zero_usable_features")
    if X.shape[1] > MAX_EVAL_COLS:
        raise ValueError(f"eval_cols_exceeds_cap({X.shape[1]}>{MAX_EVAL_COLS})")

    # Identify numeric vs categorical columns.
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            num_cols.append(c)
        else:
            # Check if object column is actually mostly numeric strings.
            if pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c]):
                non_na = X[c].dropna()
                if len(non_na) > 0:
                    converted = pd.to_numeric(non_na, errors="coerce")
                    if converted.notna().mean() >= 0.99:
                        X[c] = pd.to_numeric(X[c], errors="coerce")
                        num_cols.append(c)
                        continue
            cat_cols.append(c)

    # Target encoding / validation.
    if task == "classification":
        y_str = y_s.astype(str)
        le = LabelEncoder()
        y_arr = le.fit_transform(y_str).astype(np.int64)
        n_classes = int(len(le.classes_))
        if n_classes < 2:
            raise ValueError(f"single_class_target({n_classes})")
        if n_classes > 50:
            raise ValueError(f"too_many_classes({n_classes})")
        class_counts = np.bincount(y_arr)
        # Drop rare classes with <3 samples only? Better to skip cleanly if min class < 3.
        if int(class_counts.min()) < 3:
            raise ValueError(f"min_class_count_lt_3({int(class_counts.min())})")
    else:
        y_num = pd.to_numeric(y_s, errors="coerce")
        fin_mask = y_num.notna() & np.isfinite(y_num.to_numpy(dtype=np.float64, na_value=np.nan))
        if int(fin_mask.sum()) < 30:
            raise ValueError("too_few_finite_regression_targets")
        X = X.loc[fin_mask].reset_index(drop=True)
        y_arr = y_num.loc[fin_mask].to_numpy(dtype=np.float64)
        n_classes = 1
        if float(np.std(y_arr)) < 1e-12:
            raise ValueError("constant_regression_target")

    # Deterministic subsample if rows > MAX_EVAL_ROWS.
    rng = np.random.default_rng(seed)
    subsampled = False
    if len(X) > MAX_EVAL_ROWS:
        subsampled = True
        if task == "classification":
            # Stratified deterministic subsample keeping >=3 per class if possible.
            picked: list[int] = []
            for cls_val in np.unique(y_arr):
                idxs = np.flatnonzero(y_arr == cls_val)
                k = max(3, int(round(len(idxs) * MAX_EVAL_ROWS / len(X))))
                k = min(k, len(idxs))
                chosen = rng.choice(idxs, size=k, replace=False)
                picked.extend(chosen.tolist())
            if len(picked) > MAX_EVAL_ROWS:
                picked = sorted(rng.choice(np.array(picked), size=MAX_EVAL_ROWS, replace=False).tolist())
            else:
                picked.sort()
            idx_arr = np.array(picked, dtype=np.int64)
        else:
            idx_arr = np.sort(rng.choice(len(X), size=MAX_EVAL_ROWS, replace=False))
        X = X.iloc[idx_arr].reset_index(drop=True)
        y_arr = y_arr[idx_arr]
        if task == "classification":
            # Re-encode contiguous labels and re-verify min count >= 3.
            le2 = LabelEncoder()
            y_arr = le2.fit_transform(y_arr).astype(np.int64)
            n_classes = int(len(le2.classes_))
            if n_classes < 2 or int(np.bincount(y_arr).min()) < 3:
                raise ValueError("post_subsample_class_too_small")

    if len(X) < 30:
        raise ValueError(f"too_few_rows({len(X)})")

    # Build raw numeric matrix for 64-D fingerprint (NaN preserved!).
    fp_mat = np.full((len(X), len(num_cols) + len(cat_cols)), np.nan, dtype=np.float64)
    col_i = 0
    for c in num_cols:
        arr = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        fp_mat[:, col_i] = arr
        col_i += 1
    for c in cat_cols:
        # Map distinct non-null categories to integer codes; keep missing strictly as NaN.
        codes = pd.Categorical(X[c]).codes.astype(np.float64, copy=True)
        codes[codes < 0] = np.nan
        fp_mat[:, col_i] = codes
        col_i += 1

    miss_frac = float(np.isnan(fp_mat).mean())
    try:
        dup_frac = float(X.duplicated().mean())
    except Exception:
        dup_frac = 0.0

    # Replace inf in DataFrame numeric columns with NaN so sklearn imputers work cleanly.
    for c in num_cols:
        arr = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        X[c] = arr
    for c in cat_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    fp_rows = fp_mat.tolist()
    fp_y = y_arr.astype(np.float64).tolist()
    fp_64 = dataset_fingerprint_f64(fp_rows, fp_y)
    if len(fp_64) != 64 or any(not math.isfinite(v) for v in fp_64):
        raise ValueError("invalid_fingerprint_64d")

    stats = {
        "eval_n_rows": int(len(X)),
        "eval_n_cols": int(X.shape[1]),
        "n_numeric_cols": len(num_cols),
        "n_categorical_cols": len(cat_cols),
        "n_classes": n_classes,
        "missing_fraction": round(miss_frac, 6),
        "duplicate_row_fraction": round(dup_frac, 6),
        "subsampled_to_cap": subsampled,
    }
    return X, y_arr, num_cols, cat_cols, fp_64, stats


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], *, scale: bool) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64)),
        ]
        if scale:
            cat_steps.append(("scaler", StandardScaler()))
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def _make_estimator(family: str, task: str, num_cols: list[str], cat_cols: list[str]) -> Any:
    if family == "ridge_linear":
        pre = _make_preprocessor(num_cols, cat_cols, scale=True)
        if task == "classification":
            return Pipeline([("pre", pre), ("est", LogisticRegression(max_iter=400, C=1.0, random_state=42))])
        return Pipeline([
            ("pre", pre),
            ("est", TransformedTargetRegressor(regressor=Ridge(alpha=1.0), transformer=StandardScaler())),
        ])
    if family == "hist_gbdt":
        pre = _make_preprocessor(num_cols, cat_cols, scale=False)
        if task == "classification":
            return Pipeline([
                ("pre", pre),
                ("est", HistGradientBoostingClassifier(max_iter=80, max_depth=6, random_state=42)),
            ])
        return Pipeline([
            ("pre", pre),
            ("est", HistGradientBoostingRegressor(max_iter=80, max_depth=6, random_state=42)),
        ])
    if family == "extra_trees":
        pre = _make_preprocessor(num_cols, cat_cols, scale=False)
        if task == "classification":
            return Pipeline([
                ("pre", pre),
                ("est", ExtraTreesClassifier(n_estimators=80, max_depth=16, n_jobs=1, random_state=42)),
            ])
        return Pipeline([
            ("pre", pre),
            ("est", ExtraTreesRegressor(n_estimators=80, max_depth=16, n_jobs=1, random_state=42)),
        ])
    if family == "random_forest":
        pre = _make_preprocessor(num_cols, cat_cols, scale=False)
        if task == "classification":
            return Pipeline([
                ("pre", pre),
                ("est", RandomForestClassifier(n_estimators=80, max_depth=16, n_jobs=1, random_state=42)),
            ])
        return Pipeline([
            ("pre", pre),
            ("est", RandomForestRegressor(n_estimators=80, max_depth=16, n_jobs=1, random_state=42)),
        ])
    if family == "mlp_tabular":
        pre = _make_preprocessor(num_cols, cat_cols, scale=True)
        if task == "classification":
            return Pipeline([
                ("pre", pre),
                ("est", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=False, random_state=42)),
            ])
        return Pipeline([
            ("pre", pre),
            (
                "est",
                TransformedTargetRegressor(
                    regressor=MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=False, random_state=42),
                    transformer=StandardScaler(),
                ),
            ),
        ])
    raise ValueError(f"Unknown family: {family}")


def _evaluate_dataset_cv(
    rec: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    fp_64: list[float],
    stats: dict[str, Any],
    raw_sha256: str,
    host: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task = str(rec["task"])
    if task == "classification":
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))
    else:
        splitter = KFold(n_splits=3, shuffle=True, random_state=42)
        splits = list(splitter.split(X))

    fam_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    proc = psutil.Process()

    for fam in FAMILIES:
        fold_accs: list[float] = []
        fold_f1s: list[float] = []
        fold_r2s: list[float] = []
        fold_nrmses: list[float] = []

        avail_mib = round(psutil.virtual_memory().available / (1024 * 1024), 1)
        rss_before_mib = proc.memory_info().rss / (1024.0 * 1024.0)
        import warnings
        from sklearn.exceptions import ConvergenceWarning

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for tr_idx, va_idx in splits:
                X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
                X_va, y_va = X.iloc[va_idx], y[va_idx]
                est = _make_estimator(fam, task, num_cols, cat_cols)
                est.fit(X_tr, y_tr)
                preds = est.predict(X_va)
                if task == "classification":
                    fold_accs.append(float(accuracy_score(y_va, preds)))
                    fold_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
                else:
                    preds_f = np.asarray(preds, dtype=np.float64)
                    if not np.all(np.isfinite(preds_f)):
                        raise ValueError("non_finite_regression_preds")
                    fold_r2s.append(float(r2_score(y_va, preds_f)))
                    rmse = float(math.sqrt(mean_squared_error(y_va, preds_f)))
                    y_std = max(float(np.std(y_va)), 1e-12)
                    fold_nrmses.append(rmse / y_std)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_live_after_mib = proc.memory_info().rss / (1024.0 * 1024.0)
        rss_hwm_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        # Separate 1-fold tracemalloc peak probe so 3-fold wall_ms stays uncontaminated.
        tr0, va0 = splits[0]
        tracemalloc.start()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                probe_est = _make_estimator(fam, task, num_cols, cat_cols)
                probe_est.fit(X.iloc[tr0], y[tr0])
                _ = probe_est.predict(X.iloc[va0])
        finally:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        peak_mib = peak_bytes / (1024.0 * 1024.0)
        rss_delta_mib = max(0.0, rss_live_after_mib - rss_before_mib)

        if task == "classification":
            cv_acc = float(np.mean(fold_accs))
            cv_f1 = float(np.mean(fold_f1s))
            cv_r2 = None
            cv_nrmse = None
            norm_score = max(0.0, min(1.0, cv_f1))
            primary_metric = "macro_f1"
            primary_val = cv_f1
            fold_scores = [round(v, 6) for v in fold_f1s]
        else:
            cv_acc = None
            cv_f1 = None
            cv_r2 = float(np.mean(fold_r2s))
            cv_nrmse = float(np.mean(fold_nrmses))
            norm_score = max(0.0, min(1.0, cv_r2))
            primary_metric = "r2_clipped_01"
            primary_val = cv_r2
            fold_scores = [round(v, 6) for v in fold_r2s]

        row = {
            "dataset_id": rec["dataset_id"],
            "generating_family_id": rec["generating_family_id"],
            "partition": rec["partition"],
            "portal": rec["portal"],
            "portal_id": rec["portal_id"],
            "license_id": rec.get("license_id"),
            "task": task,
            "raw_sha256": raw_sha256,
            "raw_n_rows": rec.get("n_rows"),
            "raw_n_cols": rec.get("n_cols"),
            "eval_n_rows": stats["eval_n_rows"],
            "eval_n_cols": stats["eval_n_cols"],
            "n_classes": stats["n_classes"],
            "missing_fraction": stats["missing_fraction"],
            "categorical_count": stats["n_categorical_cols"],
            "duplicate_row_fraction": stats["duplicate_row_fraction"],
            "subsampled_to_cap": stats["subsampled_to_cap"],
            "descriptor_64d": [round(float(v), 8) for v in fp_64],
            "family": fam,
            "family_code": FAMILY_CODES[fam],
            "is_neural": fam == "mlp_tabular",
            "primary_metric": primary_metric,
            "cv_score_primary": round(primary_val, 6),
            "cv_accuracy": None if cv_acc is None else round(cv_acc, 6),
            "cv_macro_f1": None if cv_f1 is None else round(cv_f1, 6),
            "cv_r2": None if cv_r2 is None else round(cv_r2, 6),
            "cv_nrmse": None if cv_nrmse is None else round(cv_nrmse, 6),
            "fold_scores": fold_scores,
            "norm_score": round(norm_score, 6),
            "wall_ms": round(wall_ms, 3),
            "tracemalloc_peak_mib": round(peak_mib, 4),
            "rss_mib_live_after": round(rss_live_after_mib, 3),
            "rss_delta_mib": round(rss_delta_mib, 4),
            "rss_mib_after": round(rss_hwm_mib, 3),
            "host_profile_id": host["host_profile_id"],
        }
        fam_rows.append(row)

        trace_rows.append({
            "dataset_id": rec["dataset_id"],
            "generating_family_id": rec["generating_family_id"],
            "partition": rec["partition"],
            "task": task,
            "family": fam,
            "family_code": FAMILY_CODES[fam],
            "is_neural": fam == "mlp_tabular",
            "n_rows": stats["eval_n_rows"],
            "n_cols": stats["eval_n_cols"],
            "n_classes": stats["n_classes"],
            "cpu_threads": 2,
            "n_jobs_sklearn": 1,
            "available_ram_mib": avail_mib,
            "cv_folds": 3,
            "wall_ms": round(wall_ms, 3),
            "tracemalloc_peak_mib": round(peak_mib, 4),
            "rss_mib_live_after": round(rss_live_after_mib, 3),
            "rss_delta_mib": round(rss_delta_mib, 4),
            "rss_mib_after": round(rss_hwm_mib, 3),
            "host_profile_id": host["host_profile_id"],
            "distinct_host_profiles": 1,
            "multi_host_qualified": False,
            "status": "PARTIAL_SINGLE_HOST_ONLY",
        })

    best_norm = max(r["norm_score"] for r in fam_rows)
    default_norm = next(r["norm_score"] for r in fam_rows if r["family"] == DEFAULT_FAMILY)
    best_family = max(fam_rows, key=lambda r: (r["norm_score"], -r["wall_ms"]))["family"]
    for r in fam_rows:
        r["best_norm_score"] = round(best_norm, 6)
        r["default_norm_score"] = round(default_norm, 6)
        r["regret"] = round(best_norm - r["norm_score"], 6)
        r["delta_vs_default"] = round(r["norm_score"] - default_norm, 6)
        r["beats_default_by_delta_min"] = bool((r["norm_score"] - default_norm) >= DELTA_MIN_BEATS_DEFAULT)
        r["is_best_family"] = r["family"] == best_family
    return fam_rows, trace_rows


def _build_data_005_catalog(p_train_ids: set[str], locked_families: set[str]) -> dict[str, Any]:
    """DATA-005 real non-tabular + builtin eval catalog (zero holdout overlap)."""
    builtins = [
        {"dataset_id": "sklearn_digits_uci", "modality": "image_8x8_tabular", "task": "classification", "n_rows": 1797, "n_cols": 64, "license_id": "BSD-3-Clause", "in_p_train": "sklearn_digits_uci" in p_train_ids},
        {"dataset_id": "sklearn_wine_uci", "modality": "tabular_multiclass", "task": "classification", "n_rows": 178, "n_cols": 13, "license_id": "BSD-3-Clause", "in_p_train": "sklearn_wine_uci" in p_train_ids},
        {"dataset_id": "sklearn_breast_cancer_wisconsin", "modality": "tabular_binary", "task": "classification", "n_rows": 569, "n_cols": 30, "license_id": "BSD-3-Clause", "in_p_train": "sklearn_breast_cancer_wisconsin" in p_train_ids},
        {"dataset_id": "sklearn_diabetes_efron2004", "modality": "tabular_regression", "task": "regression", "n_rows": 442, "n_cols": 10, "license_id": "BSD-3-Clause", "in_p_train": "sklearn_diabetes_efron2004" in p_train_ids},
    ]
    nontabs = [
        {"eval_id": "graph_sbm_2block_det", "modality": "graph", "generator": "deterministic_sbm_2block", "n_nodes": 80, "seed": 42, "metric": "node_classification_macro_f1", "synthetic_smoke": True},
        {"eval_id": "ts_multiseasonal_ar2_det", "modality": "time_series", "generator": "deterministic_seasonal_ar2", "n_steps": 360, "horizon": 12, "seed": 42, "metric": "rmse_and_conformal_coverage", "synthetic_smoke": True},
        {"eval_id": "image_patch_conv_det", "modality": "image", "generator": "sklearn_digits_8x8_reshaped", "shape": [1797, 1, 8, 8], "seed": 42, "metric": "macro_f1", "synthetic_smoke": False},
        {"eval_id": "audio_stft_chirp_det", "modality": "audio", "generator": "deterministic_chirp_tone_filterbank", "n_clips": 120, "sample_rate_hz": 8000, "seed": 42, "metric": "macro_f1", "synthetic_smoke": True},
    ]
    for item in builtins:
        assert item["dataset_id"] not in locked_families
    return {
        "schema_version": "amde.v8.data_005_eval_catalog.v1",
        "sklearn_builtin_datasets": builtins,
        "non_tabular_eval_specs": nontabs,
        "note": "sklearn_digits/wine/breast_cancer/diabetes are explicitly marked in_p_train=True where registered in GLOBAL_FAMILY_REGISTRY.json so they are NEVER double-counted as unseen holdout data.",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return _sha256_file(path)


def _select_candidates(recs: list[dict[str, Any]], *, allow_backup_cap: int, max_datasets: int | None) -> list[dict[str, Any]]:
    primary: list[dict[str, Any]] = []
    backup: list[dict[str, Any]] = []
    for r in recs:
        nr = int(r.get("n_rows") or 0)
        nc = int(r.get("n_cols") or 0)
        if r["portal"] == "openml" and isinstance(r.get("portal_id"), int):
            if nr <= MAX_EVAL_ROWS and nc <= MAX_EVAL_COLS:
                primary.append(r)
            elif allow_backup_cap > MAX_EVAL_ROWS and nr <= allow_backup_cap and nc <= MAX_EVAL_COLS:
                backup.append(r)
        elif r["portal"] == "scikit-learn":
            primary.append(r)
    backup.sort(key=lambda r: (int(r.get("n_rows") or 0), str(r["dataset_id"])))
    ordered = primary + backup
    if max_datasets is not None:
        return ordered[:max_datasets]
    return ordered


def _run_partition(
    name: str,
    recs: list[dict[str, Any]],
    cache_dir: Path,
    locked_ids: set[str],
    locked_portal_ids: set[int],
    locked_families: set[str],
    host: dict[str, Any],
    *,
    allow_backup_cap: int,
    max_datasets: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = _select_candidates(recs, allow_backup_cap=allow_backup_cap, max_datasets=max_datasets)
    all_rows: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    cand_ids = {r["dataset_id"] for r in candidates}
    for r in recs:
        if r["dataset_id"] not in cand_ids:
            skipped.append({
                "dataset_id": r["dataset_id"],
                "partition": name,
                "reason": f"size_exceeds_cap(n_rows={r.get('n_rows')},n_cols={r.get('n_cols')})",
            })

    signal.signal(signal.SIGALRM, _alarm_handler)
    for idx, rec in enumerate(candidates, start=1):
        did = str(rec["dataset_id"])
        fid = str(rec["generating_family_id"])
        assert did not in locked_ids and fid not in locked_families, f"Q4 violation blocked: {did}"
        t_ds = time.perf_counter()
        try:
            signal.alarm(ALARM_TIMEOUT_S)
            try:
                if rec["portal"] == "openml":
                    X_raw, y_raw, raw_sha, dmeta = _fetch_and_parse_openml(
                        int(rec["portal_id"]),
                        str(rec["task"]),
                        cache_dir,
                        locked_portal_ids=locked_portal_ids,
                    )
                elif rec["portal"] == "scikit-learn":
                    X_raw, y_raw, raw_sha, dmeta = _load_sklearn_builtin(did)
                else:
                    raise ValueError(f"unsupported_portal({rec['portal']})")
            finally:
                signal.alarm(0)

            X, y_arr, num_cols, cat_cols, fp_64, stats = _prepare_xy_and_fingerprint(
                X_raw, y_raw, str(rec["task"]), seed=42
            )
            fam_rows, trace_rows = _evaluate_dataset_cv(
                rec, X, y_arr, num_cols, cat_cols, fp_64, stats, raw_sha, host
            )
            all_rows.extend(fam_rows)
            all_traces.extend(trace_rows)
            elapsed_s = time.perf_counter() - t_ds
            completed.append({
                "dataset_id": did,
                "generating_family_id": fid,
                "partition": name,
                "task": rec["task"],
                "raw_sha256": raw_sha,
                "eval_n_rows": stats["eval_n_rows"],
                "eval_n_cols": stats["eval_n_cols"],
                "subsampled_to_cap": stats["subsampled_to_cap"],
                "openml_licence_reported": dmeta.get("openml_licence"),
                "elapsed_s": round(elapsed_s, 3),
            })
            print(
                f"[{name} {idx}/{len(candidates)}] OK {did} ({rec['task']}, "
                f"{stats['eval_n_rows']}x{stats['eval_n_cols']}) in {elapsed_s:.2f}s",
                flush=True,
            )
        except Exception as exc:
            signal.alarm(0)
            reason = f"{type(exc).__name__}: {exc}"[:240]
            skipped.append({"dataset_id": did, "partition": name, "reason": reason})
            print(f"[{name} {idx}/{len(candidates)}] SKIP {did}: {reason}", flush=True)
    return all_rows, all_traces, completed, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Build WP-008 DATA-003/004/005 real meta-datasets")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-dev", type=int, default=None)
    args = parser.parse_args()

    reset_native_kernels_cache()
    fp_backend = backend_used()
    print(f"WP-008 start | fingerprint backend={fp_backend} | cache_dir={args.cache_dir}", flush=True)

    p_train, p_dev_cal, vault_info = _load_partitions_strict()
    locked_ids = vault_info.pop("_locked_ids")
    locked_portal_ids = vault_info.pop("_locked_portal_ids")
    locked_families = vault_info.pop("_locked_families")
    host = _host_profile()

    t0 = time.perf_counter()
    tr_rows, tr_traces, tr_done, tr_skip = _run_partition(
        "P-TRAIN",
        p_train,
        args.cache_dir,
        locked_ids,
        locked_portal_ids,
        locked_families,
        host,
        allow_backup_cap=MAX_EVAL_ROWS,
        max_datasets=args.max_train,
    )
    dv_rows, dv_traces, dv_done, dv_skip = _run_partition(
        "P-DEV-CAL",
        p_dev_cal,
        args.cache_dir,
        locked_ids,
        locked_portal_ids,
        locked_families,
        host,
        allow_backup_cap=MAX_RAW_ROWS_DEV_BACKUP,
        max_datasets=args.max_dev,
    )

    # Final programmatic zero-overlap assertion over actual completed datasets.
    used_train_ids = {d["dataset_id"] for d in tr_done}
    used_dev_ids = {d["dataset_id"] for d in dv_done}
    used_train_fams = {d["generating_family_id"] for d in tr_done}
    used_dev_fams = {d["generating_family_id"] for d in dv_done}
    assert not (used_train_ids & locked_ids)
    assert not (used_dev_ids & locked_ids)
    assert not (used_train_ids & used_dev_ids)
    assert not (used_train_fams & locked_families)
    assert not (used_dev_fams & locked_families)
    assert not (used_train_fams & used_dev_fams)

    out_train = args.cache_dir / "data_003_p_train.jsonl"
    out_dev = args.cache_dir / "data_003_p_dev_cal.jsonl"
    out_traces = args.cache_dir / "data_004_resource_traces.jsonl"
    sha_train = _write_jsonl(out_train, tr_rows)
    sha_dev = _write_jsonl(out_dev, dv_rows)
    sha_traces = _write_jsonl(out_traces, tr_traces + dv_traces)

    data_005 = _build_data_005_catalog(used_train_ids, locked_families)
    total_s = time.perf_counter() - t0

    manifest = {
        "schema_version": "amde.v8.anmc_data_manifests.v1",
        "work_package_id": "WP-008",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(total_s, 3),
        "fingerprint_backend": fp_backend,
        "thread_and_eval_config": {
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "sklearn_n_jobs": 1,
            "cv_folds": 3,
            "cv_seed": 42,
            "max_eval_rows": MAX_EVAL_ROWS,
            "max_eval_cols": MAX_EVAL_COLS,
            "families": list(FAMILIES),
            "default_family": DEFAULT_FAMILY,
            "delta_min_beats_default": DELTA_MIN_BEATS_DEFAULT,
            "ridge_linear_note": "Ridge(alpha=1.0)+StandardScaler for regression; LogisticRegression(C=1.0, max_iter=400)+StandardScaler for classification.",
            "norm_score_note": "macro_f1 in [0,1] for classification; max(0, min(1, r2)) for regression (raw r2 & nrmse also logged).",
            "lightgbm_status": "SKIPPED_MISSING_LIBGOMP_IN_ENV",
            "leakage_guard": "SimpleImputer(median/most_frequent), OrdinalEncoder, StandardScaler, and TransformedTargetRegressor fit strictly inside each CV fold.",
        },
        "host_profile": host,
        "q4_holdout_isolation_proof": {
            **vault_info,
            "used_train_vs_locked_id_overlap": 0,
            "used_dev_vs_locked_id_overlap": 0,
            "used_train_vs_dev_id_overlap": 0,
            "used_train_vs_locked_family_overlap": 0,
            "used_dev_vs_locked_family_overlap": 0,
            "used_train_vs_dev_family_overlap": 0,
        },
        "artifacts": {
            "data_003_p_train": {
                "path": str(out_train),
                "sha256": sha_train,
                "n_datasets": len(tr_done),
                "n_rows_jsonl": len(tr_rows),
                "task_counts": dict(Counter(d["task"] for d in tr_done)),
            },
            "data_003_p_dev_cal": {
                "path": str(out_dev),
                "sha256": sha_dev,
                "n_datasets": len(dv_done),
                "n_rows_jsonl": len(dv_rows),
                "task_counts": dict(Counter(d["task"] for d in dv_done)),
            },
            "data_004_resource_traces": {
                "path": str(out_traces),
                "sha256": sha_traces,
                "n_rows_jsonl": len(tr_traces) + len(dv_traces),
                "distinct_host_profiles": 1,
                "multi_host_qualified": False,
                "status": "PARTIAL_SINGLE_HOST_ONLY",
                "note": "All traces collected on a single WSL2 Linux host; >=4 distinct OS/hardware profiles required for multi-host qualification.",
            },
        },
        "counts": {
            "p_train_completed": len(tr_done),
            "p_train_skipped": len(tr_skip),
            "p_dev_cal_completed": len(dv_done),
            "p_dev_cal_skipped": len(dv_skip),
            "target_p_train_min": 30,
            "target_p_dev_cal_min": 15,
            "status": (
                "PASS_DATA003_PARTIAL_DATA004"
                if (len(tr_done) >= 30 and len(dv_done) >= 15)
                else "PARTIAL"
            ),
        },
        "p_train_completed": tr_done,
        "p_train_skipped": tr_skip,
        "p_dev_cal_completed": dv_done,
        "p_dev_cal_skipped": dv_skip,
        "data_005_eval_catalog": data_005,
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"WP-008 DONE in {total_s:.1f}s | P-TRAIN={len(tr_done)} (skip={len(tr_skip)}) | "
        f"P-DEV-CAL={len(dv_done)} (skip={len(dv_skip)}) | status={manifest['counts']['status']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
