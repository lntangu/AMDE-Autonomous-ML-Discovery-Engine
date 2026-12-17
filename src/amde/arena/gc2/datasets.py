"""GC2 verified OpenML dataset registry, external staging, native-dtype preservation, splits, and leakage audits."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit

from amde.arena.gc2.store import scrub_secrets

HONEST_HOLDOUT_STATUS = "PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED"

DISALLOWED_LICENCE_TOKENS = (
    "see source",
    "copyright",
    "non-commercial",
    "proprietary",
)


def default_staging_dir() -> Path:
    env = os.environ.get("GC2_STAGING_DIR")
    if env:
        return Path(env)
    return Path.home() / "Downloads" / "AMDE_GC2_STAGED_DATA"


def is_open_licence(licence: str | None) -> bool:
    raw = str(licence or "").strip()
    if not raw or raw.upper() in {"NA", "NONE", "UNKNOWN", "NULL"}:
        return False
    low = raw.lower()
    if any(tok in low for tok in DISALLOWED_LICENCE_TOKENS):
        return False
    return any(
        tok in low
        for tok in ("public", "cc0", "cc 0", "cc by", "cc-by", "mit", "bsd", "apache", "gpl", "open database", "odbl", "pddl")
    )


def serialize_dataframe_preserving_dtypes(df: pd.DataFrame, out_dir: Path, name: str = "dataset") -> dict[str, Any]:
    """Write DataFrame to Parquet (or csv.gz fallback if pyarrow is absent) + explicit dtype schema JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    schema_path = out_dir / f"{name}_schema.json"

    schema_records: list[dict[str, Any]] = []
    df_copy = df.copy()
    for col in df_copy.columns:
        ser = df_copy[col]
        if isinstance(ser.dtype, pd.CategoricalDtype):
            cat_dt = ser.cat.categories.dtype
            if pd.api.types.is_integer_dtype(cat_dt):
                cat_vtype = "int"
            elif pd.api.types.is_float_dtype(cat_dt):
                cat_vtype = "float"
            elif pd.api.types.is_bool_dtype(cat_dt):
                cat_vtype = "bool"
            else:
                cat_vtype = "str"
            categories = [str(c) for c in ser.cat.categories.tolist()]
            schema_records.append(
                {
                    "column": str(col),
                    "kind": "categorical",
                    "category_value_type": cat_vtype,
                    "ordered": bool(ser.cat.ordered),
                    "categories": categories,
                }
            )
            # Map via cat.codes so int/bool categories containing NaNs never float-promote ('10' -> '10.0')
            codes = ser.cat.codes.tolist()
            df_copy[col] = pd.Series(
                [pd.NA if int(code) < 0 else categories[int(code)] for code in codes],
                index=df_copy.index,
                dtype="string",
            )
        elif pd.api.types.is_bool_dtype(ser.dtype):
            schema_records.append({"column": str(col), "kind": "bool"})
        elif pd.api.types.is_integer_dtype(ser.dtype):
            schema_records.append({"column": str(col), "kind": "int", "dtype": str(ser.dtype)})
        elif pd.api.types.is_float_dtype(ser.dtype):
            schema_records.append({"column": str(col), "kind": "float", "dtype": str(ser.dtype)})
        elif pd.api.types.is_string_dtype(ser.dtype) or ser.dtype == object:
            schema_records.append({"column": str(col), "kind": "string"})
            df_copy[col] = ser.astype("string")
        else:
            schema_records.append({"column": str(col), "kind": str(ser.dtype)})

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        data_path = out_dir / f"{name}.parquet"
        table = pa.Table.from_pandas(df_copy, preserve_index=False)
        pq.write_table(table, str(data_path), compression="snappy")
        fmt = "parquet"
    except ImportError:
        data_path = out_dir / f"{name}.csv.gz"
        df_copy.to_csv(data_path, index=False, compression="gzip", na_rep="__GC2_NA__")
        fmt = "csv_gz"

    schema_doc = {
        "schema_version": "gc2_dataset_dtype_schema_v1",
        "format": fmt,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": schema_records,
    }
    schema_bytes = json.dumps(schema_doc, sort_keys=True, indent=2).encode("utf-8")
    schema_path.write_bytes(schema_bytes)

    h = hashlib.sha256()
    h.update(schema_bytes)
    h.update(data_path.read_bytes())
    content_sha256 = h.hexdigest()

    return {
        "parquet_path": data_path,
        "schema_path": schema_path,
        "content_sha256": content_sha256,
        "schema": schema_doc,
    }


def load_dataframe_preserving_dtypes(parquet_path: Path, schema_path: Path) -> pd.DataFrame:
    """Restore DataFrame from Parquet or csv.gz + dtype schema JSON preserving native categoricals/strings/bools."""
    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    fmt = schema_doc.get("format") or ("csv_gz" if str(parquet_path).endswith(".csv.gz") else "parquet")
    if fmt == "csv_gz":
        str_cols = {
            s["column"]: "string"
            for s in schema_doc.get("columns", [])
            if s.get("kind") in ("categorical", "string")
        }
        df = pd.read_csv(
            parquet_path,
            compression="gzip",
            dtype=str_cols,
            keep_default_na=False,
            na_values=["__GC2_NA__"],
        )
    else:
        import pyarrow.parquet as pq  # type: ignore

        df = pq.read_table(str(parquet_path)).to_pandas()
    for spec in schema_doc.get("columns", []):
        col = spec["column"]
        kind = spec["kind"]
        if col not in df.columns:
            continue
        if kind == "categorical":
            raw_cats = spec.get("categories", [])
            ordered = bool(spec.get("ordered", False))
            cat_vtype = spec.get("category_value_type", "str")
            raw_objs = df[col].astype("object").where(df[col].notna(), None).tolist()
            if cat_vtype == "int":
                cats: list[Any] = [int(float(c)) for c in raw_cats]
                vals: list[Any] = [int(float(v)) if v is not None else None for v in raw_objs]
            elif cat_vtype == "float":
                cats = [float(c) for c in raw_cats]
                vals = [float(v) if v is not None else None for v in raw_objs]
            elif cat_vtype == "bool":
                cats = [str(c).strip().lower() in ("true", "1") if not isinstance(c, bool) else c for c in raw_cats]
                vals = [(str(v).strip().lower() in ("true", "1") if not isinstance(v, bool) else v) if v is not None else None for v in raw_objs]
            else:
                cats = [str(c) for c in raw_cats]
                vals = [str(v) if v is not None else None for v in raw_objs]
            dtype = pd.CategoricalDtype(categories=cats, ordered=ordered)
            df[col] = pd.Series(pd.Categorical(vals, categories=cats, ordered=ordered), index=df.index, dtype=dtype)
        elif kind == "string":
            df[col] = df[col].astype("string")
        elif kind == "bool":
            if df[col].isna().any():
                df[col] = df[col].astype("boolean")
            else:
                df[col] = df[col].astype(bool)
        elif kind == "int":
            target_dt = spec.get("dtype")
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if target_dt and not df[col].isna().any():
                df[col] = df[col].astype(target_dt)
        elif kind == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _to_numeric_for_shift(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        med = np.nanmedian(vals) if np.any(np.isfinite(vals)) else 0.0
        return np.where(np.isfinite(vals), vals, med)
    codes = pd.Categorical(series.astype("string").fillna("__NA__")).codes.astype(np.float64)
    return codes


def _feature_signature_groups(df: pd.DataFrame, target_col: str) -> np.ndarray:
    """Hash feature rows deterministically so identical feature vectors share a split group."""
    feat_cols = [c for c in df.columns if c != target_col]
    return pd.util.hash_pandas_object(df[feat_cols], index=False).to_numpy(dtype=np.uint64)


def build_split_indices(
    df: pd.DataFrame,
    *,
    target_col: str,
    task_type: str,
    category: str,
    seed: int = 101,
    split_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate deterministic non-overlapping train/val/test indices for all 5 GC2 dataset categories."""
    cfg = dict(split_config or {})
    n = len(df)
    if n < 30:
        raise ValueError(f"Dataset too small for 60/20/20 split: n={n}")

    y = df[target_col]
    idx_all = np.arange(n, dtype=np.int64)
    feat_groups = _feature_signature_groups(df, target_col)
    has_dup_features = int(len(np.unique(feat_groups))) < n

    if category == "iid_classification":
        y_str = y.astype("string").fillna("__NA__").to_numpy()
        if has_dup_features:
            assigned = False
            try:
                sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(seed))
                folds = [test_f for _, test_f in sgkf.split(idx_all, y_str, groups=feat_groups)]
                if len(folds) == 5 and all(len(f) > 0 for f in folds):
                    test_idx = folds[0]
                    val_idx = folds[1]
                    train_idx = np.concatenate(folds[2:])
                    if len(np.unique(y_str[train_idx])) == len(np.unique(y_str)) and len(np.unique(y_str[test_idx])) >= 2:
                        assigned = True
            except Exception:
                assigned = False
            if assigned:
                meta: dict[str, Any] = {
                    "policy": "stratified_feature_group_disjoint_iid",
                    "feature_group_disjoint": True,
                }
            else:
                gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=int(seed))
                trv_pos, test_pos = next(gss1.split(idx_all, y_str, groups=feat_groups))
                gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed) + 1)
                tr_rel, val_rel = next(gss2.split(trv_pos, y_str[trv_pos], groups=feat_groups[trv_pos]))
                train_idx, val_idx, test_idx = trv_pos[tr_rel], trv_pos[val_rel], test_pos
                meta = {"policy": "feature_group_disjoint_iid", "feature_group_disjoint": True}
        else:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=int(seed))
            trv_pos, test_pos = next(sss1.split(idx_all, y_str))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed) + 1)
            tr_rel, val_rel = next(sss2.split(trv_pos, y_str[trv_pos]))
            train_idx, val_idx, test_idx = trv_pos[tr_rel], trv_pos[val_rel], test_pos
            meta = {"policy": "stratified_iid", "feature_group_disjoint": True}

    elif category == "iid_regression":
        if has_dup_features:
            gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=int(seed))
            trv_pos, test_pos = next(gss1.split(idx_all, groups=feat_groups))
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed) + 1)
            tr_rel, val_rel = next(gss2.split(trv_pos, groups=feat_groups[trv_pos]))
            train_idx, val_idx, test_idx = trv_pos[tr_rel], trv_pos[val_rel], test_pos
            meta = {"policy": "feature_group_disjoint_iid", "feature_group_disjoint": True}
        else:
            ss1 = ShuffleSplit(n_splits=1, test_size=0.20, random_state=int(seed))
            trv_pos, test_pos = next(ss1.split(idx_all))
            ss2 = ShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed) + 1)
            tr_rel, val_rel = next(ss2.split(trv_pos))
            train_idx, val_idx, test_idx = trv_pos[tr_rel], trv_pos[val_rel], test_pos
            meta = {"policy": "random_iid", "feature_group_disjoint": True}

    elif category == "temporal_generalization":
        t_col = cfg.get("temporal_col") or "__row_order__"
        desc = bool(cfg.get("temporal_descending", False))
        if t_col == "__row_order__":
            order = idx_all[::-1] if desc else idx_all
        else:
            t_cols = [str(c) for c in t_col] if isinstance(t_col, (list, tuple)) else [str(t_col)]
            missing_t = [c for c in t_cols if c not in df.columns]
            if missing_t:
                raise KeyError(f"Temporal columns {missing_t} not in dataset")
            sort_frame = pd.DataFrame(index=df.index)
            for c in t_cols:
                ser = df[c]
                if pd.api.types.is_numeric_dtype(ser.dtype):
                    sort_frame[c] = pd.to_numeric(ser, errors="coerce")
                else:
                    dt = pd.to_datetime(ser.astype("string"), errors="coerce")
                    sort_frame[c] = dt if not dt.isna().all() else ser.astype("string")
            sorted_idx = sort_frame.sort_values(by=t_cols, ascending=not desc, kind="mergesort").index
            # Map positional indices cleanly in case df.index is non-contiguous or non-integer
            pos_map = {lbl: pos for pos, lbl in enumerate(df.index)}
            order = np.asarray([pos_map[lbl] for lbl in sorted_idx], dtype=np.int64)
        n_tr = int(0.60 * n)
        n_va = int(0.20 * n)
        train_idx = order[:n_tr]
        val_idx = order[n_tr : n_tr + n_va]
        test_idx = order[n_tr + n_va :]
        meta = {"policy": "temporal_forward", "temporal_col": t_col, "temporal_descending": desc}

    elif category == "grouped_generalization":
        g_col = str(cfg.get("group_col") or "")
        if not g_col or g_col not in df.columns:
            raise KeyError(f"Group column {g_col!r} missing from dataset columns")
        groups = df[g_col].astype("string").fillna("__NA__").to_numpy()
        unique_groups = np.unique(groups)
        if len(unique_groups) < 6:
            raise ValueError(f"Grouped split requires >=6 distinct groups on {g_col!r}, found {len(unique_groups)}")
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=int(seed))
        trv_pos, test_pos = next(gss1.split(idx_all, groups=groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed) + 1)
        tr_rel, val_rel = next(gss2.split(trv_pos, groups=groups[trv_pos]))
        train_idx, val_idx, test_idx = trv_pos[tr_rel], trv_pos[val_rel], test_pos

        g_tr = set(groups[train_idx].tolist())
        g_va = set(groups[val_idx].tolist())
        g_te = set(groups[test_idx].tolist())
        if (g_tr & g_te) or (g_va & g_te) or (g_tr & g_va):
            raise RuntimeError("Group leakage detected across splits")
        meta = {
            "policy": "group_disjoint",
            "group_col": g_col,
            "n_groups_total": int(len(unique_groups)),
            "n_groups_train": len(g_tr),
            "n_groups_val": len(g_va),
            "n_groups_test": len(g_te),
            "group_overlap": 0,
        }

    elif category == "distribution_shift":
        s_col = str(cfg.get("shift_col") or "")
        if not s_col or s_col not in df.columns:
            raise KeyError(f"Shift column {s_col!r} missing from dataset columns")
        vals = _to_numeric_for_shift(df[s_col])
        order = np.argsort(vals, kind="mergesort")
        if bool(cfg.get("shift_low_tail", False)):
            raw_cut = max(1, int(0.20 * n))
            min_cut, max_cut = max(1, int(0.10 * n)), max(2, int(0.35 * n))
            cand_cuts = [c for c in range(min_cut, min(n, max_cut + 1)) if vals[order[c - 1]] < vals[order[c]]]
            cut = min(cand_cuts, key=lambda c: abs(c - raw_cut)) if cand_cuts else raw_cut
            test_idx = order[:cut]
            trv_pos = order[cut:]
        else:
            raw_cut = int(0.80 * n)
            min_cut, max_cut = max(2, int(0.65 * n)), min(n - 1, int(0.90 * n))
            cand_cuts = [c for c in range(min_cut, max_cut + 1) if vals[order[c - 1]] < vals[order[c]]]
            split_cut = min(cand_cuts, key=lambda c: abs(c - raw_cut)) if cand_cuts else raw_cut
            trv_pos = order[:split_cut]
            test_idx = order[split_cut:]
        # Deterministic 75/25 split of in-domain portion -> feature-disjoint train / val
        trv_groups = feat_groups[trv_pos]
        if int(len(np.unique(trv_groups))) < len(trv_pos):
            if task_type in ("binary", "multiclass"):
                y_trv = y.iloc[trv_pos].astype("string").fillna("__NA__").to_numpy()
                try:
                    sgkf_tv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=int(seed))
                    folds_tv = [val_r for _, val_r in sgkf_tv.split(trv_pos, y_trv, groups=trv_groups)]
                    val_rel = folds_tv[0]
                    tr_rel = np.concatenate(folds_tv[1:])
                except Exception:
                    gss_tv = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
                    tr_rel, val_rel = next(gss_tv.split(trv_pos, groups=trv_groups))
            else:
                gss_tv = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
                tr_rel, val_rel = next(gss_tv.split(trv_pos, groups=trv_groups))
        elif task_type in ("binary", "multiclass"):
            y_trv = y.iloc[trv_pos].astype("string").fillna("__NA__").to_numpy()
            if pd.Series(y_trv).value_counts().min() >= 2:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
                tr_rel, val_rel = next(sss.split(trv_pos, y_trv))
            else:
                ss = ShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
                tr_rel, val_rel = next(ss.split(trv_pos))
        else:
            ss = ShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
            tr_rel, val_rel = next(ss.split(trv_pos))
        train_idx, val_idx = trv_pos[tr_rel], trv_pos[val_rel]

        v_in = vals[np.concatenate([train_idx, val_idx])]
        v_ood = vals[test_idx]
        std_in = float(np.std(v_in))
        smd = abs(float(np.mean(v_ood)) - float(np.mean(v_in))) / (std_in if std_in > 1e-12 else 1.0)
        meta = {
            "policy": "covariate_shift_quantile",
            "shift_col": s_col,
            "shift_mode": "COVARIATE_SHIFT_DOMAIN_SPLIT",
            "standardized_mean_shift": round(float(smd), 4),
            "boundary_tie_disjoint": True,
        }
    else:
        raise ValueError(f"Unsupported GC2 dataset category: {category!r}")

    # Verify index disjointness and non-empty splits
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise RuntimeError("Index overlap across train/val/test splits")
    if not (len(train_idx) and len(val_idx) and len(test_idx)):
        raise ValueError("Empty split produced")

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "split_meta": meta,
    }


def audit_dataset_quality(
    df: pd.DataFrame,
    *,
    target_col: str,
    task_type: str,
    splits: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Audit missingness, duplicates, constant/ID columns, target leakage clues, and train-test overlap."""
    feat_cols = [c for c in df.columns if c != target_col]
    n_rows = int(len(df))
    missing_rate = float(df[feat_cols].isna().sum().sum() / max(1, n_rows * max(1, len(feat_cols))))
    dup_rate = float(df[feat_cols].duplicated().sum() / max(1, n_rows))
    const_cols = [str(c) for c in feat_cols if df[c].nunique(dropna=False) <= 1]

    cat_cols = [
        str(c)
        for c in feat_cols
        if isinstance(df[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(df[c].dtype)
        or pd.api.types.is_bool_dtype(df[c].dtype)
        or df[c].dtype == object
    ]
    num_cols = [str(c) for c in feat_cols if c not in cat_cols]

    id_like_cols = [
        str(c)
        for c in feat_cols
        if (df[c].nunique(dropna=True) == n_rows and ("id" in str(c).lower() or pd.api.types.is_integer_dtype(df[c].dtype)))
    ]

    high_corr_cols: list[str] = []
    if task_type in ("binary", "regression"):
        y_num = pd.to_numeric(df[target_col], errors="coerce") if task_type == "regression" else pd.Series(pd.Categorical(df[target_col]).codes, index=df.index, dtype=float)
        if y_num.notna().all() and float(y_num.std()) > 1e-12:
            for c in num_cols:
                col_num = pd.to_numeric(df[c], errors="coerce")
                if col_num.notna().sum() >= max(10, int(0.8 * n_rows)) and float(col_num.std()) > 1e-12:
                    corr = abs(float(col_num.corr(y_num)))
                    if np.isfinite(corr) and corr >= 0.995:
                        high_corr_cols.append(str(c))

    # Feature-level & (X, y) duplicate / conflicting-label forensics across train/val/test
    x_all_h = pd.util.hash_pandas_object(df[feat_cols], index=False).to_numpy()
    xy_all_h = pd.util.hash_pandas_object(df[feat_cols + [target_col]], index=False).to_numpy()
    exact_xy_dup_rows = int(n_rows - len(np.unique(xy_all_h)))
    tmp_conf = pd.DataFrame({"xh": x_all_h, "y": df[target_col].astype("string").fillna("__NA__")})
    y_per_x = tmp_conf.groupby("xh")["y"].nunique()
    conflicting_groups = int((y_per_x > 1).sum())
    conflicting_rows = int(tmp_conf["xh"].isin(y_per_x[y_per_x > 1].index).sum())

    tr_hashes = set(x_all_h[splits["train_idx"]].tolist())
    va_hashes = x_all_h[splits["val_idx"]].tolist()
    te_hashes = x_all_h[splits["test_idx"]].tolist()
    exact_overlap = int(sum(1 for h in te_hashes if h in tr_hashes))
    exact_tr_va_overlap = int(sum(1 for h in va_hashes if h in tr_hashes))

    imbalance_ratio: float | None = None
    n_classes: int | None = None
    if task_type in ("binary", "multiclass"):
        vc = df[target_col].value_counts(dropna=True)
        n_classes = int(len(vc))
        if len(vc) >= 2 and int(vc.min()) > 0:
            imbalance_ratio = round(float(vc.max() / vc.min()), 4)

    return {
        "n_rows": n_rows,
        "n_features": int(len(feat_cols)),
        "n_numeric_features": len(num_cols),
        "n_categorical_or_text_features": len(cat_cols),
        "categorical_columns": cat_cols[:25],
        "missing_rate": round(missing_rate, 6),
        "exact_duplicate_row_rate": round(dup_rate, 6),
        "exact_xy_duplicate_rows": exact_xy_dup_rows,
        "conflicting_label_feature_groups": conflicting_groups,
        "conflicting_label_rows": conflicting_rows,
        "exact_train_val_row_overlap": exact_tr_va_overlap,
        "exact_train_test_row_overlap": exact_overlap,
        "constant_columns": const_cols,
        "id_like_columns": id_like_cols,
        "high_target_corr_columns": high_corr_cols,
        "n_classes": n_classes,
        "class_imbalance_ratio": imbalance_ratio,
    }


def _d(
    stage: str,
    dataset_id: str,
    tid: int,
    did: int,
    name: str,
    task_type: str,
    category: str,
    licence: str,
    primary_metric: str,
    family: str,
    *,
    temporal_col: Any = None,
    temporal_descending: bool = False,
    group_col: str | None = None,
    shift_col: str | None = None,
) -> dict[str, Any]:
    split_cfg: dict[str, Any] = {}
    if temporal_col is not None:
        split_cfg["temporal_col"] = temporal_col
    if temporal_descending:
        split_cfg["temporal_descending"] = True
    if group_col is not None:
        split_cfg["group_col"] = group_col
    if shift_col is not None:
        split_cfg["shift_col"] = shift_col
    return {
        "stage": stage,
        "dataset_id": dataset_id,
        "external_id": f"openml_task:{tid}",
        "openml_task_id": int(tid),
        "openml_data_id": int(did),
        "name": name,
        "source": "OpenML",
        "task_type": task_type,
        "category": category,
        "licence": licence,
        "primary_metric": primary_metric,
        "dataset_family_key": family,
        "split_config": split_cfg,
    }


GC2_CURATED_CATALOG: list[dict[str, Any]] = [
    # ================= STAGE A (32 datasets) =================
    # IID Classification (10)
    _d("stage_a_screening", "oml_kr_vs_kp", 3, 3, "kr-vs-kp", "binary", "iid_classification", "Public", "roc_auc", "kr-vs-kp"),
    _d("stage_a_screening", "oml_credit_g", 31, 31, "credit-g", "binary", "iid_classification", "Public", "roc_auc", "credit-g"),
    _d("stage_a_screening", "oml_diabetes", 37, 37, "diabetes", "binary", "iid_classification", "Public", "roc_auc", "diabetes"),
    _d("stage_a_screening", "oml_spambase", 43, 44, "spambase", "binary", "iid_classification", "Public", "roc_auc", "spambase"),
    _d("stage_a_screening", "oml_phoneme", 9952, 1489, "phoneme", "binary", "iid_classification", "Public", "roc_auc", "phoneme"),
    _d("stage_a_screening", "oml_phishing_websites", 14952, 4534, "PhishingWebsites", "binary", "iid_classification", "Public", "roc_auc", "phishingwebsites"),
    _d("stage_a_screening", "oml_car", 146821, 40975, "car", "multiclass", "iid_classification", "Public", "neg_log_loss", "car"),
    _d("stage_a_screening", "oml_satimage", 2074, 182, "satimage", "multiclass", "iid_classification", "Public", "neg_log_loss", "satimage"),
    _d("stage_a_screening", "oml_segment", 146822, 40984, "segment", "multiclass", "iid_classification", "Public", "neg_log_loss", "segment"),
    _d("stage_a_screening", "oml_optdigits", 28, 28, "optdigits", "multiclass", "iid_classification", "Public", "neg_log_loss", "optdigits"),
    # IID Regression (10)
    _d("stage_a_screening", "oml_concrete", 361237, 44959, "concrete_compressive_strength", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "concrete"),
    _d("stage_a_screening", "oml_airfoil", 361235, 44957, "airfoil_self_noise", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "airfoil"),
    _d("stage_a_screening", "oml_red_wine", 361250, 44972, "red_wine", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "wine_quality"),
    _d("stage_a_screening", "oml_auction", 361236, 44958, "auction_verification", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "auction_verification"),
    _d("stage_a_screening", "oml_sulfur", 361085, 44145, "sulfur", "regression", "iid_regression", "Public", "norm_rmse_skill", "sulfur"),
    _d("stage_a_screening", "oml_brazilian_houses", 361267, 44990, "brazilian_houses", "regression", "iid_regression", "CC 0: Public Domain", "norm_rmse_skill", "brazilian_houses"),
    _d("stage_a_screening", "oml_naval_propulsion", 361247, 44969, "naval_propulsion_plant", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "naval_propulsion"),
    _d("stage_a_screening", "oml_elevators", 359936, 216, "elevators", "regression", "iid_regression", "Public", "norm_rmse_skill", "elevators"),
    _d("stage_a_screening", "oml_superconductivity", 361242, 44964, "superconductivity", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "superconductivity"),
    _d("stage_a_screening", "oml_diamonds", 233211, 42225, "diamonds", "regression", "iid_regression", "public domain", "norm_rmse_skill", "diamonds"),
    # Temporal Generalization (4)
    _d("stage_a_screening", "oml_electricity_temporal", 219, 151, "electricity", "binary", "temporal_generalization", "Public", "roc_auc", "electricity", temporal_col=["date", "period"]),
    _d("stage_a_screening", "oml_bike_sharing_temporal", 361099, 44063, "Bike_Sharing_Demand", "regression", "temporal_generalization", "Public", "norm_rmse_skill", "bike_sharing", temporal_col=["year", "month", "hour"]),
    _d("stage_a_screening", "oml_house_sales_temporal", 359949, 42731, "house_sales", "regression", "temporal_generalization", "CC0 Public Domain", "norm_rmse_skill", "king_county_house_sales", temporal_col=["date_year", "date_month", "date_day"]),
    _d("stage_a_screening", "oml_appliances_energy_temporal", 362086, 46283, "appliances_energy_prediction", "regression", "temporal_generalization", "CC BY 4.0", "norm_rmse_skill", "appliances_energy", temporal_col="__row_order__"),
    # Grouped Generalization (4)
    _d("stage_a_screening", "oml_amazon_employee_grp", 359979, 4135, "Amazon_employee_access", "binary", "grouped_generalization", "Public", "roc_auc", "amazon_employee", group_col="MGR_ID"),
    _d("stage_a_screening", "oml_vowel_speaker_grp", 3022, 307, "vowel", "multiclass", "grouped_generalization", "Public", "neg_log_loss", "vowel", group_col="Speaker_Number"),
    _d("stage_a_screening", "oml_ames_housing_grp", 359951, 42563, "house_prices_nominal", "regression", "grouped_generalization", "Public", "norm_rmse_skill", "ames_housing", group_col="Neighborhood"),
    _d("stage_a_screening", "oml_fifa_nation_grp", 361272, 45012, "fifa", "regression", "grouped_generalization", "CC0: Public Domain", "norm_rmse_skill", "fifa", group_col="nationality_name"),
    # Distribution Shift (4)
    _d("stage_a_screening", "oml_adult_shift", 7592, 1590, "adult", "binary", "distribution_shift", "Public", "roc_auc", "adult", shift_col="age"),
    _d("stage_a_screening", "oml_credit_default_shift", 361275, 45020, "default-of-credit-card-clients", "binary", "distribution_shift", "CC0", "roc_auc", "credit_card_default", shift_col="x1"),
    _d("stage_a_screening", "oml_california_housing_shift", 361255, 44977, "california_housing", "regression", "distribution_shift", "Public", "norm_rmse_skill", "california_housing", shift_col="medianIncome"),
    _d("stage_a_screening", "oml_cps88wages_shift", 361261, 44984, "cps88wages", "regression", "distribution_shift", "Public", "norm_rmse_skill", "cps88wages", shift_col="experience"),
    # ================= STAGE B (30 datasets) =================
    # IID Classification (10)
    _d("stage_b_confirmatory", "oml_australian", 146818, 40981, "Australian", "binary", "iid_classification", "Public", "roc_auc", "australian"),
    _d("stage_b_confirmatory", "oml_blood_transfusion", 10101, 1464, "blood-transfusion-service-center", "binary", "iid_classification", "Public", "roc_auc", "blood_transfusion"),
    _d("stage_b_confirmatory", "oml_qsar_biodeg", 9957, 1494, "qsar-biodeg", "binary", "iid_classification", "Public", "roc_auc", "qsar_biodeg"),
    _d("stage_b_confirmatory", "oml_banknote_auth", 10093, 1462, "banknote-authentication", "binary", "iid_classification", "Public", "roc_auc", "banknote"),
    _d("stage_b_confirmatory", "oml_jasmine", 168911, 41143, "jasmine", "binary", "iid_classification", "Public", "roc_auc", "jasmine"),
    _d("stage_b_confirmatory", "oml_wilt", 146820, 40983, "wilt", "binary", "iid_classification", "Public", "roc_auc", "wilt"),
    _d("stage_b_confirmatory", "oml_churn", 167141, 40701, "churn", "binary", "iid_classification", "public", "roc_auc", "churn"),
    _d("stage_b_confirmatory", "oml_cmc", 23, 23, "cmc", "multiclass", "iid_classification", "Public", "neg_log_loss", "cmc"),
    _d("stage_b_confirmatory", "oml_steel_plates", 146817, 40982, "steel-plates-fault", "multiclass", "iid_classification", "Public", "neg_log_loss", "steel_plates"),
    _d("stage_b_confirmatory", "oml_pendigits", 32, 32, "pendigits", "multiclass", "iid_classification", "Public", "neg_log_loss", "pendigits"),
    # IID Regression (10)
    _d("stage_b_confirmatory", "oml_moneyball", 167210, 41021, "Moneyball", "regression", "iid_regression", "Public", "norm_rmse_skill", "moneyball"),
    _d("stage_b_confirmatory", "oml_cars", 361622, 44994, "cars", "regression", "iid_regression", "Public", "norm_rmse_skill", "cars"),
    _d("stage_b_confirmatory", "oml_quake", 359930, 550, "quake", "regression", "iid_regression", "Public", "norm_rmse_skill", "quake"),
    _d("stage_b_confirmatory", "oml_abalone", 361234, 44956, "abalone", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "abalone"),
    _d("stage_b_confirmatory", "oml_yprop", 361279, 45032, "yprop_4_1", "regression", "iid_regression", "Public", "norm_rmse_skill", "yprop_4_1"),
    _d("stage_b_confirmatory", "oml_pol", 359946, 201, "pol", "regression", "iid_regression", "Public", "norm_rmse_skill", "pol"),
    _d("stage_b_confirmatory", "oml_us_crime", 359945, 42730, "us_crime", "regression", "iid_regression", "Public", "norm_rmse_skill", "us_crime"),
    _d("stage_b_confirmatory", "oml_solar_flare", 361244, 44966, "solar_flare", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "solar_flare"),
    _d("stage_b_confirmatory", "oml_protein", 361241, 44963, "physiochemical_protein", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "protein"),
    _d("stage_b_confirmatory", "oml_kegg_directed", 362089, 46288, "kegg_metabolic_directed", "regression", "iid_regression", "CC BY 4.0", "norm_rmse_skill", "kegg_directed"),
    # Temporal Generalization (4)
    _d("stage_b_confirmatory", "oml_wind_temporal", 4417, 847, "wind", "binary", "temporal_generalization", "Public", "roc_auc", "wind", temporal_col=["year", "month", "day"]),
    _d("stage_b_confirmatory", "oml_bitcoin_heist_temporal", 361284, 45037, "BitcoinHeist_Ransomware", "binary", "temporal_generalization", "Public", "roc_auc", "bitcoin_heist", temporal_col=["day"]),
    _d("stage_b_confirmatory", "oml_eucalyptus_temporal", 2079, 188, "eucalyptus", "multiclass", "temporal_generalization", "Public", "neg_log_loss", "eucalyptus", temporal_col=["Year"]),
    _d("stage_b_confirmatory", "oml_online_news_temporal", 359941, 42724, "OnlineNewsPopularity", "regression", "temporal_generalization", "Public", "norm_rmse_skill", "online_news", temporal_col=["timedelta"], temporal_descending=True),
    # Grouped Generalization (3)
    _d("stage_b_confirmatory", "oml_click_pred_user_grp", 359992, 42733, "Click_prediction_small", "binary", "grouped_generalization", "Public", "roc_auc", "click_prediction", group_col="user_id"),
    _d("stage_b_confirmatory", "oml_bengaluru_loc_grp", 362088, 46284, "bengaluru_real_estate_price", "regression", "grouped_generalization", "CC0: Public Domain", "norm_rmse_skill", "bengaluru_real_estate", group_col="location"),
    _d("stage_b_confirmatory", "oml_seattlecrime_sector_grp", 361289, 45043, "seattlecrime6", "regression", "grouped_generalization", "CC0", "norm_rmse_skill", "seattlecrime6", group_col="Sector"),
    # Distribution Shift (3)
    _d("stage_b_confirmatory", "oml_compas_shift", 361286, 45039, "compas-two-years", "binary", "distribution_shift", "Public", "roc_auc", "compas", shift_col="age"),
    _d("stage_b_confirmatory", "oml_house16h_shift", 359952, 574, "house_16H", "regression", "distribution_shift", "Public", "norm_rmse_skill", "house_16h", shift_col="P1"),
    _d("stage_b_confirmatory", "oml_health_insurance_shift", 361269, 44993, "health_insurance", "regression", "distribution_shift", "GPL (>= 2)", "norm_rmse_skill", "health_insurance", shift_col="experience"),
]

FROZEN_STAGE_A_DATASET_IDS: tuple[str, ...] = tuple(
    str(d["dataset_id"]) for d in GC2_CURATED_CATALOG if d["stage"] == "stage_a_screening"
)
FROZEN_STAGE_B_DATASET_IDS: tuple[str, ...] = tuple(
    str(d["dataset_id"]) for d in GC2_CURATED_CATALOG if d["stage"] == "stage_b_confirmatory"
)


def get_frozen_stage_dataset_ids(stage: str, *, manifest_path: Path | None = None) -> tuple[str, ...]:
    """Return frozen dataset_ids for a GC2 stage from manifest or curated catalog."""
    if manifest_path is not None and Path(manifest_path).is_file():
        doc = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        ids = tuple(str(d["dataset_id"]) for d in doc.get("datasets", []) if d.get("stage") == stage and d.get("dataset_id"))
        if ids:
            return ids
    if stage == "stage_a_screening":
        return FROZEN_STAGE_A_DATASET_IDS
    if stage == "stage_b_confirmatory":
        return FROZEN_STAGE_B_DATASET_IDS
    return ()


def stage_gc2_datasets(
    catalog: Sequence[Mapping[str, Any]] = GC2_CURATED_CATALOG,
    *,
    staging_dir: Path | None = None,
    manifest_out: Path | None = None,
    yaml_out: Path | None = None,
) -> dict[str, Any]:
    """Download, verify targets/licenses/splits/leakage, hash, and stage all 62 GC2 datasets externally."""
    import openml
    import yaml

    stage_root = staging_dir or default_staging_dir()
    stage_root.mkdir(parents=True, exist_ok=True)
    cache_root = stage_root / "_openml_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(cache_root))

    staged_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_tids: set[int] = set()
    seen_dids: set[int] = set()
    seen_families: set[str] = set()

    for entry in catalog:
        ds_id = str(entry["dataset_id"])
        tid = int(entry["openml_task_id"])
        did = int(entry["openml_data_id"])
        family = str(entry["dataset_family_key"])

        if ds_id in seen_ids or tid in seen_tids or did in seen_dids or family in seen_families:
            raise ValueError(f"Duplicate identity or family key in catalog: {ds_id} (tid={tid}, did={did}, family={family})")
        seen_ids.add(ds_id)
        seen_tids.add(tid)
        seen_dids.add(did)
        seen_families.add(family)

        ds_obj = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
        verified_licence = str(ds_obj.licence or entry.get("licence") or "")
        if not is_open_licence(verified_licence):
            raise ValueError(f"Dataset {ds_id} (did={did}) has non-open licence: {verified_licence!r}")

        task_obj = openml.tasks.get_task(tid, download_data=False)
        target_col = str(getattr(task_obj, "target_name", None) or ds_obj.default_target_attribute)
        X_df, y_ser, _, _ = ds_obj.get_data(target=target_col, dataset_format="dataframe")
        full_df = X_df.copy()
        full_df[target_col] = y_ser

        # Drop rows with missing target only (never impute feature NAs silently)
        if full_df[target_col].isna().any():
            full_df = full_df.loc[full_df[target_col].notna()].reset_index(drop=True)

        ds_dir = stage_root / ds_id
        ser_info = serialize_dataframe_preserving_dtypes(full_df, ds_dir, name="data")
        roundtrip_df = load_dataframe_preserving_dtypes(ser_info["parquet_path"], ser_info["schema_path"])

        splits = build_split_indices(
            roundtrip_df,
            target_col=target_col,
            task_type=str(entry["task_type"]),
            category=str(entry["category"]),
            seed=101 if entry["stage"] == "stage_a_screening" else 303,
            split_config=entry.get("split_config"),
        )
        leakage = audit_dataset_quality(
            roundtrip_df,
            target_col=target_col,
            task_type=str(entry["task_type"]),
            splits=splits,
        )

        # Estimate runtime budget tier by matrix cells
        cells = leakage["n_rows"] * max(1, leakage["n_features"])
        tier = "small" if cells <= 100_000 else ("medium" if cells <= 800_000 else "large")

        staged_records.append(
            scrub_secrets(
                {
                    "dataset_id": ds_id,
                    "stage": entry["stage"],
                    "category": entry["category"],
                    "source": "OpenML",
                    "external_id": f"openml_task:{tid}",
                    "openml_task_id": tid,
                    "openml_data_id": did,
                    "name": ds_obj.name,
                    "version": str(getattr(ds_obj, "version", "1")),
                    "licence": verified_licence,
                    "task_type": entry["task_type"],
                    "target_column": target_col,
                    "primary_metric": entry["primary_metric"],
                    "dataset_family_key": family,
                    "budget_tier": tier,
                    "content_sha256": ser_info["content_sha256"],
                    "holdout_status": HONEST_HOLDOUT_STATUS,
                    "officiality": "OFFICIAL_STAGED_VERIFIED",
                    "split_meta": splits["split_meta"],
                    "split_sizes": {
                        "train": int(len(splits["train_idx"])),
                        "val": int(len(splits["val_idx"])),
                        "test": int(len(splits["test_idx"])),
                    },
                    "leakage_audit": leakage,
                }
            )
        )

    stage_a_recs = [r for r in staged_records if r["stage"] == "stage_a_screening"]
    stage_b_recs = [r for r in staged_records if r["stage"] == "stage_b_confirmatory"]

    manifest = {
        "schema_version": "gc2_dataset_staging_manifest_v1",
        "protocol_version": "2.0.0",
        "holdout_status": HONEST_HOLDOUT_STATUS,
        "holdout_disclosure": (
            "All 62 staged benchmark datasets come from public OpenML tasks whose raw labels exist publicly upstream. "
            "Consequently labels are evaluator-gated inside the referee/evaluation service rather than cryptographically secret."
        ),
        "disjointness_verified": True,
        "total_datasets": len(staged_records),
        "stage_a_count": len(stage_a_recs),
        "stage_b_count": len(stage_b_recs),
        "datasets": staged_records,
    }

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if yaml_out is not None and yaml_out.exists():
        spec = yaml.safe_load(yaml_out.read_text(encoding="utf-8"))
        spec["stages"]["stage_a_screening"]["n_datasets"] = len(stage_a_recs)
        spec["stages"]["stage_a_screening"]["datasets"] = [
            {
                "dataset_id": r["dataset_id"],
                "external_id": r["external_id"],
                "openml_task_id": r["openml_task_id"],
                "openml_data_id": r["openml_data_id"],
                "dataset_family_key": r["dataset_family_key"],
                "source": r["source"],
                "name": r["name"],
                "task_type": r["task_type"],
                "category": r["category"],
                "licence": r["licence"],
                "primary_metric": r["primary_metric"],
                "split_policy": r["split_meta"]["policy"],
                "holdout_status": r["holdout_status"],
                "content_sha256": r["content_sha256"],
                "budget_tier": r["budget_tier"],
                "tier": r["budget_tier"],
            }
            for r in stage_a_recs
        ]
        spec["stages"]["stage_b_confirmatory"]["n_datasets"] = len(stage_b_recs)
        spec["stages"]["stage_b_confirmatory"]["datasets"] = [
            {
                "dataset_id": r["dataset_id"],
                "external_id": r["external_id"],
                "openml_task_id": r["openml_task_id"],
                "openml_data_id": r["openml_data_id"],
                "dataset_family_key": r["dataset_family_key"],
                "source": r["source"],
                "name": r["name"],
                "task_type": r["task_type"],
                "category": r["category"],
                "licence": r["licence"],
                "primary_metric": r["primary_metric"],
                "split_policy": r["split_meta"]["policy"],
                "holdout_status": r["holdout_status"],
                "content_sha256": r["content_sha256"],
                "budget_tier": r["budget_tier"],
                "tier": r["budget_tier"],
            }
            for r in stage_b_recs
        ]
        yaml_out.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return manifest


def load_staged_dataset_splits(
    dataset_id: str,
    *,
    staging_dir: Path | None = None,
    manifest_path: Path | None = None,
    seed: int = 101,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Load a staged GC2 dataset, verify its SHA-256 integrity, and return deterministic train/val/test splits."""
    stage_root = Path(staging_dir) if staging_dir is not None else default_staging_dir()
    ds_dir = stage_root / str(dataset_id)
    schema_path = ds_dir / "data_schema.json"
    parquet_path = ds_dir / "data.parquet"
    csv_gz_path = ds_dir / "data.csv.gz"
    data_path = parquet_path if parquet_path.is_file() else csv_gz_path
    if not schema_path.is_file() or not data_path.is_file():
        raise FileNotFoundError(
            f"Staged dataset {dataset_id!r} missing data/schema files under {ds_dir}"
        )

    catalog_entry = next((dict(e) for e in GC2_CURATED_CATALOG if str(e["dataset_id"]) == str(dataset_id)), None)
    manifest_entry: dict[str, Any] | None = None
    if manifest_path is not None and Path(manifest_path).is_file():
        m_doc = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest_entry = next(
            (dict(d) for d in m_doc.get("datasets", []) if str(d.get("dataset_id")) == str(dataset_id)),
            None,
        )

    h = hashlib.sha256()
    h.update(schema_path.read_bytes())
    h.update(data_path.read_bytes())
    actual_sha256 = h.hexdigest()

    if verify_hash:
        if manifest_path is None or not Path(manifest_path).is_file():
            raise FileNotFoundError(
                f"Cannot verify SHA-256 for staged dataset {dataset_id!r}: manifest_path missing ({manifest_path!r})."
            )
        if manifest_entry is None:
            raise KeyError(
                f"Cannot verify SHA-256 for staged dataset {dataset_id!r}: dataset missing from manifest {manifest_path}."
            )
        expected_sha = str(manifest_entry.get("content_sha256") or "").strip()
        if not expected_sha or actual_sha256 != expected_sha:
            raise ValueError(
                f"Staged dataset {dataset_id!r} SHA-256 mismatch: expected={expected_sha}, actual={actual_sha256}"
            )

    if catalog_entry is not None and manifest_entry is not None:
        for meta_key in ("task_type", "primary_metric", "stage", "category"):
            c_val = str(catalog_entry.get(meta_key) or "").strip()
            m_val = str(manifest_entry.get(meta_key) or "").strip()
            if c_val and m_val and c_val != m_val:
                raise ValueError(
                    f"Dataset {dataset_id!r} manifest/catalog conflict on {meta_key!r}: "
                    f"catalog={c_val!r} vs manifest={m_val!r}"
                )

    df = load_dataframe_preserving_dtypes(data_path, schema_path)
    target_col = str(
        (manifest_entry or {}).get("target_column")
        or df.columns[-1]
    )
    if target_col not in df.columns:
        raise KeyError(f"Target column {target_col!r} not found in staged dataset {dataset_id!r}")

    task_type = str((manifest_entry or catalog_entry or {}).get("task_type") or "binary")
    category = str((manifest_entry or catalog_entry or {}).get("category") or "iid_classification")
    primary_metric = str((manifest_entry or catalog_entry or {}).get("primary_metric") or "roc_auc")
    stage = str((manifest_entry or catalog_entry or {}).get("stage") or "stage_b_confirmatory")
    budget_tier = str((manifest_entry or {}).get("budget_tier") or "small")
    split_config = (catalog_entry or {}).get("split_config") or {}

    splits = build_split_indices(
        df,
        target_col=target_col,
        task_type=task_type,
        category=category,
        seed=int(seed),
        split_config=split_config,
    )
    feat_cols = [c for c in df.columns if c != target_col]
    X_df = df[feat_cols]
    y_arr = df[target_col].to_numpy()
    split_kind = (
        "temporal"
        if "temporal" in category
        else ("grouped" if "grouped" in category else ("shift" if "shift" in category else "iid"))
    )

    return {
        "dataset_id": str(dataset_id),
        "stage": stage,
        "task_type": task_type,
        "category": category,
        "split_kind": split_kind,
        "primary_metric": primary_metric,
        "budget_tier": budget_tier,
        "target_column": target_col,
        "content_sha256": actual_sha256,
        "split_meta": splits["split_meta"],
        "X_train": X_df.iloc[splits["train_idx"]].reset_index(drop=True),
        "y_train": y_arr[splits["train_idx"]],
        "X_val": X_df.iloc[splits["val_idx"]].reset_index(drop=True),
        "y_val": y_arr[splits["val_idx"]],
        "X_test": X_df.iloc[splits["test_idx"]].reset_index(drop=True),
        "y_test": y_arr[splits["test_idx"]],
    }

