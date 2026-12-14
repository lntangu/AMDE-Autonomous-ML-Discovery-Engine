"""Hardened isolated container worker entrypoint for GC2 OFFICIAL_SANDBOXED runs.

Reads strictly staged train/val/X_test inputs from `--input-dir` (never receives y_test),
invokes the registered GC2 adapter, and writes JSON predictions + telemetry to `--output-dir`.
Uses JSON + NumPy .npz (allow_pickle=False) + CSV/dtype JSON without pickle deserialization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amde.arena.gc2.adapters import build_gc2_adapter


def _parse_bool_cell(val: Any) -> Any:
    if pd.isna(val):
        return pd.NA
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return pd.NA


def _load_dataframe_split(in_dir: Path, split_name: str, dtype_spec: dict[str, Any]) -> pd.DataFrame:
    csv_path = in_dir / f"{split_name}.csv"
    str_dtypes = {
        col: "string"
        for col, info in dtype_spec.items()
        if info.get("kind") == "string"
        or (info.get("kind") == "category" and info.get("category_value_type", "str") == "str")
    }
    df = pd.read_csv(
        csv_path,
        dtype=str_dtypes,
        keep_default_na=False,
        na_values=["__GC2_NA__"],
    )
    for col, info in dtype_spec.items():
        if col not in df.columns:
            continue
        kind = info.get("kind")
        if kind == "category":
            cat_vtype = info.get("category_value_type", "str")
            ordered = bool(info.get("ordered", False))
            raw_cats = info.get("categories") or []
            if cat_vtype == "int":
                cats = [int(float(c)) for c in raw_cats]
                num = pd.to_numeric(df[col], errors="coerce")
                vals: Any = [int(v) if pd.notna(v) else None for v in num.tolist()]
            elif cat_vtype == "float":
                cats = [float(c) for c in raw_cats]
                vals = pd.to_numeric(df[col], errors="coerce").tolist()
            elif cat_vtype == "bool":
                cats = [bool(c) for c in raw_cats]
                vals = [_parse_bool_cell(v) for v in df[col].tolist()]
                vals = [None if pd.isna(v) else bool(v) for v in vals]
            else:
                cats = [str(c) for c in raw_cats]
                vals = [None if pd.isna(v) else str(v) for v in df[col].tolist()]
            df[col] = pd.Series(
                pd.Categorical(vals, categories=cats, ordered=ordered),
                index=df.index,
            )
        elif kind == "bool":
            parsed = pd.Series([_parse_bool_cell(v) for v in df[col].tolist()], index=df.index, dtype="boolean")
            df[col] = parsed if parsed.isna().any() else parsed.astype(bool)
        elif kind == "string":
            df[col] = df[col].astype("string")
        elif kind == "int":
            try:
                df[col] = pd.to_numeric(df[col], errors="raise").astype(info.get("dtype", "int64"))
            except Exception:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        elif kind == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _to_json_array(arr: Any) -> list[Any] | None:
    if arr is None:
        return None
    return np.asarray(arr).tolist()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GC2 sandboxed container worker")
    parser.add_argument("--input-dir", required=True, help="Read-only staged task input directory")
    parser.add_argument("--output-dir", required=True, help="Writable prediction output directory")
    args = parser.parse_args(argv)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads((in_dir / "task_spec.json").read_text(encoding="utf-8"))
    if (in_dir / "y_test.json").exists():
        raise RuntimeError("Holdout violation: y_test.json must never be staged inside worker /input")

    if spec.get("x_format") == "dataframe":
        dtype_spec = json.loads((in_dir / "dtypes.json").read_text(encoding="utf-8"))
        X_train: Any = _load_dataframe_split(in_dir, "X_train", dtype_spec)
        X_val: Any = _load_dataframe_split(in_dir, "X_val", dtype_spec)
        X_test: Any = _load_dataframe_split(in_dir, "X_test", dtype_spec)
    else:
        with np.load(in_dir / "X_splits.npz", allow_pickle=False) as npz:
            X_train = npz["X_train"]
            X_val = npz["X_val"]
            X_test = npz["X_test"]

    y_train = np.asarray(json.loads((in_dir / "y_train.json").read_text(encoding="utf-8")))
    y_val = np.asarray(json.loads((in_dir / "y_val.json").read_text(encoding="utf-8")))

    adapter = build_gc2_adapter(str(spec["entrant_id"]))
    fit_res = adapter.run_task(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        task_type=str(spec["task_type"]),
        seed=int(spec["seed"]),
        time_budget_s=float(spec["time_budget_s"]),
        max_evals=int(spec.get("max_evals", 5)),
        max_workers=int(spec.get("max_workers", 1)),
    )

    payload = {
        "entrant_id": fit_res.entrant_id,
        "status": fit_res.status,
        "train_time_s": fit_res.train_time_s,
        "inference_time_s": fit_res.inference_time_s,
        "peak_rss_mb": fit_res.peak_rss_mb,
        "eval_trials": fit_res.eval_trials,
        "error": fit_res.error,
        "metadata": dict(fit_res.metadata or {}),
        "y_test_pred": _to_json_array(fit_res.y_test_pred),
        "y_test_proba": _to_json_array(fit_res.y_test_proba),
    }
    (out_dir / "predictions.json").write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
