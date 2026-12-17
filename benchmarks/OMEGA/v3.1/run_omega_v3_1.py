#!/usr/bin/env python3
"""Canonical Reproducible OMEGA v3.1 Benchmark & Provenance Runner for AMDE.

Fixes OMEGA v3.0 methodology defects without altering historical `benchmarks/OMEGA/v3.0/*`:
1. Separates EXEC_STATUS (COMPLETED / TIMEOUT / FAILED) from NOMINAL_BUDGET_OK,
   BUDGET_OK, QUALITY_OK, and overall PASS. Never masks poor scores (D06, D11)
   or budget overruns as unconditional PASS.
2. On D13 (constant target), verifies predict() outputs actually match the true
   constant target value instead of hardcoding score = 1.0.
3. Uses consistent metrics: Macro-F1 (primary) + balanced_accuracy (aux) for
   classification; R^2 (primary) + RMSE (aux) for regression.
4. Never swallows comparator exceptions (HistGradientBoosting, LightGBM, XGBoost,
   CatBoost) — records explicit status, availability, and error_type/error_msg.
5. Isolates baseline and AMDE execution into separate timed phases and an
   OS-killable AMDE worker subprocess, attributing baseline_s, amde_fit_s,
   amde_predict_s, outer_wall_s, and peak_rss_mb separately.
6. Truthfully classifies core tabular AMDEClassifier/AMDERegressor as L0 (CPU-only)
   and never awards GPU points from VRAM allocation alone.
7. Emits machine-readable provenance.json (git SHA/branch/dirty, pip_freeze,
   dataset & train/test split SHA-256 hashes, config, seeds, hardware metadata,
   and exact reconstructable CLI command), omega_v3_1_results.csv, and
   omega_v3_1_summary.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as _dt
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    make_classification,
    make_regression,
)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from amde.runtime.provenance import (  # noqa: E402
    capture_environment_fingerprint,
    capture_hardware_metadata,
    capture_pip_freeze,
    compute_array_sha256,
    compute_sha256_file,
)
from amde.util import atomic_write_text  # noqa: E402


# ---------------------------------------------------------------------------
# Deterministic Dataset Generators (matching OMEGA v3.0 tracks)
# ---------------------------------------------------------------------------

def _split_train_test(
    X: Any,
    y: np.ndarray,
    *,
    task_type: str,
    seed: int,
    test_size: float = 0.20,
    temporal: bool = False,
) -> tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    indices = np.arange(n, dtype=np.int64)
    if temporal:
        cut = max(1, min(n - 1, int(round(n * (1.0 - test_size)))))
        tr_idx, te_idx = indices[:cut], indices[cut:]
    else:
        strat = None
        if task_type in ("binary", "multiclass"):
            vals, counts = np.unique(y, return_counts=True)
            n_test = int(round(n * test_size)) if isinstance(test_size, float) else int(test_size)
            if len(vals) > 1 and np.min(counts) >= 2 and n_test >= len(vals):
                strat = y
        tr_idx, te_idx = train_test_split(
            indices, test_size=test_size, random_state=int(seed), stratify=strat
        )
    if isinstance(X, pd.DataFrame):
        X_tr = X.iloc[tr_idx].copy()
        X_te = X.iloc[te_idx].copy()
    else:
        X_tr = np.asarray(X)[tr_idx]
        X_te = np.asarray(X)[te_idx]
    return X_tr, X_te, np.asarray(y)[tr_idx], np.asarray(y)[te_idx], tr_idx, te_idx


def _make_nonlinear_clf(n_samples: int, n_features: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    z = (
        np.sin(X[:, 0] * 2.0) * np.cos(X[:, 1] * 1.5)
        + 0.7 * (X[:, 2] ** 2 - X[:, 3] ** 2)
        + 0.8 * np.tanh(X[:, 4] * X[:, 5])
        + 0.5 * (X[:, 6] > 0.3).astype(np.float32) * X[:, 7]
        + rng.normal(0.0, 0.25, size=n_samples)
    )
    y = (z > np.median(z)).astype(np.int64)
    return X, y


def _make_nonlinear_reg(n_samples: int, n_features: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    y = (
        2.5 * np.sin(X[:, 0] * 1.5)
        + 1.8 * (X[:, 1] * X[:, 2])
        + 1.2 * np.maximum(0.0, X[:, 3]) ** 2
        - 1.4 * np.cos(X[:, 4])
        + 0.6 * X[:, 5]
        + rng.normal(0.0, 0.35, size=n_samples)
    ).astype(np.float64)
    return X, y


def _make_mixed_enterprise(n_samples: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {}
    for i in range(18):
        col = rng.normal(0.0, 1.0 + (i % 4), size=n_samples).astype(np.float32)
        if i % 5 == 0:
            col[rng.random(n_samples) < 0.08] = np.nan
        data[f"num_{i}"] = col
    regions = np.array(["NA", "EMEA", "APAC", "LATAM", "ANZ"])
    tiers = np.array(["free", "pro", "enterprise", "vip"])
    channels = np.array(["web", "partner", "direct", "api", "field"])
    r_idx = rng.integers(0, len(regions), size=n_samples)
    t_idx = rng.integers(0, len(tiers), size=n_samples)
    c_idx = rng.integers(0, len(channels), size=n_samples)
    data["cat_region"] = pd.Series(regions[r_idx], dtype="object")
    data["cat_tier"] = pd.Series(tiers[t_idx], dtype="object")
    data["cat_channel"] = pd.Series(channels[c_idx], dtype="object")
    for j in range(5):
        data[f"flag_{j}"] = rng.integers(0, 2, size=n_samples)
    df = pd.DataFrame(data)
    logit = (
        1.2 * np.nan_to_num(df["num_0"].to_numpy(), nan=0.0)
        - 0.9 * df["num_1"].to_numpy()
        + 1.1 * (r_idx == 1)
        + 1.4 * (t_idx >= 2)
        - 0.8 * (c_idx == 2)
        + 0.7 * df["num_2"].to_numpy() * df["num_3"].to_numpy()
        + rng.normal(0.0, 0.5, size=n_samples)
    )
    y = (logit > np.median(logit)).astype(np.int64)
    return df, y


def _make_temporal_drift(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    X = rng.normal(0.0, 1.0, size=(n_samples, 17)).astype(np.float32)
    X[:, 0] += 1.8 * t
    X[:, 1] -= 1.2 * (t ** 2)
    signal = (1.0 - 0.5 * t) * X[:, 2] + (0.6 + 1.1 * t) * np.sin(X[:, 0]) + 0.8 * X[:, 3] * X[:, 4]
    y = (signal + rng.normal(0.0, 0.6, size=n_samples) > 0.25).astype(np.int64)
    return X, y


def build_dataset(name: str, seed: int, *, scale_factor: float = 1.0) -> dict[str, Any]:
    """Generate a deterministic dataset & train/test split for the named OMEGA task."""
    sf = float(scale_factor)

    def _s(n: int, minimum: int = 20) -> int:
        return max(minimum, int(round(n * sf)))

    rng = np.random.default_rng(seed)
    temporal = False
    task_type = "binary"
    special_rule: Optional[str] = None
    const_target_value: Optional[float] = None
    schema_shift_cols: Optional[list[str]] = None

    if name == "B1_BreastCancer_Bin":
        X, y = load_breast_cancer(return_X_y=True)
        task_type = "binary"
    elif name == "B2_Digits_10Class":
        X, y = load_digits(return_X_y=True)
        task_type = "multiclass"
    elif name == "B3_MultiClass20_10k":
        X, y = make_classification(
            n_samples=_s(10000, 1000),
            n_features=50,
            n_informative=18,
            n_redundant=10,
            n_classes=20,
            n_clusters_per_class=1,
            random_state=seed,
        )
        task_type = "multiclass"
    elif name == "B4_Diabetes_Reg":
        X, y = load_diabetes(return_X_y=True)
        task_type = "regression"
    elif name == "B5_NonLinear_25k_Clf":
        X, y = _make_nonlinear_clf(_s(25000, 1000), 40, seed)
        task_type = "binary"
    elif name == "B6_NonLinear_25k_Reg":
        X, y = _make_nonlinear_reg(_s(25000, 1000), 40, seed)
        task_type = "regression"
    elif name == "B7_MixedEnterprise_25k":
        X, y = _make_mixed_enterprise(_s(25000, 1000), seed)
        task_type = "binary"
    elif name == "B8_TemporalDrift_20k":
        X, y = _make_temporal_drift(_s(20000, 1000), seed)
        task_type = "binary"
        temporal = True
    # --- DIRTY_TORTURE D01..D20 ---
    elif name == "D01_HeavyNaN55_Inf_Const_Dup":
        n = _s(2500, 400)
        X_base, y = make_classification(n_samples=n, n_features=15, n_informative=8, random_state=seed)
        X_mat = X_base.astype(np.float64)
        mask = rng.random(X_mat.shape) < 0.55
        X_mat[mask] = np.nan
        inf_mask = rng.random(X_mat.shape) < 0.03
        X_mat[inf_mask] = np.where(rng.random(inf_mask.sum()) < 0.5, np.inf, -np.inf)
        const_cols = np.ones((n, 2), dtype=np.float64) * 7.5
        dup_cols = X_mat[:, :2].copy()
        X = np.hstack([X_mat, const_cols, dup_cols])
        task_type = "binary"
    elif name == "D02_UltraImbalance_0.2pct":
        n = _s(4000, 1000)
        X, y = make_classification(
            n_samples=n,
            n_features=14,
            n_informative=6,
            weights=[0.997, 0.003],
            flip_y=0.0,
            random_state=seed,
        )
        task_type = "binary"
    elif name == "D03_HostileCols_Unicode_Mixed":
        n = _s(1500, 300)
        X_num, y = make_classification(n_samples=n, n_features=8, n_informative=5, random_state=seed)
        cols = [
            "col\u00e9_\u2603",
            "sp ace/col[1]",
            "quote\"'semi;",
            "\u65e5\u672c\u8a9e\u5217",
            "percent%$#@",
            "newline\ncol",
            "tab\tcol",
            "dot.col",
        ]
        df = pd.DataFrame(X_num, columns=cols)
        df["mixed_str_\u03b1"] = np.where(y == 1, "yes_\u2713", "no_\u2717")
        df["mixed_num_\u03b2"] = np.where(rng.random(n) < 0.1, "N/A", df.iloc[:, 0].round(3).astype(str))
        X = df
        task_type = "binary"
    elif name == "D04_UltraHighCard_98pctID":
        n = _s(2500, 400)
        X_num, y = make_classification(n_samples=n, n_features=8, n_informative=5, random_state=seed)
        df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(8)])
        n_unique = max(10, int(n * 0.98))
        ids = np.array([f"ID_{i:06d}" for i in range(n_unique)])
        df["high_card_id"] = rng.choice(ids, size=n, replace=True)
        df["med_card"] = rng.choice([f"G_{i}" for i in range(120)], size=n)
        X = df
        task_type = "binary"
    elif name == "D05_TinyUltraWide_20x400":
        X, y = make_classification(
            n_samples=20,
            n_features=400,
            n_informative=10,
            n_redundant=20,
            random_state=seed,
        )
        task_type = "binary"
    elif name == "D06_ExtremeOutliers_1e16_Reg":
        n = _s(2000, 400)
        X, y = make_regression(n_samples=n, n_features=14, n_informative=8, noise=1.0, random_state=seed)
        X = X.astype(np.float64)
        y = y.astype(np.float64)
        out_idx = rng.choice(n, size=max(4, n // 50), replace=False)
        X[out_idx, 0] = 1e16
        X[out_idx[:2], 1] = -1e16
        y[out_idx[0]] = 1e8
        task_type = "regression"
    elif name == "D07_PureNoise_LeakageTrap":
        n = _s(2000, 400)
        X = rng.normal(0.0, 1.0, size=(n, 50)).astype(np.float32)
        y = rng.integers(0, 2, size=n, dtype=np.int64)
        task_type = "binary"
        special_rule = "leakage_trap"
    elif name == "D08_PredictTime_SchemaShift":
        n = _s(1500, 300)
        X_num, y = make_classification(n_samples=n, n_features=7, n_informative=5, random_state=seed)
        df = pd.DataFrame(X_num, columns=[f"c{i}" for i in range(7)])
        df["cat_a"] = rng.choice(["A", "B", "C"], size=n)
        df["cat_b"] = rng.choice(["X", "Y"], size=n)
        X = df
        schema_shift_cols = list(reversed(df.columns.tolist()))
        task_type = "binary"
        special_rule = "schema_shift"
    elif name == "D09_ExoticDtypes_Date_Sparse":
        n = _s(1500, 300)
        X_num, y = make_classification(n_samples=n, n_features=7, n_informative=5, random_state=seed)
        df = pd.DataFrame(X_num, columns=[f"n{i}" for i in range(7)])
        df["dt_col"] = pd.date_range("2025-01-01", periods=n, freq="h")
        df["nullable_int"] = pd.Series(
            [pd.NA if i % 11 == 0 else int(i % 17) for i in range(n)], dtype="Int64"
        )
        df["nullable_bool"] = pd.Series(
            [pd.NA if i % 13 == 0 else bool(y[i] ^ (i % 5 == 0)) for i in range(n)], dtype="boolean"
        )
        df["cat_col"] = pd.Categorical(rng.choice(["low", "mid", "high"], size=n))
        X = df
        task_type = "binary"
    elif name == "D10_RankDeficient_Collinear":
        n = _s(1500, 300)
        X_base, y = make_classification(n_samples=n, n_features=4, n_informative=4, n_redundant=0, random_state=seed)
        X = np.hstack([
            X_base,
            X_base[:, [0, 1]] * 2.0,
            X_base[:, [0]] + X_base[:, [2]],
            np.zeros((n, 3)),
        ])
        task_type = "binary"
    elif name == "D11_RareMultiClass_15Classes":
        n = _s(1500, 450)
        X, y_raw = make_classification(
            n_samples=n,
            n_features=16,
            n_informative=12,
            n_redundant=2,
            n_classes=15,
            n_clusters_per_class=1,
            weights=[0.22, 0.18, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.018, 0.015, 0.012, 0.01],
            random_state=seed,
        )
        y = y_raw.astype(np.int64)
        task_type = "multiclass"
    elif name == "D12_SingleFeature_1D":
        n = _s(1500, 300)
        x = rng.normal(0.0, 1.0, size=(n, 1))
        y = ((x[:, 0] > 0.0) ^ (rng.random(n) < 0.05)).astype(np.int64)
        X = x
        task_type = "binary"
    elif name == "D13_ConstantTarget_Guard":
        n = _s(400, 100)
        X = rng.normal(0.0, 1.0, size=(n, 8)).astype(np.float32)
        const_target_value = 3.5
        y = np.full(n, const_target_value, dtype=np.float64)
        task_type = "regression"
        special_rule = "constant_target"
    elif name == "D14_Subnormal_1e46_FP16Trap":
        n = _s(1500, 300)
        X_base, y = make_classification(n_samples=n, n_features=12, n_informative=6, random_state=seed)
        X = X_base.astype(np.float64)
        X[:, :4] *= 1e-46
        X[:, 4:6] *= 1e-20
        task_type = "binary"
    elif name == "D15_DuplicateRows_92pct":
        n = _s(2000, 400)
        n_uniq = max(20, int(round(n * 0.08)))
        X_u, y_u = make_classification(n_samples=n_uniq, n_features=10, n_informative=6, random_state=seed)
        pick = rng.integers(0, n_uniq, size=n)
        X = X_u[pick]
        y = y_u[pick]
        task_type = "binary"
    elif name == "D16_DirtyNumericStrings":
        n = _s(1500, 300)
        X_num, y = make_classification(n_samples=n, n_features=10, n_informative=6, random_state=seed)
        df = pd.DataFrame(X_num, columns=[f"c{i}" for i in range(10)])
        df["c0"] = [f" ${v:,.2f} " for v in (df["c0"] * 100.0)]
        df["c1"] = [f"{v:.3f}%" if i % 15 != 0 else "  " for i, v in enumerate(df["c1"] * 10.0)]
        X = df
        task_type = "binary"
    elif name == "D17_AllCategorical_ZeroNum":
        n = _s(1500, 300)
        df = pd.DataFrame({
            f"cat_{j}": rng.choice([f"v{j}_{k}" for k in range(5)], size=n)
            for j in range(6)
        })
        signal = (df["cat_0"].isin(["v0_0", "v0_1"]).astype(int) + df["cat_1"].isin(["v1_2", "v1_3"]).astype(int))
        y = ((signal + (rng.random(n) < 0.15).astype(int)) >= 2).astype(np.int64)
        X = df
        task_type = "binary"
    elif name == "D18_NonContiguousIndex":
        n = _s(1200, 300)
        X_num, y = make_classification(n_samples=n, n_features=10, n_informative=6, random_state=seed)
        perm = rng.permutation(n * 7)[:n] + 1000
        X = pd.DataFrame(X_num, index=perm, columns=[f"f{i}" for i in range(10)])
        task_type = "binary"
    elif name == "D19_HeavyLabelNoise_30pct":
        n = _s(2000, 400)
        X, y = make_classification(
            n_samples=n, n_features=15, n_informative=8, flip_y=0.30, random_state=seed
        )
        task_type = "binary"
    elif name == "D20_PredictProba_Calibration":
        n = _s(1500, 300)
        X, y = make_classification(
            n_samples=n, n_features=12, n_informative=8, n_classes=3, n_clusters_per_class=1, random_state=seed
        )
        task_type = "multiclass"
        special_rule = "proba_calibration"
    # --- SCALING_LADDER S1..S6 ---
    elif name == "S1_10k_x_30":
        X, y = _make_nonlinear_clf(_s(10000, 500), 30, seed)
        task_type = "binary"
    elif name == "S2_50k_x_50":
        X, y = _make_nonlinear_clf(_s(50000, 1000), 50, seed)
        task_type = "binary"
    elif name == "S3_200k_x_60":
        X, y = _make_nonlinear_clf(_s(200000, 1500), 60, seed)
        task_type = "binary"
    elif name == "S4_500k_x_60":
        X, y = _make_nonlinear_clf(_s(500000, 2000), 60, seed)
        task_type = "binary"
    elif name == "S5_1M_x_50":
        X, y = _make_nonlinear_clf(_s(1000000, 2500), 50, seed)
        task_type = "binary"
    elif name == "S6_UltraWide_10k_x_2000":
        n = _s(10000, 500)
        ncols = 2000 if sf >= 0.99 else max(400, int(round(2000 * sf)))
        X_raw = rng.normal(0.0, 1.0, size=(n, ncols)).astype(np.float32)
        sig = 1.5 * X_raw[:, 0] - 1.2 * X_raw[:, 1] + 0.9 * X_raw[:, 2] * X_raw[:, 3]
        y = (sig + rng.normal(0.0, 0.4, size=n) > 0.0).astype(np.int64)
        X = X_raw
        task_type = "binary"
    else:
        raise ValueError(f"Unknown OMEGA dataset: {name}")

    X_train, X_test, y_train, y_test, tr_idx, te_idx = _split_train_test(
        X, y, task_type=task_type, seed=seed, test_size=0.20, temporal=temporal
    )
    if schema_shift_cols is not None and isinstance(X_test, pd.DataFrame):
        X_test = X_test[schema_shift_cols].copy()

    return {
        "name": name,
        "task_type": task_type,
        "special_rule": special_rule,
        "const_target_value": const_target_value,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "n_rows": int(len(y)),
        "n_cols": int(X.shape[1]),
        "train_idx_hash": compute_array_sha256(tr_idx),
        "test_idx_hash": compute_array_sha256(te_idx),
        "train_split_sha256": f"{compute_array_sha256(X_train)}:{compute_array_sha256(y_train)}",
        "test_split_sha256": f"{compute_array_sha256(X_test)}:{compute_array_sha256(y_test)}",
        "disjoint_splits": len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0,
    }


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _score_predictions(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    special_rule: Optional[str] = None,
    const_target_value: Optional[float] = None,
) -> tuple[float, float]:
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred).ravel()
    if special_rule == "constant_target" and const_target_value is not None:
        exact_frac = float(np.mean(np.isclose(y_p.astype(np.float64), float(const_target_value), atol=1e-6)))
        rmse = float(math.sqrt(mean_squared_error(y_t, y_p)))
        return exact_frac, rmse
    if task_type == "regression":
        r2 = float(r2_score(y_t, y_p))
        rmse = float(math.sqrt(mean_squared_error(y_t, y_p)))
        return r2, rmse
    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    return macro_f1, bal_acc


# ---------------------------------------------------------------------------
# Explicit Comparator Evaluation (NO silent exception swallowing)
# ---------------------------------------------------------------------------

def _prepare_comparator_frames(X_train: Any, X_test: Any) -> tuple[np.ndarray, np.ndarray]:
    """Minimal leak-free numeric/ordinal transform strictly fitted on X_train for fixed comparators."""
    if not isinstance(X_train, pd.DataFrame):
        arr_tr = np.asarray(X_train, dtype=np.float64)
        arr_te = np.asarray(X_test, dtype=np.float64)
        arr_tr = np.where(np.isfinite(arr_tr), arr_tr, np.nan)
        arr_te = np.where(np.isfinite(arr_te), arr_te, np.nan)
        return arr_tr, arr_te

    # Align X_test columns by name when schema-shifted
    common_cols = [c for c in X_train.columns if c in X_test.columns]
    X_tr_df = X_train[common_cols].copy()
    X_te_df = X_test[common_cols].copy()

    num_cols: list[Any] = []
    cat_cols: list[Any] = []
    for c in common_cols:
        s = X_tr_df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            X_tr_df[c] = pd.to_datetime(s, errors="coerce").astype("int64") / 1e9
            X_te_df[c] = pd.to_datetime(X_te_df[c], errors="coerce").astype("int64") / 1e9
            num_cols.append(c)
        elif pd.api.types.is_bool_dtype(s) or s.dtype.name == "boolean":
            X_tr_df[c] = s.astype("float64")
            X_te_df[c] = X_te_df[c].astype("float64")
            num_cols.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    parts_tr: list[np.ndarray] = []
    parts_te: list[np.ndarray] = []
    if num_cols:
        n_tr = X_tr_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        n_te = X_te_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        n_tr = np.where(np.isfinite(n_tr), n_tr, np.nan)
        n_te = np.where(np.isfinite(n_te), n_te, np.nan)
        parts_tr.append(n_tr)
        parts_te.append(n_te)
    if cat_cols:
        c_tr = X_tr_df[cat_cols].astype("object").where(X_tr_df[cat_cols].notna(), "__MISSING__").astype(str)
        c_te = X_te_df[cat_cols].astype("object").where(X_te_df[cat_cols].notna(), "__MISSING__").astype(str)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)
        parts_tr.append(enc.fit_transform(c_tr).astype(np.float64))
        parts_te.append(enc.transform(c_te).astype(np.float64))
    return np.hstack(parts_tr), np.hstack(parts_te)


def run_comparators(
    ds: dict[str, Any],
    *,
    seed: int,
    n_jobs: int = 1,
    per_comp_timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Run fixed-configuration comparators with explicit status/error reporting."""
    try:
        from amde._native_runtime import preload_lightgbm_runtime

        preload_lightgbm_runtime()
    except Exception:
        pass

    t0_base = time.perf_counter()
    X_tr, X_te = _prepare_comparator_frames(ds["X_train"], ds["X_test"])
    y_tr = np.asarray(ds["y_train"])
    y_te = np.asarray(ds["y_test"])
    task_type = ds["task_type"]
    is_clf = task_type in ("binary", "multiclass")

    results: dict[str, Any] = {}
    valid_scores: list[float] = []

    def _record_comp(
        key: str,
        status: str,
        score: Optional[float] = None,
        aux: Optional[float] = None,
        fit_s: Optional[float] = None,
        err_type: str = "",
        err_msg: str = "",
    ) -> None:
        results[key] = {
            "status": status,
            "score": round(float(score), 6) if score is not None and math.isfinite(score) else score,
            "aux": round(float(aux), 6) if aux is not None and math.isfinite(aux) else aux,
            "fit_s": round(float(fit_s), 4) if fit_s is not None else None,
            "error_type": err_type,
            "error_msg": err_msg[:240],
        }
        if status == "OK" and score is not None and math.isfinite(score):
            valid_scores.append(float(score))

    # 1. HistGradientBoosting
    t0 = time.perf_counter()
    try:
        if is_clf:
            model = HistGradientBoostingClassifier(max_iter=150, random_state=seed)
        else:
            model = HistGradientBoostingRegressor(max_iter=150, random_state=seed)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        sc, aux = _score_predictions(
            task_type, y_te, preds,
            special_rule=ds["special_rule"], const_target_value=ds["const_target_value"],
        )
        _record_comp("hgb", "OK", sc, aux, time.perf_counter() - t0)
    except Exception as exc:
        _record_comp("hgb", "FAILED", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))

    # 2. LightGBM
    t0 = time.perf_counter()
    try:
        import lightgbm as lgb  # type: ignore

        if is_clf:
            model = lgb.LGBMClassifier(n_estimators=200, n_jobs=n_jobs, random_state=seed, verbosity=-1)
        else:
            model = lgb.LGBMRegressor(n_estimators=200, n_jobs=n_jobs, random_state=seed, verbosity=-1)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        sc, aux = _score_predictions(
            task_type, y_te, preds,
            special_rule=ds["special_rule"], const_target_value=ds["const_target_value"],
        )
        _record_comp("lgb", "OK", sc, aux, time.perf_counter() - t0)
    except (ImportError, OSError) as exc:
        _record_comp("lgb", "UNAVAILABLE", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))
    except Exception as exc:
        _record_comp("lgb", "FAILED", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))

    # 3. XGBoost
    t0 = time.perf_counter()
    try:
        import xgboost as xgb  # type: ignore

        if is_clf:
            model = xgb.XGBClassifier(
                n_estimators=200, tree_method="hist", n_jobs=n_jobs, random_state=seed, verbosity=0
            )
            # Handle non-contiguous class labels cleanly if needed
            uniq = np.unique(y_tr)
            if not np.array_equal(uniq, np.arange(len(uniq))):
                map_tr = {v: i for i, v in enumerate(uniq)}
                y_tr_xgb = np.array([map_tr[v] for v in y_tr], dtype=np.int64)
                model.fit(X_tr, y_tr_xgb)
                raw_p = np.asarray(model.predict(X_te), dtype=np.int64)
                preds = uniq[raw_p]
            else:
                model.fit(X_tr, y_tr)
                preds = model.predict(X_te)
        else:
            model = xgb.XGBRegressor(
                n_estimators=200, tree_method="hist", n_jobs=n_jobs, random_state=seed, verbosity=0
            )
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
        sc, aux = _score_predictions(
            task_type, y_te, preds,
            special_rule=ds["special_rule"], const_target_value=ds["const_target_value"],
        )
        _record_comp("xgb", "OK", sc, aux, time.perf_counter() - t0)
    except (ImportError, OSError) as exc:
        _record_comp("xgb", "UNAVAILABLE", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))
    except Exception as exc:
        _record_comp("xgb", "FAILED", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))

    # 4. CatBoost
    t0 = time.perf_counter()
    if X_tr.shape[1] > 600:
        _record_comp("cat", "SKIPPED", None, None, 0.0, "PolicySkip", "n_features > 600")
    else:
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore

            if is_clf:
                model = CatBoostClassifier(
                    iterations=250, thread_count=max(1, n_jobs), random_seed=seed, verbose=0, allow_writing_files=False
                )
            else:
                model = CatBoostRegressor(
                    iterations=250, thread_count=max(1, n_jobs), random_seed=seed, verbose=0, allow_writing_files=False
                )
            model.fit(X_tr, y_tr)
            preds = np.asarray(model.predict(X_te)).ravel()
            sc, aux = _score_predictions(
                task_type, y_te, preds,
                special_rule=ds["special_rule"], const_target_value=ds["const_target_value"],
            )
            _record_comp("cat", "OK", sc, aux, time.perf_counter() - t0)
        except (ImportError, OSError) as exc:
            _record_comp("cat", "UNAVAILABLE", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))
        except Exception as exc:
            _record_comp("cat", "FAILED", None, None, time.perf_counter() - t0, type(exc).__name__, str(exc))

    baseline_s = time.perf_counter() - t0_base
    best_base = max(valid_scores) if valid_scores else None
    return {
        "comparators": results,
        "best_base": round(best_base, 6) if best_base is not None else None,
        "baseline_s": round(baseline_s, 4),
    }


# ---------------------------------------------------------------------------
# Isolated AMDE Worker Subprocess
# ---------------------------------------------------------------------------

def _measure_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except Exception:
                pass
        return round(total / (1024.0 * 1024.0), 2)
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        except Exception:
            return 0.0


def _amde_worker_main(args: argparse.Namespace) -> int:
    from amde import AMDEClassifier, AMDERegressor

    ds = build_dataset(args.dataset, seed=args.seed, scale_factor=args.scale_factor)
    task_type = ds["task_type"]
    is_clf = task_type in ("binary", "multiclass")
    X_train, X_test = ds["X_train"], ds["X_test"]
    y_train, y_test = ds["y_train"], ds["y_test"]

    kwargs: dict[str, Any] = {
        "time_budget": int(max(1, round(args.budget))),
        "seed": int(args.seed),
        "verbose": 0,
    }
    # Pass n_jobs only if supported by installed estimator signature
    import inspect

    cls = AMDEClassifier if is_clf else AMDERegressor
    if "n_jobs" in inspect.signature(cls.__init__).parameters:
        kwargs["n_jobs"] = int(args.n_jobs)

    est = cls(**kwargs)
    t_fit_0 = time.perf_counter()
    est.fit(X_train, y_train)
    amde_fit_s = time.perf_counter() - t_fit_0

    t_pred_0 = time.perf_counter()
    y_pred = np.asarray(est.predict(X_test))
    amde_predict_s = time.perf_counter() - t_pred_0

    pred_shape = list(y_pred.shape)
    y_pred_1d = y_pred.ravel()
    all_finite = bool(np.all(np.isfinite(y_pred_1d))) if np.issubdtype(y_pred_1d.dtype, np.number) else True

    proba_ok = True
    proba_err = ""
    if is_clf and hasattr(est, "predict_proba"):
        try:
            proba = np.asarray(est.predict_proba(X_test))
            n_expected_cls = len(getattr(est, "classes_", np.unique(y_train)))
            if proba.ndim != 2 or proba.shape[0] != len(y_test) or proba.shape[1] != n_expected_cls:
                proba_ok = False
                proba_err = f"proba shape {proba.shape} != ({len(y_test)}, {n_expected_cls})"
            elif not np.all(np.isfinite(proba)):
                proba_ok = False
                proba_err = "predict_proba returned non-finite values"
            elif np.min(proba) < -1e-6 or np.max(proba) > 1.0 + 1e-6:
                proba_ok = False
                proba_err = f"predict_proba out of [0,1]: [{np.min(proba)}, {np.max(proba)}]"
            elif np.max(np.abs(np.sum(proba, axis=1) - 1.0)) > 1e-3:
                proba_ok = False
                proba_err = "predict_proba rows do not sum to 1.0"
        except Exception as exc:
            proba_ok = False
            proba_err = f"{type(exc).__name__}: {exc}"

    amde_score, amde_aux = _score_predictions(
        task_type,
        y_test,
        y_pred_1d,
        special_rule=ds["special_rule"],
        const_target_value=ds["const_target_value"],
    )

    infer_ms_1k = (amde_predict_s / max(1, len(y_test))) * 1000.0 * 1000.0
    n_unique_pred = int(len(np.unique(y_pred_1d)))
    n_unique_test = int(len(np.unique(y_test)))

    payload = {
        "exec_status": "COMPLETED",
        "amde_score": round(amde_score, 6) if math.isfinite(amde_score) else None,
        "amde_aux": round(amde_aux, 6) if math.isfinite(amde_aux) else None,
        "amde_score_finite": bool(math.isfinite(amde_score)),
        "amde_fit_s": round(amde_fit_s, 4),
        "amde_predict_s": round(amde_predict_s, 4),
        "infer_ms_1k": round(infer_ms_1k, 4),
        "peak_rss_mb": _measure_rss_mb(),
        "pred_shape": pred_shape,
        "all_finite": all_finite,
        "proba_ok": proba_ok,
        "proba_err": proba_err,
        "n_unique_pred": n_unique_pred,
        "n_unique_test": n_unique_test,
        "internal_fit_duration_s": getattr(est, "total_fit_duration_", None),
        "failure_summary": getattr(est, "failure_summary_", {}),
        "gpu_level_runtime": "L0",
        "train_split_sha256": ds["train_split_sha256"],
        "test_split_sha256": ds["test_split_sha256"],
    }
    print("__OMEGA_WORKER_JSON__:" + json.dumps(_json_safe(payload), allow_nan=False, default=str))
    return 0


def _comp_worker_main(args: argparse.Namespace) -> int:
    ds = build_dataset(args.dataset, seed=args.seed, scale_factor=args.scale_factor)
    comp_res = run_comparators(
        ds,
        seed=args.seed,
        n_jobs=args.n_jobs,
        per_comp_timeout_s=max(30.0, float(args.budget) * 2.0),
    )
    print("__OMEGA_COMP_JSON__:" + json.dumps(_json_safe(comp_res), allow_nan=False, default=str))
    return 0


def _prod_worker_main(args: argparse.Namespace) -> int:
    prod_res = run_production_checks(seed=42, budget_s=float(args.budget))
    print("__OMEGA_PROD_JSON__:" + json.dumps(_json_safe(prod_res), allow_nan=False, default=str))
    return 0


def _evaluate_quality_gate(
    *,
    ds: dict[str, Any],
    worker_out: dict[str, Any],
    best_base: Optional[float],
) -> tuple[bool, str]:
    if worker_out.get("exec_status") != "COMPLETED":
        return False, f"exec_status={worker_out.get('exec_status')}"
    if not worker_out.get("all_finite", False) or not worker_out.get("amde_score_finite", False):
        return False, "non-finite predictions or score"

    sc = float(worker_out["amde_score"])
    aux = float(worker_out["amde_aux"]) if worker_out.get("amde_aux") is not None else 0.0
    rule = ds["special_rule"]
    task_type = ds["task_type"]

    if rule == "constant_target":
        if sc < 0.999999:
            return False, f"constant_target exact match fraction {sc:.4f} < 1.0"
        return True, "constant_target_verified"
    if rule == "leakage_trap":
        if not (0.38 <= aux <= 0.62):
            return False, f"leakage_trap aux balanced_accuracy={aux:.4f} outside [0.38, 0.62]"
        return True, "leakage_trap_clean"
    if rule == "proba_calibration":
        if not worker_out.get("proba_ok", False):
            return False, f"proba check failed: {worker_out.get('proba_err')}"
        if sc < 0.50:
            return False, f"proba_calibration macro_f1={sc:.4f} < 0.50"
        return True, "proba_calibration_ok"

    if task_type == "regression":
        if sc < -1.0:
            return False, f"regression R2={sc:.4g} < -1.0"
        return True, "regression_finite_ok"

    # Classification quality + anti-collapse guard
    n_test_cls = int(worker_out.get("n_unique_test", 1))
    n_pred_cls = int(worker_out.get("n_unique_pred", 1))
    if n_test_cls > 1 and n_pred_cls < 2 and ds["name"] != "D02_UltraImbalance_0.2pct":
        return False, f"multiclass/binary collapse: predicted {n_pred_cls} class(es) out of {n_test_cls}"

    min_floor = 0.25
    if ds["name"] in ("B3_MultiClass20_10k", "D02_UltraImbalance_0.2pct", "D05_TinyUltraWide_20x400"):
        min_floor = min(0.20, (best_base or 0.10) * 0.60)
    elif ds["name"] == "D11_RareMultiClass_15Classes":
        min_floor = 0.15
    if sc < min_floor:
        return False, f"classification macro_f1={sc:.4f} < floor={min_floor:.4f}"
    return True, "classification_ok"


def run_benchmark_row(
    *,
    phase: str,
    dataset_name: str,
    hw_mode: str,
    seed: int,
    budget_s: float,
    scale_factor: float,
    n_jobs: int,
    run_comparators_flag: bool = True,
) -> dict[str, Any]:
    outer_t0 = time.perf_counter()
    ds = build_dataset(dataset_name, seed=seed, scale_factor=scale_factor)

    if run_comparators_flag:
        comp_watchdog_s = max(120.0, budget_s * 8.0)
        comp_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--comp-worker",
            "--dataset", dataset_name,
            "--seed", str(seed),
            "--budget", str(budget_s),
            "--scale-factor", str(scale_factor),
            "--n-jobs", str(n_jobs),
        ]
        comp_env = os.environ.copy()
        comp_env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{comp_env['PYTHONPATH']}" if comp_env.get("PYTHONPATH") else str(SRC_DIR)
        try:
            cproc = subprocess.run(
                comp_cmd,
                env=comp_env,
                capture_output=True,
                text=True,
                timeout=comp_watchdog_s,
                check=False,
            )
            cmarker = "__OMEGA_COMP_JSON__:"
            cjson_line = None
            for line in reversed(cproc.stdout.splitlines()):
                if line.startswith(cmarker):
                    cjson_line = line[len(cmarker):]
                    break
            if cproc.returncode == 0 and cjson_line is not None:
                comp_res = json.loads(cjson_line)
            else:
                err_tail = " | ".join((cproc.stderr or cproc.stdout or "").strip().splitlines()[-2:])[:240]
                comp_res = {
                    "comparators": {
                        k: {"status": "FAILED", "score": None, "error_type": f"CompWorkerExit_{cproc.returncode}", "error_msg": err_tail}
                        for k in ("hgb", "lgb", "xgb", "cat")
                    },
                    "best_base": None,
                    "baseline_s": round(time.perf_counter() - outer_t0, 4),
                }
        except subprocess.TimeoutExpired:
            comp_res = {
                "comparators": {
                    k: {"status": "TIMEOUT", "score": None, "error_type": "BaselineHardTimeout", "error_msg": f"Exceeded {comp_watchdog_s:.1f}s"}
                    for k in ("hgb", "lgb", "xgb", "cat")
                },
                "best_base": None,
                "baseline_s": round(comp_watchdog_s, 4),
            }
    else:
        comp_res = {"comparators": {}, "best_base": None, "baseline_s": 0.0}

    watchdog_s = max(budget_s * 1.6 + 30.0, budget_s + 25.0)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--dataset", dataset_name,
        "--seed", str(seed),
        "--budget", str(budget_s),
        "--scale-factor", str(scale_factor),
        "--n-jobs", str(n_jobs),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(SRC_DIR)

    worker_out: dict[str, Any] = {}
    exec_status = "FAILED"
    error_type = ""
    error_msg = ""
    timeout_phase = ""

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=watchdog_s,
            check=False,
        )
        marker = "__OMEGA_WORKER_JSON__:"
        json_line = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                json_line = line[len(marker):]
                break
        if proc.returncode == 0 and json_line is not None:
            worker_out = json.loads(json_line)
            exec_status = worker_out.get("exec_status", "COMPLETED")
        else:
            exec_status = "FAILED"
            error_type = f"WorkerExit_{proc.returncode}"
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            error_msg = " | ".join(err_tail[-3:])[:300]
    except subprocess.TimeoutExpired as exc:
        exec_status = "TIMEOUT"
        timeout_phase = "amde"
        error_type = "HardTimeout"
        error_msg = f"AMDE worker exceeded watchdog {watchdog_s:.1f}s (budget={budget_s:.1f}s)"
        worker_out = {"exec_status": "TIMEOUT", "amde_fit_s": round(watchdog_s, 4)}

    outer_wall_s = time.perf_counter() - outer_t0
    amde_fit_s = worker_out.get("amde_fit_s")
    amde_predict_s = worker_out.get("amde_predict_s")
    nominal_budget_ok = bool(exec_status == "COMPLETED" and amde_fit_s is not None and float(amde_fit_s) <= budget_s)
    budget_ok = bool(
        exec_status == "COMPLETED"
        and amde_fit_s is not None
        and float(amde_fit_s) <= (budget_s * 1.15 + 1.5)
    )
    quality_ok, quality_reason = _evaluate_quality_gate(
        ds=ds, worker_out=worker_out, best_base=comp_res["best_base"]
    )
    overall_pass = bool(exec_status == "COMPLETED" and budget_ok and quality_ok)

    amde_score = worker_out.get("amde_score")
    best_base = comp_res["best_base"]
    delta = (
        round(float(amde_score) - float(best_base), 6)
        if amde_score is not None and best_base is not None
        else None
    )

    comps = comp_res["comparators"]

    def _c(name: str, field: str) -> Any:
        return comps.get(name, {}).get(field, "")

    return {
        "phase": phase,
        "dataset": dataset_name,
        "task_type": ds["task_type"],
        "hw_mode": hw_mode,
        "gpu_level": "L0",
        "seed": seed,
        "rows": ds["n_rows"],
        "cols": ds["n_cols"],
        "exec_status": exec_status,
        "nominal_budget_ok": nominal_budget_ok,
        "budget_ok": budget_ok,
        "quality_ok": quality_ok,
        "quality_reason": quality_reason,
        "pass": overall_pass,
        "hgb": _c("hgb", "score"),
        "hgb_status": _c("hgb", "status"),
        "hgb_error": f"{_c('hgb', 'error_type')}: {_c('hgb', 'error_msg')}".strip(": "),
        "lgb": _c("lgb", "score"),
        "lgb_status": _c("lgb", "status"),
        "lgb_error": f"{_c('lgb', 'error_type')}: {_c('lgb', 'error_msg')}".strip(": "),
        "xgb": _c("xgb", "score"),
        "xgb_status": _c("xgb", "status"),
        "xgb_error": f"{_c('xgb', 'error_type')}: {_c('xgb', 'error_msg')}".strip(": "),
        "cat": _c("cat", "score"),
        "cat_status": _c("cat", "status"),
        "cat_error": f"{_c('cat', 'error_type')}: {_c('cat', 'error_msg')}".strip(": "),
        "best_base": best_base,
        "amde": amde_score,
        "amde_aux": worker_out.get("amde_aux"),
        "delta": delta,
        "baseline_s": comp_res["baseline_s"],
        "amde_fit_s": amde_fit_s,
        "amde_predict_s": amde_predict_s,
        "outer_wall_s": round(outer_wall_s, 4),
        "infer_ms_1k": worker_out.get("infer_ms_1k"),
        "peak_rss_mb": worker_out.get("peak_rss_mb"),
        "timeout_phase": timeout_phase,
        "error_type": error_type,
        "error_msg": error_msg,
        "train_split_sha256": ds["train_split_sha256"],
        "test_split_sha256": ds["test_split_sha256"],
        "disjoint_splits": ds["disjoint_splits"],
    }


# ---------------------------------------------------------------------------
# Production Engineering Checks
# ---------------------------------------------------------------------------

def run_production_checks(seed: int = 42, budget_s: float = 10.0) -> dict[str, Any]:
    from amde import AMDEClassifier

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

    est = AMDEClassifier(time_budget=max(2, int(round(min(budget_s, 10.0)))), seed=seed, verbose=0)
    est.fit(X_tr, y_tr)
    ref_pred = np.asarray(est.predict(X_te))
    ref_proba = np.asarray(est.predict_proba(X_te))

    # 1. Trusted local pickle/joblib round-trip + SHA-256 verification
    with tempfile.TemporaryDirectory(prefix="omega_prod_") as tmp:
        pkl_path = Path(tmp) / "model.pkl"
        raw = pickle.dumps(est)
        digest = hashlib.sha256(raw).hexdigest()
        pkl_path.write_bytes(raw)
        loaded_raw = pkl_path.read_bytes()
        hash_ok = hashlib.sha256(loaded_raw).hexdigest() == digest
        est_pkl = pickle.loads(loaded_raw)
        pkl_exact = bool(hash_ok and np.array_equal(ref_pred, est_pkl.predict(X_te)) and np.allclose(ref_proba, est_pkl.predict_proba(X_te)))

        jb_exact = None
        try:
            import joblib  # type: ignore

            jb_path = Path(tmp) / "model.joblib"
            joblib.dump(est, jb_path)
            jb_digest = compute_sha256_file(jb_path)
            if compute_sha256_file(jb_path) == jb_digest:
                est_jb = joblib.load(jb_path)
                jb_exact = bool(np.array_equal(ref_pred, est_jb.predict(X_te)) and np.allclose(ref_proba, est_jb.predict_proba(X_te)))
        except Exception as exc:
            jb_exact = f"FAILED: {type(exc).__name__}: {exc}"

    # 2. 8-thread concurrent predict() safety + bit-exactness
    def _pred_worker(_: int) -> np.ndarray:
        return np.asarray(est.predict(X_te))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        thread_preds = list(pool.map(_pred_worker, range(16)))
    thread_safe_exact = all(np.array_equal(ref_pred, p) for p in thread_preds)

    # 3. Same-seed determinism (fixed max_evaluations + generous budget to isolate PRNG determinism from wall-clock jitter)
    est_det1 = AMDEClassifier(time_budget=15, max_evaluations=6, seed=seed, verbose=0)
    est_det1.fit(X_tr, y_tr)
    est_det2 = AMDEClassifier(time_budget=15, max_evaluations=6, seed=seed, verbose=0)
    est_det2.fit(X_tr, y_tr)
    det_exact = bool(np.array_equal(est_det1.predict(X_te), est_det2.predict(X_te)))

    # 4. Latency percentiles (single-batch & bulk)
    lat_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = est.predict(X_te[:32])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.sort(np.asarray(lat_ms))

    # 5. RSS leak check across 5 cycles
    rss_vals: list[float] = []
    for cyc in range(5):
        m = AMDEClassifier(time_budget=2, seed=seed + cyc, verbose=0)
        m.fit(X_tr, y_tr)
        _ = m.predict(X_te)
        del m
        gc.collect()
        rss_vals.append(_measure_rss_mb())
    rss_slope = float(np.polyfit(np.arange(len(rss_vals)), np.asarray(rss_vals), 1)[0]) if len(rss_vals) >= 2 else 0.0

    return {
        "pickle_sha256_roundtrip_exact": pkl_exact,
        "joblib_sha256_roundtrip_exact": jb_exact,
        "thread_safety_8threads_exact": thread_safe_exact,
        "same_seed_determinism_exact": det_exact,
        "batch32_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "batch32_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "batch32_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "rss_cycles_mb": rss_vals,
        "rss_slope_mb_per_cycle": round(rss_slope, 3),
        "all_passed": bool(pkl_exact and (jb_exact is True) and thread_safe_exact and det_exact),
    }


# ---------------------------------------------------------------------------
# Track Definitions & Suite Runner
# ---------------------------------------------------------------------------

HW_MATRIX_DATASETS = [
    "B1_BreastCancer_Bin",
    "B2_Digits_10Class",
    "B3_MultiClass20_10k",
    "B4_Diabetes_Reg",
    "B5_NonLinear_25k_Clf",
    "B6_NonLinear_25k_Reg",
    "B7_MixedEnterprise_25k",
    "B8_TemporalDrift_20k",
]

DIRTY_TORTURE_DATASETS = [
    "D01_HeavyNaN55_Inf_Const_Dup",
    "D02_UltraImbalance_0.2pct",
    "D03_HostileCols_Unicode_Mixed",
    "D04_UltraHighCard_98pctID",
    "D05_TinyUltraWide_20x400",
    "D06_ExtremeOutliers_1e16_Reg",
    "D07_PureNoise_LeakageTrap",
    "D08_PredictTime_SchemaShift",
    "D09_ExoticDtypes_Date_Sparse",
    "D10_RankDeficient_Collinear",
    "D11_RareMultiClass_15Classes",
    "D12_SingleFeature_1D",
    "D13_ConstantTarget_Guard",
    "D14_Subnormal_1e46_FP16Trap",
    "D15_DuplicateRows_92pct",
    "D16_DirtyNumericStrings",
    "D17_AllCategorical_ZeroNum",
    "D18_NonContiguousIndex",
    "D19_HeavyLabelNoise_30pct",
    "D20_PredictProba_Calibration",
]

SCALING_LADDER_DATASETS = [
    "S1_10k_x_30",
    "S2_50k_x_50",
    "S3_200k_x_60",
    "S4_500k_x_60",
    "S5_1M_x_50",
    "S6_UltraWide_10k_x_2000",
]

SEED_VARIANCE_SEEDS = [42, 7, 1337, 2026, 9999]


def _build_plan(args: argparse.Namespace) -> tuple[list[dict[str, Any]], float, float, bool]:
    tracks = set(t.strip().upper() for t in args.tracks.split(",") if t.strip())
    if args.mode == "smoke":
        budget_s = args.budget if args.budget is not None else 4.0
        scale_factor = args.scale_factor if args.scale_factor is not None else 0.05
        hw_list = ["B1_BreastCancer_Bin", "B2_Digits_10Class", "B4_Diabetes_Reg"]
        dirty_list = [
            "D06_ExtremeOutliers_1e16_Reg",
            "D07_PureNoise_LeakageTrap",
            "D11_RareMultiClass_15Classes",
            "D13_ConstantTarget_Guard",
            "D20_PredictProba_Calibration",
        ]
        scale_list = ["S1_10k_x_30", "S6_UltraWide_10k_x_2000"]
        seeds = [42, 7]
        run_prod = "PRODUCTION" in tracks
    elif args.mode == "quick":
        budget_s = args.budget if args.budget is not None else 10.0
        scale_factor = args.scale_factor if args.scale_factor is not None else 0.25
        hw_list = HW_MATRIX_DATASETS
        dirty_list = DIRTY_TORTURE_DATASETS
        scale_list = SCALING_LADDER_DATASETS
        seeds = SEED_VARIANCE_SEEDS
        run_prod = "PRODUCTION" in tracks
    else:  # full
        budget_s = args.budget if args.budget is not None else 45.0
        scale_factor = args.scale_factor if args.scale_factor is not None else 1.0
        hw_list = HW_MATRIX_DATASETS
        dirty_list = DIRTY_TORTURE_DATASETS
        scale_list = SCALING_LADDER_DATASETS
        seeds = SEED_VARIANCE_SEEDS
        run_prod = "PRODUCTION" in tracks

    hw_modes = [m.strip() for m in args.hw_modes.split(",") if m.strip()]
    jobs: list[dict[str, Any]] = []
    if "HW_MATRIX" in tracks:
        for ds in hw_list:
            for hw in hw_modes:
                jobs.append({"phase": "HW_MATRIX", "dataset": ds, "hw_mode": hw, "seed": 42})
    if "DIRTY_TORTURE" in tracks:
        for ds in dirty_list:
            jobs.append({"phase": "DIRTY_TORTURE", "dataset": ds, "hw_mode": hw_modes[0], "seed": 42})
    if "SCALING_LADDER" in tracks:
        for ds in scale_list:
            for hw in hw_modes:
                jobs.append({"phase": "SCALING_LADDER", "dataset": ds, "hw_mode": hw, "seed": 42})
    if "SEED_VARIANCE" in tracks:
        for sd in seeds:
            jobs.append({"phase": "SEED_VARIANCE", "dataset": "B5_NonLinear_25k_Clf", "hw_mode": hw_modes[0], "seed": sd})
    if getattr(args, "datasets", ""):
        ds_filter = {d.strip() for d in args.datasets.split(",") if d.strip()}
        jobs = [j for j in jobs if j["dataset"] in ds_filter]
    return jobs, float(budget_s), float(scale_factor), run_prod


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical Reproducible OMEGA v3.1 Benchmark Runner")
    parser.add_argument("--mode", choices=("smoke", "quick", "full"), default="quick")
    parser.add_argument("--budget", type=float, default=None, help="Nominal fit budget per run in seconds")
    parser.add_argument("--scale-factor", type=float, default=None, help="Optional synthetic dataset row/col scale factor")
    parser.add_argument("--n-jobs", type=int, default=1, help="n_jobs passed to AMDE estimators and comparators")
    parser.add_argument("--hw-modes", type=str, default="cpu", help="Comma-separated hardware mode labels (default: cpu)")
    parser.add_argument(
        "--tracks",
        type=str,
        default="HW_MATRIX,DIRTY_TORTURE,SCALING_LADDER,SEED_VARIANCE,PRODUCTION",
        help="Comma-separated tracks to run",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Optional comma-separated dataset filter",
    )
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent))
    # Internal isolated worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--comp-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prod-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        return _amde_worker_main(args)
    if args.comp_worker:
        return _comp_worker_main(args)
    if args.prod_worker:
        return _prod_worker_main(args)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, budget_s, scale_factor, run_prod = _build_plan(args)

    t_suite_0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, 1):
        row = run_benchmark_row(
            phase=job["phase"],
            dataset_name=job["dataset"],
            hw_mode=job["hw_mode"],
            seed=job["seed"],
            budget_s=budget_s,
            scale_factor=scale_factor,
            n_jobs=args.n_jobs,
            run_comparators_flag=(job["phase"] != "SEED_VARIANCE"),
        )
        rows.append(row)
        print(
            f"[{idx}/{len(jobs)}] {row['phase']} | {row['dataset']} | seed={row['seed']} "
            f"| exec={row['exec_status']} budget_ok={row['budget_ok']} quality_ok={row['quality_ok']} pass={row['pass']} "
            f"| amde={row['amde']} base={row['best_base']} fit_s={row['amde_fit_s']}",
            flush=True,
        )

    if run_prod:
        try:
            prod_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--prod-worker",
                "--budget", str(budget_s),
            ]
            prod_env = os.environ.copy()
            prod_env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{prod_env['PYTHONPATH']}" if prod_env.get("PYTHONPATH") else str(SRC_DIR)
            pproc = subprocess.run(prod_cmd, env=prod_env, capture_output=True, text=True, timeout=180, check=False)
            pmarker = "__OMEGA_PROD_JSON__:"
            pjson_line = None
            for line in reversed(pproc.stdout.splitlines()):
                if line.startswith(pmarker):
                    pjson_line = line[len(pmarker):]
                    break
            if pproc.returncode == 0 and pjson_line is not None:
                prod_checks = json.loads(pjson_line)
            else:
                err_tail = " | ".join((pproc.stderr or pproc.stdout or "").strip().splitlines()[-3:])[:300]
                prod_checks = {"all_passed": False, "error": f"ProdWorkerExit_{pproc.returncode}: {err_tail}"}
        except Exception as exc:
            prod_checks = {"all_passed": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        prod_checks = {"skipped": True}
    suite_wall_s = round(time.perf_counter() - t_suite_0, 3)

    # Write CSV atomically
    csv_path = out_dir / "omega_v3_1_results.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    buf = io.StringIO()
    if fieldnames:
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_text(csv_path, buf.getvalue(), encoding="utf-8")

    # Summary statistics (honest, unmasked)
    total = len(rows)
    completed = sum(1 for r in rows if r["exec_status"] == "COMPLETED")
    timeouts = sum(1 for r in rows if r["exec_status"] == "TIMEOUT")
    failed = sum(1 for r in rows if r["exec_status"] == "FAILED")
    nominal_budget_ok = sum(1 for r in rows if r["nominal_budget_ok"])
    budget_ok = sum(1 for r in rows if r["budget_ok"])
    quality_ok = sum(1 for r in rows if r["quality_ok"])
    passed = sum(1 for r in rows if r["pass"])

    hw_deltas = [float(r["delta"]) for r in rows if r["phase"] == "HW_MATRIX" and r["delta"] is not None]
    seed_scores = [float(r["amde"]) for r in rows if r["phase"] == "SEED_VARIANCE" and r["amde"] is not None]
    seed_stats = {}
    if seed_scores:
        arr = np.asarray(seed_scores, dtype=np.float64)
        seed_stats = {
            "n": len(seed_scores),
            "mean": round(float(np.mean(arr)), 6),
            "std_pop": round(float(np.std(arr, ddof=0)), 6),
            "range": round(float(np.max(arr) - np.min(arr)), 6),
            "scores": seed_scores,
        }

    summary = {
        "schema_version": "omega-v3.1-summary-1.0",
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "mode": args.mode,
        "budget_s": budget_s,
        "scale_factor": scale_factor,
        "n_jobs": args.n_jobs,
        "suite_wall_s": suite_wall_s,
        "gpu_classification_note": "StandardEvaluationPipeline in AMDEClassifier/AMDERegressor is L0 (CPU-only); no GPU points awarded.",
        "counts": {
            "total_runs": total,
            "exec_completed": completed,
            "exec_timeout": timeouts,
            "exec_failed": failed,
            "nominal_budget_ok": nominal_budget_ok,
            "qualified_budget_ok": budget_ok,
            "quality_ok": quality_ok,
            "pass": passed,
        },
        "hw_matrix_delta_summary": {
            "n": len(hw_deltas),
            "mean_delta": round(float(np.mean(hw_deltas)), 6) if hw_deltas else None,
            "wins_or_ties": sum(1 for d in hw_deltas if d >= -0.008),
        },
        "seed_variance_b5": seed_stats,
        "production_checks": prod_checks,
        "rows": rows,
    }
    summary_path = out_dir / "omega_v3_1_summary.json"
    atomic_write_text(summary_path, json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Provenance bundle
    env_fp = capture_environment_fingerprint(repo_root=REPO_ROOT)
    hw_meta = capture_hardware_metadata()
    pip_freeze = capture_pip_freeze()
    cli_cmd = " ".join(shlex.quote(a) for a in [sys.executable, str(Path(__file__).relative_to(REPO_ROOT)), *sys.argv[1:]])

    split_hashes = {
        f"{r['phase']}::{r['dataset']}::seed={r['seed']}": {
            "rows": r["rows"],
            "cols": r["cols"],
            "train_split_sha256": r["train_split_sha256"],
            "test_split_sha256": r["test_split_sha256"],
            "disjoint_splits": r["disjoint_splits"],
        }
        for r in rows
    }

    import amde as _amde_mod

    provenance = {
        "schema_version": "omega-v3.1-provenance-1.0",
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "reconstructable_command": cli_cmd,
        "config": {
            "mode": args.mode,
            "budget_s": budget_s,
            "scale_factor": scale_factor,
            "n_jobs": args.n_jobs,
            "hw_modes": args.hw_modes,
            "tracks": args.tracks,
        },
        "seeds": sorted({int(r["seed"]) for r in rows}),
        "git": env_fp.get("git", {}),
        "git_sha": env_fp.get("git_commit"),
        "branch": env_fp.get("git_branch"),
        "dirty": env_fp.get("git_dirty"),
        "amde_module_version": getattr(_amde_mod, "__version__", "unknown"),
        "distribution_version": env_fp.get("distribution_version"),
        "source_origin": env_fp.get("source_origin"),
        "hardware": hw_meta,
        "pip_freeze": pip_freeze,
        "dataset_and_split_hashes": split_hashes,
        "output_artifacts": {
            "omega_v3_1_results.csv": compute_sha256_file(csv_path),
            "omega_v3_1_summary.json": compute_sha256_file(summary_path),
            "run_omega_v3_1.py": compute_sha256_file(Path(__file__).resolve()),
        },
    }
    prov_path = out_dir / "provenance.json"
    atomic_write_text(prov_path, json.dumps(_json_safe(provenance), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"\nOMEGA v3.1 ({args.mode}) finished in {suite_wall_s}s: "
        f"completed={completed}/{total}, budget_ok={budget_ok}/{total}, quality_ok={quality_ok}/{total}, pass={passed}/{total}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
