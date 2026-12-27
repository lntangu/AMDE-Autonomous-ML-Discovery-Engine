#!/usr/bin/env python3
"""WP-009: Train SPEC-M1..M4 native JSON meta-specialists + MODEL-008 Level-A eval.

Strict rules:
- Zero pickle / joblib artifacts: canonical JSON only.
- Pure-Python sklearn tree converter targeting AMDE's `eval_tree_ensemble_f64`
  schema (`base_score`, `objective`: `"identity"|"sigmoid"`, `trees`).
- Verifies sklearn-to-JSON parity `< 1e-9` on `P-DEV-CAL` (and Rust vs Python fallback).
- Fits strictly on `P-TRAIN`; tunes/calibrates thresholds, Platt scaling, and
  split-conformal quantiles strictly on `P-DEV-CAL`.
- NEVER accesses `P-HOLDOUT-LOCKED`.
- Preserves honest guards:
  - `SPEC-M3`: `calibration_status = "INSUFFICIENT_EVIDENCE_UNCALIBRATED"` when CI95 upper >= 0.0.
  - `SPEC-M4`: `multi_host_qualified = False`, `distinct_host_profiles = 1`.
  - `SPEC-M1` leakage trees clearly labeled `"heuristic_proxy_target"`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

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

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from amde_v8.algo_discovery import AlgorithmDiscoveryEngine, _make_candidate_pool  # noqa: E402
from amde_v8.anmc.specialists.algo_search import (  # noqa: E402
    DEFAULT_CANDIDATE_FAMILIES,
    AlgoSearchSpecialist,
)
from amde_v8.anmc.specialists.data_intel import (  # noqa: E402
    DESCRIPTOR_DIM,
    compute_mahalanobis_diag,
)
from amde_v8.anmc.specialists.discovery_guided import (  # noqa: E402
    SubtreePCFG,
    rank_ir_candidates,
)
from amde_v8.anmc.specialists.quality_voi import (  # noqa: E402
    CALIBRATED_STATUS,
    UNCALIBRATED_STATUS,
    paired_brier_delta_bootstrap_ci95,
)
from amde_v8.anmc.specialists.resource_exec import ResourceExecSpecialist, WorkloadHardwareFeatures  # noqa: E402
from amde_v8.native_kernels import backend_used, eval_tree_ensemble_f64, reset_native_kernels_cache  # noqa: E402
from amde_v8.symbolic_regression import SymExpr, discover_symbolic_equation  # noqa: E402

DEFAULT_DATA_DIR = Path("/home/lnta/AMDE_BUILD_CACHE/data/anmc_data")
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "evidence" / "anmc_artifacts"
DEFAULT_REPORT_OUT = REPO_ROOT / "evidence" / "anmc_level_a_meta_v1.json"
DEFAULT_FAMILY = "hist_gbdt"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_TREE_DEPTH_GUARD = 16


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Pure-Python sklearn -> AMDE native JSON tree ensemble converter
# ---------------------------------------------------------------------------

def _convert_tree_node(tree: Any, node_id: int, *, scale: float, depth: int = 0) -> dict[str, Any]:
    if depth > MAX_TREE_DEPTH_GUARD:
        raise ValueError(f"Exported tree depth {depth} exceeds guard {MAX_TREE_DEPTH_GUARD}")
    left_id = int(tree.children_left[node_id])
    right_id = int(tree.children_right[node_id])
    if left_id == right_id:  # leaf (-1 == -1)
        val = float(tree.value[node_id, 0, 0]) * scale
        if not math.isfinite(val):
            raise ValueError(f"Non-finite leaf value at node {node_id}: {val}")
        return {"leaf_value": val}
    feat = int(tree.feature[node_id])
    thresh = float(tree.threshold[node_id])
    if not math.isfinite(thresh):
        raise ValueError(f"Non-finite threshold at node {node_id}: {thresh}")
    default_left = True
    if hasattr(tree, "missing_go_to_left"):
        default_left = bool(tree.missing_go_to_left[node_id])
    return {
        "split_feature": feat,
        "threshold": thresh,
        "decision_type": "<=",
        "default_left": default_left,
        "left": _convert_tree_node(tree, left_id, scale=scale, depth=depth + 1),
        "right": _convert_tree_node(tree, right_id, scale=scale, depth=depth + 1),
    }


def sklearn_to_native_tree_json(model: Any, n_features: int) -> str:
    """Convert fitted sklearn DecisionTreeRegressor / GradientBoosting{Regressor,Classifier} to JSON."""
    if isinstance(model, DecisionTreeRegressor):
        payload: dict[str, Any] = {
            "base_score": 0.0,
            "objective": "identity",
            "trees": [_convert_tree_node(model.tree_, 0, scale=1.0)],
        }
    elif isinstance(model, GradientBoostingRegressor):
        dummy = np.zeros((1, n_features), dtype=np.float64)
        base = float(model._raw_predict_init(dummy)[0, 0])
        if not math.isfinite(base):
            raise ValueError(f"Non-finite base_score: {base}")
        lr = float(model.learning_rate)
        trees = [_convert_tree_node(stage[0].tree_, 0, scale=lr) for stage in model.estimators_]
        payload = {"base_score": base, "objective": "identity", "trees": trees}
    elif isinstance(model, GradientBoostingClassifier):
        if len(model.classes_) != 2:
            raise ValueError(f"Only binary GradientBoostingClassifier supported, got {len(model.classes_)} classes")
        dummy = np.zeros((1, n_features), dtype=np.float64)
        base = float(model._raw_predict_init(dummy)[0, 0])
        if not math.isfinite(base):
            raise ValueError(f"Non-finite base_score: {base}")
        lr = float(model.learning_rate)
        trees = [_convert_tree_node(stage[0].tree_, 0, scale=lr) for stage in model.estimators_]
        payload = {"base_score": base, "objective": "sigmoid", "trees": trees}
    else:
        raise TypeError(f"Unsupported sklearn model type: {type(model).__name__}")

    model_json = json.dumps(payload, separators=(",", ":"))
    if len(model_json.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("Serialized tree JSON exceeds 16 MiB limit")
    return model_json


def verify_tree_parity(
    model: Any,
    model_json: str,
    X: np.ndarray,
    *,
    is_classifier: bool = False,
    tol: float = 1e-9,
) -> dict[str, float]:
    """Verify sklearn `.predict`/`.predict_proba` matches AMDE Rust & Python JSON evaluator."""
    # sklearn decision trees cast X to float32 internally before comparing thresholds.
    X_f32_as_f64 = np.asarray(X, dtype=np.float32).astype(np.float64)
    if is_classifier:
        sk_preds = np.asarray(model.predict_proba(X_f32_as_f64)[:, 1], dtype=np.float64)
    else:
        sk_preds = np.asarray(model.predict(X_f32_as_f64), dtype=np.float64)

    rows_f32 = X_f32_as_f64.tolist()
    amde_auto = np.asarray(eval_tree_ensemble_f64(model_json, rows_f32), dtype=np.float64)
    amde_py = np.asarray(eval_tree_ensemble_f64(model_json, rows_f32, backend="python_fallback"), dtype=np.float64)
    max_diff_auto = float(np.max(np.abs(sk_preds - amde_auto)))
    max_diff_py = float(np.max(np.abs(sk_preds - amde_py)))
    max_diff_rust_py = float(np.max(np.abs(amde_auto - amde_py)))

    # Also measure float64 raw X discrepancy for transparency (threshold float32 boundary effects).
    if is_classifier:
        sk_raw = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    else:
        sk_raw = np.asarray(model.predict(X), dtype=np.float64)
    amde_raw = np.asarray(eval_tree_ensemble_f64(model_json, X.tolist()), dtype=np.float64)
    max_diff_raw_f64 = float(np.max(np.abs(sk_raw - amde_raw)))

    if max_diff_auto >= tol:
        raise AssertionError(
            f"Tree JSON parity check failed: max_diff_auto={max_diff_auto:.3e} >= tol={tol:.1e}"
        )
    return {
        "max_abs_diff_vs_sklearn_f32_aligned": max_diff_auto,
        "max_abs_diff_py_fallback_vs_sklearn": max_diff_py,
        "max_abs_diff_active_vs_py_fallback": max_diff_rust_py,
        "max_abs_diff_raw_f64_diagnostic": max_diff_raw_f64,
        "n_rows_checked": float(len(X)),
    }


def _cluster_bootstrap_mean_ci95(
    values_by_group: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    keys = sorted(values_by_group.keys())
    g_means = [sum(values_by_group[k]) / len(values_by_group[k]) for k in keys]
    mean_val = sum(g_means) / len(g_means)
    rng = random.Random(seed)
    m = len(g_means)
    boots = sorted(sum(g_means[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot))
    return {
        "mean": round(mean_val, 6),
        "ci95_low": round(boots[int(0.025 * (n_boot - 1))], 6),
        "ci95_high": round(boots[int(0.975 * (n_boot - 1))], 6),
        "n_clusters": m,
    }


def _group_by_dataset(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        grouped[str(r["dataset_id"])][str(r["family"])] = r
    return dict(grouped)


def _ds_features_68(sample_row: dict[str, Any]) -> list[float]:
    fp = [float(v) for v in sample_row["descriptor_64d"]]
    nr = int(sample_row["eval_n_rows"])
    nc = int(sample_row["eval_n_cols"])
    is_cls = 1.0 if sample_row["task"] == "classification" else 0.0
    return fp + [math.log1p(nr), math.log1p(nc), float(nr) / max(1.0, float(nc)), is_cls]


def _median_iqr(vals: Sequence[float]) -> dict[str, float]:
    s = sorted(float(v) for v in vals)
    n = len(s)
    return {
        "median": round(statistics.median(s), 6),
        "iqr": round(s[(3 * n) // 4] - s[n // 4], 6) if n >= 4 else round(s[-1] - s[0], 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
    }


def _write_json_artifact(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


# ---------------------------------------------------------------------------
# SPEC-M1: Data Intelligence Specialist
# ---------------------------------------------------------------------------

def _fit_spec_m1(
    train_ds: dict[str, dict[str, dict[str, Any]]],
    dev_ds: dict[str, dict[str, dict[str, Any]]],
    artifact_dir: Path,
) -> tuple[dict[str, Any], list[float], list[float], dict[str, Any]]:
    train_fps: list[list[float]] = []
    X_tr_leak: list[list[float]] = []
    y_tr_leak: list[float] = []

    for did in sorted(train_ds.keys()):
        r = next(iter(train_ds[did].values()))
        fp = [float(v) for v in r["descriptor_64d"]]
        train_fps.append(fp)
        nr = float(r["eval_n_rows"])
        nc = float(r["eval_n_cols"])
        miss = float(r["missing_fraction"])
        cat_frac = min(1.0, float(r["categorical_count"]) / max(1.0, nc))
        dup = float(r["duplicate_row_fraction"])
        is_cls = 1.0 if r["task"] == "classification" else 0.0
        # Explicitly synthetic heuristic proxy scenarios (NOT real-world leakage incident labels).
        for dup_s, grp_s, tim_s in (
            (dup, 0.0, 0.0),
            (min(1.0, max(dup, 0.35)), 0.0, 0.0),
            (dup, 1.0, 0.0),
            (dup, 0.0, 1.0),
        ):
            r2c = nr / max(1.0, nc)
            target = min(
                1.0,
                max(
                    0.0,
                    0.45 * dup_s + 0.25 * tim_s + 0.20 * grp_s + (0.15 if r2c < 3.0 else 0.0),
                ),
            )
            X_tr_leak.append(fp + [math.log1p(nr), math.log1p(nc), miss, cat_frac, dup_s, is_cls, grp_s, tim_s])
            y_tr_leak.append(target)

    fp_mat = np.asarray(train_fps, dtype=np.float64)
    mean_64 = fp_mat.mean(axis=0).tolist()
    std_64 = fp_mat.std(axis=0).tolist()

    X_dv_leak: list[list[float]] = []
    y_dv_leak: list[float] = []
    dev_oods: list[float] = []
    for did in sorted(dev_ds.keys()):
        r = next(iter(dev_ds[did].values()))
        fp = [float(v) for v in r["descriptor_64d"]]
        dev_oods.append(compute_mahalanobis_diag(fp, mean_64, std_64))
        nr = float(r["eval_n_rows"])
        nc = float(r["eval_n_cols"])
        miss = float(r["missing_fraction"])
        cat_frac = min(1.0, float(r["categorical_count"]) / max(1.0, nc))
        dup = float(r["duplicate_row_fraction"])
        is_cls = 1.0 if r["task"] == "classification" else 0.0
        for dup_s, grp_s, tim_s in ((dup, 0.0, 0.0), (0.6, 1.0, 0.0), (dup, 0.0, 1.0)):
            r2c = nr / max(1.0, nc)
            target = min(1.0, max(0.0, 0.45 * dup_s + 0.25 * tim_s + 0.20 * grp_s + (0.15 if r2c < 3.0 else 0.0)))
            X_dv_leak.append(fp + [math.log1p(nr), math.log1p(nc), miss, cat_frac, dup_s, is_cls, grp_s, tim_s])
            y_dv_leak.append(target)

    X_tr_arr = np.asarray(X_tr_leak, dtype=np.float64)
    y_tr_arr = np.asarray(y_tr_leak, dtype=np.float64)
    X_dv_arr = np.asarray(X_dv_leak, dtype=np.float64)
    y_dv_arr = np.asarray(y_dv_leak, dtype=np.float64)

    reg = GradientBoostingRegressor(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.08,
        min_samples_leaf=3,
        random_state=42,
    )
    reg.fit(X_tr_arr, y_tr_arr)
    model_json = sklearn_to_native_tree_json(reg, X_tr_arr.shape[1])
    parity = verify_tree_parity(reg, model_json, X_dv_arr, is_classifier=False, tol=1e-9)
    dv_preds = np.asarray(eval_tree_ensemble_f64(model_json, X_dv_arr.tolist()), dtype=np.float64)
    proxy_mae = float(np.mean(np.abs(dv_preds - y_dv_arr)))

    train_oods = [compute_mahalanobis_diag(fp, mean_64, std_64) for fp in train_fps]
    artifact = {
        "schema_version": "amde.v8.spec_m1.artifact.v1",
        "model_id": "SPEC-M1",
        "serialization": "canonical_json_no_pickle",
        "trained_on_partition": "P-TRAIN",
        "n_train_datasets": len(train_ds),
        "n_dev_cal_datasets": len(dev_ds),
        "descriptor_dim": DESCRIPTOR_DIM,
        "train_mean_64d": [round(float(v), 8) for v in mean_64],
        "train_std_64d": [round(float(v), 8) for v in std_64],
        "leakage_target_kind": "heuristic_proxy_target",
        "leakage_synthetic_augmentation": True,
        "leakage_feature_dim": int(X_tr_arr.shape[1]),
        "leakage_tree_model_json": model_json,
        "params_calibrated": False,
        "calibration_note": "Centroid fit strictly on P-TRAIN real 64-D fingerprints; leakage tree trained on explicitly labeled heuristic_proxy_target scenarios (NOT verified real-world leakage incident labels).",
    }
    art_path = artifact_dir / "spec_m1.json"
    sha = _write_json_artifact(art_path, artifact)
    report = {
        "artifact_path": str(art_path.relative_to(REPO_ROOT)),
        "artifact_sha256": sha,
        "n_train_datasets": len(train_ds),
        "n_dev_cal_datasets": len(dev_ds),
        "train_mahalanobis_stats": _median_iqr(train_oods),
        "dev_cal_mahalanobis_stats": _median_iqr(dev_oods),
        "leakage_target_kind": "heuristic_proxy_target",
        "leakage_proxy_dev_mae": round(proxy_mae, 6),
        "sklearn_json_parity": parity,
        "verdict": "PARTIAL",
        "verdict_note": "Real P-TRAIN 64-D centroid + native JSON tree parity PASS (<1e-9); leakage risk head uses heuristic_proxy_target pending real leakage incident labels.",
    }
    return artifact, mean_64, std_64, report


# ---------------------------------------------------------------------------
# SPEC-M2: Algorithm Selection Specialist
# ---------------------------------------------------------------------------

def _fit_spec_m2(
    train_ds: dict[str, dict[str, dict[str, Any]]],
    dev_ds: dict[str, dict[str, dict[str, Any]]],
    mean_64: list[float],
    std_64: list[float],
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_dids = sorted(train_ds.keys())
    dev_dids = sorted(dev_ds.keys())

    X_tr = np.asarray([_ds_features_68(next(iter(train_ds[d].values()))) for d in train_dids], dtype=np.float64)
    X_dv = np.asarray([_ds_features_68(next(iter(dev_ds[d].values()))) for d in dev_dids], dtype=np.float64)

    family_models_json: dict[str, str] = {}
    parity_by_family: dict[str, dict[str, float]] = {}
    dev_pred_by_family: dict[str, np.ndarray] = {}

    for fam in DEFAULT_CANDIDATE_FAMILIES:
        y_tr = np.asarray([float(train_ds[d][fam]["norm_score"]) for d in train_dids], dtype=np.float64)
        reg = GradientBoostingRegressor(
            n_estimators=50,
            max_depth=2,
            learning_rate=0.05,
            min_samples_leaf=3,
            subsample=0.8,
            random_state=42,
        )
        reg.fit(X_tr, y_tr)
        mj = sklearn_to_native_tree_json(reg, X_tr.shape[1])
        parity_by_family[fam] = verify_tree_parity(reg, mj, X_dv, is_classifier=False, tol=1e-9)
        family_models_json[fam] = mj
        dev_pred_by_family[fam] = np.asarray(eval_tree_ensemble_f64(mj, X_dv.tolist()), dtype=np.float64)

    # Expected gain over deterministic default (hist_gbdt).
    y_tr_gain = np.asarray(
        [
            max(0.0, float(train_ds[d][DEFAULT_FAMILY]["best_norm_score"]) - float(train_ds[d][DEFAULT_FAMILY]["norm_score"]))
            for d in train_dids
        ],
        dtype=np.float64,
    )
    gain_reg = GradientBoostingRegressor(
        n_estimators=50,
        max_depth=2,
        learning_rate=0.05,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42,
    )
    gain_reg.fit(X_tr, y_tr_gain)
    gain_mj = sklearn_to_native_tree_json(gain_reg, X_tr.shape[1])
    gain_parity = verify_tree_parity(gain_reg, gain_mj, X_dv, is_classifier=False, tol=1e-9)

    # Best single constant family chosen STRICTLY on P-TRAIN.
    train_mean_regret = {
        fam: float(np.mean([train_ds[d][fam]["regret"] for d in train_dids]))
        for fam in DEFAULT_CANDIDATE_FAMILIES
    }
    best_const_train = min(train_mean_regret, key=lambda k: (train_mean_regret[k], k))

    # P-DEV-CAL raw regret table (no abstention).
    dev_oods: list[float] = []
    dev_m2_pick: list[str] = []
    dev_m2_regret: list[float] = []
    dev_def_regret: list[float] = []
    dev_rand_regret: list[float] = []
    dev_const_tr_regret: list[float] = []
    dev_gain_preds: list[float] = list(eval_tree_ensemble_f64(gain_mj, X_dv.tolist()))
    dev_fams_grp: list[str] = []

    for i, d in enumerate(dev_dids):
        sample = next(iter(dev_ds[d].values()))
        dev_fams_grp.append(str(sample["generating_family_id"]))
        dev_oods.append(compute_mahalanobis_diag(sample["descriptor_64d"], mean_64, std_64))
        pick = max(DEFAULT_CANDIDATE_FAMILIES, key=lambda f: (float(dev_pred_by_family[f][i]), -float(DEFAULT_CANDIDATE_FAMILIES.index(f))))
        dev_m2_pick.append(pick)
        dev_m2_regret.append(float(dev_ds[d][pick]["regret"]))
        dev_def_regret.append(float(dev_ds[d][DEFAULT_FAMILY]["regret"]))
        dev_rand_regret.append(float(np.mean([dev_ds[d][f]["regret"] for f in DEFAULT_CANDIDATE_FAMILIES])))
        dev_const_tr_regret.append(float(dev_ds[d][best_const_train]["regret"]))

    # Oracle constant on P-DEV-CAL reported transparently as reference lower bound.
    dev_mean_regret_per_fam = {
        fam: float(np.mean([dev_ds[d][fam]["regret"] for d in dev_dids]))
        for fam in DEFAULT_CANDIDATE_FAMILIES
    }
    oracle_const_dev = min(dev_mean_regret_per_fam, key=lambda k: (dev_mean_regret_per_fam[k], k))

    # Tune tau_ood ONLY on P-DEV-CAL (fallback to deterministic default hist_gbdt when OOD).
    tau_ood_grid = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0]
    tau_ood_results: list[dict[str, Any]] = []
    best_tau_ood = 4.0
    best_tau_regret = math.inf
    for tau in tau_ood_grid:
        regs = [
            dev_def_regret[i] if dev_oods[i] > tau else dev_m2_regret[i]
            for i in range(len(dev_dids))
        ]
        abstain_rate = sum(1 for o in dev_oods if o > tau) / max(1, len(dev_oods))
        mr = float(np.mean(regs))
        tau_ood_results.append({
            "tau_ood": tau,
            "mean_regret_default_fallback": round(mr, 6),
            "abstain_rate": round(abstain_rate, 4),
        })
        if mr < best_tau_regret - 1e-12 or (abs(mr - best_tau_regret) <= 1e-12 and tau > best_tau_ood):
            best_tau_regret = mr
            best_tau_ood = tau

    # Tune tau_gain ONLY on P-DEV-CAL (switch from default only when predicted gain > tau_gain).
    tau_gain_grid = [0.0, 0.01, 0.02, 0.05, 0.10]
    tau_gain_results: list[dict[str, Any]] = []
    best_tau_gain = 0.0
    best_tg_regret = math.inf
    for tg in tau_gain_grid:
        regs = [
            dev_m2_regret[i] if dev_gain_preds[i] > tg else dev_def_regret[i]
            for i in range(len(dev_dids))
        ]
        switch_rate = sum(1 for g in dev_gain_preds if g > tg) / max(1, len(dev_gain_preds))
        mr = float(np.mean(regs))
        tau_gain_results.append({
            "tau_gain": tg,
            "mean_regret": round(mr, 6),
            "switch_rate": round(switch_rate, 4),
        })
        if mr < best_tg_regret - 1e-12:
            best_tg_regret = mr
            best_tau_gain = tg

    # Cluster bootstrap 95% CIs on paired regret deltas (M2 - baseline; <0 means M2 better).
    def _paired_ci(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
        by_grp: dict[str, list[float]] = defaultdict(list)
        for g, a, b in zip(dev_fams_grp, a_vals, b_vals, strict=True):
            by_grp[g].append(a - b)
        return _cluster_bootstrap_mean_ci95(by_grp, n_boot=2000, seed=42)

    m2_gated_regret = [
        dev_def_regret[i] if dev_oods[i] > best_tau_ood else dev_m2_regret[i]
        for i in range(len(dev_dids))
    ]
    ci_raw_vs_default = _paired_ci(dev_m2_regret, dev_def_regret)
    ci_raw_vs_random = _paired_ci(dev_m2_regret, dev_rand_regret)
    ci_raw_vs_const_tr = _paired_ci(dev_m2_regret, dev_const_tr_regret)
    ci_gated_vs_default = _paired_ci(m2_gated_regret, dev_def_regret)
    ci_gated_vs_random = _paired_ci(m2_gated_regret, dev_rand_regret)

    artifact = {
        "schema_version": "amde.v8.spec_m2.artifact.v1",
        "model_id": "SPEC-M2",
        "serialization": "canonical_json_no_pickle",
        "trained_on_partition": "P-TRAIN",
        "calibrated_on_partition": "P-DEV-CAL",
        "n_train_datasets": len(train_dids),
        "n_dev_cal_datasets": len(dev_dids),
        "feature_dim": int(X_tr.shape[1]),
        "descriptor_dim": DESCRIPTOR_DIM,
        "train_mean_64d": [round(float(v), 8) for v in mean_64],
        "train_std_64d": [round(float(v), 8) for v in std_64],
        "families": list(DEFAULT_CANDIDATE_FAMILIES),
        "default_family": DEFAULT_FAMILY,
        "best_const_family_from_p_train": best_const_train,
        "tau_ood": best_tau_ood,
        "tau_gain": best_tau_gain,
        "family_tree_models_json": family_models_json,
        "expected_gain_tree_model_json": gain_mj,
        "params_calibrated": False,
        "calibration_note": "verdict=INCONCLUSIVE vs constant hist_gbdt on P-DEV-CAL; keep params_calibrated=False",
    }
    art_path = artifact_dir / "spec_m2.json"
    sha = _write_json_artifact(art_path, artifact)

    # Sanity smoke check through the actual specialist class.
    spec = AlgoSearchSpecialist.from_json_file(art_path)
    sample0 = next(iter(dev_ds[dev_dids[0]].values()))
    rec0 = spec.recommend(
        sample0["descriptor_64d"],
        n_rows=int(sample0["eval_n_rows"]),
        n_cols=int(sample0["eval_n_cols"]),
        is_classification=sample0["task"] == "classification",
        remaining_budget_ms=10000.0,
    )
    assert rec0.backend == "amde_native_tree_json"

    if ci_raw_vs_default["ci95_high"] < 0.0 and ci_raw_vs_random["ci95_high"] < 0.0:
        verdict = "PASS"
    elif ci_raw_vs_random["ci95_high"] < 0.0:
        verdict = "PARTIAL"
    else:
        verdict = "INCONCLUSIVE"

    report = {
        "artifact_path": str(art_path.relative_to(REPO_ROOT)),
        "artifact_sha256": sha,
        "n_train_datasets": len(train_dids),
        "n_dev_cal_datasets": len(dev_dids),
        "best_const_family_from_p_train": best_const_train,
        "oracle_const_family_on_p_dev_cal": oracle_const_dev,
        "tuned_tau_ood": best_tau_ood,
        "tuned_tau_gain": best_tau_gain,
        "tau_ood_grid_p_dev_cal": tau_ood_results,
        "tau_gain_grid_p_dev_cal": tau_gain_results,
        "p_dev_cal_mean_regret": {
            "spec_m2_raw": round(float(np.mean(dev_m2_regret)), 6),
            "spec_m2_ood_gated_default_fallback": round(float(np.mean(m2_gated_regret)), 6),
            "default_hist_gbdt": round(float(np.mean(dev_def_regret)), 6),
            "uniform_random_family": round(float(np.mean(dev_rand_regret)), 6),
            "best_const_from_p_train": round(float(np.mean(dev_const_tr_regret)), 6),
            "oracle_best_const_on_p_dev_cal": round(dev_mean_regret_per_fam[oracle_const_dev], 6),
            "per_family_mean_regret_p_dev_cal": {k: round(v, 6) for k, v in dev_mean_regret_per_fam.items()},
        },
        "paired_regret_delta_ci95_m2_minus_baseline": {
            "raw_vs_default_hist_gbdt": ci_raw_vs_default,
            "raw_vs_uniform_random": ci_raw_vs_random,
            "raw_vs_best_const_p_train": ci_raw_vs_const_tr,
            "ood_gated_vs_default_hist_gbdt": ci_gated_vs_default,
            "ood_gated_vs_uniform_random": ci_gated_vs_random,
        },
        "sklearn_json_parity_family_models": parity_by_family,
        "sklearn_json_parity_expected_gain": gain_parity,
        "verdict": verdict,
        "verdict_note": "Strictly honest comparison on P-DEV-CAL (negative delta CI95_high < 0 required for PASS over default hist_gbdt and random).",
    }
    return artifact, report


# ---------------------------------------------------------------------------
# SPEC-M3: Quality / VOI Calibration Specialist (non-forcing)
# ---------------------------------------------------------------------------

def _voi_feature_vec(row: dict[str, Any]) -> list[float]:
    fp = [float(v) for v in row["descriptor_64d"]]
    nr = float(row["eval_n_rows"])
    nc = float(row["eval_n_cols"])
    is_cls = 1.0 if row["task"] == "classification" else 0.0
    cat_frac = min(1.0, float(row["categorical_count"]) / max(1.0, nc))
    return fp + [
        math.log1p(nr),
        math.log1p(nc),
        nr / max(1.0, nc),
        is_cls,
        float(row["family_code"]),
        float(row["missing_fraction"]),
        cat_frac,
        float(row["duplicate_row_fraction"]),
    ]


def _fit_platt(raw_probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p_clip = np.clip(raw_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(p_clip / (1.0 - p_clip))
    y_f = y.astype(np.float64)

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * logits + b, -40.0, 40.0)
        # Stable BCE + mild shrinkage toward identity (1, 0) to prevent small-n divergence.
        bce = np.mean(np.logaddexp(0.0, z) - y_f * z)
        reg = 0.01 * ((a - 1.0) ** 2 + b * b)
        return float(bce + reg)

    res = minimize(_loss, x0=np.array([1.0, 0.0], dtype=np.float64), method="BFGS")
    a = float(max(0.05, min(10.0, res.x[0])))
    b = float(max(-10.0, min(10.0, res.x[1])))
    return a, b


def _apply_platt(raw_probs: np.ndarray, a: float, b: float) -> np.ndarray:
    p_clip = np.clip(raw_probs, 0.01, 0.99)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(a * logits + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_spec_m3(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tr_cand = [r for r in train_rows if r["family"] != DEFAULT_FAMILY]
    dv_cand = [r for r in dev_rows if r["family"] != DEFAULT_FAMILY]

    X_tr = np.asarray([_voi_feature_vec(r) for r in tr_cand], dtype=np.float64)
    y_tr = np.asarray([1 if r["beats_default_by_delta_min"] else 0 for r in tr_cand], dtype=np.int64)
    X_dv = np.asarray([_voi_feature_vec(r) for r in dv_cand], dtype=np.float64)
    y_dv = np.asarray([1 if r["beats_default_by_delta_min"] else 0 for r in dv_cand], dtype=np.int64)
    dv_groups = [str(r["generating_family_id"]) for r in dv_cand]

    const_base_rate = float(min(0.99, max(0.01, float(np.mean(y_tr)))))

    clf = GradientBoostingClassifier(
        n_estimators=40,
        max_depth=2,
        learning_rate=0.05,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)
    mj = sklearn_to_native_tree_json(clf, X_tr.shape[1])
    parity = verify_tree_parity(clf, mj, X_dv, is_classifier=True, tol=1e-9)

    dv_raw_probs = np.asarray(eval_tree_ensemble_f64(mj, X_dv.tolist()), dtype=np.float64)
    platt_a, platt_b = _fit_platt(dv_raw_probs, y_dv)
    dv_platt_insample = _apply_platt(dv_raw_probs, platt_a, platt_b)

    # Honest GroupKFold OOF Platt calibration inside P-DEV-CAL (prevents 2-param optimism).
    n_unique_groups = len(set(dv_groups))
    n_splits = min(5, max(2, n_unique_groups))
    dv_platt_oof = np.empty_like(dv_raw_probs)
    gkf = GroupKFold(n_splits=n_splits)
    for fit_idx, val_idx in gkf.split(X_dv, y_dv, groups=dv_groups):
        a_f, b_f = _fit_platt(dv_raw_probs[fit_idx], y_dv[fit_idx])
        dv_platt_oof[val_idx] = _apply_platt(dv_raw_probs[val_idx], a_f, b_f)

    ci_raw = paired_brier_delta_bootstrap_ci95(
        dv_raw_probs.tolist(), const_base_rate, y_dv.tolist(), group_ids=dv_groups, n_boot=2000, seed=42
    )
    ci_platt_insample = paired_brier_delta_bootstrap_ci95(
        dv_platt_insample.tolist(), const_base_rate, y_dv.tolist(), group_ids=dv_groups, n_boot=2000, seed=42
    )
    ci_platt_oof = paired_brier_delta_bootstrap_ci95(
        dv_platt_oof.tolist(), const_base_rate, y_dv.tolist(), group_ids=dv_groups, n_boot=2000, seed=42
    )

    # Strict non-forcing calibration gate: BOTH raw and GroupKFold-OOF Platt CI95 upper must be < 0.0.
    if ci_platt_oof["ci95_high"] < 0.0 and ci_raw["ci95_high"] < 0.0:
        cal_status = CALIBRATED_STATUS
        verdict = "PASS"
    else:
        cal_status = UNCALIBRATED_STATUS
        verdict = UNCALIBRATED_STATUS

    artifact = {
        "schema_version": "amde.v8.spec_m3.artifact.v1",
        "model_id": "SPEC-M3",
        "serialization": "canonical_json_no_pickle",
        "trained_on_partition": "P-TRAIN",
        "calibrated_on_partition": "P-DEV-CAL",
        "n_train_rows": len(tr_cand),
        "n_dev_cal_rows": len(dv_cand),
        "n_dev_cal_clusters": n_unique_groups,
        "feature_dim": int(X_tr.shape[1]),
        "feature_names": (
            [f"fp_{i}" for i in range(DESCRIPTOR_DIM)]
            + [
                "log1p_rows",
                "log1p_cols",
                "rows_to_cols",
                "is_classification",
                "family_code",
                "missing_fraction",
                "categorical_fraction",
                "duplicate_row_fraction",
            ]
        ),
        "delta_min_beats_default": 0.005,
        "default_family": DEFAULT_FAMILY,
        "const_base_rate": round(const_base_rate, 6),
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "brier_delta_ci95_upper": round(float(ci_platt_oof["ci95_high"]), 6),
        "brier_delta_ci95_upper_raw": round(float(ci_raw["ci95_high"]), 6),
        "calibration_status": cal_status,
        "voi_tree_model_json": mj,
        "params_calibrated": cal_status == CALIBRATED_STATUS,
    }
    art_path = artifact_dir / "spec_m3.json"
    sha = _write_json_artifact(art_path, artifact)
    report = {
        "artifact_path": str(art_path.relative_to(REPO_ROOT)),
        "artifact_sha256": sha,
        "n_train_rows": len(tr_cand),
        "n_dev_cal_rows": len(dv_cand),
        "n_dev_cal_clusters": n_unique_groups,
        "p_train_base_rate": round(const_base_rate, 6),
        "p_dev_cal_base_rate": round(float(np.mean(y_dv)), 6),
        "platt_params_full_dev_cal": {"a": round(platt_a, 6), "b": round(platt_b, 6)},
        "paired_brier_delta_vs_p_train_const": {
            "raw_tree_json": {k: round(float(v), 6) for k, v in ci_raw.items()},
            "platt_insample_dev_cal": {k: round(float(v), 6) for k, v in ci_platt_insample.items()},
            "platt_groupkfold_oof_dev_cal": {k: round(float(v), 6) for k, v in ci_platt_oof.items()},
        },
        "calibration_status": cal_status,
        "sklearn_json_parity": parity,
        "verdict": verdict,
        "verdict_note": "Strictly retains INSUFFICIENT_EVIDENCE_UNCALIBRATED whenever paired Brier delta CI95 upper >= 0.0.",
    }
    return artifact, report


# ---------------------------------------------------------------------------
# SPEC-M4: Resource & Execution Forecast Specialist (single-host honest)
# ---------------------------------------------------------------------------

def _hw_vec(trace: dict[str, Any]) -> list[float]:
    return WorkloadHardwareFeatures(
        n_rows=int(trace["n_rows"]),
        n_cols=int(trace["n_cols"]),
        n_classes=int(trace["n_classes"]),
        model_family_code=int(trace["family_code"]),
        cpu_threads=int(trace["cpu_threads"]),
        available_ram_mib=float(trace["available_ram_mib"]),
        is_neural=bool(trace["is_neural"]),
    ).to_vector()


def _conformal_quantile(nonneg_residuals: np.ndarray, alpha_cov: float) -> float:
    s = np.sort(nonneg_residuals)
    n = len(s)
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * alpha_cov)) - 1))
    return float(s[idx])


def _fit_spec_m4(
    traces: list[dict[str, Any]],
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tr_traces = [t for t in traces if t["partition"] == "P-TRAIN"]
    dv_traces = [t for t in traces if t["partition"] == "P-DEV-CAL"]

    distinct_hosts = sorted({str(t["host_profile_id"]) for t in traces})
    multi_host_qualified = len(distinct_hosts) >= 4

    X_tr = np.asarray([_hw_vec(t) for t in tr_traces], dtype=np.float64)
    y_tr_wall = np.log1p(np.asarray([max(0.0, float(t["wall_ms"])) for t in tr_traces], dtype=np.float64))
    y_tr_rss = np.log1p(np.asarray([max(0.0, float(t.get("rss_mib_live_after", t["rss_mib_after"]))) for t in tr_traces], dtype=np.float64))

    X_dv = np.asarray([_hw_vec(t) for t in dv_traces], dtype=np.float64)
    y_dv_wall = np.log1p(np.asarray([max(0.0, float(t["wall_ms"])) for t in dv_traces], dtype=np.float64))
    y_dv_rss = np.log1p(np.asarray([max(0.0, float(t.get("rss_mib_live_after", t["rss_mib_after"]))) for t in dv_traces], dtype=np.float64))
    dv_groups = [str(t["generating_family_id"]) for t in dv_traces]

    wall_reg = GradientBoostingRegressor(
        n_estimators=60, max_depth=3, learning_rate=0.06, min_samples_leaf=3, random_state=42
    )
    rss_reg = GradientBoostingRegressor(
        n_estimators=60, max_depth=3, learning_rate=0.06, min_samples_leaf=3, random_state=42
    )
    wall_reg.fit(X_tr, y_tr_wall)
    rss_reg.fit(X_tr, y_tr_rss)

    wall_mj = sklearn_to_native_tree_json(wall_reg, X_tr.shape[1])
    rss_mj = sklearn_to_native_tree_json(rss_reg, X_tr.shape[1])
    wall_parity = verify_tree_parity(wall_reg, wall_mj, X_dv, is_classifier=False, tol=1e-9)
    rss_parity = verify_tree_parity(rss_reg, rss_mj, X_dv, is_classifier=False, tol=1e-9)

    pred_dv_wall = np.asarray(eval_tree_ensemble_f64(wall_mj, X_dv.tolist()), dtype=np.float64)
    pred_dv_rss = np.asarray(eval_tree_ensemble_f64(rss_mj, X_dv.tolist()), dtype=np.float64)

    res_wall = np.maximum(0.0, y_dv_wall - pred_dv_wall)
    res_rss = np.maximum(0.0, y_dv_rss - pred_dv_rss)
    q90_wall = _conformal_quantile(res_wall, 0.90)
    q95_rss = _conformal_quantile(res_rss, 0.95)

    cov_wall_p90_full = float(np.mean(y_dv_wall <= pred_dv_wall + q90_wall))
    cov_rss_p95_full = float(np.mean(y_dv_rss <= pred_dv_rss + q95_rss))

    # GroupKFold OOF conformal coverage on P-DEV-CAL (honest non-in-sample check).
    n_splits = min(5, max(2, len(set(dv_groups))))
    gkf = GroupKFold(n_splits=n_splits)
    oof_hit_wall: list[float] = []
    oof_hit_rss: list[float] = []
    for fit_idx, val_idx in gkf.split(X_dv, y_dv_wall, groups=dv_groups):
        qw = _conformal_quantile(res_wall[fit_idx], 0.90)
        qr = _conformal_quantile(res_rss[fit_idx], 0.95)
        oof_hit_wall.extend((y_dv_wall[val_idx] <= pred_dv_wall[val_idx] + qw).astype(float).tolist())
        oof_hit_rss.extend((y_dv_rss[val_idx] <= pred_dv_rss[val_idx] + qr).astype(float).tolist())

    cov_wall_p90_oof = float(np.mean(oof_hit_wall))
    cov_rss_p95_oof = float(np.mean(oof_hit_rss))
    wall_mae_log1p = float(np.mean(np.abs(y_dv_wall - pred_dv_wall)))
    rss_mae_log1p = float(np.mean(np.abs(y_dv_rss - pred_dv_rss)))

    artifact = {
        "schema_version": "amde.v8.spec_m4.artifact.v1",
        "model_id": "SPEC-M4",
        "serialization": "canonical_json_no_pickle",
        "trained_on_partition": "P-TRAIN",
        "calibrated_on_partition": "P-DEV-CAL",
        "n_train_traces": len(tr_traces),
        "n_dev_cal_traces": len(dv_traces),
        "feature_dim": int(X_tr.shape[1]),
        "wall_log1p_tree_model_json": wall_mj,
        "rss_log1p_tree_model_json": rss_mj,
        "conformal_q90_wall_log1p": round(q90_wall, 6),
        "conformal_q95_rss_log1p": round(q95_rss, 6),
        "empirical_coverage_wall_p90": round(cov_wall_p90_full, 4),
        "empirical_coverage_rss_p95": round(cov_rss_p95_full, 4),
        "oof_empirical_coverage_wall_p90": round(cov_wall_p90_oof, 4),
        "oof_empirical_coverage_rss_p95": round(cov_rss_p95_oof, 4),
        "distinct_host_profiles": len(distinct_hosts),
        "host_profile_ids": distinct_hosts,
        "multi_host_qualified": multi_host_qualified,
        "status": "QUALIFIED" if multi_host_qualified else "PARTIAL_SINGLE_HOST_ONLY",
        "note": "rss_mib_after is monotonic process HWM RSS (conservative upper bound); tracemalloc_peak_mib logged separately in DATA-004.",
    }
    art_path = artifact_dir / "spec_m4.json"
    sha = _write_json_artifact(art_path, artifact)

    # Smoke check specialist loader.
    spec = ResourceExecSpecialist.from_json_file(art_path)
    assert spec.multi_host_qualified is multi_host_qualified

    report = {
        "artifact_path": str(art_path.relative_to(REPO_ROOT)),
        "artifact_sha256": sha,
        "n_train_traces": len(tr_traces),
        "n_dev_cal_traces": len(dv_traces),
        "distinct_host_profiles": len(distinct_hosts),
        "multi_host_qualified": multi_host_qualified,
        "wall_log1p_mae_p_dev_cal": round(wall_mae_log1p, 6),
        "rss_log1p_mae_p_dev_cal": round(rss_mae_log1p, 6),
        "conformal_q90_wall_log1p": round(q90_wall, 6),
        "conformal_q95_rss_log1p": round(q95_rss, 6),
        "empirical_coverage_wall_p90_dev_cal": round(cov_wall_p90_full, 4),
        "empirical_coverage_rss_p95_dev_cal": round(cov_rss_p95_full, 4),
        "oof_empirical_coverage_wall_p90_dev_cal": round(cov_wall_p90_oof, 4),
        "oof_empirical_coverage_rss_p95_dev_cal": round(cov_rss_p95_oof, 4),
        "sklearn_json_parity_wall": wall_parity,
        "sklearn_json_parity_rss": rss_parity,
        "verdict": "PARTIAL" if not multi_host_qualified else "PASS",
        "verdict_note": "Single-host WSL2 evaluation only (distinct_host_profiles=1); multi_host_qualified remains strictly False until >=4 distinct OS/hardware profiles are collected.",
    }
    return artifact, report


# ---------------------------------------------------------------------------
# MODEL-008 (SPEC-M5) Level-A discovery benchmark (>= 6 deterministic workloads)
# ---------------------------------------------------------------------------

def _run_model008_level_a() -> dict[str, Any]:
    seeds = (1, 2, 3, 4, 5)
    sr_specs = [
        {
            "workload_id": "sr_1_sin_sqrt_add",
            "fn": lambda x: math.sin(x[0]) + math.sqrt(abs(x[1])),
            "n_vars": 3,
            "control_mismatch": False,
            "elites": [
                (SymExpr("add", left=SymExpr("sin", left=SymExpr("var", 0)), right=SymExpr("sqrt_abs", left=SymExpr("var", 1))), 0.99),
                (SymExpr("add", left=SymExpr("sin", left=SymExpr("var", 2)), right=SymExpr("sqrt_abs", left=SymExpr("var", 0))), 0.95),
            ] * 4,
        },
        {
            "workload_id": "sr_2_cos_log1p_add",
            "fn": lambda x: math.cos(x[0]) + math.log1p(abs(x[1])),
            "n_vars": 3,
            "control_mismatch": False,
            "elites": [
                (SymExpr("add", left=SymExpr("cos", left=SymExpr("var", 1)), right=SymExpr("log1p_abs", left=SymExpr("var", 2))), 0.98),
                (SymExpr("add", left=SymExpr("cos", left=SymExpr("var", 2)), right=SymExpr("log1p_abs", left=SymExpr("var", 0))), 0.94),
            ] * 4,
        },
        {
            "workload_id": "sr_3_mul_sin",
            "fn": lambda x: x[0] * math.sin(x[1]),
            "n_vars": 3,
            "control_mismatch": False,
            "elites": [
                (SymExpr("mul", left=SymExpr("var", 1), right=SymExpr("sin", left=SymExpr("var", 2))), 0.99),
                (SymExpr("mul", left=SymExpr("var", 2), right=SymExpr("sin", left=SymExpr("var", 0))), 0.96),
            ] * 4,
        },
        {
            "workload_id": "sr_4_mismatch_control",
            "fn": lambda x: math.sqrt(abs(x[0])) - math.cos(x[1]),
            "n_vars": 3,
            "control_mismatch": True,
            # Deliberately mismatched operator priors (trained on mul + log1p_abs).
            "elites": [
                (SymExpr("mul", left=SymExpr("log1p_abs", left=SymExpr("var", 0)), right=SymExpr("var", 2)), 0.97),
            ] * 6,
        },
    ]

    sr_results: list[dict[str, Any]] = []
    for idx, spec in enumerate(sr_specs):
        rng = random.Random(200 + idx)
        nv = spec["n_vars"]
        fn = spec["fn"]
        X_tr = [[rng.uniform(-2.0, 2.0) for _ in range(nv)] for _ in range(45)]
        y_tr = [fn(r) for r in X_tr]
        X_te = [[rng.uniform(-2.0, 2.0) for _ in range(nv)] for _ in range(30)]
        y_te = [fn(r) for r in X_te]

        pcfg = SubtreePCFG().fit_from_scored_exprs(spec["elites"], n_vars=nv, top_quantile=1.0)
        u_rmses: list[float] = []
        g_rmses: list[float] = []
        u_ms: list[float] = []
        g_ms: list[float] = []
        wins = ties = losses = 0

        for s in seeds:
            t0 = time.perf_counter()
            ru = discover_symbolic_equation(X_tr, y_tr, X_te, y_te, candidates_n=80, max_depth=2, seed=s)
            u_ms.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            rg = discover_symbolic_equation(
                X_tr, y_tr, X_te, y_te, candidates_n=80, max_depth=2, seed=s, candidate_sampler=pcfg.sample
            )
            g_ms.append((time.perf_counter() - t1) * 1000.0)
            ur = float(ru["best"]["heldout_rmse"])
            gr = float(rg["best"]["heldout_rmse"])
            u_rmses.append(ur)
            g_rmses.append(gr)
            if gr < ur - 1e-6:
                wins += 1
            elif abs(gr - ur) <= 1e-6:
                ties += 1
            else:
                losses += 1

        sr_results.append({
            "workload_id": spec["workload_id"],
            "kind": "symbolic_regression",
            "control_mismatch": spec["control_mismatch"],
            "seeds": list(seeds),
            "unguided_rmse": _median_iqr(u_rmses),
            "guided_rmse": _median_iqr(g_rmses),
            "unguided_wall_ms": _median_iqr(u_ms),
            "guided_wall_ms": _median_iqr(g_ms),
            "guided_seed_wins_ties_losses": {"wins": wins, "ties": ties, "losses": losses},
            "guided_median_delta_rmse": round(statistics.median(g_rmses) - statistics.median(u_rmses), 6),
        })

    # IR-1 & IR-2 deterministic algorithm discovery workloads.
    ir_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="amde_m5_level_a_") as td:
        base_pool = _make_candidate_pool()
        trap = next(p for p in base_pool if p.name == "diverging_overflow_trap")
        non_traps = [p for p in base_pool if p.name != "diverging_overflow_trap"]
        adv_pool = [trap] + list(reversed(non_traps))

        for wid, pool, max_c, refuted in (
            ("ir_1_default_pool_cap6", base_pool, 6, ()),
            ("ir_2_adversarial_trap_first_cap8", adv_pool, 8, ("sign_momentum",)),
        ):
            t0 = time.perf_counter()
            eng_u = AlgorithmDiscoveryEngine(Path(td) / f"{wid}_u")
            rep_u = eng_u.discover(run_id=f"{wid}-u", max_candidates=max_c, candidate_pool=pool)
            ms_u = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            eng_g = AlgorithmDiscoveryEngine(Path(td) / f"{wid}_g")
            rep_g = eng_g.discover(
                run_id=f"{wid}-g",
                max_candidates=max_c,
                candidate_pool=pool,
                guided_ranker=lambda progs, _ref=refuted: rank_ir_candidates(progs, atlas_refuted=_ref),
            )
            ms_g = (time.perf_counter() - t1) * 1000.0

            u_best = rep_u.top_leaderboard[0]["heldout_log10"] if rep_u.top_leaderboard else None
            g_best = rep_g.top_leaderboard[0]["heldout_log10"] if rep_g.top_leaderboard else None
            ir_results.append({
                "workload_id": wid,
                "kind": "ir_algorithm_discovery",
                "max_candidates": max_c,
                "unguided": {
                    "candidates_succeeded": rep_u.candidates_succeeded,
                    "candidates_diverged_or_rejected": rep_u.candidates_diverged_or_rejected,
                    "best_heldout_log10_loss": u_best,
                    "best_candidate": rep_u.top_leaderboard[0]["name"] if rep_u.top_leaderboard else None,
                    "wall_ms": round(ms_u, 3),
                },
                "guided": {
                    "candidates_succeeded": rep_g.candidates_succeeded,
                    "candidates_diverged_or_rejected": rep_g.candidates_diverged_or_rejected,
                    "best_heldout_log10_loss": g_best,
                    "best_candidate": rep_g.top_leaderboard[0]["name"] if rep_g.top_leaderboard else None,
                    "wall_ms": round(ms_g, 3),
                },
            })

    matched_sr = [r for r in sr_results if not r["control_mismatch"]]
    matched_improved_or_tied = sum(1 for r in matched_sr if r["guided_median_delta_rmse"] <= 0.0)
    ir_safe = all(r["guided"]["candidates_diverged_or_rejected"] == 0 for r in ir_results)
    verdict = "PASS" if (matched_improved_or_tied >= 2 and ir_safe) else "PARTIAL"
    return {
        "workloads_total": len(sr_results) + len(ir_results),
        "symbolic_regression_workloads": sr_results,
        "ir_discovery_workloads": ir_results,
        "matched_sr_improved_or_tied_count": matched_improved_or_tied,
        "matched_sr_total": len(matched_sr),
        "ir_guided_zero_divergences": ir_safe,
        "advisory_only": True,
        "can_certify": False,
        "verdict": verdict,
        "verdict_note": "Includes 3 matched-family SR workloads, 1 deliberate mismatched-operator control (sr_4_mismatch_control), and 2 IR workloads (including diverging_overflow_trap placed first).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WP-009 train SPEC-M1..M4 + MODEL-008 Level-A eval")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    args = parser.parse_args()

    reset_native_kernels_cache()
    active_backend = backend_used()

    p_train_path = args.data_dir / "data_003_p_train.jsonl"
    p_dev_path = args.data_dir / "data_003_p_dev_cal.jsonl"
    traces_path = args.data_dir / "data_004_resource_traces.jsonl"

    train_rows = _load_jsonl(p_train_path)
    dev_rows = _load_jsonl(p_dev_path)
    traces = _load_jsonl(traces_path)

    # Double-check partition purity before any fitting.
    assert all(r["partition"] == "P-TRAIN" for r in train_rows)
    assert all(r["partition"] == "P-DEV-CAL" for r in dev_rows)
    tr_ids = {r["dataset_id"] for r in train_rows}
    dv_ids = {r["dataset_id"] for r in dev_rows}
    tr_fams = {r["generating_family_id"] for r in train_rows}
    dv_fams = {r["generating_family_id"] for r in dev_rows}
    assert not (tr_ids & dv_ids), "ID overlap between P-TRAIN and P-DEV-CAL"
    assert not (tr_fams & dv_fams), "Family overlap between P-TRAIN and P-DEV-CAL"

    train_ds = _group_by_dataset(train_rows)
    dev_ds = _group_by_dataset(dev_rows)

    print(
        f"WP-009 start | backend={active_backend} | P-TRAIN={len(train_ds)} ds ({len(train_rows)} rows) | "
        f"P-DEV-CAL={len(dev_ds)} ds ({len(dev_rows)} rows)",
        flush=True,
    )
    t0 = time.perf_counter()

    _, mean_64, std_64, r_m1 = _fit_spec_m1(train_ds, dev_ds, args.artifact_dir)
    print(f"  SPEC-M1 done: verdict={r_m1['verdict']} parity={r_m1['sklearn_json_parity']['max_abs_diff_vs_sklearn_f32_aligned']:.2e}", flush=True)

    _, r_m2 = _fit_spec_m2(train_ds, dev_ds, mean_64, std_64, args.artifact_dir)
    print(
        f"  SPEC-M2 done: verdict={r_m2['verdict']} raw={r_m2['p_dev_cal_mean_regret']['spec_m2_raw']:.4f} "
        f"def={r_m2['p_dev_cal_mean_regret']['default_hist_gbdt']:.4f} "
        f"rand={r_m2['p_dev_cal_mean_regret']['uniform_random_family']:.4f}",
        flush=True,
    )

    _, r_m3 = _fit_spec_m3(train_rows, dev_rows, args.artifact_dir)
    print(
        f"  SPEC-M3 done: status={r_m3['calibration_status']} "
        f"oof_ci95_hi={r_m3['paired_brier_delta_vs_p_train_const']['platt_groupkfold_oof_dev_cal']['ci95_high']:.5f}",
        flush=True,
    )

    _, r_m4 = _fit_spec_m4(traces, args.artifact_dir)
    print(
        f"  SPEC-M4 done: verdict={r_m4['verdict']} multi_host={r_m4['multi_host_qualified']} "
        f"wall_cov90_oof={r_m4['oof_empirical_coverage_wall_p90_dev_cal']:.3f} "
        f"rss_cov95_oof={r_m4['oof_empirical_coverage_rss_p95_dev_cal']:.3f}",
        flush=True,
    )

    r_m5 = _run_model008_level_a()
    print(f"  SPEC-M5 (MODEL-008) done: verdict={r_m5['verdict']} workloads={r_m5['workloads_total']}", flush=True)

    report = {
        "schema_version": "amde.v8.anmc_level_a_meta.v1",
        "work_package_id": "WP-009",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "native_kernel_backend": active_backend,
        "serialization_policy": "canonical_json_zero_pickle",
        "holdout_accessed": False,
        "input_data_sha256": {
            "data_003_p_train": _sha256_file(p_train_path),
            "data_003_p_dev_cal": _sha256_file(p_dev_path),
            "data_004_resource_traces": _sha256_file(traces_path),
        },
        "specialists": {
            "SPEC-M1": r_m1,
            "SPEC-M2": r_m2,
            "SPEC-M3": r_m3,
            "SPEC-M4": r_m4,
            "SPEC-M5_MODEL-008": r_m5,
        },
        "verdict_summary": {
            "SPEC-M1": r_m1["verdict"],
            "SPEC-M2": r_m2["verdict"],
            "SPEC-M3": r_m3["verdict"],
            "SPEC-M4": r_m4["verdict"],
            "SPEC-M5_MODEL-008": r_m5["verdict"],
        },
        "limitations": [
            "P-HOLDOUT-LOCKED was never fetched, loaded, inspected, or evaluated (Level-A dev/cal only).",
            "DATA-004 / SPEC-M4 traces come from a single WSL2 host (distinct_host_profiles=1, multi_host_qualified=False).",
            "SPEC-M1 leakage tree uses heuristic_proxy_target scenarios pending real-world leakage incident labels.",
            "LightGBM unavailable in local env (missing libgomp.so.1); meta-dataset uses 5 consistent sklearn families.",
            "No pickle/joblib binaries produced; all model artifacts are canonical JSON validated against AMDE native evaluator.",
        ],
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WP-009 DONE in {report['total_wall_s']:.2f}s | report={args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
