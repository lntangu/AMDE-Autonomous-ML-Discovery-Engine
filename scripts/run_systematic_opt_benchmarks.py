#!/usr/bin/env python3
"""Controlled interleaved benchmark runner for AMDE V8 systematic optimization campaign.

Run with single-threaded BLAS for repeatable latency & tail measurements:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
        python3 scripts/run_systematic_opt_benchmarks.py
"""

from __future__ import annotations

import builtins
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_diabetes, make_friedman1, make_friedman2, make_friedman3
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split

from amde_v8.algorithm_ecosystem import _caruana_regression_weights
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.distributed import (
    GENESIS_HASH,
    LocalCasObjectStore,
    LocalPartitionedWalLog,
    WorkerResultArtifact,
)
from amde_v8.modalities.audio import extract_audio_features
from amde_v8.modalities.cross_modal import evaluate_modality_dropout
from amde_v8.modalities.spatial_3d import extract_point_cloud_features, regress_point_clouds
from amde_v8.modalities.spatiotemporal_4d import (
    classify_spatiotemporal_4d,
    extract_4d_spatiotemporal_features,
    forecast_4d_energy_causal,
    regress_spatiotemporal_4d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "evidence"


def _stats(samples_ms: list[float], seed: int = 42, n_boot: int = 2000) -> dict[str, Any]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    q25, q50, q75, q95 = np.percentile(arr, [25, 50, 75, 95])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    ci_lo, ci_hi = np.percentile(meds, [2.5, 97.5])
    return {
        "trials": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "p95": round(float(q95), 4),
        "max": round(float(np.max(arr)), 4),
        "median_ci95_boot": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
    }


def _interleave_bench(fn_a: Callable[[], Any], fn_b: Callable[[], Any], n_trials: int, n_warmup: int = 2) -> tuple[list[float], list[float]]:
    for _ in range(n_warmup):
        fn_a()
        fn_b()
    ta: list[float] = []
    tb: list[float] = []
    for i in range(n_trials):
        if i % 2 == 0:
            t0 = time.perf_counter()
            fn_a()
            ta.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            fn_b()
            tb.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            fn_b()
            tb.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            fn_a()
            ta.append((time.perf_counter() - t0) * 1000.0)
    return ta, tb


def _bench_audio() -> dict[str, Any]:
    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("forced pure-Python DFT baseline")
        return real_import(name, *args, **kwargs)

    out: dict[str, Any] = {}
    for n in (10000, 16000):
        samples = [
            math.sin(2.0 * math.pi * 440.0 * i / 16000.0)
            + 0.3 * math.sin(2.0 * math.pi * 1200.0 * i / 16000.0)
            for i in range(n)
        ]

        def run_py(s: list[float] = samples) -> list[float]:
            builtins.__import__ = _block_numpy
            try:
                return extract_audio_features(s, 16000)
            finally:
                builtins.__import__ = real_import

        def run_rfft(s: list[float] = samples) -> list[float]:
            return extract_audio_features(s, 16000)

        ref_py = run_py()
        ref_rfft = run_rfft()
        max_abs_diff = max(abs(a - b) for a, b in zip(ref_py, ref_rfft, strict=True))
        assert max_abs_diff < 1e-12, f"Audio parity violated: {max_abs_diff}"
        t_py, t_rfft = _interleave_bench(run_py, run_rfft, n_trials=10, n_warmup=2)
        s_py, s_rf = _stats(t_py), _stats(t_rfft)
        out[f"audio_{n}"] = {
            "pure_python_dft_ms": s_py,
            "lazy_numpy_rfft_ms": s_rf,
            "speedup_median_x": round(s_py["median"] / max(1e-9, s_rf["median"]), 2),
            "max_abs_parity_diff": float(f"{max_abs_diff:.3e}"),
        }
    return out


def _make_art(task_id: str, part: str, seq: int, head: str, dig: str) -> WorkerResultArtifact:
    return WorkerResultArtifact(
        task_id=task_id,
        worker_id="bench",
        partition_id=part,
        attempt=1,
        parent_head_seq=seq,
        parent_head_sha256=head,
        input_payload_sha256=dig,
        result_artifact_sha256=dig,
        status="OK",
        metrics={},
        elapsed_ms=0.1,
        created_at="2026-12-27T00:00:00Z",
    )


def _bench_distributed() -> dict[str, Any]:
    results: dict[str, Any] = {}
    for n_items, n_trials in ((200, 5), (1000, 3)):
        t_single: list[float] = []
        t_batch: list[float] = []
        for trial in range(n_trials):
            with tempfile.TemporaryDirectory(prefix="amde_dist_bench_") as td:
                tp = Path(td)
                cas_s = LocalCasObjectStore(tp / "cas_s")
                dig_s = cas_s.put_bytes(b'{"bench":1}')
                wal_s = LocalPartitionedWalLog(tp / "wal_s")
                t0 = time.perf_counter()
                seen_s: set[str] = set()
                for i in range(n_items):
                    wal_s.commit_worker_result(
                        _make_art(f"s{trial}_{i}", f"p{i % 4}", 0, GENESIS_HASH, dig_s),
                        object_store=cas_s,
                        seen_task_ids=seen_s,
                        allow_stale_parent=True,
                    )
                t_single.append((time.perf_counter() - t0) * 1000.0)
                vs = wal_s.verify_all()
                assert vs["ok"] and vs["dedup_watermark"]["msg"] == "SYNCED"

                cas_b = LocalCasObjectStore(tp / "cas_b")
                dig_b = cas_b.put_bytes(b'{"bench":1}')
                wal_b = LocalPartitionedWalLog(tp / "wal_b")
                arts = [_make_art(f"b{trial}_{i}", f"p{i % 4}", 0, GENESIS_HASH, dig_b) for i in range(n_items)]
                t0 = time.perf_counter()
                seen_b: set[str] = set()
                out_b = wal_b.commit_worker_results_batch(
                    arts,
                    object_store=cas_b,
                    seen_task_ids=seen_b,
                    allow_stale_parent=True,
                )
                t_batch.append((time.perf_counter() - t0) * 1000.0)
                assert all(o["status"] == "COMMITTED" for o in out_b)
                vb = wal_b.verify_all()
                assert vb["ok"] and vb["dedup_watermark"]["msg"] == "SYNCED"
        s_one, s_bat = _stats(t_single), _stats(t_batch)
        results[f"distributed_{n_items}_commits"] = {
            "single_commit_ms": s_one,
            "batch_commit_ms": s_bat,
            "single_ms_per_commit": round(s_one["median"] / n_items, 4),
            "batch_ms_per_commit": round(s_bat["median"] / n_items, 4),
            "speedup_median_x": round(s_one["median"] / max(1e-9, s_bat["median"]), 2),
            "durability_note": "Both keep SQLite synchronous=FULL, SHA-256 event chain, CAS verification, and SYNCED dedup watermark.",
        }
    return results


def _bench_caruana_micro() -> dict[str, Any]:
    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("forced pure-Python Caruana baseline")
        return real_import(name, *args, **kwargs)

    rng = np.random.default_rng(42)
    n, k = 5000, 8
    y = rng.normal(0.0, 1.0, n)
    oof = {f"m{i}": (y + rng.normal(0.0, 0.3 + 0.1 * i, n)).tolist() for i in range(k)}
    y_list = y.tolist()

    def run_py() -> dict[str, float]:
        builtins.__import__ = _block_numpy
        try:
            return _caruana_regression_weights(oof, y_list, max_steps=50, mode="greedy", early_stop=True)
        finally:
            builtins.__import__ = real_import

    def run_vec() -> dict[str, float]:
        return _caruana_regression_weights(oof, y_list, max_steps=50, mode="greedy", early_stop=True)

    def run_simplex() -> dict[str, float]:
        return _caruana_regression_weights(oof, y_list, max_steps=50, mode="simplex")

    wp = run_py()
    wv = run_vec()
    diff = max(abs(wp[m] - wv[m]) for m in wp)
    assert diff < 1e-12, f"Caruana parity violated: {diff}"

    t_py, t_vec = _interleave_bench(run_py, run_vec, n_trials=10, n_warmup=2)
    _, t_sim = _interleave_bench(run_vec, run_simplex, n_trials=10, n_warmup=2)
    sp, sv, ss = _stats(t_py), _stats(t_vec), _stats(t_sim)
    return {
        "matrix_shape": [n, k],
        "max_steps": 50,
        "pure_python_ms": sp,
        "vectorized_greedy_ms": sv,
        "fista_simplex_ms": ss,
        "speedup_vec_vs_py_x": round(sp["median"] / max(1e-9, sv["median"]), 2),
        "max_abs_parity_diff": float(f"{diff:.3e}"),
    }


def _build_regression_corpora() -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    X_dia, y_dia = load_diabetes(return_X_y=True)
    X_f1, y_f1 = make_friedman1(n_samples=600, n_features=12, noise=1.0, random_state=10)
    X_f2, y_f2 = make_friedman2(n_samples=600, noise=10.0, random_state=11)
    X_f3, y_f3 = make_friedman3(n_samples=600, noise=0.05, random_state=12)

    rng = np.random.default_rng(13)
    # Correlated sparse linear + nonlinear interaction
    Z = rng.normal(size=(500, 12))
    Z[:, 1] = 0.9 * Z[:, 0] + 0.1 * rng.normal(size=500)
    Z[:, 2] = 0.85 * Z[:, 0] - 0.15 * rng.normal(size=500)
    y_col = 2.5 * Z[:, 0] - 1.2 * Z[:, 3] + 0.8 * Z[:, 4] * Z[:, 5] + rng.normal(0.0, 0.5, size=500)

    # Heteroscedastic heavy-tail regime
    Xh = rng.normal(size=(500, 8))
    noise_h = rng.standard_t(df=4, size=500) * (0.2 + np.abs(Xh[:, 0]))
    yh = 3.0 * np.sin(Xh[:, 0]) + 1.5 * Xh[:, 1] ** 2 - 0.7 * Xh[:, 2] + noise_h

    # Piecewise step + smooth blend regime
    Xp = rng.uniform(-3.0, 3.0, size=(500, 8))
    yp = 2.0 * Xp[:, 0] + 3.0 * (Xp[:, 1] > 0.5).astype(float) - 1.5 * np.cos(Xp[:, 2]) + rng.normal(0.0, 0.4, size=500)

    return [
        ("sklearn_diabetes_efron2004", "real_stdlib", X_dia, y_dia),
        ("friedman1_n600", "synthetic_stress", X_f1, y_f1),
        ("friedman2_n600", "synthetic_stress", X_f2, y_f2),
        ("friedman3_n600", "synthetic_stress", X_f3, y_f3),
        ("collinear_interaction_n500", "synthetic_stress", Z, y_col),
        ("heteroscedastic_t4_n500", "synthetic_stress", Xh, yh),
        ("piecewise_smooth_n500", "synthetic_stress", Xp, yp),
    ]


def _bench_regression_comparison() -> dict[str, Any]:
    corpora = _build_regression_corpora()
    strategies = ("best_single", "greedy_early", "greedy_50", "simplex_fista")
    per_dataset: list[dict[str, Any]] = []
    cluster_means: dict[str, list[float]] = {s: [] for s in strategies}

    for name, origin, X, y in corpora:
        seed_rmses: dict[str, list[float]] = {s: [] for s in strategies}
        for seed in (0, 1, 2, 3, 4):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
            models = {
                "ridge": Ridge(alpha=1.0),
                "enet": ElasticNet(alpha=0.01, random_state=seed, max_iter=5000),
                "rf": RandomForestRegressor(n_estimators=80, random_state=seed, n_jobs=1),
                "et": ExtraTreesRegressor(n_estimators=80, random_state=seed, n_jobs=1),
                "gbr": GradientBoostingRegressor(random_state=seed),
                "hgb": HistGradientBoostingRegressor(random_state=seed),
            }
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            oof = {m: np.zeros(len(ytr), dtype=np.float64) for m in models}
            te_preds: dict[str, np.ndarray] = {}
            for m, est in models.items():
                for ti, vi in kf.split(Xtr):
                    oof[m][vi] = clone(est).fit(Xtr[ti], ytr[ti]).predict(Xtr[vi])
                te_preds[m] = clone(est).fit(Xtr, ytr).predict(Xte)
            oof_l = {m: oof[m].tolist() for m in models}
            ytr_l = ytr.tolist()

            best_m = min(models, key=lambda m: math.sqrt(float(mean_squared_error(ytr, oof[m]))))
            weights_map = {
                "best_single": {m: (1.0 if m == best_m else 0.0) for m in models},
                "greedy_early": _caruana_regression_weights(oof_l, ytr_l, max_steps=20, mode="greedy", early_stop=True),
                "greedy_50": _caruana_regression_weights(oof_l, ytr_l, max_steps=50, mode="greedy", early_stop=False),
                "simplex_fista": _caruana_regression_weights(oof_l, ytr_l, max_steps=50, mode="simplex"),
            }
            for s, w in weights_map.items():
                pred = sum(w[m] * te_preds[m] for m in models)
                seed_rmses[s].append(math.sqrt(float(mean_squared_error(yte, pred))))

        summary = {}
        for s in strategies:
            mu = float(np.mean(seed_rmses[s]))
            cluster_means[s].append(mu)
            summary[s] = {
                "rmse_mean": round(mu, 5),
                "rmse_std": round(float(np.std(seed_rmses[s])), 5),
            }
        per_dataset.append({"name": name, "origin": origin, "n_rows": int(X.shape[0]), "n_features": int(X.shape[1]), "summary": summary})

    # Exact paired sign-flip test (clustered by dataset, n=7 -> underpowered for Holm m=5 alpha=0.05!)
    def _exact_sign_flip_p(diffs: list[float]) -> float:
        obs = abs(sum(diffs))
        cnt = 0
        total = 1 << len(diffs)
        for mask in range(total):
            s = sum(-d if (mask >> i) & 1 else d for i, d in enumerate(diffs))
            if abs(s) >= obs - 1e-12:
                cnt += 1
        return cnt / total

    diffs_simplex_vs_legacy = [
        cluster_means["simplex_fista"][i] - cluster_means["greedy_early"][i]
        for i in range(len(corpora))
    ]
    diffs_g50_vs_legacy = [
        cluster_means["greedy_50"][i] - cluster_means["greedy_early"][i]
        for i in range(len(corpora))
    ]
    wins_sim = sum(1 for d in diffs_simplex_vs_legacy if d < 0.0)
    wins_g50 = sum(1 for d in diffs_g50_vs_legacy if d < 0.0)

    # Historical reference summary from evidence/classic_regression_ensemble_eval_v2_ra.json
    hist_path = EVIDENCE_DIR / "classic_regression_ensemble_eval_v2_ra.json"
    hist_agg = json.loads(hist_path.read_text(encoding="utf-8")).get("aggregate", {}) if hist_path.exists() else {}

    return {
        "schema_version": "amde.v8.regression_comparison.v1",
        "seeds": [0, 1, 2, 3, 4],
        "statistical_unit": "dataset_cluster_mean_over_5_seeds",
        "n_clusters_total": len(corpora),
        "n_clusters_real": sum(1 for _, o, _, _ in corpora if o == "real_stdlib"),
        "n_clusters_synthetic": sum(1 for _, o, _, _ in corpora if o == "synthetic_stress"),
        "power_floor_note": "n=7 clusters (only 1 real dataset offline) < mandatory n>=12 real confirmatory floor; default remains greedy_early for backwards compatibility.",
        "verdict": "INCONCLUSIVE_UNDERPOWERED_FOR_DEFAULT_PROMOTION",
        "paired_vs_greedy_early": {
            "simplex_fista": {
                "wins": wins_sim,
                "n": len(corpora),
                "mean_rmse_delta": round(float(np.mean(diffs_simplex_vs_legacy)), 6),
                "exact_two_sided_sign_flip_p": round(_exact_sign_flip_p(diffs_simplex_vs_legacy), 5),
            },
            "greedy_50": {
                "wins": wins_g50,
                "n": len(corpora),
                "mean_rmse_delta": round(float(np.mean(diffs_g50_vs_legacy)), 6),
                "exact_two_sided_sign_flip_p": round(_exact_sign_flip_p(diffs_g50_vs_legacy), 5),
            },
        },
        "datasets": per_dataset,
        "historical_10x5_real_reference": hist_agg,
    }


def _synth_4d(t_len: int, d: int, h: int, w: int, base: float, slope: float, *, hotspot: bool = False) -> list[list[list[list[float]]]]:
    return [
        [
            [
                [
                    base + slope * t + 0.05 * z + 0.02 * y - 0.01 * x + (5.0 if hotspot and z == d // 2 and y == h // 2 and x == w // 2 else 0.0)
                    for x in range(w)
                ]
                for y in range(h)
            ]
            for z in range(d)
        ]
        for t in range(t_len)
    ]


def _bench_4d_and_modalities() -> tuple[dict[str, Any], dict[str, Any]]:
    v_bench = _synth_4d(12, 4, 4, 4, 1.0, 0.25, hotspot=True)
    t_4d: list[float] = []
    for _ in range(2):
        extract_4d_spatiotemporal_features(v_bench, spacing=(2.0, 1.0, 0.5))
    for _ in range(10):
        t0 = time.perf_counter()
        extract_4d_spatiotemporal_features(v_bench, spacing=(2.0, 1.0, 0.5))
        t_4d.append((time.perf_counter() - t0) * 1000.0)

    tr_v = [_synth_4d(6, 3, 3, 3, 1.0 + 0.05 * i, 0.5) for i in range(6)] + [
        _synth_4d(6, 3, 3, 3, 4.0 + 0.05 * i, -0.5, hotspot=True) for i in range(6)
    ]
    tr_y = [0] * 6 + [1] * 6
    te_v = [_synth_4d(6, 3, 3, 3, 1.1, 0.45), _synth_4d(6, 3, 3, 3, 4.2, -0.45, hotspot=True)]
    te_y = [0, 1]
    with tempfile.TemporaryDirectory(prefix="amde_4d_eval_") as td:
        cls_4d = classify_spatiotemporal_4d(tr_v, tr_y, te_v, test_labels=te_y, model="logreg", workspace_dir=Path(td) / "ws")

    tr_ry = [1.0 + 2.0 * i for i in range(10)]
    tr_rv = [_synth_4d(5, 2, 2, 2, y, 0.3) for y in tr_ry]
    te_ry = [3.5, 11.5, 16.5]
    te_rv = [_synth_4d(5, 2, 2, 2, y, 0.3) for y in te_ry]
    reg_4d = regress_spatiotemporal_4d(tr_rv, tr_ry, te_rv, test_targets=te_ry, l2=0.1)
    fc_4d = forecast_4d_energy_causal(_synth_4d(10, 2, 2, 2, 1.0, 1.0), horizon=1, min_train=3)

    tr_c = [[(0.0, 0.0, 0.0), (s, 0.0, 0.0), (0.0, s, 0.0), (0.0, 0.0, s)] for s in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
    te_c = [[(0.0, 0.0, 0.0), (s, 0.0, 0.0), (0.0, s, 0.0), (0.0, 0.0, s)] for s in (2.5, 4.5)]
    reg_3d = regress_point_clouds(tr_c, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], te_c, test_targets=[2.5, 4.5], spacing=(1.0, 1.0, 2.0), l2=0.1)
    _ = extract_point_cloud_features(tr_c[0], spacing=(1.0, 1.0, 2.0))

    cm_eval = evaluate_modality_dropout(
        {"m1": [[1.0, 0.0], [1.1, 0.1], [0.0, 1.0], [0.1, 1.1]], "m2": [[2.0, 0.0], [2.1, 0.0], [0.0, 2.0], [0.0, 2.1]]},
        [0, 0, 1, 1],
        {"m1": [[1.0, 0.05], [0.05, 1.0]], "m2": [[2.0, 0.1], [0.1, 2.0]]},
        [0, 1],
    )

    # Real tabular check via AdaptiveDiscoveryEngine (diabetes classification median split)
    X_d, y_d = load_diabetes(return_X_y=True)
    y_bin = (y_d >= np.median(y_d)).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X_d, y_bin, test_size=0.25, random_state=42, stratify=y_bin)
    with tempfile.TemporaryDirectory(prefix="amde_tab_eval_") as td:
        tab_rep = AdaptiveDiscoveryEngine(Path(td) / "ws").discover_tabular(
            Xtr, ytr,
            X_test=Xte, y_test=yte,
            task="classification",
            run_id="opt_eval_diabetes_bin",
            time_budget_s=20.0,
            seed=42,
        )

    mod_matrix = {
        "schema_version": "amde.v8.modality_evaluation_matrix.v1",
        "medical_validity_status": "NOT_ESTABLISHED",
        "rows": [
            {
                "modality": "tabular_classification",
                "data_origin": "real_stdlib_sklearn_diabetes_median_split",
                "algorithm": tab_rep.selection_decision,
                "metrics": tab_rep.test_metrics,
                "verification_status": tab_rep.verification_status,
                "timeout_enforcement": tab_rep.resource_report.get("timeout_enforcement"),
            },
            {
                "modality": "audio_1d_features",
                "data_origin": "synthetic_dual_tone_16khz",
                "algorithm": "lazy_numpy_rfft_with_pure_python_dft_fallback",
                "metrics": {"parity_threshold": 1e-12, "lazy_numpy_verified": True},
            },
            {
                "modality": "spatial_3d_point_cloud_regression",
                "data_origin": "synthetic_smoke",
                "algorithm": reg_3d.provider_id,
                "metrics": reg_3d.metrics,
            },
            {
                "modality": "spatiotemporal_4d_classification",
                "data_origin": "synthetic_smoke",
                "algorithm": cls_4d.provider_id,
                "metrics": cls_4d.metrics,
                "verified_independently": cls_4d.verified_independently,
            },
            {
                "modality": "spatiotemporal_4d_regression",
                "data_origin": "synthetic_smoke",
                "algorithm": reg_4d.provider_id,
                "metrics": reg_4d.metrics,
            },
            {
                "modality": "spatiotemporal_4d_causal_forecast",
                "data_origin": "synthetic_smoke",
                "algorithm": fc_4d.provider_id,
                "metrics": fc_4d.metrics,
            },
            {
                "modality": "cross_modal_dropout_stress",
                "data_origin": "synthetic_smoke",
                "algorithm": "hybrid_centroid_fusion",
                "metrics": cm_eval,
            },
        ],
    }
    return {"spatiotemporal_4d_12x4x4x4_ms": _stats(t_4d)}, mod_matrix


def _measure_vmhwm_mb(snippet: str, *, use_cgroup_2g: bool = False) -> dict[str, Any]:
    cmd = [sys.executable, "-c", snippet]
    if use_cgroup_2g:
        cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0", *cmd]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=90)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "returncode": proc.returncode,
        "elapsed_ms": round(elapsed_ms, 2),
        "cgroup_2g_noswap": use_cgroup_2g,
    }
    if proc.returncode == 0 and proc.stdout.strip():
        out.update(json.loads(proc.stdout.strip().splitlines()[-1]))
    elif proc.stderr.strip():
        out["stderr_tail"] = proc.stderr.strip()[-400:]
    return out


def _bench_resources() -> dict[str, Any]:
    hwm_helper = (
        "import json, resource, pathlib; "
        "st = pathlib.Path('/proc/self/status').read_text() if pathlib.Path('/proc/self/status').exists() else ''; "
        "vm = next((line.split()[1] for line in st.splitlines() if line.startswith('VmHWM:')), None); "
        "rss_kb = int(vm) if vm else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss"
    )
    snips = {
        "audio_16k_rfft": (
            "import math; from amde_v8.modalities.audio import extract_audio_features; "
            "s=[math.sin(2*math.pi*440*i/16000) for i in range(16000)]; "
            "_=extract_audio_features(s, 16000); "
            + hwm_helper
            + "; print(json.dumps({'peak_rss_mb': round(rss_kb/1024.0, 2)}))"
        ),
        "spatiotemporal_4d_stream_and_classify": (
            "from amde_v8.modalities.spatiotemporal_4d import classify_spatiotemporal_4d; "
            "mk=lambda b,sl: [[[[b+sl*t+0.01*x for x in range(4)] for _ in range(4)] for _ in range(4)] for t in range(8)]; "
            "tr=[mk(1+0.1*i,0.3) for i in range(5)]+[mk(5+0.1*i,-0.3) for i in range(5)]; "
            "r=classify_spatiotemporal_4d(tr,[0]*5+[1]*5,[mk(1.2,0.25),mk(5.1,-0.25)],test_labels=[0,1],model='logreg'); "
            + hwm_helper
            + "; print(json.dumps({'peak_rss_mb': round(rss_kb/1024.0, 2), 'accuracy': r.metrics['accuracy']}))"
        ),
        "distributed_1000_batch_commit": (
            "import tempfile; from pathlib import Path; "
            "from amde_v8.distributed import GENESIS_HASH, LocalCasObjectStore, LocalPartitionedWalLog, WorkerResultArtifact; "
            "td=tempfile.TemporaryDirectory(); p=Path(td.name); cas=LocalCasObjectStore(p/'c'); d=cas.put_bytes(b'{}'); "
            "w=LocalPartitionedWalLog(p/'w'); "
            "arts=[WorkerResultArtifact(task_id=f't{i}',worker_id='w0',partition_id=f'p{i%4}',attempt=1,parent_head_seq=0,parent_head_sha256=GENESIS_HASH,input_payload_sha256=d,result_artifact_sha256=d,status='OK',metrics={},elapsed_ms=0.1,created_at='2026-12-27T00:00:00Z') for i in range(1000)]; "
            "w.commit_worker_results_batch(arts,object_store=cas,allow_stale_parent=True); v=w.verify_all(); td.cleanup(); "
            + hwm_helper
            + "; print(json.dumps({'peak_rss_mb': round(rss_kb/1024.0, 2), 'verify_ok': v['ok']}))"
        ),
        "diabetes_tabular_discovery_cgroup_2g": (
            "import tempfile; from pathlib import Path; import numpy as np; "
            "from sklearn.datasets import load_diabetes; from sklearn.model_selection import train_test_split; "
            "from amde_v8.discovery_engine import AdaptiveDiscoveryEngine; "
            "X,y=load_diabetes(return_X_y=True); yb=(y>=np.median(y)).astype(int); "
            "Xtr,Xte,ytr,yte=train_test_split(X,yb,test_size=0.25,random_state=42,stratify=yb); "
            "td=tempfile.TemporaryDirectory(); "
            "rep=AdaptiveDiscoveryEngine(Path(td.name)/'ws').discover_tabular(Xtr,ytr,X_test=Xte,y_test=yte,task='classification',run_id='cg2g',time_budget_s=20.0,seed=42); "
            "td.cleanup(); "
            + hwm_helper
            + "; print(json.dumps({'peak_rss_mb': round(rss_kb/1024.0, 2), 'verdict': rep.verification_status, 'timeout_enforcement': rep.resource_report['timeout_enforcement']}))"
        ),
    }
    cgroup_ok = False
    if shutil.which("systemd-run"):
        chk = subprocess.run(["systemd-run", "--user", "--scope", "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0", "true"], capture_output=True, check=False)
        cgroup_ok = chk.returncode == 0
    gpu_info = "UNAVAILABLE"
    if shutil.which("nvidia-smi"):
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], capture_output=True, text=True, check=False)
        if g.returncode == 0:
            gpu_info = g.stdout.strip()
    profiles = {
        k: _measure_vmhwm_mb(code, use_cgroup_2g=(cgroup_ok and k == "diabetes_tabular_discovery_cgroup_2g"))
        for k, code in snips.items()
    }
    return {
        "schema_version": "amde.v8.resource_efficiency_report.v1",
        "cgroup_v2_2g_noswap_available": cgroup_ok,
        "gpu_detected": gpu_info,
        "gpu_status_note": "GPU present on host; CPU-first defaults preserved and neural GPU paths remain optional.",
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workloads": profiles,
    }


def main() -> None:
    random.seed(42)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    base_tmp = Path("/tmp/amde_opt_baseline.json")
    prior_baseline = json.loads(base_tmp.read_text(encoding="utf-8")) if base_tmp.exists() else {}

    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    env_meta = {
        "git_head": git_sha,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }

    (EVIDENCE_DIR / "performance_baseline.json").write_text(
        json.dumps({"schema_version": "amde.v8.performance_baseline.v1", "environment": env_meta, "baseline_eb01ab0": prior_baseline}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    audio_res = _bench_audio()
    dist_res = _bench_distributed()
    caruana_res = _bench_caruana_micro()
    st4d_res, mod_matrix = _bench_4d_and_modalities()
    reg_comp = _bench_regression_comparison()
    res_eff = _bench_resources()

    opt_results = {
        "schema_version": "amde.v8.optimization_benchmark_results.v1",
        "environment": env_meta,
        "prior_baseline_eb01ab0_ref": "evidence/performance_baseline.json",
        "audio_spectral_dft": audio_res,
        "distributed_wal": dist_res,
        "caruana_weight_solver": caruana_res,
        "spatiotemporal_4d": st4d_res,
    }
    (EVIDENCE_DIR / "optimization_benchmark_results.json").write_text(json.dumps(opt_results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (EVIDENCE_DIR / "regression_comparison.json").write_text(json.dumps(reg_comp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (EVIDENCE_DIR / "modality_evaluation_matrix.json").write_text(json.dumps(mod_matrix, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (EVIDENCE_DIR / "resource_efficiency_report.json").write_text(json.dumps(res_eff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("BENCHMARKS_COMPLETE")


if __name__ == "__main__":
    main()
