#!/usr/bin/env python3
"""Phase AN: Reproducible Multi-Family & Modality Benchmark Runner (AMDE V8 FULL).

Measures real held-out performance, runtime, and resource metadata across:
1. Tabular classification (`breast_cancer`, `wine`) & regression (`diabetes`) across
   linear, tree, ensemble, MLP, and installed optional GBDT providers (`lightgbm`,
   `xgboost`, `catboost`).
2. Unsupervised clustering & anomaly detection (`make_blobs`, unsupervised metrics only).
3. Time-series forecasting (expanding-window temporal CV, zero future leakage).
4. Optimization (gradient + derivative-free families on convex sphere & non-convex Rosenbrock).
5. Modality pipelines (text, image_2d, audio, video, graph, spatial_3d, spatiotemporal_4d, cross_modal).
6. Out-of-core chunked N-D execution (1 MB disk-backed stream in 64 KB bounded chunks).
7. External competitor availability honesty check (AutoGluon / auto-sklearn / FLAML / H2O).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

from amde_v75.resources import ResourceControllerV2
from amde_v8.adaptive_compute import probe_os_hard_limit_capability
from amde_v8.algorithm_ecosystem import (
    run_derivative_free_optimizer,
    run_gradient_optimizer,
    run_supervised_eval,
    run_unsupervised_eval,
)
from amde_v8.capability_registry import build_default_capability_registry
from amde_v8.modalities.audio import classify_audio
from amde_v8.modalities.cross_modal import cross_modal_retrieval, fuse_multimodal_classify
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.image_2d import classify_images
from amde_v8.modalities.spatial_3d import classify_point_clouds
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.text import classify_text
from amde_v8.modalities.timeseries import evaluate_temporal_cv
from amde_v8.modalities.video import classify_videos
from amde_v8.nd_data import NDTensorContract
from amde_v8.nd_engine import ChunkedNDArrayStore
from amde_v8.primitive_library import compose_primitives, verify_and_promote_composition

ROOT = Path(__file__).resolve().parents[1]


def _check_external_competitors() -> dict[str, dict[str, Any]]:
    comps = {}
    for pkg in ("autogluon", "autosklearn", "flaml", "h2o"):
        avail = importlib.util.find_spec(pkg) is not None
        comps[pkg] = {
            "installed": avail,
            "status": "AVAILABLE" if avail else "NOT_INSTALLED_IN_ENV_NO_RESULT_CLAIMED",
        }
    return comps


def run_benchmark(*, seed: int = 42) -> dict[str, Any]:
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine, make_blobs
    from sklearn.model_selection import train_test_split

    t_start = time.perf_counter()
    results: dict[str, Any] = {
        "schema": "amde-v8-global-benchmark/1.0.0",
        "seed": seed,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "os_enforcement_probe": probe_os_hard_limit_capability(),
        "external_automl_competitors": _check_external_competitors(),
    }

    # 1. Tabular classification
    opt_gbdt = [p for p in ("lightgbm", "xgboost", "catboost") if importlib.util.find_spec(p) is not None]
    clf_algos = ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting", "mlp"] + opt_gbdt
    optional_provider_errors: dict[str, str] = {}

    def _safe_eval(algo: str, task: str, Xtr: Any, ytr: Any, Xte: Any, yte: Any) -> dict[str, Any]:
        try:
            return {**run_supervised_eval(algo, task, Xtr, ytr, Xte, yte, seed=seed), "status": "OK"}
        except (OSError, ImportError, RuntimeError) as exc:
            optional_provider_errors[algo] = f"{type(exc).__name__}: {exc}"
            return {"algo_id": algo, "task": task, "status": "UNAVAILABLE_RUNTIME_ERROR", "error": f"{type(exc).__name__}: {exc}"}

    clf_out: dict[str, list[dict[str, Any]]] = {}
    for ds_name, loader in (("breast_cancer", load_breast_cancer), ("wine", load_wine)):
        X, y = loader(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        clf_out[ds_name] = [_safe_eval(a, "classification", Xtr, ytr, Xte, yte) for a in clf_algos]
    results["tabular_classification"] = clf_out

    # 2. Tabular regression
    reg_algos = ["ridge", "elastic_net", "random_forest", "hist_gradient_boosting"] + opt_gbdt
    Xr, yr = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.3, random_state=seed)
    results["tabular_regression"] = {
        "diabetes": [_safe_eval(a, "regression", Xtr, ytr, Xte, yte) for a in reg_algos]
    }
    results["optional_provider_runtime_errors"] = optional_provider_errors

    # 3. Unsupervised
    Xb, _ = make_blobs(n_samples=150, centers=3, random_state=seed)
    results["unsupervised"] = [
        run_unsupervised_eval("kmeans", Xb, n_clusters=3, seed=seed),
        run_unsupervised_eval("gmm", Xb, n_clusters=3, seed=seed),
        run_unsupervised_eval("agglomerative", Xb, n_clusters=3, seed=seed),
        run_unsupervised_eval("isolation_forest", Xb, seed=seed),
    ]

    # 4. Time-series temporal CV
    series = [10.0 + 0.4 * t + 3.0 * math.sin(2.0 * math.pi * t / 7.0) for t in range(72)]
    results["time_series_cv"] = evaluate_temporal_cv(series, horizon=4, min_train=24, season=7).to_dict()["metrics"]

    # 5. Optimization (Rosenbrock 2D + Sphere 4D)
    sphere = lambda x: sum(v * v for v in x)  # noqa: E731
    sphere_g = lambda x: [2.0 * v for v in x]  # noqa: E731
    results["optimization_sphere_4d"] = {
        "gradient": [
            run_gradient_optimizer(m, sphere_g, sphere, [2.0, -2.0, 1.5, -1.0], steps=60, lr=0.15)
            for m in ("sgd", "momentum", "nesterov", "rmsprop", "adam", "adamw", "amsgrad")
        ],
        "derivative_free": [
            run_derivative_free_optimizer(m, sphere, [(-3.0, 3.0)] * 4, budget=160, seed=seed)
            for m in ("random_search", "pattern_search", "differential_evolution", "evolution_strategy", "particle_swarm")
        ],
    }

    # 6. Modality smoke benchmarks
    def _img(lv: float, rv: float):
        return [[[lv if x < 4 else rv] for x in range(8)] for _ in range(8)]

    sr = 1000
    _sine = lambda f: [math.sin(2.0 * math.pi * f * t / sr) for t in range(128)]  # noqa: E731
    v_up = [_img(10 + 40 * t, 10 + 40 * t) for t in range(5)]
    v_dn = [_img(220 - 40 * t, 220 - 40 * t) for t in range(5)]
    g = SimpleGraph(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
    line_pc = [(float(i), 0.0, 0.0) for i in range(10)]
    cube_pc = [(float(x), float(y), float(z)) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    vol_c = [[[1.0, 1.0], [1.0, 1.0]]]
    vol_j = [[[9.0, 9.0], [9.0, 9.0]]]
    tr_m = {"m1": [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], "m2": [[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95]]}
    te_m = {"m1": [[0.92, 0.08], None, [0.05, 0.95]], "m2": [[0.88, 0.12], [0.95, 0.05], None]}

    results["modalities"] = {
        "text": classify_text(["sgd adam momentum", "gradient loss", "sqlite wal ledger", "hash provenance"], ["ml", "ml", "sys", "sys"], ["adam gradient", "wal hash"], ["ml", "sys"]).metrics,
        "image_2d": classify_images([_img(10, 20), _img(220, 240)], ["d", "b"], [_img(12, 22), _img(230, 238)], ["d", "b"]).metrics,
        "audio": classify_audio([_sine(60), _sine(360)], ["low", "high"], [_sine(65), _sine(350)], sample_rate_hz=sr, test_labels=["low", "high"]).metrics,
        "video": classify_videos([v_up, v_dn], ["up", "dn"], [v_up, v_dn], fps=10.0, test_labels=["up", "dn"]).metrics,
        "graph": g.node_classification_label_prop({0: "A", 4: "B"}, [1, 2, 3, 5], ["A", "A", "A", "B"]).metrics,
        "spatial_3d": classify_point_clouds([line_pc, cube_pc], ["line", "cube"], [line_pc, cube_pc], ["line", "cube"]).metrics,
        "spatiotemporal_4d": analyze_spatiotemporal_4d([vol_c, vol_c, vol_c, vol_j, vol_j, vol_j]).metrics,
        "cross_modal_hybrid": fuse_multimodal_classify(tr_m, [0, 0, 1, 1], te_m, [0, 0, 1], fusion="hybrid").metrics,
        "cross_modal_retrieval": cross_modal_retrieval([[1.0, 0.0], [0.0, 1.0]], [[0.99, 0.01], [0.01, 0.99]], top_k=1),
    }

    # 7. Primitive composition held-out check
    comp = compose_primitives("bench-clip-tanh", ["clip_10", "clip_10", "tanh_safe"])
    results["primitive_composition"] = verify_and_promote_composition(comp, [-50.0, -1.0, 0.0, 1.0, 50.0])

    # 8. Out-of-core N-D streaming (131,072 float64 = 1 MiB in 64 KiB chunks)
    with tempfile.TemporaryDirectory() as td:
        n = 131_072
        st = ChunkedNDArrayStore(Path(td) / "nd", NDTensorContract("scientific_array", (n,), ("N",), units="kelvin"), chunk_elements=8192)
        t_nd = time.perf_counter()
        st.write_stream((float(i % 256) for i in range(n)))
        nd_stats = st.compute_streaming_stats(n_hist_bins=8, hist_range=(0.0, 256.0))
        nd_stats["elapsed_ms"] = round((time.perf_counter() - t_nd) * 1000.0, 3)
        nd_stats["array_bytes"] = n * 8
        results["out_of_core_nd_streaming"] = nd_stats

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 3)
    results["memory_report"] = ResourceControllerV2().verify_enforcement(require_hard_limit=False).to_dict()
    return results


def main() -> int:
    ev_dir = ROOT / "evidence"
    ev_dir.mkdir(exist_ok=True)
    bench = run_benchmark(seed=42)
    (ev_dir / "amde_v8_global_benchmark_results.json").write_text(
        json.dumps(bench, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    reg = build_default_capability_registry()
    inv = reg.export_inventory()
    (ev_dir / "AMDE_V8_CAPABILITY_INVENTORY.json").write_text(
        json.dumps({"schema": "amde-v8-capability-inventory/1.0.0", "count": len(inv), "capabilities": inv}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    qual_rows = [
        {
            "capability_id": c["capability_id"],
            "required_profile": c["required_profile"],
            "qualification_status": c["qualification_status"],
            "verification_status": c["verification_status"],
            "runnable_in_env": c["availability"]["runnable"],
            "known_failure_modes": c["known_failure_modes"],
            "evidence_refs": c["evidence_refs"],
        }
        for c in inv
    ]
    (ev_dir / "AMDE_V8_QUALIFICATION_MATRIX.json").write_text(
        json.dumps(
            {
                "schema": "amde-v8-qualification-matrix/1.0.0",
                "total_capabilities": len(qual_rows),
                "external_competitors": bench["external_automl_competitors"],
                "memory_limit_enforced": bench["memory_report"]["memory_limit_enforced"],
                "voi_calibration_status": "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
                "rows": qual_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Benchmark completed in {bench['total_elapsed_s']}s; capabilities={len(inv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
