"""WP-003 Tests: Parity, extreme IEEE-754 robustness, DoS guards, and 10-trial Rust-vs-Python benchmark."""

from __future__ import annotations

import json
import math
import random
import statistics
import time

import pytest

from amde_v8.native_kernels import (
    backend_used,
    dataset_fingerprint_f64,
    eval_tree_ensemble_f64,
    nd_chunk_stats_f64,
    reset_native_kernels_cache,
    sparse_csr_spmm_f64,
)


def _require_rust() -> None:
    reset_native_kernels_cache()
    if backend_used() != "rust":
        pytest.skip("Rust extension '_amde_v75_core' with V8 kernels is not on sys.path")


def _sample_tree_model(objective: str = "identity", *, n_trees: int = 8, n_feats: int = 6, seed: int = 7) -> str:
    rng = random.Random(seed)

    def _build(depth: int) -> dict:
        if depth >= 3:
            return {"leaf_value": round(rng.uniform(-1.5, 1.5), 6)}
        return {
            "split_feature": rng.randrange(n_feats),
            "threshold": round(rng.uniform(-2.0, 2.0), 6),
            "decision_type": "<=" if rng.random() < 0.7 else "<",
            "default_left": bool(rng.random() < 0.5),
            "left": _build(depth + 1),
            "right": _build(depth + 1),
        }

    return json.dumps(
        {
            "base_score": 0.25,
            "objective": objective,
            "trees": [_build(0) for _ in range(n_trees)],
        }
    )


def _median_iqr_ms(samples_ms: list[float]) -> tuple[float, float]:
    s = sorted(samples_ms)
    med = statistics.median(s)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    return med, q3 - q1


def test_wp003_python_fallback_validation_and_extremes() -> None:
    model = json.dumps(
        {
            "base_score": 0.5,
            "objective": "identity",
            "trees": [
                {
                    "split_feature": 0,
                    "threshold": 1.0,
                    "decision_type": "<=",
                    "default_left": False,
                    "left": {"leaf_value": -1.5},
                    "right": {"leaf_value": 2.0},
                }
            ],
        }
    )
    preds = eval_tree_ensemble_f64(model, [[1.0], [1.0 + 1e-12], [math.nan]], backend="python_fallback")
    assert preds == [-1.0, 2.5, 2.5]

    # Extreme values never overflow/underflow in nd_chunk_stats_f64 or dataset_fingerprint_f64.
    mean_lo, std_lo, mn_lo, mx_lo, rms_lo = nd_chunk_stats_f64([1e-320, 1e-320, 2e-320], backend="python_fallback")
    assert mn_lo == 1e-320 and mx_lo == 2e-320
    assert math.isfinite(mean_lo) and mean_lo > 0.0 and math.isfinite(std_lo) and math.isfinite(rms_lo)

    mean_hi, std_hi, mn_hi, mx_hi, rms_hi = nd_chunk_stats_f64([-1e307, 1e307], backend="python_fallback")
    assert (mean_hi, std_hi, mn_hi, mx_hi, rms_hi) == (0.0, 1e307, -1e307, 1e307, 1e307)

    rows = [
        [1e-320, 5.0, math.nan],
        [1e-150, 5.0, math.nan],
        [1.0, 5.0, math.nan],
        [1e150, 5.0, math.nan],
        [1e307, 5.0, math.nan],
        [-1e307, 5.0, math.nan],
    ]
    fp = dataset_fingerprint_f64(rows, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], backend="python_fallback")
    assert len(fp) == 64 and all(math.isfinite(v) for v in fp)

    # Validation & anti-DoS checks (Python fallback).
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64("{bad json", [], backend="python_fallback")
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64(model, [[math.inf]], backend="python_fallback")
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64(json.dumps({"base_score": 0.0, "objective": "softmax", "trees": []}), [], backend="python_fallback")

    # Depth > 64 rejected cleanly (no RecursionError).
    deep = {"leaf_value": 1.0}
    for _ in range(66):
        deep = {"split_feature": 0, "threshold": 0.0, "left": deep, "right": {"leaf_value": 0.0}}
    with pytest.raises(ValueError, match="depth"):
        eval_tree_ensemble_f64(json.dumps({"base_score": 0.0, "objective": "identity", "trees": [deep]}), [[0.0]], backend="python_fallback")

    # CSR out-of-bounds, non-monotonic, and ragged x rejected cleanly.
    with pytest.raises(ValueError):
        sparse_csr_spmm_f64(2, [0, 2, 3], [0, 99, 1], [1.0, 1.0, 1.0], [[1.0], [2.0], [3.0]], backend="python_fallback")
    with pytest.raises(ValueError):
        sparse_csr_spmm_f64(2, [0, 2, 1], [0, 1], [1.0, 1.0], [[1.0], [2.0]], backend="python_fallback")
    with pytest.raises(ValueError):
        sparse_csr_spmm_f64(1, [0, 1], [0], [1.0], [[1.0, 2.0], [3.0]], backend="python_fallback")


def test_wp003_rust_vs_python_exact_parity_and_errors() -> None:
    _require_rust()
    rng = random.Random(123)

    # 1. eval_tree_ensemble_f64: identity (0-ULP bit-exact!) and sigmoid (<= 1e-12)
    m_id = _sample_tree_model("identity", n_trees=12, n_feats=6, seed=11)
    m_sig = _sample_tree_model("sigmoid", n_trees=12, n_feats=6, seed=19)
    feats = [[rng.uniform(-3.0, 3.0) if rng.random() > 0.1 else math.nan for _ in range(6)] for _ in range(80)]
    r_id = eval_tree_ensemble_f64(m_id, feats, backend="rust")
    p_id = eval_tree_ensemble_f64(m_id, feats, backend="python_fallback")
    assert r_id == p_id, f"Expected 0-ULP bit-exact identity tree parity, max diff={max(abs(a-b) for a,b in zip(r_id, p_id, strict=True))}"

    r_sig = eval_tree_ensemble_f64(m_sig, feats, backend="rust")
    p_sig = eval_tree_ensemble_f64(m_sig, feats, backend="python_fallback")
    max_sig = max(abs(a - b) for a, b in zip(r_sig, p_sig, strict=True))
    assert max_sig <= 1e-12

    # 2. nd_chunk_stats_f64 across extreme finite scales
    max_stats_rel = 0.0
    for vec in (
        [1e-320, 1e-320, 2e-320],
        [1e-150, -2e-150, 3e-150, 0.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [1e150, -1e150, 0.5e150],
        [-1e307, 1e307],
        [0.0, -0.0, 0.0],
    ):
        rv = nd_chunk_stats_f64(vec, backend="rust")
        pv = nd_chunk_stats_f64(vec, backend="python_fallback")
        for a, b in zip(rv, pv, strict=True):
            denom = max(1.0, abs(b))
            rel = abs(a - b) / denom
            max_stats_rel = max(max_stats_rel, rel)
            assert rel <= 1e-12, (vec, rv, pv)

    # 3. dataset_fingerprint_f64 with NaN, constant, all-NaN, and 1e-320..1e307 values
    rows = [
        [1e-320, 5.0, math.nan, rng.uniform(-10, 10)],
        [1e-150, 5.0, math.nan, math.nan],
        [1.0, 5.0, math.nan, rng.uniform(-10, 10)],
        [1e150, 5.0, math.nan, rng.uniform(-10, 10)],
        [1e307, 5.0, math.nan, rng.uniform(-10, 10)],
        [-1e307, 5.0, math.nan, rng.uniform(-10, 10)],
    ]
    y = [1.0, 2.5, math.nan, 4.0, -1.0, 3.0]
    r_fp = dataset_fingerprint_f64(rows, y, backend="rust")
    p_fp = dataset_fingerprint_f64(rows, y, backend="python_fallback")
    assert len(r_fp) == 64 and len(p_fp) == 64
    max_fp = max(abs(a - b) for a, b in zip(r_fp, p_fp, strict=True))
    assert max_fp <= 1e-12, f"dataset_fingerprint max diff={max_fp}"

    # 4. sparse_csr_spmm_f64 parity
    n_rows, n_cols, k = 15, 12, 5
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for _ in range(n_rows):
        for c in sorted(rng.sample(range(n_cols), 3)):
            indices.append(c)
            data.append(rng.uniform(-2.0, 2.0))
        indptr.append(len(indices))
    x = [[rng.uniform(-5.0, 5.0) for _ in range(k)] for _ in range(n_cols)]
    r_sp = sparse_csr_spmm_f64(n_rows, indptr, indices, data, x, backend="rust")
    p_sp = sparse_csr_spmm_f64(n_rows, indptr, indices, data, x, backend="python_fallback")
    max_sp = max(abs(a - b) for rr, pr in zip(r_sp, p_sp, strict=True) for a, b in zip(rr, pr, strict=True))
    assert max_sp <= 1e-12
    print(
        "PARITY_MAX_DIFFS="
        + json.dumps(
            {
                "eval_tree_identity_exact": r_id == p_id,
                "eval_tree_sigmoid_max_abs": max_sig,
                "nd_chunk_stats_max_rel": max_stats_rel,
                "dataset_fingerprint_max_abs": max_fp,
                "sparse_csr_spmm_max_abs": max_sp,
            },
            sort_keys=True,
        )
    )

    # 5. Rust PyValueError parity on malformed/hostile inputs
    deep = {"leaf_value": 1.0}
    for _ in range(66):
        deep = {"split_feature": 0, "threshold": 0.0, "left": deep, "right": {"leaf_value": 0.0}}
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64(json.dumps({"base_score": 0.0, "objective": "identity", "trees": [deep]}), [[0.0]], backend="rust")
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64("{bad", [], backend="rust")
    with pytest.raises(ValueError):
        eval_tree_ensemble_f64(m_id, [[math.inf] * 6], backend="rust")
    with pytest.raises(ValueError):
        sparse_csr_spmm_f64(2, [0, 2, 3], [0, 99, 1], [1.0, 1.0, 1.0], [[1.0], [2.0], [3.0]], backend="rust")
    with pytest.raises(ValueError):
        nd_chunk_stats_f64([1.0, math.nan], backend="rust")
    with pytest.raises(ValueError):
        dataset_fingerprint_f64(rows, [1.0], backend="rust")


def test_wp003_interleaved_10_trial_benchmark() -> None:
    _require_rust()
    rng = random.Random(2026)

    model_json = _sample_tree_model("sigmoid", n_trees=40, n_feats=12, seed=99)
    feats = [[rng.uniform(-3.0, 3.0) for _ in range(12)] for _ in range(500)]
    fp_rows = [[rng.uniform(-100.0, 100.0) if rng.random() > 0.05 else math.nan for _ in range(16)] for _ in range(250)]
    fp_y = [rng.uniform(-10.0, 10.0) for _ in range(250)]
    chunk_vals = [rng.uniform(-1e6, 1e6) for _ in range(20_000)]

    n_rows, n_cols, k = 300, 300, 16
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for _ in range(n_rows):
        for c in sorted(rng.sample(range(n_cols), 8)):
            indices.append(c)
            data.append(rng.uniform(-1.0, 1.0))
        indptr.append(len(indices))
    x_mat = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(n_cols)]

    benches = {
        "eval_tree_ensemble_f64": lambda b: eval_tree_ensemble_f64(model_json, feats, backend=b),
        "dataset_fingerprint_f64": lambda b: dataset_fingerprint_f64(fp_rows, fp_y, backend=b),
        "nd_chunk_stats_f64": lambda b: nd_chunk_stats_f64(chunk_vals, backend=b),
        "sparse_csr_spmm_f64": lambda b: sparse_csr_spmm_f64(n_rows, indptr, indices, data, x_mat, backend=b),
    }

    summary: dict[str, dict[str, float]] = {}
    for name, fn in benches.items():
        # Warmup
        fn("rust")
        fn("python_fallback")
        rust_ms: list[float] = []
        py_ms: list[float] = []
        for trial in range(10):
            order = ("rust", "python_fallback") if trial % 2 == 0 else ("python_fallback", "rust")
            for bk in order:
                t0 = time.perf_counter()
                fn(bk)
                dt = (time.perf_counter() - t0) * 1000.0
                (rust_ms if bk == "rust" else py_ms).append(dt)
        r_med, r_iqr = _median_iqr_ms(rust_ms)
        p_med, p_iqr = _median_iqr_ms(py_ms)
        speedup = p_med / max(1e-9, r_med)
        summary[name] = {
            "rust_median_ms": round(r_med, 3),
            "rust_iqr_ms": round(r_iqr, 3),
            "py_median_ms": round(p_med, 3),
            "py_iqr_ms": round(p_iqr, 3),
            "speedup_x": round(speedup, 2),
        }
    print("BENCH_WP003=" + json.dumps(summary, sort_keys=True))
    assert all(v["rust_median_ms"] > 0.0 and v["py_median_ms"] > 0.0 for v in summary.values())
