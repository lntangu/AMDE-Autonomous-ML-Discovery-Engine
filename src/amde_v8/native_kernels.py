"""AMDE V8 Lazy Native Rust Kernel Bridge (`_amde_v75_core`) with Exact Pure-Python Fallbacks.

Zero eager heavy-ML imports (`numpy`, `sklearn`, `torch`, `lightgbm`, `scipy`, `PIL`, `amde.aim_ultra`).
Exposes 4 overflow-guarded, bounds-checked fp64 kernels backed by `rust/amde_v75_core` when a
contract-compatible `_amde_v75_core` extension is importable, or exact pure-Python stdlib fallbacks:

1. `eval_tree_ensemble_f64(model_json, features)`
2. `dataset_fingerprint_f64(rows, y)`
3. `nd_chunk_stats_f64(values)`
4. `sparse_csr_spmm_f64(n_rows, indptr, indices, data, x)`
"""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

_MAX_MODEL_JSON_BYTES = 16 * 1024 * 1024
_MAX_TREES = 10_000
_MAX_TREE_DEPTH = 64
_MAX_TOTAL_NODES = 200_000
_MAX_DENSE_OUTPUT_ELEMS = 64 * 1024 * 1024

_REQUIRED_KERNEL_NAMES = (
    "eval_tree_ensemble_f64",
    "dataset_fingerprint_f64",
    "nd_chunk_stats_f64",
    "sparse_csr_spmm_f64",
)

_CACHED_RUST_MOD: Any = None
_CACHED_RUST_RESOLVED = False


def reset_native_kernels_cache() -> None:
    """Clear cached native kernel module lookup (useful for tests & dynamic wheel loading)."""
    global _CACHED_RUST_MOD, _CACHED_RUST_RESOLVED
    _CACHED_RUST_MOD = None
    _CACHED_RUST_RESOLVED = False


def _get_rust_kernels_mod() -> Any | None:
    global _CACHED_RUST_MOD, _CACHED_RUST_RESOLVED
    if _CACHED_RUST_RESOLVED:
        return _CACHED_RUST_MOD
    from amde_v75.compute import load_verified_native_core

    mod = load_verified_native_core()
    if mod is not None and all(callable(getattr(mod, name, None)) for name in _REQUIRED_KERNEL_NAMES):
        _CACHED_RUST_MOD = mod
    else:
        _CACHED_RUST_MOD = None
    _CACHED_RUST_RESOLVED = True
    return _CACHED_RUST_MOD


def backend_used() -> str:
    """Return active backend name: `'rust'` or `'python_fallback'`."""
    return "rust" if _get_rust_kernels_mod() is not None else "python_fallback"


def _resolve_backend(backend: str | None) -> Any | None:
    if backend is None or backend == "auto":
        return _get_rust_kernels_mod()
    if backend == "python_fallback":
        return None
    if backend == "rust":
        mod = _get_rust_kernels_mod()
        if mod is None:
            raise RuntimeError("Rust backend '_amde_v75_core' with V8 additive kernels is unavailable")
        return mod
    raise ValueError(f"Unsupported backend {backend!r}; expected None, 'auto', 'rust', or 'python_fallback'")


def _require_real_not_bool(v: Any, label: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{label} must be a real float/int (not bool), got {v!r}")
    return float(v)


def _require_finite(v: Any, label: str) -> float:
    fv = _require_real_not_bool(v, label)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {fv!r}")
    return fv


def _require_not_inf(v: Any, label: str) -> float:
    fv = _require_real_not_bool(v, label)
    if math.isinf(fv):
        raise ValueError(f"{label} must not be infinite, got {fv!r}")
    return fv


def _require_index(v: Any, label: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {v!r}")
    return int(v)


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _validate_tree_node(node: Any, n_feats: int | None) -> tuple[dict[str, Any], int]:
    """Iteratively validate a tree node (enforcing depth and node count caps without recursion)."""
    if not isinstance(node, dict):
        raise ValueError("Tree node must be a JSON object")
    node_count = 0
    stack: list[tuple[Any, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if not isinstance(cur, dict):
            raise ValueError("Tree node must be a JSON object")
        if depth > _MAX_TREE_DEPTH:
            raise ValueError(f"Tree depth exceeds maximum allowed ({_MAX_TREE_DEPTH})")
        node_count += 1
        if node_count > _MAX_TOTAL_NODES:
            raise ValueError(f"Tree node count exceeds maximum allowed ({_MAX_TOTAL_NODES})")
        has_leaf = "leaf_value" in cur and cur["leaf_value"] is not None
        split_keys = ("split_feature", "threshold", "left", "right")
        has_any_split = any(cur.get(k) is not None for k in (*split_keys, "decision_type", "default_left"))
        if has_leaf:
            if has_any_split:
                raise ValueError("Leaf node must not define split fields")
            _require_finite(cur["leaf_value"], "leaf_value")
        else:
            if any(cur.get(k) is None for k in split_keys):
                raise ValueError("Internal tree node must define split_feature, threshold, left, and right")
            sf = _require_index(cur["split_feature"], "split_feature")
            if n_feats is not None and sf >= n_feats:
                raise ValueError(f"split_feature {sf} out of bounds for feature width {n_feats}")
            _require_finite(cur["threshold"], "threshold")
            dtype = cur.get("decision_type", "<=")
            if dtype is None:
                dtype = "<="
            if dtype not in ("<=", "<"):
                raise ValueError(f"Unsupported decision_type {dtype!r}; allowed: '<=' or '<'")
            dl = cur.get("default_left", True)
            if dl is not None and not isinstance(dl, bool):
                raise ValueError(f"default_left must be a bool, got {dl!r}")
            stack.append((cur["right"], depth + 1))
            stack.append((cur["left"], depth + 1))
    return node, node_count


def _py_eval_tree_ensemble_f64(model_json: str, features: Sequence[Sequence[float]]) -> list[float]:
    if not isinstance(model_json, str):
        raise ValueError("model_json must be a str")
    if len(model_json.encode("utf-8")) > _MAX_MODEL_JSON_BYTES:
        raise ValueError(f"model_json exceeds {_MAX_MODEL_JSON_BYTES} byte limit")
    try:
        model = json.loads(model_json)
    except ValueError as exc:
        raise ValueError(f"Malformed model JSON: {exc}") from exc
    if not isinstance(model, dict):
        raise ValueError("model_json root must be an object")
    base_score = _require_finite(model.get("base_score", 0.0), "base_score")
    objective = model.get("objective", "identity")
    if objective not in ("identity", "sigmoid"):
        raise ValueError(f"Unsupported objective {objective!r}; allowed: 'identity' or 'sigmoid'")
    trees = model.get("trees")
    if not isinstance(trees, list):
        raise ValueError("model JSON 'trees' must be a list")
    if len(trees) > _MAX_TREES:
        raise ValueError(f"Tree count {len(trees)} exceeds maximum allowed ({_MAX_TREES})")

    clean_rows: list[list[float]] = []
    n_feats: int | None = None
    for r_idx, row in enumerate(features):
        if n_feats is None:
            n_feats = len(row)
        elif len(row) != n_feats:
            raise ValueError(f"Ragged features row {r_idx}: {len(row)} != {n_feats}")
        clean_rows.append([_require_not_inf(v, f"features[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])

    total_nodes = 0
    for tree in trees:
        _, cnt = _validate_tree_node(tree, n_feats)
        total_nodes += cnt
        if total_nodes > _MAX_TOTAL_NODES:
            raise ValueError(f"Total tree nodes exceed maximum allowed ({_MAX_TOTAL_NODES})")

    if not clean_rows:
        return []

    out: list[float] = []
    for row in clean_rows:
        acc = base_score
        for tree in trees:
            cur = tree
            while True:
                lv = cur.get("leaf_value")
                if lv is not None:
                    acc += float(lv)
                    break
                sf = cur["split_feature"]
                th = float(cur["threshold"])
                val = row[sf]
                if math.isnan(val):
                    go_left = True if cur.get("default_left", True) is None else bool(cur.get("default_left", True))
                else:
                    dtype = cur.get("decision_type", "<=") or "<="
                    go_left = (val <= th) if dtype == "<=" else (val < th)
                cur = cur["left"] if go_left else cur["right"]
        if not math.isfinite(acc):
            raise ValueError("Tree ensemble raw score overflowed to non-finite value")
        out.append(_stable_sigmoid(acc) if objective == "sigmoid" else acc)
    return out


def _py_nd_chunk_stats_f64(values: Sequence[float]) -> tuple[float, float, float, float, float]:
    n = len(values)
    if n == 0:
        raise ValueError("values must be non-empty")
    clean: list[float] = []
    min_v = math.inf
    max_v = -math.inf
    max_abs = 0.0
    for i, raw in enumerate(values):
        v = _require_finite(raw, f"values[{i}]")
        clean.append(v)
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v
        av = abs(v)
        if av > max_abs:
            max_abs = av
    if max_abs == 0.0:
        return (0.0, 0.0, min_v, max_v, 0.0)
    inv_n = 1.0 / float(n)
    sum_u = 0.0
    sum_u2 = 0.0
    for v in clean:
        u = v / max_abs
        sum_u += u
        sum_u2 += u * u
    mean_u = sum_u * inv_n
    rms_u = math.sqrt(sum_u2 * inv_n)
    var_u = 0.0
    for v in clean:
        d = (v / max_abs) - mean_u
        var_u += d * d
    std_u = math.sqrt(var_u * inv_n)
    mean = mean_u * max_abs
    std = std_u * max_abs
    rms = rms_u * max_abs
    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(min_v) and math.isfinite(max_v) and math.isfinite(rms)):
        raise ValueError("Computed chunk statistics overflowed to non-finite value")
    return (mean, std, min_v, max_v, rms)


def _log_mag(v: float) -> float:
    av = abs(v)
    if av == 0.0:
        return 0.0
    scaled = (math.log10(av) + 324.0) / 632.0
    if scaled < 0.0:
        return 0.0
    if scaled > 1.0:
        return 1.0
    return scaled


def _slog_mag(v: float) -> float:
    if v == 0.0:
        return 0.0
    mag = _log_mag(v)
    return mag if v > 0.0 else -mag


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - float(lo)
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _summary8(vals: Sequence[float]) -> list[float]:
    if not vals:
        return [0.0] * 8
    s = sorted(vals)
    mean, std, min_v, max_v, rms = _py_nd_chunk_stats_f64(s)
    return [
        mean,
        std,
        min_v,
        _quantile_sorted(s, 0.25),
        _quantile_sorted(s, 0.50),
        _quantile_sorted(s, 0.75),
        max_v,
        rms,
    ]


def _scaled_moments(vals: Sequence[float]) -> tuple[float, float, float, float, float, float, float]:
    """Return (mean, std, min, max, skew, excess_kurt, rms) safe across 1e-320..f64::MAX."""
    n = len(vals)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    min_v = vals[0]
    max_v = vals[0]
    max_abs = 0.0
    for v in vals:
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v
        av = abs(v)
        if av > max_abs:
            max_abs = av
    if max_abs == 0.0:
        return (0.0, 0.0, min_v, max_v, 0.0, 0.0, 0.0)
    inv_n = 1.0 / float(n)
    sum_u = 0.0
    sum_u2 = 0.0
    for v in vals:
        u = v / max_abs
        sum_u += u
        sum_u2 += u * u
    mean_u = sum_u * inv_n
    rms_u = math.sqrt(sum_u2 * inv_n)
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for v in vals:
        d = (v / max_abs) - mean_u
        d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2
    m2 *= inv_n
    m3 *= inv_n
    m4 *= inv_n
    std_u = math.sqrt(m2)
    if std_u == 0.0 or m2 == 0.0:
        skew = 0.0
        kurt = 0.0
    else:
        skew = _clamp(m3 / (m2 * std_u), -100.0, 100.0)
        kurt = _clamp((m4 / (m2 * m2)) - 3.0, -100.0, 1000.0)
    return (mean_u * max_abs, std_u * max_abs, min_v, max_v, skew, kurt, rms_u * max_abs)


def _scaled_abs_pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    max_x = max(abs(v) for v in xs)
    max_y = max(abs(v) for v in ys)
    if max_x == 0.0 or max_y == 0.0:
        return 0.0
    inv_n = 1.0 / float(n)
    mx = sum(v / max_x for v in xs) * inv_n
    my = sum(v / max_y for v in ys) * inv_n
    sxy = 0.0
    sxx = 0.0
    syy = 0.0
    for x, y in zip(xs, ys, strict=True):
        dx = (x / max_x) - mx
        dy = (y / max_y) - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx == 0.0 or syy == 0.0:
        return 0.0
    r = abs(sxy / math.sqrt(sxx * syy))
    return _clamp(r, 0.0, 1.0)


def _py_dataset_fingerprint_f64(rows: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
    n_rows = len(rows)
    if n_rows == 0:
        raise ValueError("rows must be non-empty")
    if len(y) != n_rows:
        raise ValueError(f"rows/y length mismatch: {n_rows} != {len(y)}")
    n_cols = len(rows[0])
    if n_cols == 0:
        raise ValueError("rows must have at least one feature column")

    clean_rows: list[list[float]] = []
    for r_idx, row in enumerate(rows):
        if len(row) != n_cols:
            raise ValueError(f"Ragged row {r_idx}: {len(row)} != {n_cols}")
        clean_rows.append([_require_not_inf(v, f"rows[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    clean_y = [_require_not_inf(v, f"y[{i}]") for i, v in enumerate(y)]

    total_cells = float(n_rows * n_cols)
    total_nan = 0
    all_nan_cols = 0
    const_cols = 0
    any_nan_cols = 0
    complete_cols = 0
    fin_fracs: list[float] = []
    col_means: list[float] = []
    col_stds: list[float] = []
    col_skews: list[float] = []
    col_kurts: list[float] = []
    abs_corrs: list[float] = []

    for c_idx in range(n_cols):
        col_vals: list[float] = []
        pair_x: list[float] = []
        pair_y: list[float] = []
        nan_cnt = 0
        for r_idx in range(n_rows):
            v = clean_rows[r_idx][c_idx]
            if math.isnan(v):
                nan_cnt += 1
            else:
                col_vals.append(v)
                yv = clean_y[r_idx]
                if not math.isnan(yv):
                    pair_x.append(v)
                    pair_y.append(yv)
        total_nan += nan_cnt
        if nan_cnt > 0:
            any_nan_cols += 1
        else:
            complete_cols += 1
        fin_fracs.append(float(len(col_vals)) / float(n_rows))
        if not col_vals:
            all_nan_cols += 1
            const_cols += 1
            continue
        mean, std, min_v, max_v, skew, kurt, _ = _scaled_moments(col_vals)
        if min_v == max_v:
            const_cols += 1
        col_means.append(_slog_mag(mean))
        col_stds.append(_log_mag(std))
        col_skews.append(skew)
        col_kurts.append(kurt)
        abs_corrs.append(_scaled_abs_pearson(pair_x, pair_y))

    y_fin = [v for v in clean_y if not math.isnan(v)]
    y_nan_rate = float(n_rows - len(y_fin)) / float(n_rows)
    y_mean, y_std, y_min, y_max, y_skew, y_kurt, y_rms = _scaled_moments(y_fin)
    if y_fin:
        y_sorted = sorted(y_fin)
        uniq = 1
        for i in range(1, len(y_sorted)):
            if y_sorted[i] != y_sorted[i - 1]:
                uniq += 1
        y_uniq_ratio = float(uniq) / float(len(y_fin))
    else:
        y_uniq_ratio = 0.0

    row_rms_mags: list[float] = []
    for row in clean_rows:
        r_fin = [v for v in row if not math.isnan(v)]
        if not r_fin:
            row_rms_mags.append(0.0)
        else:
            _, _, _, _, rms = _py_nd_chunk_stats_f64(r_fin)
            row_rms_mags.append(_log_mag(rms))

    ff_sum = _summary8(fin_fracs)
    ff_sum[7] = float(complete_cols) / float(n_cols)

    corr_s = _summary8(abs_corrs)
    row_s = _summary8(row_rms_mags)

    fp: list[float] = [
        math.log1p(float(n_rows)),
        math.log1p(float(n_cols)),
        math.log1p(float(n_rows) / float(n_cols)),
        float(total_nan) / total_cells,
        float(all_nan_cols) / float(n_cols),
        float(const_cols) / float(n_cols),
        float(any_nan_cols) / float(n_cols),
        y_nan_rate,
    ]
    fp.extend(ff_sum)
    fp.extend(_summary8(col_means))
    fp.extend(_summary8(col_stds))
    fp.extend(_summary8(col_skews))
    fp.extend(_summary8(col_kurts))
    fp.extend([
        _slog_mag(y_mean),
        _log_mag(y_std),
        _slog_mag(y_min),
        _slog_mag(y_max),
        y_skew,
        y_kurt,
        _log_mag(y_rms),
        y_uniq_ratio,
    ])
    fp.extend([corr_s[0], corr_s[1], corr_s[6], corr_s[4]])
    fp.extend([row_s[0], row_s[1], row_s[2], row_s[6]])
    return fp


def _py_sparse_csr_spmm_f64(
    n_rows: int,
    indptr: Sequence[int],
    indices: Sequence[int],
    data: Sequence[float],
    x: Sequence[Sequence[float]],
) -> list[list[float]]:
    nr = _require_index(n_rows, "n_rows")
    if len(indptr) != nr + 1:
        raise ValueError(f"indptr length {len(indptr)} != n_rows + 1 ({nr + 1})")
    nnz = len(data)
    if len(indices) != nnz:
        raise ValueError(f"indices length {len(indices)} != data length {nnz}")
    ip = [_require_index(v, f"indptr[{i}]") for i, v in enumerate(indptr)]
    if ip[0] != 0 or ip[nr] != nnz:
        raise ValueError(f"CSR indptr endpoints invalid: indptr[0]={ip[0]}, indptr[{nr}]={ip[nr]}, nnz={nnz}")
    for r in range(nr):
        if ip[r] > ip[r + 1]:
            raise ValueError(f"CSR indptr not monotonic at row {r}: {ip[r]} > {ip[r + 1]}")

    n_cols = len(x)
    clean_data = [_require_finite(v, f"data[{i}]") for i, v in enumerate(data)]
    clean_idx: list[int] = []
    for i, raw_c in enumerate(indices):
        c = _require_index(raw_c, f"indices[{i}]")
        if c >= n_cols:
            raise ValueError(f"CSR column index {c} out of bounds for x height {n_cols}")
        clean_idx.append(c)

    k = len(x[0]) if n_cols > 0 else 0
    if nr * k > _MAX_DENSE_OUTPUT_ELEMS:
        raise ValueError(f"Output matrix size {nr}x{k} exceeds cap ({_MAX_DENSE_OUTPUT_ELEMS})")
    clean_x: list[list[float]] = []
    for r_i, row in enumerate(x):
        if len(row) != k:
            raise ValueError(f"Ragged x row {r_i}: {len(row)} != {k}")
        clean_x.append([_require_finite(v, f"x[{r_i}][{j}]") for j, v in enumerate(row)])

    if k == 0:
        return [[] for _ in range(nr)]

    out: list[list[float]] = []
    for r in range(nr):
        acc = [0.0] * k
        start, end = ip[r], ip[r + 1]
        for p in range(start, end):
            a_val = clean_data[p]
            xr = clean_x[clean_idx[p]]
            for j in range(k):
                acc[j] += a_val * xr[j]
        for j, val in enumerate(acc):
            if not math.isfinite(val):
                raise ValueError(f"CSR SpMM output overflowed to non-finite value at ({r},{j})")
        out.append(acc)
    return out


def eval_tree_ensemble_f64(
    model_json: str,
    features: Sequence[Sequence[float]],
    *,
    backend: str | None = None,
) -> list[float]:
    mod = _resolve_backend(backend)
    if mod is not None:
        return list(mod.eval_tree_ensemble_f64(model_json, [list(r) for r in features]))
    return _py_eval_tree_ensemble_f64(model_json, features)


def dataset_fingerprint_f64(
    rows: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    backend: str | None = None,
) -> list[float]:
    mod = _resolve_backend(backend)
    if mod is not None:
        return list(mod.dataset_fingerprint_f64([list(r) for r in rows], list(y)))
    return _py_dataset_fingerprint_f64(rows, y)


def nd_chunk_stats_f64(
    values: Sequence[float],
    *,
    backend: str | None = None,
) -> tuple[float, float, float, float, float]:
    mod = _resolve_backend(backend)
    if mod is not None:
        res = mod.nd_chunk_stats_f64(list(values))
        return (float(res[0]), float(res[1]), float(res[2]), float(res[3]), float(res[4]))
    return _py_nd_chunk_stats_f64(values)


def sparse_csr_spmm_f64(
    n_rows: int,
    indptr: Sequence[int],
    indices: Sequence[int],
    data: Sequence[float],
    x: Sequence[Sequence[float]],
    *,
    backend: str | None = None,
) -> list[list[float]]:
    mod = _resolve_backend(backend)
    if mod is not None:
        return [list(r) for r in mod.sparse_csr_spmm_f64(n_rows, list(indptr), list(indices), list(data), [list(r) for r in x])]
    return _py_sparse_csr_spmm_f64(n_rows, indptr, indices, data, x)


__all__ = [
    "backend_used",
    "dataset_fingerprint_f64",
    "eval_tree_ensemble_f64",
    "nd_chunk_stats_f64",
    "reset_native_kernels_cache",
    "sparse_csr_spmm_f64",
]
